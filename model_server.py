"""Multi-backend inference server for the LangGraph math agent.

Requesty backend:
- Supports the Requesty model IDs for Nemotron 3 Nano Omni, Gemma 4 31B IT,
  and Nemotron 3.5 Lightning 30B A3B.
- Exposes Requesty's reasoning_effort levels and the NVIDIA-specific inference
  parameters supported by the selected Nemotron model.
- Gemma 4 Thinking is enabled by adding the documented <|think|> control token
  to the system instruction for Gemma 4 model IDs.
- Separate reasoning / reasoning_content deltas are forwarded to the local
  client logger, never to the Agent's public assistant content.
- Native tool calls use Requesty's OpenAI-compatible tools / tool_calls
  contract. The client-side qwen_runtime executes approved tools.

Local Qwen backend:
- Uses Transformers chat templates and Qwen's enable_thinking switch.
- Native Requesty-style tools are not advertised for this backend.

The HTTP interface remains /generate with SSE output and /health for status.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any, Callable


HOST = "127.0.0.1"
PORT = 8765
REQUESTY_API_URL = "https://router.requesty.ai/v1/chat/completions"
DEFAULT_REQUESTY_MODEL = "nemotron-3-nano-omni-30b-a3b-reasoning"
DEFAULT_QWEN_MODEL_PATH = r"C:\Users\DMFRendering\Models\Qwen3-1.7B"
DEFAULT_MAX_NEW_TOKENS = 8000
MAX_REQUEST_SIZE = 2_000_000
REQUEST_TIMEOUT_SECONDS = 600
MAX_MESSAGES = 40
MAX_TOOL_DEFINITIONS = 12

REQUESTY_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
NVIDIA_REASONING_BUDGET_MIN = -1
NVIDIA_REASONING_BUDGET_MAX = 32768

# Requesty model-page output limits. A provider-specific endpoint may impose
# a lower limit, in which case that provider's error is returned by Requesty.
REQUESTY_MODEL_MAX_OUTPUT = {
    "nemotron_omni": 20_000,
    "gemma4": 8_000,
    "nemotron_35": 1_000_000,
}

ACTIVE_BACKEND = "requesty"
ACTIVE_MODEL = DEFAULT_REQUESTY_MODEL
ACTIVE_MODEL_PATH = DEFAULT_QWEN_MODEL_PATH
MAX_NEW_TOKENS = DEFAULT_MAX_NEW_TOKENS
REQUESTY_API_KEY: str | None = None
THINKING_ENABLED = True
TOOL_CALLING_ENABLED = True

# Requesty / provider-specific generation settings, configured through argparse.
REQUESTY_REASONING_EFFORT: str | None = None
REQUESTY_REASONING_BUDGET: int | None = None
REQUESTY_TEMPERATURE: float | None = None
REQUESTY_TOP_P: float | None = None
REQUESTY_TOP_K: int | None = None
REQUESTY_SEED: int | None = None

# Local Qwen objects are initialized only when that backend is selected.
torch = None
tokenizer = None
model = None
DEVICE: Any = "Requesty API"
DTYPE = None
inference_lock = Lock()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-backend inference server for the mathematical agent."
    )
    parser.add_argument(
        "--model",
        choices=("requesty", "qwen"),
        default="requesty",
        help="Inference backend: Requesty API (default) or local Qwen.",
    )
    parser.add_argument(
        "--requesty-model",
        default=DEFAULT_REQUESTY_MODEL,
        help=(
            "Requesty model ID. Supported configured IDs: "
            "nemotron-3-nano-omni-30b-a3b-reasoning, gemma-4-31b-it, "
            "nemotron-3.5-lightning-30b-a3b."
        ),
    )
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--qwen-model-path", default=DEFAULT_QWEN_MODEL_PATH)
    parser.add_argument(
        "--thinking",
        choices=("on", "off"),
        default="on",
        help=(
            "Enable or disable model thinking. Gemma 4 uses <|think|>; "
            "Nemotron 3 Nano Omni uses chat_template_kwargs when disabled; "
            "Nemotron 3.5 uses Requesty's none reasoning effort when disabled; "
            "local Qwen uses enable_thinking. Default: on."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=REQUESTY_REASONING_EFFORTS,
        default=None,
        help=(
            "Requesty reasoning effort: none, low, medium, high, xhigh, or max. "
            "Both Nemotron models list all six levels. Gemma 4 lists high; "
            "none is also supported by Requesty's reasoning interface."
        ),
    )
    parser.add_argument(
        "--reasoning-budget",
        type=int,
        default=None,
        help=(
            "NVIDIA Nemotron reasoning-token budget (-1 to 32768). "
            "Only valid for Nemotron 3 Nano Omni and Nemotron 3.5 Lightning."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature; supported by the selected Requesty endpoints.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional nucleus-sampling value (0, 1].",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-k value; only exposed for Nemotron 3 Nano Omni.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic-generation seed; exposed for the NVIDIA Nemotron models.",
    )
    parser.add_argument(
        "--tool-calling",
        choices=("on", "off"),
        default="on",
        help="Enable Requesty native function/tool calling (default: on).",
    )
    return parser.parse_args()


def _requesty_model_family(model_id: str) -> str | None:
    """Return the configured model family, accepting Requesty and provider IDs."""
    normalized = model_id.casefold()
    if "nemotron-3-nano-omni-30b-a3b-reasoning" in normalized:
        return "nemotron_omni"
    if "gemma-4-31b-it" in normalized:
        return "gemma4"
    if "nemotron-3.5-lightning-30b-a3b" in normalized:
        return "nemotron_35"
    return None


def _is_gemma4_model(model_id: str) -> bool:
    return _requesty_model_family(model_id) == "gemma4"


def _is_nemotron_omni_model(model_id: str) -> bool:
    return _requesty_model_family(model_id) == "nemotron_omni"


def _is_nemotron_35_model(model_id: str) -> bool:
    return _requesty_model_family(model_id) == "nemotron_35"


def _model_supports_native_tools() -> bool:
    # Requesty's current catalog marks all three configured model IDs as
    # supporting native tool/function calling.
    return (
        ACTIVE_BACKEND == "requesty"
        and TOOL_CALLING_ENABLED
        and _requesty_model_family(ACTIVE_MODEL) is not None
    )


def _validate_requesty_options(args) -> tuple[str | None, str | None]:
    """Validate settings against the selected model and return family + effort."""
    family = _requesty_model_family(args.requesty_model)
    if family is None:
        # Keep custom Requesty model IDs usable, but model-specific options cannot
        # be assumed to work for an unlisted model.
        model_specific_options = (
            args.reasoning_budget is not None
            or args.top_k is not None
            or args.seed is not None
        )
        if model_specific_options:
            raise ValueError(
                "--reasoning-budget, --top-k, and --seed are only configured for "
                "the three supported model IDs."
            )

    if family == "gemma4":
        if args.reasoning_budget is not None:
            raise ValueError("--reasoning-budget is not listed for Gemma 4 31B IT.")
        if args.top_k is not None:
            raise ValueError("--top-k is not listed for Gemma 4 31B IT.")
        if args.seed is not None:
            raise ValueError("--seed is not listed for Gemma 4 31B IT on Requesty.")
        if args.reasoning_effort not in (None, "high", "none"):
            raise ValueError(
                "Requesty's Gemma 4 31B IT page lists reasoning effort 'high'; "
                "'none' can be used to disable/minimize reasoning. Other effort "
                "values are not listed for this model."
            )

    if family in ("nemotron_omni", "nemotron_35"):
        if args.reasoning_budget is not None:
            if args.thinking == "off":
                raise ValueError("--reasoning-budget is only meaningful when thinking is enabled.")
            if not (
                NVIDIA_REASONING_BUDGET_MIN
                <= args.reasoning_budget
                <= NVIDIA_REASONING_BUDGET_MAX
            ):
                raise ValueError(
                    "--reasoning-budget must be between -1 and 32768 for Nemotron."
                )
            if args.reasoning_budget >= 0 and args.reasoning_budget >= args.max_new_tokens:
                raise ValueError(
                    "For a non-negative --reasoning-budget, --max-new-tokens must be "
                    "greater than the reasoning budget so room remains for the final answer."
                )
        if args.seed is not None and family not in ("nemotron_omni", "nemotron_35"):
            raise ValueError("--seed is only configured for the NVIDIA Nemotron models.")

    if args.top_k is not None and family != "nemotron_omni":
        raise ValueError("--top-k is only exposed for Nemotron 3 Nano Omni.")
    if args.top_k is not None and args.thinking == "on":
        raise ValueError(
            "The Nemotron 3 Nano Omni model card lists top_k for Instruct mode, "
            "not Thinking mode. Use --thinking off with --top-k, or omit --top-k."
        )
    if args.top_k is not None and args.top_k < 1:
        raise ValueError("--top-k must be greater than zero.")

    if args.temperature is not None:
        if args.temperature < 0:
            raise ValueError("--temperature cannot be negative.")
        if family == "nemotron_35" and args.temperature > 1:
            raise ValueError("Nemotron 3.5 Lightning temperature must not exceed 1.0.")
        if family == "nemotron_omni" and args.temperature > 2:
            raise ValueError("Nemotron 3 Nano Omni temperature must not exceed 2.0.")

    if args.top_p is not None and not (0 < args.top_p <= 1):
        raise ValueError("--top-p must be greater than zero and at most 1.")

    if args.thinking == "off":
        if args.reasoning_effort not in (None, "none"):
            raise ValueError(
                "--thinking off conflicts with a non-none --reasoning-effort. "
                "Use --reasoning-effort none or omit it."
            )
        effective_effort = "none"
    else:
        if args.reasoning_effort == "none":
            raise ValueError(
                "--thinking on conflicts with --reasoning-effort none. "
                "Use --thinking off to disable reasoning."
            )
        effective_effort = args.reasoning_effort

    if family == "gemma4" and args.thinking == "on" and effective_effort is None:
        # Requesty's Gemma 4 catalog lists high as its available effort level.
        effective_effort = "high"

    if args.max_new_tokens > REQUESTY_MODEL_MAX_OUTPUT.get(family, args.max_new_tokens):
        limit = REQUESTY_MODEL_MAX_OUTPUT[family]
        raise ValueError(
            f"--max-new-tokens exceeds the Requesty catalog limit for this model ({limit})."
        )

    return family, effective_effort


def load_model(args):
    global ACTIVE_BACKEND, ACTIVE_MODEL, ACTIVE_MODEL_PATH
    global MAX_NEW_TOKENS, REQUESTY_API_KEY, THINKING_ENABLED
    global TOOL_CALLING_ENABLED
    global REQUESTY_REASONING_EFFORT, REQUESTY_REASONING_BUDGET
    global REQUESTY_TEMPERATURE, REQUESTY_TOP_P, REQUESTY_TOP_K, REQUESTY_SEED
    global torch, tokenizer, model, DEVICE, DTYPE

    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be greater than zero.")
    if not (1 <= args.port <= 65535):
        raise ValueError("--port must be between 1 and 65535.")
    if not isinstance(args.requesty_model, str) or not args.requesty_model.strip():
        raise ValueError("--requesty-model cannot be empty.")

    ACTIVE_BACKEND = args.model
    MAX_NEW_TOKENS = args.max_new_tokens
    ACTIVE_MODEL_PATH = args.qwen_model_path
    THINKING_ENABLED = args.thinking == "on"
    TOOL_CALLING_ENABLED = args.tool_calling == "on"

    if ACTIVE_BACKEND == "requesty":
        family, effective_effort = _validate_requesty_options(args)
        REQUESTY_API_KEY = os.environ.get("REQUESTY_API_KEY", "").strip()
        if not REQUESTY_API_KEY:
            raise RuntimeError(
                "REQUESTY_API_KEY is not set. Add it to Windows User Environment "
                "Variables and open a new PowerShell terminal."
            )

        ACTIVE_MODEL = args.requesty_model.strip()
        REQUESTY_REASONING_EFFORT = effective_effort
        REQUESTY_REASONING_BUDGET = args.reasoning_budget
        REQUESTY_TEMPERATURE = args.temperature
        REQUESTY_TOP_P = args.top_p
        REQUESTY_TOP_K = args.top_k
        REQUESTY_SEED = args.seed
        DEVICE = "Requesty hosted inference"

        print("Selected backend: Requesty")
        print(f"Requesty model: {ACTIVE_MODEL}")
        print("Requesty API key: detected (value hidden)")
        print("Model family:", family or "custom / unclassified")
        print("Thinking:", "enabled" if THINKING_ENABLED else "disabled")
        print("Reasoning effort:", REQUESTY_REASONING_EFFORT or "provider/model default")
        if REQUESTY_REASONING_BUDGET is not None:
            print("Reasoning budget:", REQUESTY_REASONING_BUDGET)
        if REQUESTY_TEMPERATURE is not None:
            print("Temperature:", REQUESTY_TEMPERATURE)
        if REQUESTY_TOP_P is not None:
            print("Top-p:", REQUESTY_TOP_P)
        if REQUESTY_TOP_K is not None:
            print("Top-k:", REQUESTY_TOP_K)
        if REQUESTY_SEED is not None:
            print("Seed:", REQUESTY_SEED)
        print(
            "Native tool calling:",
            "enabled" if _model_supports_native_tools() else "disabled for this model/backend",
        )
        return

    # Requesty-only parameters must not be silently ignored by local Qwen.
    if any(
        value is not None
        for value in (
            args.reasoning_effort,
            args.reasoning_budget,
            args.temperature,
            args.top_p,
            args.top_k,
            args.seed,
        )
    ):
        raise ValueError(
            "--reasoning-effort, --reasoning-budget, --temperature, --top-p, "
            "--top-k, and --seed are Requesty backend options; omit them with --model qwen."
        )

    import torch as torch_module
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not Path(ACTIVE_MODEL_PATH).is_dir():
        raise FileNotFoundError(f"Qwen model directory not found: {ACTIVE_MODEL_PATH}")

    torch = torch_module
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32
    print(f"Loading local Qwen model from: {ACTIVE_MODEL_PATH}")
    print(f"Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(ACTIVE_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ACTIVE_MODEL_PATH,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.to(DEVICE)
    model.eval()
    ACTIVE_MODEL = "Qwen3-1.7B"
    TOOL_CALLING_ENABLED = False
    print("Qwen3-1.7B loaded successfully.")
    print("Local Qwen native tool calling is not exposed by this server build.")
    print("Qwen Thinking:", "enabled" if THINKING_ENABLED else "disabled")


def _apply_gemma4_thinking(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the documented Gemma 4 thinking control token to the system turn."""
    result = copy.deepcopy(messages)
    if not THINKING_ENABLED or not _is_gemma4_model(ACTIVE_MODEL):
        return result

    for message in result:
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str) and not content.lstrip().startswith("<|think|>"):
                message["content"] = "<|think|>\n" + content
            return result

    result.insert(0, {"role": "system", "content": "<|think|>"})
    return result


def _validate_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list.")
    if len(messages) > MAX_MESSAGES:
        raise ValueError(f"messages cannot contain more than {MAX_MESSAGES} items.")

    validated: list[dict[str, Any]] = []
    allowed_roles = {"system", "user", "assistant", "tool"}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] must be an object.")
        role = message.get("role")
        if role not in allowed_roles:
            raise ValueError(f"messages[{index}].role is invalid.")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError(f"messages[{index}].content must be a string, list, or null.")
        validated.append(copy.deepcopy(message))
    if not any(item.get("role") == "user" for item in validated):
        raise ValueError("messages must include at least one user message.")
    return validated


def _validate_tools(tools: Any) -> list[dict[str, Any]]:
    if tools in (None, []):
        return []
    if not _model_supports_native_tools():
        raise ValueError("Native tool calling is not enabled or supported by the selected backend/model.")
    if not isinstance(tools, list) or len(tools) > MAX_TOOL_DEFINITIONS:
        raise ValueError(f"tools must be a list with at most {MAX_TOOL_DEFINITIONS} definitions.")

    validated = []
    seen_names = set()
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError(f"tools[{index}] must use type='function'.")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ValueError(f"tools[{index}].function must be an object.")
        name = function.get("name")
        if not isinstance(name, str) or not name or len(name) > 64:
            raise ValueError(f"tools[{index}].function.name is invalid.")
        if name in seen_names:
            raise ValueError(f"Duplicate tool name: {name}")
        seen_names.add(name)
        parameters = function.get("parameters")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError(f"tools[{index}].function.parameters must be a JSON object schema.")
        validated.append(copy.deepcopy(tool))
    return validated


def _extract_delta_text(delta: dict[str, Any]) -> str:
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                value = item.get("text")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    return ""


def stream_requesty_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str | None,
    max_new_tokens: int,
    on_content_chunk: Callable[[str], None] | None = None,
    on_reasoning_chunk: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Collect one OpenAI-compatible streaming assistant message.

    The client receives structured tool_calls separately from content. Raw text
    containing strings that resemble tool tokens is never parsed as a call.
    """
    request_messages = _apply_gemma4_thinking(messages)
    payload: dict[str, Any] = {
        "model": ACTIVE_MODEL,
        "messages": request_messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": min(max_new_tokens, MAX_NEW_TOKENS),
    }

    # Requesty reasoning control. These are separate from max_tokens: effort is
    # categorical, while the NVIDIA budget is a token ceiling for internal thought.
    if REQUESTY_REASONING_EFFORT is not None:
        payload["reasoning_effort"] = REQUESTY_REASONING_EFFORT

    family = _requesty_model_family(ACTIVE_MODEL)
    if REQUESTY_REASONING_BUDGET is not None:
        payload["reasoning_budget"] = REQUESTY_REASONING_BUDGET
    if REQUESTY_TEMPERATURE is not None:
        payload["temperature"] = REQUESTY_TEMPERATURE
    if REQUESTY_TOP_P is not None:
        payload["top_p"] = REQUESTY_TOP_P
    if REQUESTY_SEED is not None:
        payload["seed"] = REQUESTY_SEED

    # The current NVIDIA model card exposes top_k for the Omni model only.
    if REQUESTY_TOP_K is not None and family == "nemotron_omni":
        payload["top_k"] = REQUESTY_TOP_K

    # Nemotron 3 Nano Omni defaults to thinking mode. Its model card documents
    # chat_template_kwargs.enable_thinking=false as the disable control.
    if family == "nemotron_omni" and not THINKING_ENABLED:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"

    request = Request(
        REQUESTY_API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {REQUESTY_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "X-Title": "Math Agent",
        },
        method="POST",
    )

    received_done = False
    content_parts: list[str] = []
    tool_call_parts: dict[int, dict[str, Any]] = {}
    reasoning_signature: str | None = None
    usage_summary: dict[str, Any] = {}

    # Keep transport diagnostics for provider responses that finish without
    # public assistant content or a structured tool call. Reasoning channel
    # chunks are forwarded only to the client-side console logger; they are
    # never mixed into public content or returned in assistant_message.
    response_id: str | None = None
    response_model: str | None = None
    finish_reasons: list[str] = []
    event_count = 0
    choice_count = 0
    reasoning_channel_seen = False
    reasoning_character_count = 0

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue

                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    received_done = True
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError as error:
                    raise RuntimeError(f"Requesty returned invalid SSE JSON: {data[:500]}") from error

                event_count += 1
                if isinstance(event.get("id"), str):
                    response_id = event["id"]
                if isinstance(event.get("model"), str):
                    response_model = event["model"]

                if event.get("error"):
                    api_error = event["error"]
                    if isinstance(api_error, dict):
                        message = api_error.get("message", str(api_error))
                    else:
                        message = str(api_error)
                    raise RuntimeError(f"Requesty API error: {message}")

                usage = event.get("usage")
                if isinstance(usage, dict):
                    # Forward provider usage to qwen_runtime so it can be
                    # aggregated in the per-problem experiment report.
                    usage_summary = copy.deepcopy(usage)
                    total_tokens = usage.get("total_tokens", "unknown")
                    cost = usage.get("cost", "unknown")
                    details = usage.get("completion_tokens_details") or {}
                    reasoning_tokens = (
                        details.get("reasoning_tokens")
                        if isinstance(details, dict)
                        else None
                    )
                    if reasoning_tokens is None:
                        reasoning_tokens = usage.get("reasoning_tokens")
                    suffix = (
                        f"; reasoning tokens: {reasoning_tokens}"
                        if reasoning_tokens is not None
                        else ""
                    )
                    print(
                        f"\n[Requesty] Usage: {total_tokens} tokens; "
                        f"cost: ${cost}{suffix}"
                    )

                for choice in event.get("choices", []):
                    choice_count += 1
                    finish_reason = choice.get("finish_reason")
                    if isinstance(finish_reason, str) and finish_reason:
                        finish_reasons.append(finish_reason)

                    delta = choice.get("delta") or {}
                    for reasoning_key in ("reasoning", "reasoning_content"):
                        reasoning_value = delta.get(reasoning_key)
                        if isinstance(reasoning_value, str) and reasoning_value:
                            reasoning_text = reasoning_value
                        elif isinstance(reasoning_value, (list, dict)) and reasoning_value:
                            # Preserve non-string provider payloads exactly as
                            # readable JSON instead of silently discarding them.
                            reasoning_text = json.dumps(reasoning_value, ensure_ascii=False)
                        else:
                            reasoning_text = ""

                        if reasoning_text:
                            reasoning_channel_seen = True
                            reasoning_character_count += len(reasoning_text)
                            if on_reasoning_chunk is not None:
                                on_reasoning_chunk(reasoning_key, reasoning_text)

                    text_chunk = _extract_delta_text(delta)
                    if text_chunk:
                        content_parts.append(text_chunk)
                        # Public content remains a separate stream.
                        if on_content_chunk is not None:
                            on_content_chunk(text_chunk)

                    # Preserve provider reasoning signatures for the tool loop.
                    signature = delta.get("reasoning_signature")
                    if isinstance(signature, str) and signature:
                        reasoning_signature = signature
                    raw_calls = delta.get("tool_calls") or []
                    for raw_call in raw_calls:
                        if not isinstance(raw_call, dict):
                            continue
                        index = raw_call.get("index", 0)
                        if not isinstance(index, int) or index < 0:
                            continue
                        current = tool_call_parts.setdefault(
                            index,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        call_id = raw_call.get("id")
                        if isinstance(call_id, str) and call_id:
                            current["id"] = call_id
                        raw_function = raw_call.get("function") or {}
                        if isinstance(raw_function, dict):
                            name_part = raw_function.get("name")
                            argument_part = raw_function.get("arguments")
                            if isinstance(name_part, str):
                                current["function"]["name"] += name_part
                            if isinstance(argument_part, str):
                                current["function"]["arguments"] += argument_part

        if not received_done:
            raise RuntimeError(
                "Requesty stream ended without the [DONE] marker. The response may be incomplete."
            )

    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Requesty returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Could not connect to Requesty: {error.reason}") from error

    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
    }

    if tool_call_parts:
        ordered_calls = []
        for index in sorted(tool_call_parts):
            call = tool_call_parts[index]
            if not call.get("id"):
                raise RuntimeError(
                    f"Requesty returned a tool call without a call ID (index {index})."
                )
            if not call["function"].get("name"):
                raise RuntimeError(f"Requesty returned a tool call without a function name (index {index}).")
            ordered_calls.append(call)
        assistant_message["tool_calls"] = ordered_calls

    if reasoning_signature:
        assistant_message["reasoning_signature"] = reasoning_signature

    # Private transport metadata. qwen_runtime removes this before putting
    # the assistant message into the provider conversation history.
    assistant_message["_run_usage"] = usage_summary

    if assistant_message.get("content") is None and not assistant_message.get("tool_calls"):
        # Return enough non-sensitive metadata to distinguish common causes:
        # reasoning-only output, an output-token limit, a provider stop with no
        # public channel, or a response that contained no choices at all.
        usage_diagnostics = {
            key: usage_summary.get(key)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cost",
                "reasoning_tokens",
            )
            if key in usage_summary
        }
        completion_details = usage_summary.get("completion_tokens_details")
        if isinstance(completion_details, dict) and "reasoning_tokens" in completion_details:
            usage_diagnostics["reasoning_tokens"] = completion_details.get("reasoning_tokens")

        diagnostics = {
            "request_id": response_id,
            "response_model": response_model,
            "finish_reasons": finish_reasons,
            "event_count": event_count,
            "choice_count": choice_count,
            "reasoning_channel_seen": reasoning_channel_seen,
            "reasoning_character_count": reasoning_character_count,
            "usage": usage_diagnostics,
            "thinking_enabled": THINKING_ENABLED,
            "reasoning_effort": REQUESTY_REASONING_EFFORT,
            "reasoning_budget": REQUESTY_REASONING_BUDGET,
            "model_max_tokens": min(max_new_tokens, MAX_NEW_TOKENS),
        }
        raise RuntimeError(
            "Requesty completed but returned no public assistant content or structured tool calls. "
            "Any available reasoning channel was forwarded separately for local observation, "
            "not used as the Agent response. Non-sensitive diagnostics: "
            + json.dumps(diagnostics, ensure_ascii=False, default=str)
            + ". Try one controlled comparison with --thinking off. "
            "If it still happens, share these diagnostics; do not increase retries blindly."
        )

    return assistant_message


def generate_qwen_response(messages: list[dict[str, Any]], max_new_tokens: int) -> str:
    """Generate one local Qwen response. This backend currently exposes no tools."""
    from transformers import TextIteratorStreamer

    with inference_lock:
        model_messages = copy.deepcopy(messages)
        try:
            inputs = tokenizer.apply_chat_template(
                model_messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=THINKING_ENABLED,
                return_tensors="pt",
                return_dict=True,
            )
        except TypeError:
            # Older Transformers chat templates may not expose enable_thinking.
            inputs = tokenizer.apply_chat_template(
                model_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            print("[Model Server] Tokenizer does not expose enable_thinking; using its default template behavior.")

        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_errors: list[Exception] = []
        generation_config = copy.deepcopy(model.generation_config)
        generation_config.do_sample = False
        generation_config.temperature = None
        generation_config.top_p = None
        generation_config.top_k = None
        generation_config.max_new_tokens = min(max_new_tokens, MAX_NEW_TOKENS)
        generation_config.pad_token_id = tokenizer.eos_token_id

        def generate():
            try:
                with torch.inference_mode():
                    model.generate(**inputs, generation_config=generation_config, streamer=streamer)
            except Exception as error:
                generation_errors.append(error)
                streamer.end()

        thread = Thread(target=generate, daemon=True)
        thread.start()
        chunks = []
        try:
            for chunk in streamer:
                if chunk:
                    chunks.append(chunk)
        finally:
            thread.join()

        if generation_errors:
            raise RuntimeError("Local Qwen generation failed.") from generation_errors[0]

        return "".join(chunks).strip()


def stream_generation(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str | None,
    max_new_tokens: int,
    on_content_chunk: Callable[[str], None] | None = None,
    on_reasoning_chunk: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    if ACTIVE_BACKEND == "requesty":
        return stream_requesty_chat(
            messages, tools, tool_choice, max_new_tokens,
            on_content_chunk=on_content_chunk,
            on_reasoning_chunk=on_reasoning_chunk,
        )
    if ACTIVE_BACKEND == "qwen":
        if tools:
            raise RuntimeError("Native tool calling is only enabled on the Requesty backend in this version.")
        return {"role": "assistant", "content": generate_qwen_response(messages, max_new_tokens)}
    raise RuntimeError(f"Unsupported backend: {ACTIVE_BACKEND}")


class ModelRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format_string, *args):
        print("[Model Server]", format_string % args)

    def send_json(self, status_code: int, data: dict[str, Any]):
        response = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(response)

    def write_sse(self, data: dict[str, Any]):
        message = ("data: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode("utf-8")
        self.wfile.write(f"{len(message):X}\r\n".encode("ascii"))
        self.wfile.write(message)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def finish_stream(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            family = _requesty_model_family(ACTIVE_MODEL) if ACTIVE_BACKEND == "requesty" else None
            self.send_json(
                200,
                {
                    "status": "ready",
                    "backend": ACTIVE_BACKEND,
                    "model": ACTIVE_MODEL,
                    "model_family": family,
                    "model_loaded": model is not None if ACTIVE_BACKEND == "qwen" else True,
                    "device": str(DEVICE),
                    "thinking_enabled": bool(THINKING_ENABLED),
                    "thinking_mode": (
                        "gemma4_control_token" if family == "gemma4" and THINKING_ENABLED
                        else "nemotron_omni_chat_template_kwargs" if family == "nemotron_omni" and not THINKING_ENABLED
                        else "requesty_reasoning_effort" if ACTIVE_BACKEND == "requesty" and not THINKING_ENABLED
                        else "transformers_enable_thinking" if ACTIVE_BACKEND == "qwen" and THINKING_ENABLED
                        else "off"
                    ),
                    "reasoning_effort": REQUESTY_REASONING_EFFORT if ACTIVE_BACKEND == "requesty" else None,
                    "reasoning_budget": REQUESTY_REASONING_BUDGET if ACTIVE_BACKEND == "requesty" else None,
                    "tool_calling_supported": _model_supports_native_tools(),
                    "tool_calling_protocol": "openai_compatible_structured_tool_calls" if _model_supports_native_tools() else None,
                },
            )
        else:
            self.send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        if self.path != "/generate":
            self.send_json(404, {"error": "Endpoint not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length <= 0 or content_length > MAX_REQUEST_SIZE:
                self.send_json(413, {"error": "Invalid request size"})
                return
            request_data = self.rfile.read(content_length)
            payload = json.loads(request_data.decode("utf-8"))
            requested_tokens = payload.get("max_new_tokens", MAX_NEW_TOKENS)
            if not isinstance(requested_tokens, int) or isinstance(requested_tokens, bool) or requested_tokens < 1:
                raise ValueError("max_new_tokens must be a positive integer.")

            if "messages" in payload:
                messages = _validate_messages(payload.get("messages"))
            else:
                system_prompt = payload.get("system_prompt")
                user_prompt = payload.get("user_prompt")
                if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
                    raise ValueError("system_prompt and user_prompt must be strings.")
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

            tools = _validate_tools(payload.get("tools", []))
            tool_choice = payload.get("tool_choice", "auto")
            if tool_choice not in {None, "auto", "none", "required"}:
                raise ValueError("tool_choice must be auto, none, required, or null.")
            if not tools:
                tool_choice = None

        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": f"Invalid generation request: {error}"})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        connected = True
        try:
            assistant_message = stream_generation(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_new_tokens=min(requested_tokens, MAX_NEW_TOKENS),
                on_content_chunk=lambda chunk: self.write_sse({"delta": chunk}),
                on_reasoning_chunk=lambda channel, chunk: self.write_sse(
                    {"reasoning_content": chunk, "reasoning_channel": channel}
                ),
            )
            self.write_sse({"assistant_message": assistant_message})
            self.write_sse({"done": True})
        except Exception as error:
            print(f"[Model Server] Generation error: {error}")
            if connected:
                try:
                    self.write_sse({"error": str(error)})
                except OSError:
                    connected = False
        finally:
            if connected:
                try:
                    self.finish_stream()
                except OSError:
                    pass


class ModelHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    args = parse_args()
    load_model(args)
    server = ModelHTTPServer((args.host, args.port), ModelRequestHandler)
    print("\nModel Server is running.")
    print(f"Backend: {ACTIVE_BACKEND}")
    print(f"Model: {ACTIVE_MODEL}")
    print(f"Endpoint: http://{args.host}:{args.port}")
    print(f"Health check: http://{args.host}:{args.port}/health")
    print("Press CTRL+C to stop the server.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Model Server...")
    finally:
        server.server_close()
        print("Model Server stopped.")


if __name__ == "__main__":
    main()
