import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The focused update archive does not duplicate the project's full agent_tools
# module. Add a harmless test double only when that module is not present.
try:
    import agent_tools  # noqa: F401
except ModuleNotFoundError:
    fake_agent_tools = types.ModuleType("agent_tools")
    fake_agent_tools.execute_tool = lambda *args, **kwargs: {"ok": True}
    fake_agent_tools.get_tool_definitions = lambda *args, **kwargs: []
    fake_agent_tools.get_tool_names_for_agent = lambda *args, **kwargs: []
    sys.modules["agent_tools"] = fake_agent_tools

import agent_logger
import model_server
import qwen_runtime


class FakeResponse:
    def __init__(self, events):
        self.status = 200
        self.lines = [
            ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf-8")
            for event in events
        ]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


class FakeProviderResponse:
    def __init__(self, events):
        self.lines = []
        for event in events:
            if event == "[DONE]":
                raw = "data: [DONE]\n\n"
            else:
                raw = "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
            self.lines.append(raw.encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


class AgentLoggingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.old_log_dir = agent_logger._DEFAULT_LOG_DIR
        agent_logger._DEFAULT_LOG_DIR = Path(self.temp_dir.name)
        self.log_path = agent_logger.start_session_logging()

    def tearDown(self):
        agent_logger.stop_session_logging()
        agent_logger._DEFAULT_LOG_DIR = self.old_log_dir
        self.temp_dir.cleanup()

    def test_terminal_output_is_mirrored_to_timestamped_log(self):
        print("AGENT TEST OUTPUT: alpha-β")
        sys.stderr.write("AGENT STDERR OUTPUT\n")
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertIn("AGENT TEST OUTPUT: alpha-β", log_text)
        self.assertIn("AGENT STDERR OUTPUT", log_text)
        self.assertRegex(self.log_path.name, r"math_agent_\d{8}_\d{6}_\d+\.log")

    def test_common_api_key_patterns_are_redacted_in_log_copy(self):
        secret = "sk-or-v1-1234567890abcdefghijklmnop"
        print(f"debug Authorization: Bearer {secret}")
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn(secret, log_text)
        self.assertIn("[REDACTED]", log_text)

    def test_runtime_logs_reasoning_and_public_content_as_separate_channels(self):
        response = FakeResponse([
            {"reasoning_content": "internal reasoning part 1", "reasoning_channel": "reasoning_content"},
            {"reasoning_content": " + part 2", "reasoning_channel": "reasoning_content"},
            {"delta": "PUBLIC ANSWER"},
            {"assistant_message": {"role": "assistant", "content": "PUBLIC ANSWER", "_run_usage": {}}},
            {"done": True},
        ])
        with (
            patch.object(
                qwen_runtime,
                "_get_capabilities",
                return_value={"tool_calling_supported": False, "thinking_mode": "gemma4_control_token"},
            ),
            patch.object(qwen_runtime, "urlopen", return_value=response),
        ):
            result = qwen_runtime.generate_response(
                "system prompt", "user prompt", "Test Agent"
            )

        self.assertEqual(result, "PUBLIC ANSWER")
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertIn("RAW REASONING CONTENT — BEGIN", log_text)
        self.assertIn("RAW REASONING CONTENT — END", log_text)
        self.assertIn("[reasoning_content]", log_text)
        self.assertIn("internal reasoning part 1 + part 2", log_text)
        self.assertIn("PUBLIC ANSWER", log_text)
        self.assertNotIn("internal reasoning part 1", result)

    def test_partial_reasoning_is_logged_when_model_stream_fails(self):
        response = FakeResponse([
            {"reasoning_content": "reasoning before failure", "reasoning_channel": "reasoning_content"},
            {"error": "upstream stream failed"},
        ])
        with (
            patch.object(
                qwen_runtime,
                "_get_capabilities",
                return_value={"tool_calling_supported": False, "thinking_mode": "gemma4_control_token"},
            ),
            patch.object(qwen_runtime, "urlopen", return_value=response),
            self.assertRaises(RuntimeError),
        ):
            qwen_runtime.generate_response("system", "user", "Failing Agent")

        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertIn("reasoning before failure", log_text)
        self.assertIn("RAW REASONING CONTENT — END", log_text)
        self.assertIn("upstream stream failed", log_text)

    def test_model_server_forwards_reasoning_but_does_not_add_it_to_agent_message(self):
        provider_response = FakeProviderResponse([
            {
                "id": "test-response",
                "model": "google/gemma-4-31b-it",
                "choices": [{
                    "delta": {
                        "reasoning_content": "provider internal reasoning",
                        "content": "public model answer",
                        "reasoning_signature": "signature-value",
                    },
                    "finish_reason": None,
                }],
            },
            "[DONE]",
        ])
        captured_reasoning = []
        captured_content = []

        with (
            patch.object(model_server, "urlopen", return_value=provider_response),
            patch.object(model_server, "REQUESTY_API_KEY", "test-key"),
        ):
            assistant_message = model_server.stream_requesty_chat(
                messages=[{"role": "user", "content": "test"}],
                tools=[],
                tool_choice=None,
                max_new_tokens=128,
                on_content_chunk=captured_content.append,
                on_reasoning_chunk=lambda channel, chunk: captured_reasoning.append((channel, chunk)),
            )

        self.assertEqual(captured_reasoning, [("reasoning_content", "provider internal reasoning")])
        self.assertEqual(captured_content, ["public model answer"])
        self.assertEqual(assistant_message["content"], "public model answer")
        self.assertNotIn("reasoning_content", assistant_message)
        self.assertEqual(assistant_message["reasoning_signature"], "signature-value")

    def test_context7_raw_response_logging_is_included(self):
        source = (ROOT / "documentation_search.py").read_text(encoding="utf-8")
        self.assertIn("RAW HTTP RESPONSE — BEGIN", source)
        self.assertIn("print(raw_text)", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
