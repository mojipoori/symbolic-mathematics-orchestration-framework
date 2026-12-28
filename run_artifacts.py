"""Per-problem run logging and metrics for the LangGraph Math Agent.

Creates one directory per input problem under ./runs/<timestamp>_<model>_<id>/
containing console.txt, result.json, result.csv, llm_calls.jsonl, and metadata.json.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ACTIVE_RUN: "RunRecorder | None" = None
_ACTIVE_LOCK = threading.RLock()


def _safe_slug(value: Any, fallback: str = "unknown-model") -> str:
    text = str(value or fallback).strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-._")
    return (text or fallback)[:72]


def _as_int(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def get_model_server_info() -> dict[str, Any]:
    """Read the selected model from the local server health endpoint."""
    base_url = os.environ.get("MATH_AGENT_MODEL_SERVER_URL", "http://127.0.0.1:8765").rstrip("/")
    request = Request(f"{base_url}/health", headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=2.5) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {"model": os.environ.get("MATH_AGENT_MODEL", "unknown-model"), "backend": "unknown"}


class Tee:
    """Duplicate text to the original terminal and a UTF-8 log file."""
    def __init__(self, terminal_stream, log_stream):
        self.terminal_stream = terminal_stream
        self.log_stream = log_stream

    def write(self, text: str) -> int:
        if not text:
            return 0
        written = self.terminal_stream.write(text)
        self.log_stream.write(_ANSI_RE.sub("", text))
        self.log_stream.flush()
        return len(text) if written is None else written

    def flush(self) -> None:
        try:
            self.terminal_stream.flush()
        finally:
            self.log_stream.flush()

    def isatty(self) -> bool:
        try:
            return bool(self.terminal_stream.isatty())
        except Exception:
            return False

    def fileno(self):
        return self.terminal_stream.fileno()

    @property
    def encoding(self):
        return getattr(self.terminal_stream, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.terminal_stream, "errors", "replace")

    def writable(self) -> bool:
        return True


class RunRecorder:
    def __init__(
        self,
        problem: str,
        workflow: str = "langgraph_math_agent",
        output_root: str | Path | None = None,
    ):
        self.problem = str(problem or "")
        self.workflow = workflow
        self.problem_id = str(uuid.uuid4())
        self.started_at = datetime.now().astimezone()
        self.started_monotonic = time.monotonic()
        self.server_info = get_model_server_info()
        self.model = str(self.server_info.get("model") or "unknown-model")
        self.backend = self.server_info.get("backend")

        project_root = Path(__file__).resolve().parent
        configured_output_root = output_root or os.environ.get("MATH_AGENT_RUNS_DIR")
        self.output_root = Path(configured_output_root) if configured_output_root else project_root / "runs"
        timestamp = self.started_at.strftime("%Y%m%d_%H%M%S_%f")
        folder_name = f"{timestamp}_{_safe_slug(self.model)}_{self.problem_id[:8]}"
        self.run_dir = self.output_root / folder_name
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self.console_path = self.run_dir / "console.txt"
        self.json_path = self.run_dir / "result.json"
        self.csv_path = self.run_dir / "result.csv"
        self.metadata_path = self.run_dir / "metadata.json"
        self.calls_path = self.run_dir / "llm_calls.jsonl"

        self._log_file = self.console_path.open("w", encoding="utf-8", buffering=1)
        self._old_stdout = None
        self._old_stderr = None
        self._closed = False
        self._finished = False
        self._lock = threading.RLock()

        self.llm_calls = 0
        self.total_tokens: int | None = 0
        self.prompt_tokens: int | None = 0
        self.completion_tokens: int | None = 0
        self.reasoning_tokens: int | None = 0
        self.tokens_observed = False
        self.token_usage_missing_calls = 0
        self.cost: float | None = 0.0
        self.cost_observed = False
        self.cost_usage_missing_calls = 0
        self.call_durations: list[float] = []
        self.call_records: list[dict[str, Any]] = []
        self.verification_history: list[dict[str, Any]] = []
        self.final_state: dict[str, Any] | None = None
        self.run_error: str | None = None
        self.started_capture = False

        metadata = {
            "problem_id": self.problem_id,
            "timestamp": self.started_at.isoformat(),
            "model": self.model,
            "backend": self.backend,
            "workflow": self.workflow,
            "problem": self.problem,
            "model_server_info": self.server_info,
        }
        self.metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def __enter__(self) -> "RunRecorder":
        global _ACTIVE_RUN
        with _ACTIVE_LOCK:
            if _ACTIVE_RUN is not None and _ACTIVE_RUN is not self and not _ACTIVE_RUN._closed:
                _ACTIVE_RUN.close()
            _ACTIVE_RUN = self
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        sys.stdout = Tee(self._old_stdout, self._log_file)
        sys.stderr = Tee(self._old_stderr, self._log_file)
        self.started_capture = True
        print("\n" + "=" * 72)
        print("MATH AGENT RUN RECORDING")
        print("Problem ID:", self.problem_id)
        print("Model:", self.model)
        print("Workflow:", self.workflow)
        print("Run directory:", self.run_dir)
        print("Problem:", self.problem)
        print("=" * 72 + "\n")
        return self

    def set_final_state(self, state: Any) -> None:
        if isinstance(state, dict):
            with self._lock:
                self.final_state = state

    def record_llm_call(
        self,
        agent_name: str,
        latency_seconds: float,
        usage: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        usage = usage if isinstance(usage, dict) else {}
        with self._lock:
            self.llm_calls += 1
            self.call_durations.append(max(0.0, float(latency_seconds)))

            total = _as_int(usage.get("total_tokens"))
            prompt = _as_int(usage.get("prompt_tokens", usage.get("input_tokens")))
            completion = _as_int(usage.get("completion_tokens", usage.get("output_tokens")))
            details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
            reasoning = _as_int(
                details.get("reasoning_tokens") if isinstance(details, dict) else usage.get("reasoning_tokens")
            )
            if total is None and prompt is not None and completion is not None:
                total = prompt + completion

            if total is not None:
                self.tokens_observed = True
                self.total_tokens = (self.total_tokens or 0) + total
            else:
                self.token_usage_missing_calls += 1
            if prompt is not None:
                self.prompt_tokens = (self.prompt_tokens or 0) + prompt
            if completion is not None:
                self.completion_tokens = (self.completion_tokens or 0) + completion
            if reasoning is not None:
                self.reasoning_tokens = (self.reasoning_tokens or 0) + reasoning

            raw_cost = usage.get("cost")
            call_cost = _as_float(raw_cost)
            if call_cost is not None:
                self.cost_observed = True
                self.cost = (self.cost or 0.0) + call_cost
            else:
                self.cost_usage_missing_calls += 1

            record = {
                "call_index": self.llm_calls,
                "agent": agent_name,
                "model": self.model,
                "latency_seconds": round(float(latency_seconds), 6),
                "usage": usage,
                "error": error,
            }
            self.call_records.append(record)
            with self.calls_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def record_verification(self, report: dict[str, Any], attempt_count: int | None = None) -> None:
        if not isinstance(report, dict):
            return
        with self._lock:
            self.verification_history.append({
                "attempt": _as_int(attempt_count) or len(self.verification_history) + 1,
                "status": str(report.get("verification_status", "INCONCLUSIVE")).upper(),
                "deterministic_comparison": report.get("deterministic_comparison"),
                "reason": report.get("reason"),
            })

    def _build_report(self, error: BaseException | None = None) -> dict[str, Any]:
        state = self.final_state if isinstance(self.final_state, dict) else {}
        verifier = state.get("verification_report", {})
        verifier = verifier if isinstance(verifier, dict) else {}
        reviewer = state.get("reviewer_feedback", {})
        reviewer = reviewer if isinstance(reviewer, dict) else {}

        final_status = str(verifier.get("verification_status", "NOT_AVAILABLE")).upper()
        history = sorted(self.verification_history, key=lambda x: (x.get("attempt", 0), len(self.verification_history)))
        first_status = history[0].get("status") if history else final_status

        iterations = _as_int(state.get("attempt_count"))
        if iterations is None:
            iterations = max((x.get("attempt", 0) for x in history), default=0)

        if first_status == "VERIFIED":
            feedback_recovery = "NOT_REQUIRED_FIRST_PASS_VERIFIED"
        elif iterations <= 1:
            feedback_recovery = "NOT_TRIGGERED_NO_RETRY"
        elif final_status == "VERIFIED":
            feedback_recovery = "RECOVERED_AFTER_FEEDBACK"
        else:
            feedback_recovery = "NOT_RECOVERED"

        failure_category = reviewer.get("error_category")
        if not failure_category or failure_category == "NONE":
            if error is not None:
                failure_category = "RUNTIME_ERROR"
            elif final_status == "FAILED":
                failure_category = "VERIFICATION_MISMATCH"
            elif final_status == "INCONCLUSIVE":
                failure_category = "VERIFICATION_INCONCLUSIVE"
            elif state.get("status") in {"completed", "success"} and final_status == "VERIFIED":
                failure_category = "NONE"
            else:
                failure_category = "UNKNOWN"

        final_answer = state.get("final_answer")
        workflow_status = state.get("status", "exception" if error else "unknown")
        latency = max(0.0, time.monotonic() - self.started_monotonic)

        return {
            "problem_id": self.problem_id,
            "model": self.model,
            "workflow": self.workflow,
            "final_correctness": final_status,
            "first_pass_correctness": first_status or "NOT_AVAILABLE",
            "feedback_recovery": feedback_recovery,
            "iterations": iterations,
            "llm_calls": self.llm_calls,
            "tokens": (
                self.total_tokens
                if self.tokens_observed and self.token_usage_missing_calls == 0
                else None
            ),
            "latency": round(latency, 6),
            "cost": (
                round(self.cost, 10)
                if self.cost_observed and self.cost_usage_missing_calls == 0
                else None
            ),
            "failure_category": str(failure_category),
            # Additional audit fields, kept in JSON and CSV for analysis.
            "workflow_status": workflow_status,
            "verification_history": history,
            "prompt_tokens": self.prompt_tokens if self.tokens_observed else None,
            "completion_tokens": self.completion_tokens if self.tokens_observed else None,
            "reasoning_tokens": self.reasoning_tokens if self.tokens_observed else None,
            "token_usage_missing_calls": self.token_usage_missing_calls,
            "cost_usage_missing_calls": self.cost_usage_missing_calls,
            "planner_revisions": _as_int(state.get("planner_revision_count")),
            "analyzer_revisions": _as_int(state.get("analysis_revision_count")),
            "final_answer": final_answer,
            "problem": self.problem,
            "backend": self.backend,
            "error": str(error) if error else self.run_error,
            "run_directory": str(self.run_dir),
        }

    def finish(self, final_state: Any = None, error: BaseException | None = None) -> dict[str, Any]:
        if final_state is not None:
            self.set_final_state(final_state)
        if error is not None:
            self.run_error = f"{type(error).__name__}: {error}"
        report = self._build_report(error)
        self.json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        csv_fields = [
            "problem_id", "model", "workflow", "final_correctness", "first_pass_correctness",
            "feedback_recovery", "iterations", "llm_calls", "tokens", "latency", "cost", "failure_category",
            "workflow_status", "prompt_tokens", "completion_tokens", "reasoning_tokens",
            "planner_revisions", "analyzer_revisions", "run_directory",
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(report)
        self._finished = True
        return report

    def close(self, error: BaseException | None = None) -> None:
        if self._closed:
            return
        global _ACTIVE_RUN
        try:
            if error is not None:
                self.run_error = f"{type(error).__name__}: {error}"
            if not self._finished:
                self.finish(error=error)
            if self.started_capture and not self._closed:
                print("\n[Run artifacts] Saved:", self.run_dir)
                print("[Run artifacts] Console log:", self.console_path)
                print("[Run artifacts] Metrics JSON:", self.json_path)
                print("[Run artifacts] Metrics CSV:", self.csv_path)
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                except Exception:
                    pass
        finally:
            if self.started_capture:
                sys.stdout = self._old_stdout
                sys.stderr = self._old_stderr
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass
            self._closed = True
            with _ACTIVE_LOCK:
                if _ACTIVE_RUN is self:
                    _ACTIVE_RUN = None

    def __exit__(self, exc_type, exc_value, exc_tb):
        if exc_value is not None and self.started_capture:
            traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
        self.close(exc_value)
        return False


def get_active_run() -> RunRecorder | None:
    with _ACTIVE_LOCK:
        return _ACTIVE_RUN


def record_model_call(agent_name: str, latency_seconds: float, usage: dict[str, Any] | None = None, error: str | None = None) -> None:
    recorder = get_active_run()
    if recorder is not None:
        recorder.record_llm_call(agent_name, latency_seconds, usage, error)


def record_verification(report: dict[str, Any], attempt_count: int | None = None) -> None:
    recorder = get_active_run()
    if recorder is not None:
        recorder.record_verification(report, attempt_count)
