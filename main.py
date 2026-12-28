"""Interactive LangGraph application with timestamped full-console logging."""

from __future__ import annotations

import json
import traceback
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from agent_logger import (
    get_log_path,
    log_marker,
    start_session_logging,
    stop_session_logging,
)


MAX_CODE_GENERATION_ATTEMPTS = 20
LANGGRAPH_RECURSION_LIMIT = 200
MODEL_SERVER_HEALTH_URL = "http://127.0.0.1:8765/health"

AVAILABLE_AGENTS = (
    "Problem Analyzer",
    "Implementation Planner",
    "Context7 Documentation Research",
    "Code Generator",
    "Python Executor",
    "Independent Verifier (if registered in workflow)",
    "Code Reviewer",
    "Answer Generator",
    "Failure Handler",
)


def _print_section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def _safe_json(value: Any, limit: int | None = None) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except Exception as error:
        rendered = f"<serialization error: {type(error).__name__}: {error}>\n{repr(value)}"
    if limit is not None and len(rendered) > limit:
        return rendered[:limit] + f"\n... [display truncated at {limit} characters]"
    return rendered


def check_model_server() -> None:
    try:
        with urlopen(MODEL_SERVER_HEALTH_URL, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        print(
            "[Main] Model server health:",
            payload.get("status", "unknown"),
            "| backend:", payload.get("backend", "unknown"),
            "| model:", payload.get("model", "unknown"),
        )
    except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as error:
        print(
            "[Main] WARNING: Model server is not reachable at 127.0.0.1:8765. "
            "Start model_server.py in a separate terminal."
        )
        print(f"[Main] Health-check detail: {type(error).__name__}: {error}")


def build_initial_state(user_problem: str) -> dict[str, Any]:
    """Create a clean state for every new user problem."""
    return {
        "user_problem": user_problem,
        "analysis": {},
        "analysis_revision_count": 0,
        "implementation_plan": {},
        "documentation_context": "",
        "documentation_sources": [],
        "documentation_search_status": "not_requested",
        "generated_code": "",
        "execution_result": {},
        "execution_diagnostics": {},
        "blind_review": {},
        "verification_report": {},
        "reviewer_assessment": {},
        "reviewer_feedback": {},
        "retry_history": [],
        "last_failure_fingerprint": "",
        "consecutive_failure_count": 0,
        "routing_decision": {},
        "final_answer": "",
        "attempt_count": 0,
        "max_attempts": MAX_CODE_GENERATION_ATTEMPTS,
        "status": "running",
    }


def display_results(final_state: dict[str, Any]) -> None:
    """Print final node state; individual raw model outputs are logged earlier."""
    sections = (
        ("PROBLEM ANALYSIS", "analysis"),
        ("IMPLEMENTATION PLAN", "implementation_plan"),
        ("CONTEXT7 DOCUMENTATION SOURCES", "documentation_sources"),
        ("EXECUTION RESULT", "execution_result"),
        ("EXECUTION DIAGNOSTICS", "execution_diagnostics"),
        ("BLIND REVIEW", "blind_review"),
        ("INDEPENDENT VERIFICATION", "verification_report"),
        ("REVIEWER ASSESSMENT", "reviewer_assessment"),
        ("REVIEWER FEEDBACK", "reviewer_feedback"),
        ("WORKFLOW ROUTING", "routing_decision"),
        ("RETRY HISTORY", "retry_history"),
    )

    for title, key in sections:
        value = final_state.get(key)
        if value not in (None, {}, []):
            _print_section(title)
            print(_safe_json(value))

    _print_section("GENERATED PYTHON CODE")
    print(final_state.get("generated_code", "No code was generated."))

    _print_section("FINAL ANSWER")
    print(final_state.get("final_answer", "No final answer was produced."))

    _print_section("WORKFLOW SUMMARY")
    summary = {
        "status": final_state.get("status", "unknown"),
        "attempt_count": final_state.get("attempt_count", 0),
        "max_attempts": final_state.get("max_attempts", MAX_CODE_GENERATION_ATTEMPTS),
        "analysis_revision_count": final_state.get("analysis_revision_count", 0),
        "planner_revision_count": (final_state.get("implementation_plan") or {}).get("planning_revision", 0),
        "verification_status": (final_state.get("verification_report") or {}).get("verification_status", "NOT_AVAILABLE"),
        "actual_route": (final_state.get("routing_decision") or {}).get("target", "NOT_AVAILABLE"),
    }
    print(_safe_json(summary))


def main() -> None:
    log_path = start_session_logging()

    try:
        _print_section("MULTI-AGENT MATHEMATICAL CODE EXECUTION AGENT")
        print(f"[Main] Timestamped session log: {log_path}")
        print("[Main] Raw LLM responses, Context7 output, Executor output, stderr, and routing prints are mirrored to this log.")

        print("\nAvailable agents:")
        for index, name in enumerate(AVAILABLE_AGENTS, 1):
            print(f"  {index}. {name}")

        print("\nMaximum code generation attempts:", MAX_CODE_GENERATION_ATTEMPTS)
        check_model_server()

        print("\n[Main] Importing and initializing LangGraph workflow...")
        # Import after installing the console tee so import-time warnings and
        # setup output are also included in the timestamped session log.
        from workflow import build_workflow
        graph = build_workflow()
        print("[Main] Workflow initialized successfully.")

        problem_number = 0
        while True:
            try:
                user_problem = input("\nEnter a mathematical problem (or 'exit'): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[Main] Input interrupted. Exiting.")
                break

            if user_problem.casefold() in {"exit", "quit"}:
                print("\n[Main] Exiting Mathematical Agent.")
                break
            if not user_problem:
                continue

            problem_number += 1
            log_marker(f"PROBLEM {problem_number:03d} START")
            initial_state = build_initial_state(user_problem)

            try:
                print("\n[Main] Starting LangGraph invocation...")
                final_state = graph.invoke(
                    initial_state,
                    config={"recursion_limit": LANGGRAPH_RECURSION_LIMIT},
                )
                print("\n[Main] LangGraph invocation completed.")
                display_results(final_state)
                log_marker(
                    f"PROBLEM {problem_number:03d} END | STATUS={final_state.get('status', 'unknown')}"
                )

            except KeyboardInterrupt:
                print("\n[Main] Current problem interrupted by user.")
                log_marker(f"PROBLEM {problem_number:03d} INTERRUPTED")
                continue

            except Exception as error:
                print(
                    f"\n[Main] Workflow exception: {type(error).__name__}: {error}"
                )
                traceback.print_exc()
                log_marker(f"PROBLEM {problem_number:03d} ERROR | {type(error).__name__}")
                print("[Main] The application remains available for another problem.")

            print("\n[Main] Ready for the next problem.")

    except Exception as error:
        print(f"\n[Main] Fatal startup/application error: {type(error).__name__}: {error}")
        traceback.print_exc()
        raise

    finally:
        active_path = get_log_path()
        stop_session_logging()
        if active_path:
            # Final path announcement uses the restored console after the file
            # is closed, so users can still locate their complete session log.
            print(f"[Main] Session log saved to: {active_path}")


if __name__ == "__main__":
    main()
