"""Bounded subprocess execution for generated mathematical Python code.

IMPORTANT: This is not an OS-level security sandbox. The process runs with the
user's filesystem/network permissions. Its environment is deliberately
sanitized to avoid passing API keys and credentials to generated code, but OS
isolation is still required before running untrusted code on sensitive hosts.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from state import AgentState


MAX_EXECUTION_SECONDS = 300
MAX_OUTPUT_CHARS = 1_200_000
READ_CHUNK_BYTES = 16_384
READER_JOIN_SECONDS = 8


def limit_output(output: str, max_chars: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(output) > max_chars:
        return output[:max_chars], True
    return output, False


def _sanitized_child_environment() -> dict[str, str]:
    """Pass runtime essentials only; never inherit API keys or user secrets."""
    source = os.environ
    if os.name == "nt":
        allowed = {
            "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT",
            "COMSPEC", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER",
            "NUMBER_OF_PROCESSORS",
        }
    else:
        allowed = {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE"}

    result: dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    for name in allowed:
        value = source.get(name)
        if value is not None:
            result[name] = value
    # Explicitly ensure common provider credentials are absent even if the
    # allow-list changes in a future revision.
    for name in list(result):
        if any(secret in name.upper() for secret in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
            result.pop(name, None)
    return result


def _terminate_process_tree(process: subprocess.Popen) -> None:
    """Best-effort process-tree cleanup for timeout; not a sandbox boundary."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            # taskkill is part of Windows. Avoid a shell and target only this
            # generated-code process tree.
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
                shell=False,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def _read_bounded(stream, buffer: bytearray, flags: dict[str, bool]) -> None:
    """Drain a pipe continuously while retaining at most MAX_OUTPUT_CHARS."""
    try:
        while True:
            chunk = stream.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            remaining = MAX_OUTPUT_CHARS - len(buffer)
            if remaining > 0:
                buffer.extend(chunk[:remaining])
            if len(chunk) > max(remaining, 0):
                flags["truncated"] = True
    except (OSError, ValueError):
        flags["reader_error"] = True
    finally:
        try:
            stream.close()
        except Exception:
            pass


def execute_python_code(code: str) -> dict[str, Any]:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Generated Python code is empty.")

    with tempfile.TemporaryDirectory(prefix="math_agent_") as temp_directory:
        script_path = Path(temp_directory) / "generated_script.py"
        script_path.write_text(code, encoding="utf-8")

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()
        stdout_flags = {"truncated": False, "reader_error": False}
        stderr_flags = {"truncated": False, "reader_error": False}
        start_time = time.perf_counter()
        process = None
        timed_out = False
        start_error = None

        try:
            creationflags = 0
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kwargs["start_new_session"] = True

            process = subprocess.Popen(
                [sys.executable, "-I", "-u", str(script_path)],
                cwd=temp_directory,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                env=_sanitized_child_environment(),
                bufsize=0,
                creationflags=creationflags,
                **popen_kwargs,
            )

            stdout_thread = threading.Thread(
                target=_read_bounded,
                args=(process.stdout, stdout_buffer, stdout_flags),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_read_bounded,
                args=(process.stderr, stderr_buffer, stderr_flags),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            try:
                process.wait(timeout=MAX_EXECUTION_SECONDS)
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_tree(process)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

            stdout_thread.join(timeout=READER_JOIN_SECONDS)
            stderr_thread.join(timeout=READER_JOIN_SECONDS)

            # If a spawned child retained an inherited pipe, close it rather
            # than letting the parent application hang forever.
            for stream, thread in ((process.stdout, stdout_thread), (process.stderr, stderr_thread)):
                if thread.is_alive():
                    try:
                        stream.close()
                    except Exception:
                        pass
                    thread.join(timeout=2)

            exit_code = process.returncode

        except Exception as error:
            start_error = f"{type(error).__name__}: {error}"
            if process is not None and process.poll() is None:
                _terminate_process_tree(process)
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass
            exit_code = None

        stdout = bytes(stdout_buffer).decode("utf-8", errors="replace")
        stderr = bytes(stderr_buffer).decode("utf-8", errors="replace")
        if start_error:
            stderr = (stderr + "\n" + start_error).strip()
        if timed_out:
            stderr = (stderr + "\nExecution timed out.").strip()

        stdout, stdout_truncated = limit_output(stdout)
        stderr, stderr_truncated = limit_output(stderr)
        output_truncated = (
            stdout_truncated
            or stderr_truncated
            or stdout_flags["truncated"]
            or stderr_flags["truncated"]
        )

        return {
            "executed_code": code,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "output_truncated": output_truncated,
            "stdout_truncated": stdout_truncated or stdout_flags["truncated"],
            "stderr_truncated": stderr_truncated or stderr_flags["truncated"],
            "process_start_error": start_error,
            "environment_sanitized": True,
        }


def python_executor(state: AgentState) -> dict[str, Any]:
    print("\n" + "=" * 20 + " Python Executor " + "=" * 20)
    print("Executing generated Python code...")

    code = state.get("generated_code", "")
    try:
        execution_result = execute_python_code(code)
    except Exception as error:
        execution_result = {
            "executed_code": str(code),
            "stdout": "",
            "stderr": f"{type(error).__name__}: {error}",
            "exit_code": None,
            "timed_out": False,
            "duration_ms": 0.0,
            "output_truncated": False,
            "process_start_error": f"{type(error).__name__}: {error}",
            "environment_sanitized": True,
        }

    print("\n[Python Executor] Execution completed.")
    print("\n--- STDOUT ---")
    print(execution_result.get("stdout", ""))
    print("\n--- STDERR ---")
    print(execution_result.get("stderr", ""))
    print("\n--- EXECUTION METADATA ---")
    print("Exit Code:", execution_result.get("exit_code"))
    print("Timed Out:", execution_result.get("timed_out"))
    print("Duration:", execution_result.get("duration_ms"), "ms")
    print("Output Truncated:", execution_result.get("output_truncated"))
    print("Child Environment Sanitized:", execution_result.get("environment_sanitized"))

    return {"execution_result": execution_result}
