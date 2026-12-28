"""Central terminal + timestamped file logging for the Math Agent.

Every write to stdout/stderr is mirrored to one UTF-8 session log. Because
LLM calls, Context7, LangGraph routing, the Python Executor, and the final
summary all write to the same process console, this captures their output
without requiring logging code in every individual Agent.

The API keys themselves are never read by this module and should never be
printed by callers. Common credential patterns are redacted in the file copy
as a defence-in-depth measure; terminal output remains unchanged.
"""

from __future__ import annotations

import atexit
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import TextIO


_PROJECT_ROOT = Path(__file__).resolve().parent
_DEFAULT_LOG_DIR = _PROJECT_ROOT / "logs"
_LOCK = threading.RLock()
_LOG_FILE: TextIO | None = None
_LOG_PATH: Path | None = None
_ORIGINAL_STDOUT: TextIO | None = None
_ORIGINAL_STDERR: TextIO | None = None
_INSTALLED = False
_CLOSED = False

_SECRET_PATTERNS = [
    # Bearer authorization headers copied into an exception or debug line.
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+"), r"\1[REDACTED]"),
    # Named environment variables accidentally printed as KEY=value.
    (re.compile(r"(?i)((?:REQUESTY|OPENROUTER|CONTEXT7)_API_KEY\s*[:=]\s*)[^\s,;\"']+"), r"\1[REDACTED]"),
    # Common provider API-key prefixes.
    (re.compile(r"\bsk-or-v1-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"\brqsty-sk-[A-Za-z0-9_-]{12,}\b", re.IGNORECASE), "[REDACTED_REQUESTY_KEY]"),
]


def _redact_for_file(value: str) -> str:
    redacted = value
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class _TeeTextStream:
    """Text stream that mirrors writes to the original console and log file."""

    def __init__(self, console: TextIO, log_file: TextIO):
        self._console = console
        self._log_file = log_file

    @property
    def encoding(self):
        return getattr(self._console, "encoding", "utf-8") or "utf-8"

    @property
    def errors(self):
        return getattr(self._console, "errors", "replace") or "replace"

    @property
    def name(self):
        return getattr(self._console, "name", "<console>")

    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        with _LOCK:
            try:
                written = self._console.write(data)
            except UnicodeEncodeError:
                # Preserve the full Unicode text in the UTF-8 log even when
                # the Windows terminal's active code page cannot render it.
                safe_console_text = data.encode(
                    self.encoding, errors="replace"
                ).decode(self.encoding, errors="replace")
                written = self._console.write(safe_console_text)
            if not _CLOSED:
                self._log_file.write(_redact_for_file(data))
                self._log_file.flush()
            return len(data) if written is None else written

    def flush(self) -> None:
        with _LOCK:
            try:
                self._console.flush()
            finally:
                if not _CLOSED:
                    self._log_file.flush()

    def isatty(self) -> bool:
        try:
            return self._console.isatty()
        except Exception:
            return False

    def fileno(self) -> int:
        return self._console.fileno()

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def close(self) -> None:
        # Do not close the original terminal or shared log handle when a
        # library happens to close its current sys.stdout/sys.stderr.
        self.flush()



def start_session_logging(log_dir: str | Path | None = None) -> Path:
    """Create a timestamped log and install stdout/stderr tee streams.

    Safe to call more than once: later calls return the active log path.
    """
    global _LOG_FILE, _LOG_PATH, _ORIGINAL_STDOUT, _ORIGINAL_STDERR
    global _INSTALLED, _CLOSED

    with _LOCK:
        if _LOG_FILE is not None and not _CLOSED and _LOG_PATH is not None:
            return _LOG_PATH

        directory = Path(log_dir).expanduser() if log_dir else _DEFAULT_LOG_DIR
        directory.mkdir(parents=True, exist_ok=True)

        now = datetime.now().astimezone()
        stamp = now.strftime("%Y%m%d_%H%M%S_%f")
        path = directory / f"math_agent_{stamp}.log"
        log_file = path.open("w", encoding="utf-8", errors="replace", buffering=1)

        _ORIGINAL_STDOUT = sys.stdout
        _ORIGINAL_STDERR = sys.stderr
        _LOG_FILE = log_file
        _LOG_PATH = path
        _CLOSED = False

        sys.stdout = _TeeTextStream(_ORIGINAL_STDOUT, log_file)  # type: ignore[assignment]
        sys.stderr = _TeeTextStream(_ORIGINAL_STDERR, log_file)  # type: ignore[assignment]
        _INSTALLED = True

        # Register only once; stop_session_logging is idempotent.
        atexit.register(stop_session_logging)

        timestamp = now.isoformat(timespec="milliseconds")
        sys.stdout.write("\n" + "=" * 88 + "\n")
        sys.stdout.write(f"MATH AGENT SESSION LOG START | {timestamp}\n")
        sys.stdout.write(f"LOG FILE: {path}\n")
        sys.stdout.write("Console stdout/stderr are mirrored to this UTF-8 file.\n")
        sys.stdout.write("=" * 88 + "\n\n")
        sys.stdout.flush()
        return path


def ensure_session_logging() -> Path:
    """Ensure logs exist, including when an Agent is called outside main.py."""
    with _LOCK:
        active = _LOG_FILE is not None and not _CLOSED and _LOG_PATH is not None
        if active:
            return _LOG_PATH  # type: ignore[return-value]
    return start_session_logging()


def get_log_path() -> Path | None:
    with _LOCK:
        return _LOG_PATH


def log_marker(message: str) -> None:
    """Write a timestamped event marker to both terminal and session log."""
    ensure_session_logging()
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    print(f"\n[{timestamp}] {message}", flush=True)


def stop_session_logging() -> None:
    """Flush and close the current log, restoring the original console streams."""
    global _LOG_FILE, _CLOSED, _INSTALLED

    with _LOCK:
        if _CLOSED or _LOG_FILE is None:
            return

        log_file = _LOG_FILE
        try:
            timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            # Write directly to avoid mirroring the final marker twice.
            log_file.write(f"\nSESSION LOG END | {timestamp}\n")
            log_file.flush()
        finally:
            if _ORIGINAL_STDOUT is not None:
                sys.stdout = _ORIGINAL_STDOUT
            if _ORIGINAL_STDERR is not None:
                sys.stderr = _ORIGINAL_STDERR
            log_file.close()
            _CLOSED = True
            _INSTALLED = False
