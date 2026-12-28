import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qwen_runtime


class FakeResponse:
    def __init__(self, events):
        self.lines = [
            ("data: " + json.dumps(event) + "\n\n").encode("utf-8")
            for event in events
        ]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


class RuntimeClientTests(unittest.TestCase):
    def test_client_collects_text_and_requires_done_marker(self):
        response = FakeResponse([{"text": "hello"}, {"done": True}])
        with patch.object(qwen_runtime, "urlopen", return_value=response):
            result = qwen_runtime.generate_response("system", "user", "test agent")
        self.assertEqual(result, "hello")

    def test_client_propagates_server_error_event(self):
        response = FakeResponse([{"error": "upstream failed"}])
        with patch.object(qwen_runtime, "urlopen", return_value=response):
            with self.assertRaises(RuntimeError):
                qwen_runtime.generate_response("system", "user", "test agent")


if __name__ == "__main__":
    unittest.main(verbosity=2)
