import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "model_server.py"
spec = importlib.util.spec_from_file_location("model_server_under_test", MODULE_PATH)
model_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_server)


class FakeResponse:
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.chunks)


class ModelServerTests(unittest.TestCase):
    def test_requesty_is_the_default_backend(self):
        with patch.object(sys, "argv", ["model_server.py"]):
            args = model_server.parse_args()
        self.assertEqual(args.model, "requesty")
        self.assertEqual(args.requesty_model, "google/gemma-4-31b-it")

    def test_qwen_remains_selectable(self):
        with patch.object(sys, "argv", ["model_server.py", "--model", "qwen"]):
            args = model_server.parse_args()
        self.assertEqual(args.model, "qwen")

    def test_requesty_stream_forwards_only_content_not_reasoning(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "hidden reasoning"}}]},
            {"choices": [{"delta": {"content": "REQUESTY_OK"}}]},
            {"choices": [], "usage": {"total_tokens": 9, "cost": 0}},
        ]
        chunks = [
            ("data: " + json.dumps(event) + "\n\n").encode("utf-8")
            for event in events
        ] + [b"data: [DONE]\n\n"]

        old = (
            model_server.ACTIVE_MODEL,
            model_server.REQUESTY_API_KEY,
            model_server.MAX_NEW_TOKENS,
        )
        try:
            model_server.ACTIVE_MODEL = "google/gemma-4-31b-it"
            model_server.REQUESTY_API_KEY = "test-key"
            model_server.MAX_NEW_TOKENS = 512
            with patch.object(model_server, "urlopen", return_value=FakeResponse(chunks)):
                output = "".join(model_server.stream_requesty_generation("sys", "user", 64))
        finally:
            (
                model_server.ACTIVE_MODEL,
                model_server.REQUESTY_API_KEY,
                model_server.MAX_NEW_TOKENS,
            ) = old

        self.assertEqual(output, "REQUESTY_OK")
        self.assertNotIn("hidden reasoning", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
