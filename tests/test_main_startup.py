import ast
import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = ROOT / "main.py"


class MainStartupTests(unittest.TestCase):
    def test_main_parses_and_contains_fresh_state_builder(self):
        source = MAIN_PATH.read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("def build_initial_state", source)
        self.assertIn('"verification_report": {}', source)
        self.assertIn('"routing_decision": {}', source)

    def test_model_server_health_check_is_advisory(self):
        source = MAIN_PATH.read_text(encoding="utf-8")
        self.assertIn("def check_model_server", source)
        self.assertIn("Start model_server.py in a separate terminal", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
