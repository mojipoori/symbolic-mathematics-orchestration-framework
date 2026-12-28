import ast
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from execution.executor import _sanitized_child_environment, execute_python_code


class ExecutorTests(unittest.TestCase):
    def test_child_environment_does_not_inherit_api_credentials(self):
        env = _sanitized_child_environment()
        for name in ("REQUESTY_API_KEY", "CONTEXT7_API_KEY", "OPENROUTER_API_KEY"):
            self.assertNotIn(name, env)
        if os.name == "nt":
            self.assertIn("SYSTEMROOT", env)
        else:
            self.assertIn("PATH", env)

    def test_child_environment_enforces_utf8_output(self):
        env = _sanitized_child_environment()
        self.assertEqual(env.get("PYTHONIOENCODING"), "utf-8")
        self.assertEqual(env.get("PYTHONUTF8"), "1")

    def test_normal_execution_captures_output_and_exit_code(self):
        result = execute_python_code('print("RESULT_JSON:{\\"result\\":4}")')
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("RESULT_JSON:", result["stdout"])
        self.assertFalse(result["timed_out"])

    def test_syntax_error_is_captured(self):
        result = execute_python_code("print(")
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("SyntaxError", result["stderr"])

    def test_empty_script_is_rejected(self):
        with self.assertRaises(ValueError):
            execute_python_code("  \n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
