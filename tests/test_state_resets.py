import importlib
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Another test module installs LangGraph stubs; remove its temporary
# code_generator stub so this test always exercises the real implementation.
sys.modules.pop("code_generator", None)
from implementation_planner import build_planner_state_update, extract_json_object
code_generator_module = importlib.import_module("code_generator")


class StateResetTests(unittest.TestCase):
    def test_revised_plan_invalidates_old_context7_material(self):
        plan = {"planning_status": "success", "planning_mode": "revision"}
        update = build_planner_state_update(plan, "revision")
        self.assertEqual(update["implementation_plan"], plan)
        self.assertEqual(update["documentation_context"], "")
        self.assertEqual(update["documentation_sources"], [])
        self.assertEqual(update["documentation_search_status"], "not_requested_for_revised_plan")

    def test_initial_plan_does_not_clear_context_fields(self):
        plan = {"planning_status": "success", "planning_mode": "initial"}
        update = build_planner_state_update(plan, "initial")
        self.assertEqual(update, {"implementation_plan": plan})

    def test_planner_json_parser_rejects_prose_prefix_and_trailing_text(self):
        with self.assertRaises(ValueError):
            extract_json_object('Here is the plan: {"implementation_summary": "x"}')
        with self.assertRaises(ValueError):
            extract_json_object('{"implementation_summary": "x"} extra')

    def test_planner_json_parser_accepts_one_complete_fence(self):
        self.assertEqual(
            extract_json_object('```json\n{"implementation_summary": "x"}\n```'),
            {"implementation_summary": "x"},
        )

    def test_new_code_generation_clears_previous_execution_after_using_it(self):
        state = {
            "user_problem": "What is 2 + 2?",
            "analysis": {"analysis_status": "success"},
            "implementation_plan": {"planning_status": "success"},
            "documentation_context": "",
            "documentation_sources": [],
            "documentation_search_status": "not_requested",
            "reviewer_feedback": {"decision": "REVISE", "reason": "Wrong result."},
            "execution_result": {"stdout": "3", "stderr": "", "exit_code": 0},
            "generated_code": "print(3)",
            "attempt_count": 1,
        }
        with patch.object(code_generator_module, "generate_response", return_value='print("RESULT_JSON:{\"result\":4}")'):
            update = code_generator_module.code_generator(state)
        self.assertEqual(update["execution_result"], {})
        self.assertEqual(update["attempt_count"], 2)
        self.assertEqual(update["reviewer_feedback"], {})
        self.assertIn("RESULT_JSON", update["generated_code"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
