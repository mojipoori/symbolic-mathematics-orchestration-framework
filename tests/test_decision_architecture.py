import importlib
import json
import sys
import types
import unittest
from unittest.mock import patch

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from code_reviewer import (
    classify_execution_error,
    parse_reviewer_headers,
    generate_failure_fingerprint,
    _extract_json_object,
)
from independent_verifier import (
    compare_scalar_results,
    extract_result_json,
    independent_verifier,
)


class ReviewerTests(unittest.TestCase):
    def test_syntax_error_takes_priority_over_empty_stdout(self):
        evidence = {
            "stdout": "",
            "stderr": "Traceback... SyntaxError: invalid syntax",
            "exit_code": 1,
            "timed_out": False,
            "output_truncated": False,
        }
        self.assertEqual(classify_execution_error(evidence), "PYTHON_SYNTAX")

    def test_diagnostic_is_only_a_hint(self):
        # The classifier itself returns a hint; decision/category are parsed
        # separately from the LLM review and are not overwritten here.
        evidence = {
            "stdout": "",
            "stderr": "AttributeError: object has no attribute x",
            "exit_code": 1,
        }
        self.assertEqual(classify_execution_error(evidence), "API_USAGE")

    def test_failure_fingerprint_does_not_depend_on_category(self):
        evidence = {"stderr": "NameError: x", "exit_code": 1}
        first = generate_failure_fingerprint("VARIABLE_ERROR", evidence, "same issue")
        second = generate_failure_fingerprint("UNKNOWN", evidence, "same issue")
        self.assertEqual(first, second)

    def test_empty_stdout_fingerprint_does_not_depend_on_reviewer_wording(self):
        evidence = {"stdout": "", "stderr": "", "exit_code": 0, "timed_out": False}
        first = generate_failure_fingerprint("OUTPUT_ERROR", evidence, "No answer was produced.")
        second = generate_failure_fingerprint("UNKNOWN", evidence, "There was no stdout.")
        self.assertEqual(first, second)

    def test_distinct_verifier_mismatches_have_distinct_fingerprints(self):
        evidence = {"stdout": "", "stderr": "", "exit_code": 0}
        first = generate_failure_fingerprint(
            "MATHEMATICAL_LOGIC", evidence, "mismatch",
            {"verification_status": "FAILED", "reason": "Mismatch.", "independent_expected_result": "4", "observed_result": "3"},
        )
        second = generate_failure_fingerprint(
            "UNKNOWN", evidence, "mismatch",
            {"verification_status": "FAILED", "reason": "Mismatch.", "independent_expected_result": "5", "observed_result": "3"},
        )
        self.assertNotEqual(first, second)

    def test_missing_header_is_not_silently_defaulted(self):
        raw = """DECISION: ACCEPT
ERROR_CATEGORY: NONE
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
"""
        with self.assertRaises(ValueError):
            parse_reviewer_headers(raw)

    def test_empty_reviewer_explanation_is_rejected(self):
        raw = """DECISION: ACCEPT
ERROR_CATEGORY: NONE
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: REASONED_REVIEW
"""
        with self.assertRaises(ValueError):
            parse_reviewer_headers(raw)

    def test_inconclusive_is_supported(self):
        raw = """DECISION: INCONCLUSIVE
ERROR_CATEGORY: UNKNOWN
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: NOT_APPLICABLE
Insufficient evidence.
"""
        parsed = parse_reviewer_headers(raw)
        self.assertEqual(parsed["decision"], "INCONCLUSIVE")

    def test_header_order_is_enforced(self):
        raw = """DECISION: ACCEPT
REPLAN: NO
ERROR_CATEGORY: NONE
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: REASONED_REVIEW
The output looks correct.
"""
        with self.assertRaises(ValueError):
            parse_reviewer_headers(raw)

    def test_duplicate_header_is_rejected(self):
        raw = """DECISION: ACCEPT
ERROR_CATEGORY: NONE
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: REASONED_REVIEW
DECISION: ACCEPT
"""
        with self.assertRaises(ValueError):
            parse_reviewer_headers(raw)

    def test_blind_review_json_rejects_prose_prefix_and_trailing_text(self):
        with self.assertRaises(ValueError):
            _extract_json_object('Here is the result: {"assessment":"INCONCLUSIVE"}')
        with self.assertRaises(ValueError):
            _extract_json_object('{"assessment":"INCONCLUSIVE"} trailing')


class FullReviewerNodeTests(unittest.TestCase):
    def test_reviewer_does_not_override_valid_llm_routing(self):
        from code_reviewer import code_reviewer
        blind = json.dumps({
            "assessment": "CONCERN",
            "likely_error_category": "IMPLEMENTATION_STRATEGY",
            "independently_derived_result": None,
            "main_concerns": ["Consider alternate method."],
            "rationale": "Initial blind concern.",
            "confidence": "MEDIUM",
        })
        contextual = """DECISION: REVISE
ERROR_CATEGORY: MATHEMATICAL_LOGIC
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: NOT_APPLICABLE
The generated calculation has a local mathematical issue; correct the code without changing the technical plan.
"""
        state = {
            "user_problem": "Evaluate a simple mathematical expression.",
            "generated_code": "print(2+2)",
            "execution_result": {
                "executed_code": "print(2+2)",
                "stdout": "4\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "duration_ms": 1,
                "output_truncated": False,
            },
            "verification_report": {"verification_status": "INCONCLUSIVE"},
            "analysis": {"analysis_status": "success"},
            "implementation_plan": {"planning_status": "success"},
        }
        with patch("code_reviewer.generate_response", side_effect=[blind, contextual]):
            result = code_reviewer(state)
        feedback = result["reviewer_feedback"]
        self.assertEqual(feedback["decision"], "REVISE")
        self.assertEqual(feedback["error_category"], "MATHEMATICAL_LOGIC")
        self.assertFalse(feedback["replan"])
        self.assertFalse(feedback["search_documentation"])
        self.assertFalse(feedback["reanalyze"])

    def test_nonzero_execution_blocks_accept_but_does_not_force_category(self):
        from code_reviewer import code_reviewer
        contextual = """DECISION: ACCEPT
ERROR_CATEGORY: NONE
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: REASONED_REVIEW
The source contains a syntax error.
"""
        state = {
            "user_problem": "Evaluate something.",
            "blind_review": {"status": "valid", "assessment": "INCONCLUSIVE"},
            "execution_result": {
                "executed_code": "print(",
                "stdout": "",
                "stderr": "SyntaxError: invalid syntax",
                "exit_code": 1,
                "timed_out": False,
                "duration_ms": 1,
                "output_truncated": False,
            },
            "verification_report": {"verification_status": "FAILED"},
        }
        with patch("code_reviewer.generate_response", return_value=contextual):
            result = code_reviewer(state)
        feedback = result["reviewer_feedback"]
        self.assertEqual(feedback["decision"], "REVISE")
        self.assertEqual(feedback["error_category"], "UNKNOWN")
        self.assertIn("Acceptance blocked", feedback["policy_vetoes"][0])


    def test_false_verified_basis_is_not_silently_downgraded_to_reasoned_accept(self):
        from code_reviewer import code_reviewer
        contextual = """DECISION: ACCEPT
ERROR_CATEGORY: NONE
REPLAN: NO
SEARCH_DOCUMENTATION: NO
REANALYZE: NO
ACCEPTANCE_BASIS: VERIFIED_RESULT
The answer appears correct.
"""
        state = {
            "user_problem": "What is 2 + 2?",
            "blind_review": {"status": "valid", "assessment": "ACCEPTABLE"},
            "execution_result": {
                "executed_code": "print(4)",
                "stdout": "4\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "duration_ms": 1,
                "output_truncated": False,
            },
            "verification_report": {
                "verification_status": "INCONCLUSIVE",
                "verification_basis": "missing_or_ambiguous_structured_result",
                "verification_method": "none",
                "reason": "No RESULT_JSON available.",
                "limitations": [],
            },
        }
        with patch("code_reviewer.generate_response", return_value=contextual):
            feedback = code_reviewer(state)["reviewer_feedback"]
        self.assertEqual(feedback["decision"], "INCONCLUSIVE")
        self.assertEqual(feedback["acceptance_basis"], "NOT_APPLICABLE")
        self.assertTrue(any("acceptance basis is inconsistent" in item.lower() for item in feedback["policy_vetoes"]))


class VerifierTests(unittest.TestCase):
    def test_verifier_json_rejects_prose_prefix_and_trailing_text(self):
        with self.assertRaises(ValueError):
            from independent_verifier import extract_json_object
            extract_json_object('Answer: {"assessment":"MATCH"}')
        with self.assertRaises(ValueError):
            from independent_verifier import extract_json_object
            extract_json_object('{"assessment":"MATCH"} extra')

    def test_safe_symbolic_match(self):
        self.assertEqual(compare_scalar_results("x**2 - 4", "(x - 2)*(x + 2)"), "MATCH")

    def test_safe_symbolic_mismatch(self):
        self.assertEqual(compare_scalar_results("5", "4"), "MISMATCH")

    def test_numeric_approximation_matches_exact_value_with_tolerance(self):
        self.assertEqual(compare_scalar_results("sqrt(2)", "1.4142135623730951"), "MATCH")

    def test_unsafe_expression_is_inconclusive(self):
        self.assertEqual(compare_scalar_results("__import__('os').system('whoami')", "1"), "INCONCLUSIVE")

    def test_extract_result_json_requires_single_line(self):
        payload, note = extract_result_json('RESULT_JSON:{"result":"4"}\n')
        self.assertEqual(payload, {"result": "4"})
        self.assertIn("Exactly one valid", note)
        payload, note = extract_result_json('RESULT_JSON:{"result":"4"}\nRESULT_JSON:{"result":"5"}')
        self.assertIsNone(payload)

    def test_verifier_derives_candidate_from_original_problem_only(self):
        state = {
            "user_problem": "What is 2 + 2?",
            "analysis": {"task_type": "different_task"},
            "generated_code": "print(999)",
            "execution_result": {
                "stdout": 'RESULT_JSON:{"result":"4"}\n',
                "stderr": "Do not trust this output.",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
        }
        model_response = json.dumps({
            "expected_result": "4",
            "derivation_summary": "Independent arithmetic gives four.",
            "confidence": "HIGH",
            "limitations": [],
            "is_scalar_result": True,
        })
        with patch("independent_verifier.generate_response", return_value=model_response) as mocked:
            report = independent_verifier(state)["verification_report"]
        self.assertEqual(report["verification_status"], "VERIFIED")
        self.assertEqual(report["deterministic_comparison"], "MATCH")
        self.assertEqual(mocked.call_args.kwargs["user_prompt"], "What is 2 + 2?")
        self.assertNotIn("RESULT_JSON", mocked.call_args.kwargs["user_prompt"])
        self.assertNotIn("print(999)", mocked.call_args.kwargs["user_prompt"])

    def test_low_confidence_independent_candidate_remains_inconclusive(self):
        state = {
            "user_problem": "What is 2 + 2?",
            "execution_result": {
                "stdout": 'RESULT_JSON:{"result":"4"}\n',
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
        }
        model_response = json.dumps({
            "expected_result": "4",
            "derivation_summary": "Tentative arithmetic derivation.",
            "confidence": "LOW",
            "limitations": ["Not confident."],
            "is_scalar_result": True,
        })
        with patch("independent_verifier.generate_response", return_value=model_response):
            report = independent_verifier(state)["verification_report"]
        self.assertEqual(report["verification_status"], "INCONCLUSIVE")

    def test_verifier_fails_on_symbolic_mismatch(self):
        state = {
            "user_problem": "What is 2 + 2?",
            "execution_result": {
                "stdout": 'RESULT_JSON:{"result":"4"}\n',
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
        }
        model_response = json.dumps({
            "expected_result": "5",
            "derivation_summary": "Independent arithmetic gives five.",
            "confidence": "HIGH",
            "limitations": [],
            "is_scalar_result": True,
        })
        with patch("independent_verifier.generate_response", return_value=model_response):
            report = independent_verifier(state)["verification_report"]
        self.assertEqual(report["verification_status"], "FAILED")
        self.assertEqual(report["deterministic_comparison"], "MISMATCH")

    def test_independent_candidate_inconclusive_does_not_get_promoted(self):
        state = {
            "user_problem": "Prove a theorem for every natural number.",
            "execution_result": {
                "stdout": 'RESULT_JSON:{"result":"True"}\n',
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
        }
        model_response = json.dumps({
            "expected_result": None,
            "derivation_summary": "A proof object is required.",
            "confidence": "LOW",
            "limitations": ["Proof-only task."],
            "is_scalar_result": False,
        })
        with patch("independent_verifier.generate_response", return_value=model_response):
            report = independent_verifier(state)["verification_report"]
        self.assertEqual(report["verification_status"], "INCONCLUSIVE")
        self.assertEqual(report["verification_method"], "none")

    def test_tiny_nonzero_value_is_not_treated_as_zero(self):
        self.assertEqual(compare_scalar_results("0", "1e-100"), "MISMATCH")

    def test_missing_result_json_remains_inconclusive_without_second_model_call(self):
        state = {
            "user_problem": "What is 2 + 2?",
            "execution_result": {
                "stdout": "The answer is 4.\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
        }
        with patch("independent_verifier.generate_response") as mocked:
            report = independent_verifier(state)["verification_report"]
        self.assertEqual(report["verification_status"], "INCONCLUSIVE")
        mocked.assert_not_called()


class WorkflowRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The unit-test environment does not require the full LangGraph runtime.
        class FakeStateGraph:
            def __init__(self, state_type):
                self.state_type = state_type
                self.nodes = {}
                self.edges = []
                self.conditional_edges = []

            def add_node(self, name, function):
                self.nodes[name] = function

            def add_edge(self, start, end):
                self.edges.append((start, end))

            def add_conditional_edges(self, start, condition, mapping):
                self.conditional_edges.append((start, condition, mapping))

            def compile(self):
                return self

        langgraph = types.ModuleType("langgraph")
        graph = types.ModuleType("langgraph.graph")
        graph.StateGraph = FakeStateGraph
        graph.START = "__start__"
        graph.END = "__end__"
        sys.modules["langgraph"] = langgraph
        sys.modules["langgraph.graph"] = graph

        fake_modules = {
            "problem_analyzer": {"problem_analyzer": lambda s: s},
            "implementation_planner": {"implementation_planner": lambda s: s},
            "documentation_search": {"documentation_search": lambda s: s},
            "code_generator": {"code_generator": lambda s: s},
            "execution.executor": {"python_executor": lambda s: s},
            "independent_verifier": {"independent_verifier": lambda s: s},
            "code_reviewer": {"code_reviewer": lambda s: s},
            "answer_generator": {"answer_generator": lambda s: s},
        }
        for name, attrs in fake_modules.items():
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            sys.modules[name] = module

        execution_package = types.ModuleType("execution")
        execution_package.__path__ = []
        sys.modules["execution"] = execution_package

        # Re-register the child after its parent package has been added.
        sys.modules["execution.executor"] = types.ModuleType("execution.executor")
        sys.modules["execution.executor"].python_executor = lambda s: s

        sys.modules.pop("workflow", None)
        cls.workflow = importlib.import_module("workflow")

    @staticmethod
    def inconclusive_report():
        return {
            "verification_status": "INCONCLUSIVE",
            "verification_basis": "missing_or_ambiguous_structured_result",
            "verification_method": "none",
            "reason": "A supported scalar result was not available for comparison.",
        }

    @staticmethod
    def common_state(decision="REVISE", **feedback_overrides):
        feedback = {
            "decision": decision,
            "error_category": "UNKNOWN" if decision != "ACCEPT" else "NONE",
            "replan": False,
            "search_documentation": False,
            "reanalyze": False,
            "parser_valid": True,
            "acceptance_basis": "REASONED_REVIEW" if decision == "ACCEPT" else "NOT_APPLICABLE",
        }
        feedback.update(feedback_overrides)
        return {
            "reviewer_feedback": feedback,
            "verification_report": WorkflowRoutingTests.inconclusive_report(),
            "execution_result": {"stdout": "4", "exit_code": 0, "timed_out": False},
            "attempt_count": 1,
            "max_attempts": 20,
            "consecutive_failure_count": 1,
            "implementation_plan": {"planning_revision": 0},
            "analysis_revision_count": 0,
        }

    def test_category_alone_does_not_force_replanning(self):
        state = self.common_state(
            "REVISE",
            error_category="MATHEMATICAL_LOGIC",
        )
        self.assertEqual(self.workflow.route_after_review(state), "code_generator")

    def test_explicit_replan_recommendation_is_followed(self):
        state = self.common_state(
            "REVISE",
            error_category="PYTHON_SYNTAX",
            replan=True,
        )
        self.assertEqual(self.workflow.route_after_review(state), "implementation_planner")

    def test_reasoned_acceptance_can_proceed_with_explicit_inconclusive_report(self):
        state = self.common_state("ACCEPT")
        self.assertEqual(self.workflow.route_after_review(state), "answer_generator")

    def test_acceptance_with_missing_verifier_report_fails_closed(self):
        state = self.common_state("ACCEPT")
        state.pop("verification_report")
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_acceptance_with_empty_verifier_report_fails_closed(self):
        state = self.common_state("ACCEPT")
        state["verification_report"] = {}
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_verified_status_requires_a_deterministic_match(self):
        state = self.common_state("ACCEPT")
        state["verification_report"] = {
            "verification_status": "VERIFIED",
            "verification_basis": "independent_candidate_and_safe_symbolic_comparison",
            "verification_method": "independent_llm_candidate_plus_safe_sympy_equivalence",
            "llm_assessment": "MATCH",
            "reason": "Model says this is correct.",
            "deterministic_comparison": "INCONCLUSIVE",
            "independent_expected_result": "4",
            "observed_result": "4",
        }
        state["reviewer_feedback"]["acceptance_basis"] = "VERIFIED_RESULT"
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_claimed_verified_acceptance_cannot_use_inconclusive_report(self):
        state = self.common_state("ACCEPT", acceptance_basis="VERIFIED_RESULT")
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_invalid_reviewer_parse_cannot_be_accepted(self):
        state = self.common_state("ACCEPT", parser_valid=False)
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_accept_with_failed_verification_cannot_reach_answer(self):
        state = self.common_state("ACCEPT")
        state["verification_report"] = {
            "verification_status": "FAILED",
            "verification_basis": "independent_candidate_and_safe_symbolic_comparison",
            "verification_method": "independent_llm_candidate_plus_safe_sympy_equivalence",
            "reason": "Expected 5 but observed 4.",
            "deterministic_comparison": "MISMATCH",
            "independent_expected_result": "5",
            "observed_result": "4",
        }
        self.assertEqual(self.workflow.route_after_review(state), "code_generator")

    def test_acceptance_with_empty_stdout_is_vetoed_and_retried(self):
        state = self.common_state("ACCEPT")
        state["execution_result"]["stdout"] = ""
        self.assertEqual(self.workflow.route_after_review(state), "code_generator")

    def test_acceptance_with_truncated_stdout_is_vetoed_and_retried(self):
        state = self.common_state("ACCEPT")
        state["execution_result"]["output_truncated"] = True
        self.assertEqual(self.workflow.route_after_review(state), "code_generator")

    def test_execution_failure_report_is_structurally_valid_and_blocks_accept(self):
        state = self.common_state("ACCEPT")
        state["verification_report"] = {
            "verification_status": "FAILED",
            "verification_basis": "execution_failure",
            "verification_method": "execution_evidence",
            "reason": "The program exited unsuccessfully.",
        }
        state["execution_result"] = {"exit_code": 1, "timed_out": False}
        self.assertEqual(self.workflow.route_after_review(state), "failure_handler")

    def test_review_router_persists_actual_route_and_reason(self):
        state = self.common_state("REVISE", replan=True)
        update = self.workflow.review_router(state)
        self.assertEqual(update["routing_decision"]["target"], "implementation_planner")
        self.assertIn("Reviewer recommends", update["routing_decision"]["reason"])
        state.update(update)
        self.assertEqual(self.workflow.route_from_routing_decision(state), "implementation_planner")

    def test_build_workflow_places_verifier_and_router_in_graph(self):
        graph = self.workflow.build_workflow()
        self.assertIn("independent_verifier", graph.nodes)
        self.assertIn("review_router", graph.nodes)
        self.assertIn(("python_executor", "independent_verifier"), graph.edges)
        self.assertIn(("independent_verifier", "code_reviewer"), graph.edges)
        self.assertIn(("code_reviewer", "review_router"), graph.edges)


    def test_acceptance_basis_verified_claim_cannot_be_downgraded_silently(self):
        from decision_contract import validate_acceptance_state
        state = {
            "reviewer_feedback": {
                "decision": "ACCEPT",
                "parser_valid": True,
                "error_category": "NONE",
                "acceptance_basis": "VERIFIED_RESULT",
            },
            "execution_result": {
                "stdout": 'RESULT_JSON:{"result":"4"}',
                "exit_code": 0,
                "timed_out": False,
                "output_truncated": False,
            },
            "verification_report": {
                "verification_status": "INCONCLUSIVE",
                "verification_basis": "missing_or_ambiguous_structured_result",
                "verification_method": "none",
                "reason": "No candidate comparison was possible.",
                "limitations": [],
            },
        }
        accepted, reason = validate_acceptance_state(state)
        self.assertFalse(accepted)
        self.assertIn("VERIFIED_RESULT", reason)


class AnswerGeneratorContractTests(unittest.TestCase):
    @staticmethod
    def accepted_state(report=None, basis="REASONED_REVIEW"):
        return {
            "user_problem": "What is 2 + 2?",
            "execution_result": {"stdout": "4", "stderr": "", "exit_code": 0, "timed_out": False},
            "reviewer_feedback": {
                "decision": "ACCEPT",
                "error_category": "NONE",
                "parser_valid": True,
                "acceptance_basis": basis,
            },
            "verification_report": report or {
                "verification_status": "INCONCLUSIVE",
                "verification_basis": "missing_or_ambiguous_structured_result",
                "verification_method": "none",
                "reason": "A supported scalar result was not available for comparison.",
            },
        }

    def test_answer_generator_blocks_missing_verifier_report_without_model_call(self):
        from answer_generator import answer_generator
        state = self.accepted_state()
        state.pop("verification_report")
        with patch("answer_generator.generate_response") as model:
            result = answer_generator(state)
        model.assert_not_called()
        self.assertEqual(result["status"], "acceptance_contract_failed")

    def test_answer_generator_blocks_failed_verification_without_model_call(self):
        from answer_generator import answer_generator
        failed = {
            "verification_status": "FAILED",
            "verification_basis": "independent_candidate_and_safe_symbolic_comparison",
            "verification_method": "independent_llm_candidate_plus_safe_sympy_equivalence",
            "reason": "Mismatch.",
            "deterministic_comparison": "MISMATCH",
            "independent_expected_result": "5",
            "observed_result": "4",
        }
        state = self.accepted_state(report=failed)
        with patch("answer_generator.generate_response") as model:
            result = answer_generator(state)
        model.assert_not_called()
        self.assertEqual(result["status"], "acceptance_contract_failed")
        self.assertIn("FAILED", result["final_answer"])

    def test_answer_generator_allows_reasoned_acceptance_with_valid_inconclusive_report(self):
        from answer_generator import answer_generator
        state = self.accepted_state()
        with patch("answer_generator.generate_response", return_value="The answer is 4.") as model:
            result = answer_generator(state)
        model.assert_called_once()
        self.assertEqual(result["status"], "completed")

    def test_answer_generator_requires_verified_basis_to_claim_verified_result(self):
        from answer_generator import answer_generator
        state = self.accepted_state(basis="VERIFIED_RESULT")
        with patch("answer_generator.generate_response") as model:
            result = answer_generator(state)
        model.assert_not_called()
        self.assertEqual(result["status"], "acceptance_contract_failed")

    def test_verified_answer_has_deterministic_non_proof_disclosure(self):
        from answer_generator import answer_generator
        verified = {
            "verification_status": "VERIFIED",
            "verification_basis": "independent_candidate_and_safe_symbolic_comparison",
            "verification_method": "independent_llm_candidate_plus_safe_sympy_equivalence",
            "llm_assessment": "MATCH",
            "reason": "Independent candidate matched the observed result.",
            "deterministic_comparison": "MATCH",
            "independent_expected_result": "4",
            "observed_result": 4,
        }
        state = self.accepted_state(report=verified, basis="VERIFIED_RESULT")
        with patch("answer_generator.generate_response", return_value="The answer is 4."):
            result = answer_generator(state)
        self.assertIn("result-consistency check: VERIFIED", result["final_answer"])
        self.assertIn("not a formal proof", result["final_answer"])

    def test_inconclusive_answer_always_discloses_verification_limit(self):
        from answer_generator import answer_generator
        state = self.accepted_state()
        with patch("answer_generator.generate_response", return_value="The answer is 4."):
            result = answer_generator(state)
        self.assertIn("Independent verification: INCONCLUSIVE", result["final_answer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
