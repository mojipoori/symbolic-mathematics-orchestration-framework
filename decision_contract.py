"""Shared, deterministic contracts for verification and final-answer acceptance."""

from __future__ import annotations

import math
from typing import Any


VALID_VERIFICATION_STATUSES = {"VERIFIED", "FAILED", "INCONCLUSIVE"}
VALID_ACCEPTANCE_BASES = {"VERIFIED_RESULT", "REASONED_REVIEW"}
VALID_VERIFICATION_BASES = {
    "execution_failure",
    "incomplete_execution_evidence",
    "missing_or_ambiguous_structured_result",
    "unsupported_structured_result_type",
    "unsupported_independent_candidate",
    "verifier_unavailable",
    "independent_candidate_and_safe_symbolic_comparison",
}
VALID_VERIFICATION_METHODS = {
    "execution_evidence",
    "none",
    "independent_llm_candidate_plus_safe_sympy_equivalence",
}


def _is_supported_scalar(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and len(value) <= 512
    if isinstance(value, int):
        return value.bit_length() <= 10000
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def validate_verification_report(report: Any) -> tuple[bool, str]:
    """Validate verifier output and the evidence required by each status."""
    if not isinstance(report, dict) or not report:
        return False, "Independent Verifier did not produce a report."

    status = report.get("verification_status")
    if status not in VALID_VERIFICATION_STATUSES:
        return False, "Verifier report has a missing or unsupported verification_status."

    basis = report.get("verification_basis")
    method = report.get("verification_method")
    if basis not in VALID_VERIFICATION_BASES:
        return False, "Verifier report has a missing or unsupported verification_basis."
    if method not in VALID_VERIFICATION_METHODS:
        return False, "Verifier report has a missing or unsupported verification_method."

    reason = report.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return False, "Verifier report is missing a valid reason."

    comparison = report.get("deterministic_comparison")

    if status == "VERIFIED":
        if basis != "independent_candidate_and_safe_symbolic_comparison":
            return False, "VERIFIED requires an independent-candidate comparison basis."
        if method != "independent_llm_candidate_plus_safe_sympy_equivalence":
            return False, "VERIFIED requires the restricted symbolic comparison method."
        if comparison != "MATCH":
            return False, "VERIFIED requires deterministic_comparison=MATCH."
        if not _is_supported_scalar(report.get("independent_expected_result")):
            return False, "VERIFIED report lacks a supported independent candidate."
        if not _is_supported_scalar(report.get("observed_result")):
            return False, "VERIFIED report lacks a supported observed result."

    elif status == "FAILED":
        if basis == "execution_failure":
            if method != "execution_evidence":
                return False, "Execution-failure reports must use execution_evidence."
            if comparison not in (None, "INCONCLUSIVE"):
                return False, "Execution-failure report contains a contradictory comparison."
        elif basis == "independent_candidate_and_safe_symbolic_comparison":
            if method != "independent_llm_candidate_plus_safe_sympy_equivalence":
                return False, "Mismatch reports require the restricted symbolic comparison method."
            if comparison != "MISMATCH":
                return False, "FAILED mismatch status requires deterministic_comparison=MISMATCH."
            if not _is_supported_scalar(report.get("independent_expected_result")):
                return False, "Mismatch report lacks a supported independent candidate."
            if not _is_supported_scalar(report.get("observed_result")):
                return False, "Mismatch report lacks a supported observed result."
        else:
            return False, "FAILED requires execution-failure evidence or a deterministic mismatch."

    elif status == "INCONCLUSIVE":
        if comparison not in (None, "INCONCLUSIVE"):
            return False, "INCONCLUSIVE report contains a contradictory comparison."
        if basis == "execution_failure":
            return False, "Execution failure cannot be labelled INCONCLUSIVE."
        if basis == "independent_candidate_and_safe_symbolic_comparison":
            return False, "An inconclusive result cannot claim a completed comparison basis."
        if method != "none":
            return False, "INCONCLUSIVE reports must use verification_method=none."

    limitations = report.get("limitations", [])
    if not isinstance(limitations, list) or not all(isinstance(item, str) for item in limitations):
        return False, "Verifier limitations must be a list of strings."

    return True, ""


def validate_execution_evidence_for_acceptance(execution: Any) -> tuple[bool, str]:
    """Require usable execution output before a result can be presented as accepted."""
    if not isinstance(execution, dict):
        return False, "Execution evidence is missing or malformed."
    if execution.get("timed_out", False) or execution.get("exit_code") != 0:
        return False, "Execution did not complete successfully."
    if execution.get("output_truncated", False):
        return False, "Execution output was truncated; the Reviewer cannot safely accept it."
    stdout = execution.get("stdout")
    if not isinstance(stdout, str) or not stdout.strip():
        return False, "Execution produced no stdout result for the Reviewer to assess."
    return True, ""


def validate_acceptance_state(state: Any) -> tuple[bool, str]:
    """Fail-closed contract checked again immediately before answer generation."""
    if not isinstance(state, dict):
        return False, "Workflow state is missing or malformed."

    feedback = state.get("reviewer_feedback")
    if not isinstance(feedback, dict):
        return False, "Reviewer feedback is missing or malformed."
    if feedback.get("decision") != "ACCEPT":
        return False, "Final answer generation requires an explicit Reviewer ACCEPT."
    if feedback.get("parser_valid") is not True:
        return False, "Reviewer ACCEPT did not come from a valid parsed response."
    if feedback.get("error_category") != "NONE":
        return False, "Reviewer ACCEPT requires error_category=NONE."

    acceptance_basis = feedback.get("acceptance_basis")
    if acceptance_basis not in VALID_ACCEPTANCE_BASES:
        return False, "Reviewer ACCEPT has a missing or invalid acceptance_basis."

    execution_valid, execution_error = validate_execution_evidence_for_acceptance(
        state.get("execution_result")
    )
    if not execution_valid:
        return False, execution_error

    report = state.get("verification_report")
    report_valid, report_error = validate_verification_report(report)
    if not report_valid:
        return False, report_error

    verification_status = report.get("verification_status")
    if verification_status == "FAILED":
        return False, "Independent verification reported FAILED; the result cannot be presented as accepted."
    if acceptance_basis == "VERIFIED_RESULT" and verification_status != "VERIFIED":
        return False, "VERIFIED_RESULT acceptance requires verification_status=VERIFIED."
    if acceptance_basis == "REASONED_REVIEW" and verification_status == "VERIFIED":
        # Reasoned acceptance is allowed even after verification, but it should
        # not conceal the stronger evidence by mislabelling the basis.
        return False, "A VERIFIED report must use VERIFIED_RESULT as the acceptance basis."

    return True, ""
