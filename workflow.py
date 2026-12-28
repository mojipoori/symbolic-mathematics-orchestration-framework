"""LangGraph workflow with fail-closed verification and auditable routing.

Python owns structural validation, graph routing, and hard resource limits.
The Reviewer LLM owns semantic diagnosis and revision recommendations.
The Independent Verifier supplies a separate result-consistency report.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import StateGraph, START, END

from state import AgentState
from problem_analyzer import problem_analyzer
from implementation_planner import implementation_planner
from documentation_search import documentation_search
from code_generator import code_generator
from execution.executor import python_executor
from independent_verifier import independent_verifier
from code_reviewer import code_reviewer
from answer_generator import answer_generator
from decision_contract import (
    validate_verification_report,
    validate_execution_evidence_for_acceptance,
)


# Hard limits are safety/resource policies, not semantic judgments.
MAX_PLANNER_REVISIONS = 6
MAX_ANALYSIS_REVISIONS = 2
MAX_CONSECUTIVE_IDENTICAL_FAILURES = 4
MAX_CODE_GENERATION_ATTEMPTS = 20

VALID_REVIEW_DECISIONS = {"ACCEPT", "REVISE", "STOP", "INCONCLUSIVE"}
VALID_ACCEPTANCE_BASES = {"VERIFIED_RESULT", "REASONED_REVIEW"}
VALID_REVIEW_ROUTES = {
    "problem_analyzer",
    "implementation_planner",
    "code_generator",
    "answer_generator",
    "failure_handler",
}


def route_after_analysis(state: AgentState) -> str:
    analysis = state.get("analysis", {})

    if not isinstance(analysis, dict) or analysis.get("analysis_status") != "success":
        print("\n[LangGraph] Analysis invalid -> Failure Handler")
        return "failure_handler"

    if analysis.get("needs_clarification", False):
        print("\n[LangGraph] Clarification required -> Failure Handler")
        return "failure_handler"

    print("\n[LangGraph] Analysis structurally accepted -> Implementation Planner")
    return "implementation_planner"


def route_after_planning(state: AgentState) -> str:
    plan = state.get("implementation_plan", {})

    if not isinstance(plan, dict) or plan.get("planning_status") != "success":
        print("\n[LangGraph] Implementation plan invalid -> Failure Handler")
        return "failure_handler"

    if plan.get("needs_clarification", False):
        print("\n[LangGraph] Implementation clarification required -> Failure Handler")
        return "failure_handler"

    # Initial plans always receive documentation research. On revisions, use
    # the Reviewer's explicit recommendation; no keyword-based override here.
    if plan.get("planning_mode", "initial") != "revision":
        print("\n[LangGraph] Initial plan -> Context7")
        return "documentation_search"

    feedback = state.get("reviewer_feedback", {})
    if isinstance(feedback, dict) and feedback.get("search_documentation", False):
        print("\n[LangGraph] Revised plan requests documentation -> Context7")
        return "documentation_search"

    print("\n[LangGraph] Revised plan -> Code Generator (no new docs requested)")
    return "code_generator"


def _resolve_review_route(state: AgentState) -> tuple[str, str]:
    """Resolve the route once; return (target, auditable reason)."""
    feedback = state.get("reviewer_feedback", {})
    if not isinstance(feedback, dict):
        feedback = {}

    decision = feedback.get("decision", "INCONCLUSIVE")
    verification = state.get("verification_report", {})
    report_valid, report_error = validate_verification_report(verification)

    attempt_count = state.get("attempt_count", 0)
    max_attempts = state.get("max_attempts", MAX_CODE_GENERATION_ATTEMPTS)
    same_failure_count = state.get("consecutive_failure_count", 0)
    plan = state.get("implementation_plan", {})
    if not isinstance(plan, dict):
        plan = {}
    planner_revision_count = plan.get("planning_revision", 0)
    analysis_revision_count = state.get("analysis_revision_count", 0)

    print("\n[LangGraph] Reviewer decision:", decision)
    print("[LangGraph] Verification report valid:", report_valid)
    if report_valid:
        print("[LangGraph] Verification status:", verification.get("verification_status"))
    else:
        print("[LangGraph] Verification report error:", report_error)
    print("[LangGraph] Same failure count:", same_failure_count)

    # The verifier node is mandatory. A missing/malformed report must never be
    # silently treated as a valid INCONCLUSIVE report.
    if not report_valid:
        return "failure_handler", report_error

    if decision not in VALID_REVIEW_DECISIONS:
        return "failure_handler", "Reviewer decision is missing or unsupported."

    # ACCEPT is stricter than other decisions: the parsed review, execution,
    # category, and acceptance basis must all agree with the evidence.
    if decision == "ACCEPT":
        if feedback.get("parser_valid") is not True:
            return "failure_handler", "Reviewer ACCEPT did not come from a valid parsed response."

        if feedback.get("error_category") != "NONE":
            return "failure_handler", "Reviewer ACCEPT requires error_category=NONE."

        acceptance_basis = feedback.get("acceptance_basis")
        if acceptance_basis not in VALID_ACCEPTANCE_BASES:
            return "failure_handler", "Reviewer ACCEPT has a missing or invalid acceptance_basis."

        verification_status = verification.get("verification_status")
        if acceptance_basis == "VERIFIED_RESULT" and verification_status != "VERIFIED":
            return "failure_handler", (
                "Reviewer claimed VERIFIED_RESULT, but the verifier did not return VERIFIED."
            )
        if verification_status == "INCONCLUSIVE" and acceptance_basis != "REASONED_REVIEW":
            return "failure_handler", (
                "INCONCLUSIVE verification requires an explicit REASONED_REVIEW acceptance basis."
            )
        if verification_status == "VERIFIED" and acceptance_basis != "VERIFIED_RESULT":
            return "failure_handler", (
                "A VERIFIED report must be reflected as VERIFIED_RESULT in the acceptance basis."
            )

        execution = state.get("execution_result")
        if not isinstance(execution, dict):
            return "failure_handler", "Execution evidence is missing or malformed."
        if execution.get("timed_out", False) or execution.get("exit_code") != 0:
            return "failure_handler", "Reviewer ACCEPT conflicts with unsuccessful execution evidence."

        execution_valid, execution_error = validate_execution_evidence_for_acceptance(execution)
        if not execution_valid:
            if attempt_count >= max_attempts:
                return "failure_handler", execution_error + " Generation attempt limit reached."
            if same_failure_count >= MAX_CONSECUTIVE_IDENTICAL_FAILURES:
                return "failure_handler", execution_error + " Repeated-failure threshold reached."
            return "code_generator", "Acceptance veto: " + execution_error

        if verification_status == "FAILED":
            # FAILED is already structurally validated. It is a hard veto even
            # if the LLM Reviewer incorrectly said ACCEPT.
            if attempt_count >= max_attempts:
                return "failure_handler", "Verifier mismatch; code-generation attempt limit reached."
            if same_failure_count >= MAX_CONSECUTIVE_IDENTICAL_FAILURES:
                return "failure_handler", "Verifier mismatch persisted to the failure threshold."
            if feedback.get("reanalyze", False):
                if analysis_revision_count >= MAX_ANALYSIS_REVISIONS:
                    return "failure_handler", "Verifier mismatch; Analyzer revision limit reached."
                return "problem_analyzer", "Verifier mismatch; Reviewer recommends re-analysis."
            if feedback.get("replan", False) or feedback.get("search_documentation", False):
                if planner_revision_count >= MAX_PLANNER_REVISIONS:
                    return "failure_handler", "Verifier mismatch; Planner revision limit reached."
                return "implementation_planner", "Verifier mismatch; Reviewer recommends plan reassessment."
            return "code_generator", "Verifier mismatch prevents acceptance; regenerate using the evidence."

        # A valid INCONCLUSIVE report may still be accepted by reasoned review.
        # The Answer Generator is instructed to disclose that no independent
        # result comparison could be completed.
        return (
            "answer_generator",
            f"Reviewer accepted using {acceptance_basis}; verification={verification_status}.",
        )

    if decision == "STOP":
        return "failure_handler", "Reviewer explicitly requested STOP."

    if decision == "INCONCLUSIVE":
        return "failure_handler", "Reviewer could not make a reliable decision."

    # REVISE: only hard resource budgets are enforced here. Semantic route
    # selection is delegated to the Reviewer's explicit recommendations.
    if attempt_count >= max_attempts:
        return "failure_handler", "Maximum code-generation attempts reached."

    if same_failure_count >= MAX_CONSECUTIVE_IDENTICAL_FAILURES:
        return "failure_handler", "The same normalized failure persisted to the configured threshold."

    if feedback.get("reanalyze", False):
        if analysis_revision_count >= MAX_ANALYSIS_REVISIONS:
            return "failure_handler", "Problem Analyzer revision limit reached."
        return "problem_analyzer", "Reviewer recommends re-examining the original problem interpretation."

    needs_replanning = bool(
        feedback.get("replan", False)
        or feedback.get("search_documentation", False)
    )
    if needs_replanning:
        if planner_revision_count >= MAX_PLANNER_REVISIONS:
            return "failure_handler", "Implementation Planner revision limit reached."
        return "implementation_planner", "Reviewer recommends revising the technical plan."

    return "code_generator", "Reviewer recommends a local implementation correction."


def route_after_review(state: AgentState) -> str:
    """Pure route function retained for direct unit tests and diagnostics."""
    target, reason = _resolve_review_route(state)
    print(f"[LangGraph] Route -> {target}: {reason}")
    return target


def review_router(state: AgentState) -> dict[str, Any]:
    """Persist the resolved route so the console and final answer can audit it."""
    target, reason = _resolve_review_route(state)
    feedback = state.get("reviewer_feedback", {})
    if not isinstance(feedback, dict):
        feedback = {}
    verification = state.get("verification_report", {})
    if not isinstance(verification, dict):
        verification = {}

    route_record = {
        "target": target,
        "reason": reason,
        "reviewer_decision": feedback.get("decision", "INCONCLUSIVE"),
        "reviewer_recommendations": {
            "reanalyze": bool(feedback.get("reanalyze", False)),
            "replan": bool(feedback.get("replan", False)),
            "search_documentation": bool(feedback.get("search_documentation", False)),
        },
        "verification_status": verification.get("verification_status", "MISSING"),
        "attempt_count": state.get("attempt_count", 0),
        "consecutive_failure_count": state.get("consecutive_failure_count", 0),
        "route_authority": "python_hard_limits_plus_reviewer_semantic_recommendations",
    }
    print(f"[LangGraph] Persisted route decision: {target} ({reason})")
    return {"routing_decision": route_record}


def route_from_routing_decision(state: AgentState) -> str:
    record = state.get("routing_decision", {})
    target = record.get("target") if isinstance(record, dict) else None
    if target not in VALID_REVIEW_ROUTES:
        print("[LangGraph] Missing/invalid persisted route -> Failure Handler")
        return "failure_handler"
    return target


def failure_handler(state: AgentState) -> dict[str, Any]:
    analysis = state.get("analysis", {})
    plan = state.get("implementation_plan", {})
    reviewer = state.get("reviewer_feedback", {})
    verification = state.get("verification_report", {})
    report_valid, report_error = validate_verification_report(verification)
    same_failure_count = state.get("consecutive_failure_count", 0)

    if not isinstance(analysis, dict) or analysis.get("analysis_status") != "success":
        message = "The Problem Analyzer could not produce a valid structured analysis."
        status = "analysis_failed"
    elif analysis.get("needs_clarification", False):
        message = "Clarification is required: " + str(analysis.get("clarification_question"))
        status = "needs_clarification"
    elif plan and (not isinstance(plan, dict) or plan.get("planning_status") != "success"):
        message = "The Implementation Planner could not produce a valid plan. " + str(
            plan.get("error", "") if isinstance(plan, dict) else "Malformed planning state."
        )
        status = "planning_failed"
    elif isinstance(plan, dict) and plan.get("needs_clarification", False):
        message = "Implementation clarification is required: " + str(plan.get("clarification_question"))
        status = "implementation_needs_clarification"
    elif not report_valid:
        message = "Workflow stopped because the Independent Verifier report is missing or invalid. " + report_error
        status = "verification_report_invalid"
    elif verification.get("verification_status") == "FAILED":
        message = "Independent verification found an execution failure or result mismatch. " + str(
            verification.get("reason", "")
        )
        status = "verification_failed"
    elif isinstance(reviewer, dict) and reviewer.get("decision") == "INCONCLUSIVE":
        message = "The Reviewer could not reach a reliable conclusion. " + str(reviewer.get("reason", ""))
        status = "review_inconclusive"
    elif isinstance(reviewer, dict) and reviewer.get("decision") == "STOP":
        message = "The Code Reviewer stopped the workflow. " + str(reviewer.get("reason", ""))
        status = "review_stopped"
    elif same_failure_count >= MAX_CONSECUTIVE_IDENTICAL_FAILURES:
        message = "The same normalized failure persisted across multiple attempts. " + str(
            reviewer.get("reason", "") if isinstance(reviewer, dict) else ""
        )
        status = "stagnated"
    elif state.get("attempt_count", 0) >= state.get("max_attempts", MAX_CODE_GENERATION_ATTEMPTS):
        message = "Maximum code-generation attempts reached. " + str(
            reviewer.get("reason", "") if isinstance(reviewer, dict) else ""
        )
        status = "max_attempts_reached"
    else:
        message = "The workflow could not complete successfully. " + str(
            reviewer.get("reason", "") if isinstance(reviewer, dict) else ""
        )
        status = "workflow_failed"

    print("\n[LangGraph] Workflow terminated:", status)
    return {"final_answer": message, "status": status}


def build_workflow():
    builder = StateGraph(AgentState)

    builder.add_node("problem_analyzer", problem_analyzer)
    builder.add_node("implementation_planner", implementation_planner)
    builder.add_node("documentation_search", documentation_search)
    builder.add_node("code_generator", code_generator)
    builder.add_node("python_executor", python_executor)
    builder.add_node("independent_verifier", independent_verifier)
    builder.add_node("code_reviewer", code_reviewer)
    builder.add_node("review_router", review_router)
    builder.add_node("answer_generator", answer_generator)
    builder.add_node("failure_handler", failure_handler)

    builder.add_edge(START, "problem_analyzer")

    builder.add_conditional_edges(
        "problem_analyzer",
        route_after_analysis,
        {
            "implementation_planner": "implementation_planner",
            "failure_handler": "failure_handler",
        },
    )

    builder.add_conditional_edges(
        "implementation_planner",
        route_after_planning,
        {
            "documentation_search": "documentation_search",
            "code_generator": "code_generator",
            "failure_handler": "failure_handler",
        },
    )

    builder.add_edge("documentation_search", "code_generator")
    builder.add_edge("code_generator", "python_executor")
    builder.add_edge("python_executor", "independent_verifier")
    builder.add_edge("independent_verifier", "code_reviewer")
    builder.add_edge("code_reviewer", "review_router")

    builder.add_conditional_edges(
        "review_router",
        route_from_routing_decision,
        {
            "problem_analyzer": "problem_analyzer",
            "implementation_planner": "implementation_planner",
            "code_generator": "code_generator",
            "answer_generator": "answer_generator",
            "failure_handler": "failure_handler",
        },
    )

    builder.add_edge("answer_generator", END)
    builder.add_edge("failure_handler", END)
    return builder.compile()
