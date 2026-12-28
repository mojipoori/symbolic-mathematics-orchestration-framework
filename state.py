from __future__ import annotations

from typing import Any, Literal, TypedDict


# ============================================================
# Error Management Contracts
# ============================================================

FailureCategory = Literal[
    "llm_transport",
    "llm_timeout",
    "llm_api_error",
    "llm_empty_response",
    "llm_invalid_output",
    "tool_error",
    "validation_error",
    "execution_error",
    "resource_limit",
    "unexpected_error",
]


RecoveryAction = Literal[
    "retry_same_node",
    "route_to_fallback",
    "reanalyze",
    "replan",
    "continue",
    "fail",
]


class FailureRecord(TypedDict, total=False):
    node: str
    agent: str
    function: str

    category: FailureCategory

    message: str
    exception_type: str

    retryable: bool
    attempt: int

    fingerprint: str
    occurred_at: str

    details: dict[str, Any]


class RecoveryDecision(TypedDict, total=False):
    action: RecoveryAction
    target_node: str

    reason: str

    attempt: int
    max_attempts: int


# ============================================================
# Main Workflow State
# ============================================================

class AgentState(TypedDict, total=False):

    # Original input and analysis

    user_problem: str

    analysis: dict[str, Any]

    analysis_revision_count: int

    # Planning and documentation

    implementation_plan: dict[str, Any]

    documentation_context: str

    documentation_sources: list[dict[str, Any]]

    documentation_search_status: str

    # Generation and execution

    generated_code: str

    execution_result: dict[str, Any]

    execution_diagnostics: dict[str, Any]

    # Independent evaluation stages

    blind_review: dict[str, Any]

    verification_report: dict[str, Any]

    reviewer_assessment: dict[str, Any]

    reviewer_feedback: dict[str, Any]

    # Error and recovery management

    current_error: FailureRecord

    error_history: list[FailureRecord]

    node_attempts: dict[str, int]

    recovery_decision: RecoveryDecision

    # Existing retry/audit history (preserved)

    retry_history: list[dict[str, Any]]

    last_failure_fingerprint: str

    consecutive_failure_count: int

    routing_decision: dict[str, Any]

    # Final response and workflow control

    final_answer: str

    attempt_count: int

    max_attempts: int

    status: str
