from typing import Any, TypedDict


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

    # Retry/audit history
    retry_history: list[dict[str, Any]]
    last_failure_fingerprint: str
    consecutive_failure_count: int
    routing_decision: dict[str, Any]

    # Final response and workflow control
    final_answer: str
    attempt_count: int
    max_attempts: int
    status: str
