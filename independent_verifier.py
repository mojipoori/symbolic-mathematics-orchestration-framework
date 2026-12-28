"""Independent, model-assisted result-consistency verifier.

The verifier receives ONLY the original user problem. It does not receive the
Analyzer output, Planner output, generated code, program stdout/stderr, parsed
program result, or previous Reviewer judgments. It derives a candidate result.
Python then compares that candidate with the program's single RESULT_JSON value
using a deliberately restricted AST-to-SymPy grammar.

This is NOT a general theorem prover and NOT a formal proof. A VERIFIED result
means only that an independently prompted model-derived candidate matched the
program's structured scalar result under this restricted symbolic comparator.
"""

from __future__ import annotations

import ast
import json
import math
from typing import Any

from state import AgentState
from qwen_runtime import generate_response


MAX_STDOUT_CHARS_FOR_SCAN = 1_200_000
MAX_RESULT_LINE_CHARS = 4_096
MAX_PROBLEM_CHARS = 20_000

VERIFY_SYSTEM_PROMPT = """
You are an independent mathematical solver used as a result-verification
component. Your task is to derive a candidate result from the ORIGINAL USER
PROBLEM alone.

You have not seen any other agent's analysis, plan, code, execution output, or
review. Do not assume another system has already computed the answer. Solve or
assess the original problem independently, preserve exact symbolic values, and
state assumptions or uncertainty.

Return exactly one valid JSON object with these fields:
{
  "expected_result": "one exact scalar result as a string, or null",
  "derivation_summary": "brief independent derivation",
  "confidence": "HIGH | MEDIUM | LOW",
  "limitations": ["..."],
  "is_scalar_result": true
}

Rules:
- Do not invent missing information or silently assume conditions.
- If the problem is ambiguous, asks for a proof rather than a scalar result, has
  multiple results, or cannot be solved confidently, set expected_result to null
  and is_scalar_result to false.
- Return exact expressions where possible, e.g. "2", "sqrt(2)", "pi/4".
- Do not claim formal proof or machine-checked verification.
- Do not include an observed result; you have not been given program output.
- Do not include Markdown fences or prose outside the JSON object.
"""

RESULT_KEYS = ("result", "answer", "value", "solution", "solutions", "limit")
_ALLOWED_NAMES = {"pi": "pi", "E": "E", "oo": "oo", "I": "I"}
_ALLOWED_SYMBOLS = {
    "x", "y", "z", "t", "a", "b", "c", "n", "m", "u", "v", "r",
    "theta", "alpha", "beta", "gamma", "lambda", "mu", "sigma",
}
_ALLOWED_FUNCTIONS = {
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "exp", "log", "Abs", "abs",
    "factorial", "gamma",
}
_ALLOWED_BINARY = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}
_ALLOWED_UNARY = {ast.UAdd, ast.USub}


def extract_result_json(stdout: str) -> tuple[dict[str, Any] | None, str]:
    """Extract exactly one valid RESULT_JSON object from captured stdout."""
    lines = [
        line.strip()
        for line in str(stdout).splitlines()
        if line.strip().startswith("RESULT_JSON:")
    ]
    if not lines:
        return None, "No RESULT_JSON line was produced."
    if len(lines) != 1:
        return None, "Multiple RESULT_JSON lines make the result ambiguous."

    raw = lines[0].split("RESULT_JSON:", 1)[1].strip()
    if len(raw) > MAX_RESULT_LINE_CHARS:
        return None, "RESULT_JSON exceeds the verifier's line-size limit."
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, f"RESULT_JSON is malformed: {error}"
    if not isinstance(payload, dict):
        return None, "RESULT_JSON must be a JSON object."
    return payload, "Exactly one valid RESULT_JSON object was found."


def extract_primary_result(payload: dict[str, Any] | None) -> Any | None:
    """Select one unambiguous scalar result; never guess among multiple keys."""
    if not isinstance(payload, dict):
        return None
    present = [key for key in RESULT_KEYS if key in payload]
    if len(present) == 1:
        value = payload[present[0]]
    elif len(present) > 1:
        return None
    elif len(payload) == 1:
        value = next(iter(payload.values()))
    else:
        return None

    if isinstance(value, (dict, list, tuple)) or value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (int, float, str)):
        return value
    return None


def safe_symbolic_parse(value: Any):
    """Parse a restricted scalar-expression grammar without eval/sympify."""
    try:
        import sympy as sp
    except Exception:
        return None

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return sp.Float(repr(value))
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        return None

    try:
        tree = ast.parse(value.strip(), mode="eval")
        nodes = list(ast.walk(tree))
        if len(nodes) > 64:
            return None
    except (SyntaxError, ValueError, RecursionError):
        return None

    def convert(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Boolean values are not supported.")
            if isinstance(node.value, int):
                return sp.Integer(node.value)
            if isinstance(node.value, float) and math.isfinite(node.value):
                return sp.Float(repr(node.value))
            raise ValueError("Unsupported literal.")

        if isinstance(node, ast.Name):
            if node.id in _ALLOWED_NAMES:
                return getattr(sp, _ALLOWED_NAMES[node.id])
            if node.id.startswith("__") or node.id not in _ALLOWED_SYMBOLS:
                raise ValueError("Symbol is outside the safe allow-list.")
            return sp.Symbol(node.id)

        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY:
            left = convert(node.left)
            right = convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if getattr(right, "free_symbols", set()):
                raise ValueError("Symbolic exponents are not supported.")
            if getattr(right, "is_number", False):
                exponent = float(right)
                if not math.isfinite(exponent) or abs(exponent) > 100:
                    raise ValueError("Exponent exceeds the verifier limit.")
            return left ** right

        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            operand = convert(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in _ALLOWED_FUNCTIONS or node.keywords:
                raise ValueError("Unsupported function call.")
            function = getattr(sp, "Abs" if name == "abs" else name)
            if len(node.args) > 3:
                raise ValueError("Too many function arguments.")
            return function(*(convert(arg) for arg in node.args))

        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    try:
        return convert(tree.body)
    except Exception:
        return None


def compare_scalar_results(expected: Any, observed: Any) -> str:
    """Return MATCH/MISMATCH/INCONCLUSIVE using safe symbolic equality.

    Exact symbolic equality is preferred. A strict relative-only numeric
    tolerance is used only when both expressions are numeric. There is no
    absolute tolerance floor, so a tiny non-zero result cannot be equated to 0.
    """
    expected_expr = safe_symbolic_parse(expected)
    observed_expr = safe_symbolic_parse(observed)
    if expected_expr is None or observed_expr is None:
        return "INCONCLUSIVE"

    try:
        import sympy as sp
        difference = sp.simplify(expected_expr - observed_expr)
        if difference == 0:
            return "MATCH"

        if expected_expr.is_number and observed_expr.is_number:
            expected_numeric = float(sp.N(expected_expr, 40))
            observed_numeric = float(sp.N(observed_expr, 40))
            if not (math.isfinite(expected_numeric) and math.isfinite(observed_numeric)):
                return "INCONCLUSIVE"
            if math.isclose(expected_numeric, observed_numeric, rel_tol=1e-12, abs_tol=0.0):
                return "MATCH"
            return "MISMATCH"

        equality = difference.equals(0)
        if equality is False:
            return "MISMATCH"
        return "INCONCLUSIVE"
    except Exception:
        return "INCONCLUSIVE"


def extract_json_object(raw_response: str) -> dict[str, Any]:
    """Parse exactly one JSON object; reject leading/trailing prose."""
    text = str(raw_response).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("No valid JSON object found in verifier response.") from error
    if not isinstance(result, dict):
        raise ValueError("The model response must be exactly one JSON object.")
    return result


def _base_report(status: str, basis: str, method: str, reason: str,
                 limitations: list[str] | None = None, **extra) -> dict[str, Any]:
    report = {
        "verification_status": status,
        "verification_basis": basis,
        "verification_method": method,
        "reason": reason,
        "limitations": limitations or [],
        "parsed_result_json": None,
        "observed_result": None,
        "independent_expected_result": None,
        "derivation_summary": "",
    }
    report.update(extra)
    return report


def independent_verifier(state: AgentState) -> dict[str, Any]:
    """Independently derive a candidate from the original question only."""
    execution = state.get("execution_result", {})
    if not isinstance(execution, dict):
        execution = {}

    exit_code = execution.get("exit_code")
    timed_out = bool(execution.get("timed_out", False))
    output_truncated = bool(execution.get("output_truncated", False))
    stdout = str(execution.get("stdout", ""))

    if timed_out or exit_code != 0:
        report = _base_report(
            "FAILED", "execution_failure", "execution_evidence",
            "The generated program did not complete successfully; no computed result can be accepted.",
            ["Execution failure is a runtime fact, not a mathematical comparison."],
        )
        return {"verification_report": report}

    if output_truncated:
        report = _base_report(
            "INCONCLUSIVE", "incomplete_execution_evidence", "none",
            "Execution output was truncated, so the complete result cannot be inspected.",
            ["Output truncation prevents reliable comparison."],
        )
        return {"verification_report": report}

    payload, payload_note = extract_result_json(stdout[:MAX_STDOUT_CHARS_FOR_SCAN])
    observed = extract_primary_result(payload)
    if observed is None:
        report = _base_report(
            "INCONCLUSIVE", "missing_or_ambiguous_structured_result", "none",
            "No single supported scalar result was available in RESULT_JSON; free-form output is not mined for a result.",
            [payload_note, "A single scalar RESULT_JSON value is required by this verifier path."],
            parsed_result_json=payload,
        )
        return {"verification_report": report}

    if safe_symbolic_parse(observed) is None:
        report = _base_report(
            "INCONCLUSIVE", "unsupported_structured_result_type", "none",
            "The program's structured result is outside the restricted scalar-expression grammar.",
            [payload_note, "Matrices, sets, lists, proof objects and unsupported expressions need dedicated verifier adapters."],
            parsed_result_json=payload,
            observed_result=observed,
        )
        return {"verification_report": report}

    original_problem = str(state.get("user_problem", "")).strip()
    if not original_problem or len(original_problem) > MAX_PROBLEM_CHARS:
        report = _base_report(
            "INCONCLUSIVE", "verifier_unavailable", "none",
            "The original problem is empty or exceeds the independent verifier's input limit.",
            ["No independent candidate could be requested."],
            parsed_result_json=payload,
            observed_result=observed,
        )
        return {"verification_report": report}

    # Crucially, the verifier receives ONLY the original question. It does not
    # receive the output, code, or any prior agent conclusion.
    try:
        raw_response = generate_response(
            system_prompt=VERIFY_SYSTEM_PROMPT,
            user_prompt=original_problem,
            agent_name="Independent Verifier - Blind Derivation",
        )
        candidate = extract_json_object(raw_response)
    except Exception as error:
        report = _base_report(
            "INCONCLUSIVE", "verifier_unavailable", "none",
            f"Independent candidate derivation could not be completed: {type(error).__name__}: {error}",
            [payload_note],
            parsed_result_json=payload,
            observed_result=observed,
        )
        return {"verification_report": report}

    expected = candidate.get("expected_result")
    is_scalar = candidate.get("is_scalar_result") is True
    derivation = candidate.get("derivation_summary", "")
    confidence = candidate.get("confidence", "LOW")
    limitations = candidate.get("limitations", [])
    if not isinstance(limitations, list):
        limitations = [str(limitations)]
    limitations = [str(item)[:500] for item in limitations[:12]]

    if (
        not is_scalar
        or safe_symbolic_parse(expected) is None
        or not isinstance(derivation, str)
        or not derivation.strip()
        or confidence not in {"HIGH", "MEDIUM"}
    ):
        limitations.append(
            "The independent candidate was missing, unsupported, unexplained, or reported with low confidence."
        )
        report = _base_report(
            "INCONCLUSIVE", "unsupported_independent_candidate", "none",
            "The independent solver did not provide a sufficiently supported scalar candidate result.",
            limitations + [payload_note],
            parsed_result_json=payload,
            observed_result=observed,
            independent_expected_result=expected,
            derivation_summary=str(derivation)[:3000],
            independent_confidence=str(confidence),
        )
        return {"verification_report": report}

    comparison = compare_scalar_results(expected, observed)
    if comparison == "MATCH":
        status = "VERIFIED"
        reason = (
            "The result candidate derived from the original problem matched the program's structured result, "
            "and the restricted symbolic comparator confirmed equivalence. This is a result-consistency check, "
            "not a proof of the derivation or a general mathematical theorem."
        )
    elif comparison == "MISMATCH":
        status = "FAILED"
        reason = (
            "The independently derived candidate result differs from the program's structured result "
            "under the restricted symbolic/numeric comparator."
        )
    else:
        status = "INCONCLUSIVE"
        reason = (
            "The independent candidate and program result could not be compared conclusively by the restricted checker."
        )
        limitations.append("The safe symbolic comparator returned INCONCLUSIVE.")

    report = _base_report(
        status,
        "independent_candidate_and_safe_symbolic_comparison" if comparison in {"MATCH", "MISMATCH"} else "unsupported_independent_candidate",
        "independent_llm_candidate_plus_safe_sympy_equivalence" if comparison in {"MATCH", "MISMATCH"} else "none",
        reason,
        limitations,
        parsed_result_json=payload,
        observed_result=observed,
        independent_expected_result=expected,
        deterministic_comparison=comparison,
        derivation_summary=str(derivation)[:3000],
        independent_confidence=str(confidence),
    )
    return {"verification_report": report}
