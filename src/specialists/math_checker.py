"""Mathematics & Quantitative Biology specialist checker using SymPy.

Parses and sanity-checks algebraic equations, population growth / Hardy-Weinberg
formulas, genetics ratios, unbalanced brackets, and malformed arithmetic operators.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Set, Tuple

from src.schemas import FlagRecord, QuestionRecord, SubjectRoutingResult

logger = logging.getLogger(__name__)

# Malformed genetics/numerical ratio patterns (e.g., 9:3::1, 3:l, 1:2:)
MALFORMED_RATIO_RE = re.compile(
    r"(?:\b\d+\s*::\s*\d+\b|\b\d+\s*:\s*[lIOo]\b|\b[lIOo]\s*:\s*\d+\b)"
)

# Valid multi-part ratio (e.g. 9:3:3:1)
VALID_RATIO_RE = re.compile(r"\b(\d+(?:\s*:\s*\d+){1,5})\b")

# Candidate algebraic equation lines (e.g., "p^2 + 2pq + q^2 = 1", "dN/dt = rN((K-N)/K)")
EQUATION_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9\(\)\[\]\s\+\-\*/\^²³\.]+=[A-Za-z0-9\(\)\[\]\s\+\-\*/\^²³\.]+)(?![A-Za-z0-9])"
)

# Broken repeated binary operators (e.g. "= =", "+ *", "/ /")
BROKEN_OPERATOR_RE = re.compile(r"(?:=\s*=|\+\s*\*|\*\s*\+|\+\s*/|/\s*\*)")


def _normalize_expr_for_sympy(expr_str: str) -> str:
    text = expr_str.strip()
    text = text.replace("²", "**2").replace("³", "**3").replace("^", "**")
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    return text


def _sympy_parse_check(expr_str: str) -> Tuple[bool, str]:
    """Safely parse a mathematical expression with SymPy (never uses eval)."""
    cleaned = _normalize_expr_for_sympy(expr_str)
    try:
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        transforms = standard_transformations + (implicit_multiplication_application,)
        parse_expr(cleaned, transformations=transforms, evaluate=False)
        return True, ""
    except ImportError:
        # Lightweight syntax fallback when sympy is absent
        if cleaned.count("(") != cleaned.count(")"):
            return False, "Unbalanced parentheses"
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _check_unbalanced_brackets(text: str) -> Optional[str]:
    """Detect unbalanced parentheses/brackets likely caused by truncated extraction."""
    # Ignore numbered option markers like "1)" or "(a)" at start of line
    cleaned = re.sub(r"(?:^|\s)[A-Da-d1-4]\)", " ", text)
    pairs = [("(", ")"), ("[", "]"), ("{", "}")]
    for open_ch, close_ch in pairs:
        if cleaned.count(open_ch) != cleaned.count(close_ch):
            return f"Unbalanced '{open_ch}{close_ch}' ({cleaned.count(open_ch)} open vs {cleaned.count(close_ch)} close)"
    return None


def _check_numeric_identity(lhs: str, rhs: str) -> Optional[str]:
    """If both sides of '=' are purely numeric arithmetic expressions, verify equality via SymPy."""
    if not (
        re.fullmatch(r"[\d\s\+\-\*/\(\)\.\^²³×÷]+", lhs.strip())
        and re.fullmatch(r"[\d\s\+\-\*/\(\)\.\^²³×÷]+", rhs.strip())
    ):
        return None
    try:
        from sympy import simplify
        from sympy.parsing.sympy_parser import parse_expr

        left_val = parse_expr(_normalize_expr_for_sympy(lhs))
        right_val = parse_expr(_normalize_expr_for_sympy(rhs))
        diff = simplify(left_val - right_val)
        if diff.is_number and abs(float(diff.evalf())) > 1e-4:
            return f"Arithmetic mismatch: {lhs.strip()} != {rhs.strip()}"
    except Exception:  # noqa: BLE001
        return None
    return None


def check_math(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
) -> List[FlagRecord]:
    """Run SymPy formula/equation sanity checks and quantitative genetics ratio checks."""
    flags: List[FlagRecord] = []
    combined_parts = [question.question_text] + [o.text for o in question.options]
    if question.answer.solution_text:
        combined_parts.append(question.answer.solution_text)
    combined_text = "\n".join(p for p in combined_parts if p)

    seen: Set[str] = set()

    # 1. Malformed ratios (e.g. 9:3::1 or 3:l)
    for match in MALFORMED_RATIO_RE.finditer(combined_text):
        bad = match.group(0)
        if bad in seen:
            continue
        seen.add(bad)
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="High",
                confidence=0.92,
                decision_mode="automated",
                uncertainty_status="certain",
                checker_name="math_checker:ratio",
                issue_summary=f"Malformed genetics/numerical ratio '{bad}'",
                evidence_text=f"Detected corrupted ratio string '{bad}'",
                recommended_action="Verify ratio digits against source PDF (e.g. '3:1' vs OCR '3:l').",
            )
        )

    # 2. Broken mathematical operators
    for match in BROKEN_OPERATOR_RE.finditer(combined_text):
        snippet = combined_text[max(0, match.start() - 15) : min(len(combined_text), match.end() + 15)].strip()
        key = f"broken_op:{snippet}"
        if key not in seen:
            seen.add(key)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity="Medium",
                    confidence=0.86,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="math_checker:syntax",
                    issue_summary=f"Malformed mathematical operator sequence in '{snippet}'",
                    evidence_text=snippet,
                    recommended_action="Inspect formula operators in the original PDF.",
                )
            )

    # 3. Unbalanced brackets/parentheses inside stem (strong truncation/formula corruption cue)
    bracket_issue = _check_unbalanced_brackets(question.question_text)
    if bracket_issue:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="Medium",
                confidence=0.82,
                decision_mode="automated",
                uncertainty_status="likely",
                checker_name="math_checker:brackets",
                issue_summary=f"Unbalanced brackets in question text: {bracket_issue}",
                evidence_text=question.question_text[:200],
                recommended_action="Check for truncated formula or missing parenthesis in question stem.",
            )
        )

    # 4. SymPy equation parsing & pure arithmetic verification
    for match in EQUATION_CANDIDATE_RE.finditer(combined_text):
        candidate = match.group(1).strip()
        # Require math operators or variables to filter prose like "A = Mitosis"
        if len(candidate) < 5 or candidate.count("=") != 1:
            continue
        lhs, rhs = [part.strip() for part in candidate.split("=", 1)]
        if not lhs or not rhs:
            continue
        # Skip prose mappings where either side has long English words (>4 consecutive letters)
        if re.search(r"[A-Za-z]{5,}", lhs) or re.search(r"[A-Za-z]{5,}", rhs):
            continue
        if not re.search(r"[\+\-\*/\^²³\d]", candidate):
            continue

        # Check arithmetic identity if purely numeric (e.g. in solutions)
        arith_err = _check_numeric_identity(lhs, rhs)
        if arith_err and arith_err not in seen:
            seen.add(arith_err)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="content_correctness",
                    severity="High",
                    confidence=0.90,
                    decision_mode="human_review_required",
                    uncertainty_status="likely",
                    checker_name="math_checker:sympy",
                    issue_summary=arith_err,
                    evidence_text=f"Equation: {candidate}",
                    recommended_action="Verify calculation step or OCR digits in the solution/question.",
                )
            )
            continue

        # Parse both sides via SymPy to detect broken formula syntax
        for side_label, side_expr in (("LHS", lhs), ("RHS", rhs)):
            ok, err_msg = _sympy_parse_check(side_expr)
            if not ok:
                key = f"sympy:{candidate}"
                if key not in seen:
                    seen.add(key)
                    flags.append(
                        FlagRecord(
                            flag_id="",
                            source_pdf=question.source_pdf,
                            question_number=question.question_number or "UNKNOWN",
                            pages=list(question.pages),
                            routed_subjects=routing.all_subjects,
                            category="text_quality",
                            severity="Medium",
                            confidence=0.84,
                            decision_mode="human_review_required",
                            uncertainty_status="likely",
                            checker_name="math_checker:sympy",
                            issue_summary=f"SymPy failed to parse {side_label} of equation '{candidate}'",
                            evidence_text=f"Parse error: {err_msg[:180]}",
                            recommended_action="Verify formula notation against the source PDF.",
                        )
                    )
                break

    return flags
