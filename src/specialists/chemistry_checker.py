"""Chemistry & Biochemistry specialist checker using ChemPy.

Validates chemical formulas, catches OCR corruptions (C02, H20, NaC1), detects
broken subscripts/superscripts (CO² or H²O instead of CO₂ / H₂O, CO_2, H^2O),
and checks atomic stoichiometry balance on explicit biochemical reactions.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from src.schemas import FlagRecord, QuestionRecord, SubjectRoutingResult

logger = logging.getLogger(__name__)

SUBSCRIPT_TO_ASCII = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPERSCRIPT_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")

# High-precision OCR corruption patterns in common biological/chemical formulas
KNOWN_OCR_FORMULA_CORRUPTIONS: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bC0[2₂]\b"), "CO₂", "Zero '0' used instead of oxygen 'O' in CO₂"),
    (re.compile(r"\bH[2₂]0\b"), "H₂O", "Zero '0' used instead of oxygen 'O' in H₂O"),
    (re.compile(r"\b0[2₂]\b(?=\s*(?:and|or|,|\+|\)|→|->|⇌|is|released|consumed|gas|molecule))"), "O₂", "Zero '0' used instead of oxygen 'O' in O₂"),
    (re.compile(r"\bC[6₆]H[1₁][2₂]0[6₆]\b"), "C₆H₁₂O₆", "Zero '0' used instead of oxygen 'O' in glucose formula C₆H₁₂O₆"),
    (re.compile(r"\bNaC1\b"), "NaCl", "Digit '1' used instead of lowercase 'l' in NaCl"),
    (re.compile(r"\bHC1\b"), "HCl", "Digit '1' used instead of lowercase 'l' in HCl"),
    (re.compile(r"\bNH[3₃]\s*\^\s*\+"), "NH₄⁺ / NH₃", "Malformed superscript syntax in ammonia/ammonium ion"),
)

# Classic PDF/OCR error: superscript digit used instead of subscript in molecular formulas
SUPERSCRIPT_AS_SUBSCRIPT_RE = re.compile(
    r"\b(?:CO[²2]?[²³]|H[²³]O|O[²³]|N[²³]|NH[³⁴]|CH[⁴]|C[⁶]H[¹][²]O[⁶]|H[²]SO[⁴]|CaCO[³])\b"
)
# Exclude legitimate ions where superscript is charge (e.g. O²⁻, Ca²⁺)
SUPER_NOT_CHARGE_RE = re.compile(r"\b(CO²|H²O|O²(?!⁻)|N²|NH³|CH⁴|H²SO⁴|CaCO³|C⁶H¹²O⁶)\b")

# Raw markup artifacts left in text (LaTeX/Markdown sub/superscript syntax)
BROKEN_CHEM_MARKUP_RE = re.compile(
    r"\b(?:CO_2|H_2O|O_2|N_2|NH_3|C_6H_\{?12\}?O_6|H\^\{?\+\}?|Ca\^\{?2\+\}?|SO_4\^\{?2-\}?)\b"
)

# Plain ASCII formulas (e.g., CO2, H2O, C6H12O6) useful to flag formatting loss at Low severity
ASCII_SUBSCRIPT_FORMULA_RE = re.compile(
    r"\b(CO2|H2O|C6H12O6|H2SO4|NH3|CH4|CaCO3|NaHCO3|HNO3|O2|N2|H2O2|NO3-|SO42-|PO43-)\b"
)

# Reaction arrow detector
REACTION_LINE_RE = re.compile(
    r"((?:\d*\s*[A-Z][A-Za-z0-9₀-₉⁰-⁹⁺⁻\(\)]+\s*(?:\+\s*\d*\s*[A-Z][A-Za-z0-9₀-₉⁰-⁹⁺⁻\(\)]+\s*)+))"
    r"(?:→|->|⇌|⟶|==>)"
    r"((?:\s*\d*\s*[A-Z][A-Za-z0-9₀-₉⁰-⁹⁺⁻\(\)]+(?:\s*\+\s*\d*\s*[A-Z][A-Za-z0-9₀-₉⁰-⁹⁺⁻\(\)]+)*))"
)


def _normalize_formula_for_chempy(raw_formula: str) -> str:
    """Convert Unicode subscripts/superscripts into ChemPy-parseable ASCII formula."""
    text = raw_formula.strip()
    text = text.translate(SUBSCRIPT_TO_ASCII)
    # Convert trailing charge superscripts like Ca²⁺ -> Ca+2, H⁺ -> H+
    charge_match = re.search(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]*)([⁺⁻])$", text)
    if charge_match:
        mag = charge_match.group(1).translate(SUPERSCRIPT_TO_ASCII)
        sign = charge_match.group(2).translate(SUPERSCRIPT_TO_ASCII)
        base = text[: charge_match.start()].translate(SUPERSCRIPT_TO_ASCII)
        return f"{base}{sign}{mag}"
    return text.translate(SUPERSCRIPT_TO_ASCII)


def _formula_composition(raw_formula: str) -> Optional[Dict[int, int]]:
    """Parse chemical formula composition using ChemPy (or fallback elemental parser)."""
    ascii_formula = _normalize_formula_for_chempy(raw_formula)
    if not ascii_formula or not re.match(r"^[A-Z]", ascii_formula):
        return None
    try:
        from chempy.util.parsing import formula_to_composition

        comp = formula_to_composition(ascii_formula)
        # Filter out charge key (0) for neutral atomic balance comparison
        return {int(k): int(v) for k, v in comp.items() if int(k) > 0}
    except ImportError:
        # Pure-Python elemental fallback for common CHNOPS + metals
        tokens = re.findall(r"([A-Z][a-z]?)(\d*)", ascii_formula)
        if not tokens:
            return None
        valid_elems = {
            "H": 1, "C": 6, "N": 7, "O": 8, "Na": 11, "Mg": 12,
            "P": 15, "S": 16, "Cl": 17, "K": 19, "Ca": 20, "Fe": 26,
        }
        counts: Dict[int, int] = {}
        for elem, num in tokens:
            if elem not in valid_elems:
                return None
            z = valid_elems[elem]
            counts[z] = counts.get(z, 0) + (int(num) if num else 1)
        return counts
    except Exception:  # noqa: BLE001
        return None


def _parse_reaction_side(side_str: str) -> Optional[Counter[int]]:
    """Sum atomic counts across one side of a reaction (e.g., '6CO₂ + 6H₂O')."""
    totals: Counter[int] = Counter()
    terms = [t.strip() for t in side_str.split("+") if t.strip()]
    if not terms:
        return None
    for term in terms:
        # Skip non-formula words like 'Energy', 'ATP', 'Sunlight', 'Chlorophyll', 'Heat'
        cleaned = re.sub(r"\((?:s|l|g|aq)\)$", "", term).strip()
        if cleaned.lower() in {"energy", "heat", "light", "sunlight", "atp", "adp", "nadph", "nadp+", "enzyme"}:
            continue
        m = re.match(r"^(\d+)?\s*([A-Z][A-Za-z0-9₀-₉⁰-⁹⁺⁻\(\)]+)$", cleaned)
        if not m:
            return None
        coeff = int(m.group(1)) if m.group(1) else 1
        comp = _formula_composition(m.group(2))
        if comp is None:
            return None
        for atomic_num, count in comp.items():
            totals[atomic_num] += coeff * count
    return totals if totals else None


def check_chemistry(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
) -> List[FlagRecord]:
    """Run ChemPy chemical formula, subscript/superscript, and stoichiometry checks."""
    flags: List[FlagRecord] = []
    combined_parts = [question.question_text] + [o.text for o in question.options]
    if question.answer.solution_text:
        combined_parts.append(question.answer.solution_text)
    combined_text = "\n".join(p for p in combined_parts if p)

    seen_summaries: Set[str] = set()

    # 1. Known OCR digit-for-element corruptions (e.g. C02, H20, NaC1)
    for pattern, expected, reason in KNOWN_OCR_FORMULA_CORRUPTIONS:
        match = pattern.search(combined_text)
        if match and reason not in seen_summaries:
            seen_summaries.add(reason)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity="High",
                    confidence=0.95,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="chemistry_checker:chempy",
                    issue_summary=f"Corrupted chemical formula '{match.group(0)}': {reason}",
                    evidence_text=f"Found '{match.group(0)}' (expected '{expected}')",
                    recommended_action=f"Replace '{match.group(0)}' with properly formatted '{expected}'.",
                )
            )

    # 2. Superscript used where subscript belongs (e.g. CO², H²O)
    for match in SUPER_NOT_CHARGE_RE.finditer(combined_text):
        bad = match.group(1)
        summary = f"Superscript digit used instead of subscript in formula '{bad}'"
        if summary not in seen_summaries:
            seen_summaries.add(summary)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity="Medium",
                    confidence=0.92,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="chemistry_checker:subscript",
                    issue_summary=summary,
                    evidence_text=f"Matched '{bad}'",
                    recommended_action="Convert superscript numerals to Unicode subscripts (e.g., CO₂, H₂O).",
                )
            )

    # 3. Unrendered raw LaTeX/underscore/caret formula artifacts (CO_2, H^+)
    for match in BROKEN_CHEM_MARKUP_RE.finditer(combined_text):
        raw = match.group(0)
        summary = f"Unrendered chemical sub/superscript markup '{raw}'"
        if summary not in seen_summaries:
            seen_summaries.add(summary)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity="Medium",
                    confidence=0.93,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="chemistry_checker:markup",
                    issue_summary=summary,
                    evidence_text=f"Found raw markup '{raw}'",
                    recommended_action="Render formula using clean Unicode subscripts/superscripts.",
                )
            )

    # 4. Flattened ASCII subscripts in biochemical formulas (Low severity formatting alert)
    ascii_hits = sorted(set(ASCII_SUBSCRIPT_FORMULA_RE.findall(combined_text)))
    if ascii_hits:
        summary = f"Chemical formula(s) missing Unicode subscripts: {', '.join(ascii_hits[:5])}"
        if summary not in seen_summaries:
            seen_summaries.add(summary)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity="Low",
                    confidence=0.88,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="chemistry_checker:chempy",
                    issue_summary=summary,
                    evidence_text=f"Plain ASCII formulas detected: {', '.join(ascii_hits)}",
                    recommended_action="Format formulas with proper Unicode subscripts (e.g., CO₂, H₂O, C₆H₁₂O₆).",
                )
            )

    # 5. Biochemical reaction stoichiometry balance verification using ChemPy
    for match in REACTION_LINE_RE.finditer(combined_text):
        lhs_str, rhs_str = match.group(1).strip(), match.group(2).strip()
        lhs_atoms = _parse_reaction_side(lhs_str)
        rhs_atoms = _parse_reaction_side(rhs_str)
        if lhs_atoms and rhs_atoms and lhs_atoms != rhs_atoms:
            # Only flag if at least one explicit stoichiometric coefficient exists
            # (unbalanced skeleton equations like 'CO2 + H2O -> C6H12O6 + O2' are sometimes intentional)
            has_coeffs = bool(re.search(r"(?:^|\+\s*)[2-9]\d*\s*[A-Z]", f"{lhs_str} + {rhs_str}"))
            severity = "High" if has_coeffs else "Low"
            conf = 0.85 if has_coeffs else 0.65
            eq_preview = f"{lhs_str} → {rhs_str}"
            summary = f"Unbalanced biochemical/chemical reaction detected: {eq_preview[:90]}"
            if summary not in seen_summaries:
                seen_summaries.add(summary)
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness" if has_coeffs else "text_quality",
                        severity=severity,
                        confidence=conf,
                        decision_mode="human_review_required",
                        uncertainty_status="likely" if has_coeffs else "unsure",
                        checker_name="chemistry_checker:chempy_stoichiometry",
                        issue_summary=summary,
                        evidence_text=f"LHS atomic counts={dict(lhs_atoms)} vs RHS={dict(rhs_atoms)}",
                        recommended_action=(
                            "Verify stoichiometric coefficients in the source PDF (check for dropped digits "
                            "or whether an unbalanced skeleton equation was printed intentionally)."
                        ),
                    )
                )

    return flags
