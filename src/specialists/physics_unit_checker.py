"""Physics & Scientific Units specialist checker using Pint.

Detects corrupted physical/biological measurement units (e.g. 'um' instead of 'µm',
'oC'/'0C' instead of '°C', UTF-8 mojibake 'Âµm', 'mol/1' instead of 'mol/L') and
validates compound scientific units via Pint's UnitRegistry.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional, Set, Tuple

from src.schemas import FlagRecord, QuestionRecord, SubjectRoutingResult

logger = logging.getLogger(__name__)

_UREG: Optional[Any] = None
_UREG_ATTEMPTED: bool = False


def _get_unit_registry() -> Optional[Any]:
    global _UREG, _UREG_ATTEMPTED
    if _UREG_ATTEMPTED:
        return _UREG
    _UREG_ATTEMPTED = True
    try:
        import pint

        _UREG = pint.UnitRegistry()
    except ImportError:
        logger.info("pint not installed; falling back to deterministic scientific unit rules.")
        _UREG = None
    return _UREG


# High-precision OCR unit corruption rules: (regex, expected_unit, severity, confidence, reason)
UNIT_CORRUPTION_RULES: Tuple[Tuple[re.Pattern[str], str, str, float, str], ...] = (
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(um)\b"),
        "µm",
        "Medium",
        0.93,
        "ASCII 'um' used instead of micrometre symbol 'µm'",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(uL|ul)\b"),
        "µL",
        "Medium",
        0.92,
        "ASCII 'uL' used instead of microlitre symbol 'µL'",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(ug)\b"),
        "µg",
        "Medium",
        0.92,
        "ASCII 'ug' used instead of microgram symbol 'µg'",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(uM)\b"),
        "µM",
        "Medium",
        0.90,
        "ASCII 'uM' used instead of micromolar symbol 'µM'",
    ),
    (
        re.compile(r"(Âµm|ÂµL|Âµg|Ã‚Âµm|\ufffdm|\ufffdC|Â°C)"),
        "µm / °C",
        "High",
        0.97,
        "UTF-8 mojibake / replacement character corrupted scientific unit",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(oC|0C|deg\s*C)\b"),
        "°C",
        "Medium",
        0.92,
        "Corrupted Celsius symbol (expected '°C')",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(mol/1|mo1/L|m0l/L)\b"),
        "mol/L",
        "High",
        0.95,
        "OCR digit corruption inside molar concentration unit (expected 'mol/L')",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(m1|rnL|rnl)\b"),
        "mL",
        "High",
        0.93,
        "OCR corruption in millilitre unit (expected 'mL')",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(rnm|rnmHg)\b"),
        "mm / mmHg",
        "High",
        0.94,
        "OCR 'rn' -> 'm' corruption in millimetre unit",
    ),
    (
        re.compile(r"\b\d+(?:\.\d+)?\s*(kpa|Mpa)\b"),
        "kPa / MPa",
        "Low",
        0.88,
        "Non-standard SI capitalization in pressure unit (expected 'kPa' or 'MPa')",
    ),
)

# Compound scientific unit candidates to parse with Pint (e.g. 5.2 mol/L, 12 m/s^2, 300 kPa)
COMPOUND_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*([µμa-zA-Z°Ω]+(?:/[µμa-zA-Z0-9²³\^\-]+)+)\b"
)

# Valid domain-specific compound expressions Pint may not define by default
PINT_ALLOWLIST = {
    "mg/dl", "mg/ml", "g/dl", "ml/min", "ml/hr", "l/min", "beats/min", "bpm",
    "kcal/mol", "kj/mol", "g/m2/yr", "kcal/m2/yr", "kg/m2", "cells/ml", "cfu/ml",
    "bp/sec", "nt/sec", "aa/sec", "a/b", "c/d", "m/f", "w/v", "v/v", "w/w",
}


def _pint_validate_compound_unit(unit_expr: str) -> bool:
    """Validate a compound measurement unit string using Pint."""
    lower = unit_expr.strip().lower()
    if lower in PINT_ALLOWLIST:
        return True
    ureg = _get_unit_registry()
    if ureg is None:
        return True
    normalized = (
        unit_expr.replace("µ", "micro")
        .replace("μ", "micro")
        .replace("²", "**2")
        .replace("³", "**3")
        .replace("°C", "degC")
        .replace("Ω", "ohm")
    )
    try:
        ureg.parse_units(normalized)
        return True
    except Exception:  # noqa: BLE001
        return False


def check_physics_units(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
) -> List[FlagRecord]:
    """Validate scientific and biological measurement units with Pint + OCR rules."""
    flags: List[FlagRecord] = []
    combined_parts = [question.question_text] + [o.text for o in question.options]
    if question.answer.solution_text:
        combined_parts.append(question.answer.solution_text)
    combined_text = "\n".join(p for p in combined_parts if p)

    seen: Set[str] = set()

    # 1. Explicit OCR unit corruption checks
    for pattern, expected, severity, conf, reason in UNIT_CORRUPTION_RULES:
        for match in pattern.finditer(combined_text):
            matched_full = match.group(0).strip()
            key = f"{reason}:{matched_full}"
            if key in seen:
                continue
            seen.add(key)
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="text_quality",
                    severity=severity,  # type: ignore[arg-type]
                    confidence=conf,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="physics_unit_checker:pint",
                    issue_summary=f"Unit corruption '{matched_full}': {reason}",
                    evidence_text=f"Matched '{matched_full}' -> expected unit '{expected}'",
                    recommended_action=f"Correct unit formatting to '{expected}' per SI/scientific standard.",
                )
            )

    # 2. Compound unit parsing via Pint
    for match in COMPOUND_UNIT_RE.finditer(combined_text):
        unit_expr = match.group(1).strip()
        # Ignore dates/fractions or plain English slashes like "and/or", "plant/animal"
        if re.match(r"^(?:and/or|yes/no|true/false|male/female|day/night|plant/animal)$", unit_expr, re.I):
            continue
        if len(unit_expr) > 20 or any(len(part) > 8 for part in unit_expr.split("/")):
            continue
        if not _pint_validate_compound_unit(unit_expr):
            key = f"pint_invalid:{unit_expr}"
            if key in seen:
                continue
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
                    confidence=0.78,
                    decision_mode="human_review_required",
                    uncertainty_status="likely",
                    checker_name="physics_unit_checker:pint",
                    issue_summary=f"Unrecognized or corrupted compound unit '{match.group(0).strip()}'",
                    evidence_text=f"Pint failed to parse compound unit expression '{unit_expr}'",
                    recommended_action="Verify unit symbols against the source PDF for OCR corruption.",
                )
            )

    return flags
