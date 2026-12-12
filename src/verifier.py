"""Verification orchestrator covering all 4 check groups, subject routing,
within-PDF & cross-PDF duplicate detection, and deterministic risk ranking.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.config import PipelineConfig, SEVERITY_ORDER
from src.extractor import normalize_option_label
from src.local_parser import detect_dropped_special_symbols
from src.schemas import (
    BatchBlindSolveResponse,
    BlindSolveVerificationResponse,
    FlagRecord,
    QuestionRecord,
    SubjectRoutingResult,
)
from src.specialists.biology_checker import check_biology
from src.specialists.chemistry_checker import check_chemistry
from src.specialists.math_checker import check_math
from src.specialists.physics_unit_checker import check_physics_units
from src.specialists.visual_checker import check_visual_consistency
from src.stitcher import normalize_question_number, normalize_section_name
from src.subject_router import route_document_questions, route_question
from src.vlm_client import BaseVLMClient

logger = logging.getLogger(__name__)

# Broken Unicode / mojibake / control artifacts
MOJIBAKE_RE = re.compile(r"(?:\ufffd|Ã—|Ã·|â†’|â€™|â€œ|â€\x9d|Âµ|Â°|[\x00-\x08\x0b\x0c\x0e-\x1f])")

# Printed answer-key tokens that explicitly indicate a corrupted/missing key
INVALID_ANSWER_KEY_TOKENS: Set[str] = {
    "none",
    "null",
    "n/a",
    "na",
    "nil",
    "?",
    "-",
    "--",
    "blank",
    "dropped",
    "bonus",
    "error",
    "invalid",
}

# Indian MCQ colon-dash endings (e.g., "composed of :-", "mustard plant is-", "following-")
# are stylistic substitutes for ":", NOT broken hyphenated words.
MCQ_COLON_DASH_WORDS: Set[str] = {
    "is", "are", "was", "were", "be", "of", "in", "by", "to", "for", "from", "with",
    "on", "at", "as", "into", "onto", "about", "under", "between", "through", "following",
    "below", "above", "given", "called", "known", "means", "shows", "refers", "includes",
    "contains", "consists", "represents", "organism", "organisms", "statement", "statements",
}

# Legitimate lowercase-initial scientific/unit/list prefixes at the start of a stem
VALID_LOWERCASE_STEM_START_RE = re.compile(
    r"^(?:"
    r"pH|pK[ab]?|pO|pCO|mRNA|tRNA|rRNA|cDNA|ssDNA|dsDNA|snRNA|miRNA|siRNA|hnRNA|gDNA|mtDNA|"
    r"nCr|nPr|d[A-Za-z]/d[A-Za-z]|e\.g\.|i\.e\.|sp\.|spp\.|vs\.?|"
    r"kPa|mL|nm|mm|cm|kg|mg|µm|μm|mol|atm|"
    r"[a-z]\)|[ivx]+\."
    r")\b"
)

# Missing inline formula / dropped symbol gaps inside a sentence
MISSING_FORMULA_DIRECTIVE_RE = re.compile(
    r"\b(?:is|are|was|were|equals|represented\s+by|denoted\s+by|given\s+by)\s+"
    r"(?:Correct\s+statements?|Incorrect\s+statements?|True\s+statements?|False\s+statements?|"
    r"Select\s+the|Choose\s+the|Which\s+of|Identify\s+the|Find\s+the|The\s+correct\s+option)\b"
)
MISSING_FORMULA_GAP_RE = re.compile(
    r"\b(?:formula|equation|ratio|value|symbol|structure|reaction)\b[^.\n]{0,45}"
    r"\b(?:is|are|=)\s*(?:\.|,|\n\s*[A-E]\.\s)",
    re.IGNORECASE,
)
EMPTY_FORMULA_CONTAINER_RE = re.compile(r"\(\s{2,}\)|\[\s{2,}\]")
DOUBLE_LINKING_VERB_RE = re.compile(r"\b(?:is|was)\s+(?:is|are|was|were)\b", re.IGNORECASE)

# Boilerplate exam lead-ins stripped before semantic duplicate detection so
# different Match-the-Column / Statement / Assertion questions never false-collide.
BOILERPLATE_LEADIN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bMatch\s+(?:the\s+)?(?:columns?|list\s*[-–—]?\s*I\s+(?:with|and)\s+list\s*[-–—]?\s*II|"
        r"column\s*[-–—]?\s*[I1A]\s+(?:with|and)\s+column\s*[-–—]?\s*[II2B]|the\s+following)[^:\.]*[:\.]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Choose|Select|Find\s+out|Pick)\s+the\s+"
        r"(?:most\s+appropriate|correct|incorrect|right|wrong|appropriate)\s+"
        r"(?:option|answer|combination|match|code|codes|statement|statements|pair|pairs)[^:\.]*[:\.]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Given\s+below\s+are\s+two\s+statements?|Read\s+the\s+following\s+(?:two\s+)?statements?|"
        r"Consider\s+the\s+following\s+(?:\w+\s+)?statements?|In\s+(?:the\s+)?light\s+of\s+the\s+above\s+statements?)"
        r"[^:\.]*[:\.]?",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:Assertion\s*\(?A\)?|Reason\s*\(?R\)?|Codes?)\s*:", re.IGNORECASE),
)

# Match-code permutation tokens (e.g. "A-2", "a-(i)", "1-b", "B: 3") excluded when measuring
# whether a question has enough substantive biological text for duplicate matching.
MATCH_CODE_TOKEN_RE = re.compile(
    r"\b(?:[A-Ea-e1-5])\s*[-–—:=→]\s*\(?(?:[A-Ea-e1-5]|i{1,3}|iv|v|vi)\)?\b"
    r"|\b(?:option|code|codes|column|list)\s*[-–—]?\s*(?:[I123A-E]+)\b",
    re.IGNORECASE,
)

# Antonym / negation prefixes and polarity word pairs for duplicate-option guardrails
NEGATION_STOPWORDS: Set[str] = {
    "not", "no", "non", "never", "without", "only", "except", "neither", "nor",
}
ANTONYM_PREFIXES: Tuple[str, ...] = (
    "un", "in", "im", "ir", "il", "non", "non-", "a", "an", "dis", "de",
    "anti", "anti-", "sub", "hyper", "hypo", "endo", "exo", "mono", "di",
    "bi", "tri", "poly", "uni", "multi", "auto", "hetero", "homo", "iso",
    "macro", "micro", "pro", "eu", "pre", "post", "inter", "intra", "extra",
)
ANTONYM_WORD_PAIRS: Set[frozenset[str]] = {
    frozenset(pair)
    for pair in (
        ("absent", "present"),
        ("true", "false"),
        ("correct", "incorrect"),
        ("right", "wrong"),
        ("increase", "decrease"),
        ("increases", "decreases"),
        ("increasing", "decreasing"),
        ("high", "low"),
        ("higher", "lower"),
        ("more", "less"),
        ("greater", "lesser"),
        ("maximum", "minimum"),
        ("major", "minor"),
        ("positive", "negative"),
        ("active", "passive"),
        ("aerobic", "anaerobic"),
        ("dominant", "recessive"),
        ("haploid", "diploid"),
        ("open", "closed"),
        ("internal", "external"),
        ("direct", "indirect"),
        ("same", "different"),
        ("similar", "dissimilar"),
        ("dependent", "independent"),
        ("symbiotic", "parasitic"),
        ("autotrophic", "heterotrophic"),
        ("prokaryotic", "eukaryotic"),
        ("unicellular", "multicellular"),
        ("vertebrate", "invertebrate"),
        ("radial", "bilateral"),
        ("dorsal", "ventral"),
        ("anterior", "posterior"),
        ("proximal", "distal"),
        ("male", "female"),
        ("and", "or"),
        ("both", "neither"),
        ("all", "none"),
    )
}

BLIND_SOLVE_SYSTEM = (
    "You are a senior Biology and STEM subject-matter expert performing an independent "
    "blind solve and scientific accuracy audit. Solve the question strictly from first "
    "principles WITHOUT assuming any answer key. If the question cannot be solved without "
    "a missing/unclear visual or is genuinely ambiguous, set `can_solve_from_given_info=false` "
    "or mark `scientific_error_detected='unsure'` rather than guessing."
)

_EMBEDDER_CACHE: Dict[str, Optional[Any]] = {}


def _load_sentence_embedder(model_name: str) -> Optional[Any]:
    """Lazy-load SentenceTransformer model (all-MiniLM-L6-v2) with fast local cache first."""
    if model_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[model_name]
    try:
        from sentence_transformers import SentenceTransformer

        try:
            # Prefer local HuggingFace cache so reruns make zero external Hub calls
            model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:  # noqa: BLE001
            model = SentenceTransformer(model_name)
        _EMBEDDER_CACHE[model_name] = model
        logger.info("Loaded SentenceTransformer model '%s' for duplicate detection", model_name)
        return model
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "SentenceTransformer '%s' unavailable (%s); falling back to RapidFuzz lexical similarity.",
            model_name,
            exc,
        )
        _EMBEDDER_CACHE[model_name] = None
        return None


def _order_sensitive_similarity(a: str, b: str) -> float:
    """Case-sensitive, order-sensitive [0, 1] similarity for option duplicate detection.

    Preserving case ensures binomial taxonomy options like 'Mangifera indica' vs
    'Mangifera Indica' are never falsely flagged as duplicates.
    """
    na = re.sub(r"\s+", " ", (a or "").strip())
    nb = re.sub(r"\s+", " ", (b or "").strip())
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(na, nb)) / 100.0
    except ImportError:
        import difflib

        return difflib.SequenceMatcher(None, na, nb).ratio()


def _words_are_antonyms_or_prefixed(w1: str, w2: str) -> bool:
    """Return True if two words are known antonyms or differ by a biological/negation prefix."""
    a = w1.lower().strip(".,;:()")
    b = w2.lower().strip(".,;:()")
    if not a or not b or a == b:
        return False
    if frozenset((a, b)) in ANTONYM_WORD_PAIRS:
        return True
    short, long = (a, b) if len(a) < len(b) else (b, a)
    if len(short) >= 3:
        for pref in ANTONYM_PREFIXES:
            if long == pref + short:
                return True
    return False


def _is_antonym_or_negation_pair(a: str, b: str) -> bool:
    """Return True if two options differ meaningfully by negation, antonym prefixes, or labels."""
    import difflib

    na = re.sub(r"\s+", " ", (a or "").strip())
    nb = re.sub(r"\s+", " ", (b or "").strip())
    if not na or not nb or na == nb:
        return False

    # Case-only difference (e.g., 'Mangifera indica' vs 'Mangifera Indica') is meaningful in Biology
    if na.lower() == nb.lower():
        return True

    toks_a = re.findall(r"[A-Za-z0-9'-]+", na)
    toks_b = re.findall(r"[A-Za-z0-9'-]+", nb)
    sm = difflib.SequenceMatcher(None, [t.lower() for t in toks_a], [t.lower() for t in toks_b])
    diff_ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not diff_ops:
        return False

    for tag, i1, i2, j1, j2 in diff_ops:
        span_a = toks_a[i1:i2]
        span_b = toks_b[j1:j2]
        if tag in {"insert", "delete"}:
            changed = span_b if tag == "insert" else span_a
            if any(w.lower() in NEGATION_STOPWORDS for w in changed):
                return True
        elif tag == "replace":
            # Single-word antonym/prefix swap (e.g., segmented vs unsegmented, absent vs present)
            if len(span_a) == 1 and len(span_b) == 1:
                wa, wb = span_a[0], span_b[0]
                if _words_are_antonyms_or_prefixed(wa, wb):
                    return True
                # Distinct numbers/labels/codes (e.g., "3'" vs "5'", "A" vs "B", "1" vs "2")
                if (
                    any(ch.isdigit() for ch in wa + wb)
                    or (len(wa) <= 2 and len(wb) <= 2 and wa.lower() != wb.lower())
                ):
                    return True
            else:
                # Multi-word swap containing negation/antonym shift (e.g., "is present" vs "is not present")
                diff_words = {w.lower() for w in span_a} ^ {w.lower() for w in span_b}
                if diff_words & NEGATION_STOPWORDS:
                    return True
                for wa in span_a:
                    for wb in span_b:
                        if _words_are_antonyms_or_prefixed(wa, wb):
                            return True
    return False


def _detect_stem_truncation(stem: str) -> Optional[str]:
    """Detect genuine stem truncation without flagging valid Indian MCQ sentence-completion stems.

    Valid Indian MCQs frequently end in verbs/prepositions ('is', 'are', 'in', 'of', 'by', 'to', 'from')
    without trailing punctuation because the options complete the sentence. We only flag:
      1. Ends mid-word with a trailing hyphen (excluding ':-' and common MCQ colon-dash endings).
      2. Ends abruptly with a trailing comma or semicolon.
      3. Unbalanced parentheses/brackets/double quotes (ignoring line-leading list markers like 'a)').
      4. Begins mid-word/lowercase (excluding valid scientific prefixes like pH, mRNA, dN/dt).
      5. Missing inline formula / blank gap collapse (e.g. 'Floral formula of Fabaceae is Correct statements').
    """
    s = (stem or "").strip()
    if len(s) < 12:
        return None
    if "___" in s[-15:]:
        return None

    # 1. Begins mid-word or broken punctuation
    if s[0] in {",", ";", ")", "]"}:
        return f"Stem starts abruptly with unexpected punctuation '{s[0]}'."
    if s[0].islower() and not VALID_LOWERCASE_STEM_START_RE.match(s):
        return f"Stem begins mid-word/lowercase ('{s[:40]}...')."

    # 2. Trailing broken comma or semicolon
    if s.endswith((",", ";")):
        return f"Stem ends abruptly with trailing '{s[-1]}'."

    # 3. Trailing mid-word hyphen (exclude ':-', ' -', and stylistic Indian MCQ colon-dash words)
    if s.endswith("-") and not s.endswith((":-", " -", "–-", "—-")):
        m_hyph = re.search(r"([A-Za-z]+)-\s*$", s)
        if m_hyph:
            word_before = m_hyph.group(1)
            if len(word_before) >= 4 and word_before.lower() not in MCQ_COLON_DASH_WORDS:
                return f"Stem ends mid-word with trailing hyphen ('{word_before}-')."

    # 4. Unbalanced brackets / parentheses / straight double quotes
    # Strip line-leading list markers like 'a)', '1)', 'i)' only at line start so '(A, B, C and D)' stays intact
    cleaned_for_brackets = re.sub(r"(?m)^\s*(?:[A-Za-z]|\d+|[ivxIVX]+)\)", "", s)
    if cleaned_for_brackets.count("(") != cleaned_for_brackets.count(")"):
        return (
            f"Unbalanced parentheses in stem "
            f"('('={cleaned_for_brackets.count('(')}, ')'={cleaned_for_brackets.count(')')})."
        )
    if cleaned_for_brackets.count("[") != cleaned_for_brackets.count("]"):
        return (
            f"Unbalanced square brackets in stem "
            f"('['={cleaned_for_brackets.count('[')}, ']'={cleaned_for_brackets.count(']')})."
        )
    if s.count('"') % 2 == 1:
        return "Unbalanced double quotation marks in stem."

    # 5. Missing inline formula / dropped symbol / blank gap collapse
    m_dir = MISSING_FORMULA_DIRECTIVE_RE.search(s)
    if m_dir:
        return f"Possible missing inline formula/term before '{m_dir.group(0).strip()}'."
    m_gap = MISSING_FORMULA_GAP_RE.search(s)
    if m_gap:
        return f"Possible dropped inline formula/equation near '{m_gap.group(0).strip()}'."
    if EMPTY_FORMULA_CONTAINER_RE.search(s):
        return "Empty blank parentheses/brackets suggest a dropped inline symbol or formula."
    if DOUBLE_LINKING_VERB_RE.search(s):
        return "Consecutive linking verbs suggest a dropped inline term/formula."

    return None


def _strip_boilerplate_leadins(text: str) -> str:
    """Remove repetitive multi-line exam instruction lead-ins before duplicate embedding."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    for pat in BOILERPLATE_LEADIN_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _canonical_question_text(question: QuestionRecord) -> Tuple[str, int]:
    """Build full-content text (stripped stem + tables + all options) for duplicate detection.

    Returns:
        (canonical_embedding_text, substantive_char_count)
        where substantive_char_count measures non-boilerplate, non-match-code content
        so image-only Match-the-Column questions with code-only options never false-collide.
    """
    stripped_stem = _strip_boilerplate_leadins(question.question_text)
    table_text = " ".join(t.strip() for t in question.tables if t and t.strip())
    opts_text = " ".join(o.text.strip() for o in question.options if o.text and o.text.strip())

    full_parts = [p for p in (stripped_stem, table_text, opts_text) if p]
    canonical = re.sub(r"\s+", " ", " | ".join(full_parts)).strip()

    # Measure substantive non-code content (strip match-code permutations like "A-2 B-1 C-3 D-4")
    substantive = MATCH_CODE_TOKEN_RE.sub(" ", canonical)
    substantive = re.sub(r"\b[A-Ea-e1-5]\b", " ", substantive)
    substantive = re.sub(r"[^A-Za-z0-9\u00b0\u00b5\u03bc\u2080-\u2089\u2070-\u2079]+", " ", substantive).strip()
    return canonical, len(substantive)


# Match-the-Column option pair parser for deterministic malformed match-code detection
# Catches repeated left-column keys such as "A-(I), B-(II), C-(IV), B-(III)" or "a-1, b-2, c-4, b-3"
MATCH_PAIR_RE = re.compile(
    r"(?:^|[\s,;\|])([A-Da-d])\s*(?:[-–—:=→])\s*\(?([1-5]|i{1,3}|iv|v|I{1,3}|IV|V|[A-Da-d])\)?(?=$|[\s,;\|])"
)


def find_duplicate_match_keys(option_text: str) -> List[str]:
    """Return any left-column keys repeated inside a Match-the-Column option string.

    Requires >= 3 match pairs in the option so normal prose (e.g., 'Vitamin B-12') never triggers.
    Example: 'A-(I), B-(II), C-(IV), B-(III)' -> ['B'].
    """
    pairs = MATCH_PAIR_RE.findall(option_text or "")
    if len(pairs) < 3:
        return []
    counts: Dict[str, int] = defaultdict(int)
    for left_key, _ in pairs:
        counts[left_key.upper()] += 1
    return sorted(k for k, cnt in counts.items() if cnt >= 2)


def _normalize_ans_key(raw: Optional[str]) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"\s+", "", raw.strip().strip("()[] .:")).upper()
    parts = [p for p in re.split(r"[,/&]+", cleaned) if p]
    if len(parts) > 1:
        return ",".join(sorted(parts))
    return cleaned


def _string_similarity(a: str, b: str) -> float:
    """Normalized [0, 1] lexical similarity using RapidFuzz with difflib fallback."""
    if not a or not b:
        return 0.0
    try:
        from rapidfuzz import fuzz

        return float(fuzz.token_sort_ratio(a, b)) / 100.0
    except ImportError:
        import difflib

        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _natural_qnum_key(qnum: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)", qnum or "")
    if match:
        return (int(match.group(1)), (qnum or "").lower())
    return (999999, (qnum or "").lower())


def _deterministic_flag_id(flag: FlagRecord, seq_idx: int) -> str:
    stem = Path(flag.source_pdf).stem
    clean_stem = re.sub(r"[^A-Za-z0-9]+", "", stem)[:12] or "PDF"
    qpart = re.sub(r"[^A-Za-z0-9]+", "", flag.question_number or "GEN")[:8] or "GEN"
    cat_code = {
        "completeness": "CMP",
        "text_quality": "TXT",
        "image_text_consistency": "VIS",
        "content_correctness": "CNT",
    }.get(flag.category, "FLG")
    digest = hashlib.sha1(
        f"{flag.source_pdf}|{flag.question_number}|{flag.category}|{flag.checker_name}|{flag.issue_summary}".encode(
            "utf-8"
        )
    ).hexdigest()[:6].upper()
    return f"{clean_stem}-Q{qpart}-{cat_code}-{digest}-{seq_idx:02d}"


def check_completeness(
    source_pdf: str,
    questions: List[QuestionRecord],
    routing_by_idx: Dict[int, SubjectRoutingResult],
    pdf_output_dir: Optional[Path] = None,
) -> List[FlagRecord]:
    """Verification Group 1: Completeness checks (gaps, duplicates, options, empties, orphan crops)."""
    flags: List[FlagRecord] = []

    # Group questions by (chapter_or_sequence_id, exercise_block) rather than subsection title
    # (e.g. Fact Based / Image Based / Match the Column), because numbering runs continuously
    # across subsections within one chapter/exercise block and resets in each new chapter or PYQ block.
    by_scope: Dict[Tuple[str, str], List[Tuple[int, QuestionRecord]]] = defaultdict(list)
    linked_crop_names: Set[str] = set()

    for idx, q in enumerate(questions):
        routing = routing_by_idx[idx]
        chap_key = normalize_section_name(q.chapter) or "chapter_1"
        block_key = normalize_section_name(q.exercise_block) or "main_practice"
        by_scope[(chap_key, block_key)].append((idx, q))

        for img in q.images:
            linked_crop_names.add(Path(img.file_path).name)
        for opt in q.options:
            for p in opt.image_paths:
                linked_crop_names.add(Path(p).name)

        # 1a. Empty question (neither text nor image)
        has_text = bool(q.question_text.strip())
        has_img = bool(q.images) or any(bool(o.image_paths) for o in q.options)
        if not has_text and not has_img:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="Critical",
                    confidence=1.0,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="completeness:empty_question",
                    issue_summary="Empty question record (contains neither question text nor images).",
                    evidence_text="question_text='' and images=[]",
                    recommended_action="Inspect source page and re-extract or remove bogus empty record.",
                )
            )
        elif not has_text and has_img:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="High",
                    confidence=0.90,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="completeness:empty_stem",
                    issue_summary="Question stem text is empty (only image(s) extracted).",
                    evidence_text=f"Linked images: {[i.file_path for i in q.images]}",
                    evidence_image_path=q.images[0].file_path if q.images else None,
                    recommended_action="Verify whether the stem text was missed or embedded inside the figure.",
                )
            )

        # 1b. Missing question number
        if not q.question_number.strip():
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number="MISSING",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="High",
                    confidence=0.95,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="completeness:missing_qnum",
                    issue_summary="Extracted question is missing its question number.",
                    evidence_text=q.question_text[:200],
                    recommended_action="Assign the printed question number or check if this is an unstitched continuation.",
                )
            )

        # 1c. Option count & label integrity checks (exempt fill-in-the-blank questions with '___')
        is_fill_in_blank = (
            len(q.options) == 0
            and (
                "___" in q.question_text
                or "fill-up" in (q.exam_meta.section or "").lower()
                or "fill in the blank" in q.question_text.lower()
            )
        )
        if len(q.options) < 4 and not is_fill_in_blank:
            sev = "Critical" if len(q.options) == 0 else "High"
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity=sev,  # type: ignore[arg-type]
                    confidence=0.92 if len(q.options) > 0 else 0.85,
                    decision_mode="automated" if len(q.options) > 0 else "human_review_required",
                    uncertainty_status="certain" if len(q.options) > 0 else "likely",
                    checker_name="completeness:option_count",
                    issue_summary=(
                        f"Question has only {len(q.options)} option(s) (expected 4 standard MCQ options)."
                    ),
                    evidence_text=f"Extracted option labels: {[o.label for o in q.options]}",
                    recommended_action=(
                        "Check source PDF for missing/cut-off options (or confirm if subjective/numerical question)."
                    ),
                )
            )
        elif len(q.options) > 5:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="Medium",
                    confidence=0.85,
                    decision_mode="human_review_required",
                    uncertainty_status="likely",
                    checker_name="completeness:excess_options",
                    issue_summary=(
                        f"Question has {len(q.options)} options — possible accidental merge of adjacent questions."
                    ),
                    evidence_text=f"Option labels: {[o.label for o in q.options]}",
                    recommended_action="Check if two adjacent questions were merged during extraction/stitching.",
                )
            )
        # Check duplicate or misprinted/out-of-order option labels (e.g. a, c, d, d)
        labels = [o.label.upper() for o in q.options]
        has_dup_labels = len(labels) >= 2 and len(set(labels)) != len(labels)
        has_malformed_note = any("malformed_option_labels" in note for note in q.detected_issues)
        if has_dup_labels or has_malformed_note:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="High",
                    confidence=0.96,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="completeness:malformed_option_labels",
                    issue_summary=f"Malformed or duplicate option labels detected: {labels}",
                    evidence_text=f"Options: {[(o.label, o.text[:40]) for o in q.options]}",
                    recommended_action="Fix misprinted/duplicate option labels against the source PDF.",
                )
            )

        # 1c-bis. Deterministic content_correctness checks on Printed Answer Keys & Explanations
        # (Zero AI guessing — handles key-vs-explanation contradictions, anomalous keys like
        # 'None'/'Bonus'/multi-answers 'b,c', and out-of-range labels)
        emitted_key_exp_mismatch = False
        if q.answer.correct_option and q.answer.explanation_option:
            norm_key = _normalize_ans_key(q.answer.correct_option)
            norm_exp = _normalize_ans_key(q.answer.explanation_option)
            if norm_key and norm_exp and norm_key != norm_exp:
                emitted_key_exp_mismatch = True
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.98,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="content_correctness:key_vs_explanation_mismatch",
                        issue_summary=(
                            f"Answer Key ('{q.answer.correct_option}') contradicts Printed Explanation "
                            f"('{q.answer.explanation_option}')."
                        ),
                        evidence_text=(
                            f"Answer Key={q.answer.correct_option!r} vs "
                            f"Explanation={q.answer.explanation_option!r}"
                        ),
                        recommended_action=(
                            "Compare the printed Answer Key table against the Printed Explanation and "
                            "correct the contradictory option letter."
                        ),
                    )
                )

        if q.answer.correct_option is not None:
            raw_ans = q.answer.correct_option.strip()
            ans_parts = [
                normalize_option_label(part)
                for part in re.split(r"[,/&]+|\band\b|\bor\b", raw_ans, flags=re.IGNORECASE)
                if part.strip()
            ]
            if raw_ans.lower() in INVALID_ANSWER_KEY_TOKENS:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.95,
                        decision_mode="human_review_required",
                        uncertainty_status="certain",
                        checker_name="content_correctness:anomalous_answer_key",
                        issue_summary=(
                            f"Anomalous printed answer key '{raw_ans}' — requires human editor resolution."
                        ),
                        evidence_text=f"answer.correct_option={raw_ans!r} | stem='{q.question_text[:140]}'",
                        recommended_action=(
                            "Human SME should review the printed erratum ('None'/'Bonus') and assign the final key."
                        ),
                    )
                )
            elif len(ans_parts) >= 2:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.94,
                        decision_mode="human_review_required",
                        uncertainty_status="certain",
                        checker_name="content_correctness:anomalous_answer_key",
                        issue_summary=(
                            f"Multi-answer printed key '{raw_ans}' on single-choice MCQ — requires human review."
                        ),
                        evidence_text=f"answer.correct_option={raw_ans!r} (parsed={ans_parts})",
                        recommended_action=(
                            "Confirm whether multiple options are genuinely correct or resolve to a single answer."
                        ),
                    )
                )
            elif len(q.options) >= 2:
                valid_opt_labels = {o.label.upper() for o in q.options}
                if ans_parts and not all(p.upper() in valid_opt_labels for p in ans_parts):
                    flags.append(
                        FlagRecord(
                            flag_id="",
                            source_pdf=q.source_pdf,
                            question_number=q.question_number or "UNKNOWN",
                            pages=list(q.pages),
                            routed_subjects=routing.all_subjects,
                            category="content_correctness",
                            severity="High",
                            confidence=0.95,
                            decision_mode="automated",
                            uncertainty_status="certain",
                            checker_name="content_correctness:invalid_answer_key",
                            issue_summary=(
                                f"Printed answer key '{raw_ans}' does not match extracted option labels "
                                f"{sorted(valid_opt_labels)}."
                            ),
                            evidence_text=f"answer.correct_option={raw_ans!r}, options={sorted(valid_opt_labels)}",
                            recommended_action="Check whether the printed answer key or option labels are misprinted.",
                        )
                    )

        # 1c-ter. Deterministic malformed Match-the-Column option code check
        # (catches repeated left-column keys like "A-(I), B-(II), C-(IV), B-(III)")
        for opt in q.options:
            dup_keys = find_duplicate_match_keys(opt.text)
            if dup_keys:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.97,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="content_correctness:malformed_match_code",
                        issue_summary=(
                            f"Option {opt.label} repeats Match-the-Column left-column key(s) "
                            f"{dup_keys} in '{opt.text[:80]}'."
                        ),
                        evidence_text=f"Option {opt.label}: {opt.text}",
                        recommended_action=(
                            "Fix the misprinted Match-the-Column option letter against the source PDF."
                        ),
                    )
                )

        # 1d. Unresolved continuation markers remaining after cross-page stitching
        if q.continues_from_prev_page or q.continues_to_next_page:
            direction = (
                "both previous and next pages"
                if (q.continues_from_prev_page and q.continues_to_next_page)
                else ("previous page" if q.continues_from_prev_page else "next page")
            )
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="High",
                    confidence=0.85,
                    decision_mode="human_review_required",
                    uncertainty_status="likely",
                    checker_name="completeness:unresolved_continuation",
                    issue_summary=f"Question still marked as continuing across {direction} after stitching.",
                    evidence_text=q.question_text[:200],
                    recommended_action="Inspect adjacent page boundaries to ensure no stem or options were truncated.",
                )
            )

        # 1e. Low extraction confidence or extraction-stage detected_issues
        if q.confidence < 0.65:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=q.source_pdf,
                    question_number=q.question_number or "UNKNOWN",
                    pages=list(q.pages),
                    routed_subjects=routing.all_subjects,
                    category="completeness",
                    severity="Medium",
                    confidence=round(1.0 - q.confidence, 2),
                    decision_mode="human_review_required",
                    uncertainty_status="unsure",
                    checker_name="completeness:low_confidence",
                    issue_summary=f"Low VLM extraction confidence ({q.confidence:.2f}).",
                    evidence_text="; ".join(q.detected_issues) or q.question_text[:180],
                    recommended_action="Manually proofread extracted question against the original PDF page.",
                )
            )

        for issue in q.detected_issues:
            if "Answer key vs Explanation conflict" in issue and not emitted_key_exp_mismatch:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.98,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="content_correctness:key_vs_explanation_mismatch",
                        issue_summary=issue,
                        evidence_text=q.question_text[:200],
                        recommended_action="Compare Answer Key table against Printed Explanations and fix contradiction.",
                    )
                )
            elif "Answer key conflict" in issue:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="content_correctness",
                        severity="High",
                        confidence=0.96,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="completeness:answer_key_conflict",
                        issue_summary=issue,
                        evidence_text=q.question_text[:200],
                        recommended_action="Verify correct answer option between inline solution and answer key table.",
                    )
                )
            elif issue.startswith("recovered_missing_option_label"):
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=q.source_pdf,
                        question_number=q.question_number or "UNKNOWN",
                        pages=list(q.pages),
                        routed_subjects=routing.all_subjects,
                        category="text_quality",
                        severity="Medium",
                        confidence=0.92,
                        decision_mode="human_review_required",
                        uncertainty_status="certain",
                        checker_name="text_quality:malformed_option_label",
                        issue_summary=(
                            "Missing option letter (bare '.' between options B and D) was recovered as Option C."
                        ),
                        evidence_text=issue,
                        recommended_action="Confirm Option C label and text against the printed PDF page.",
                    )
                )

    # 1f. Question numbering gaps and repeated question numbers scoped by (chapter, exercise_block)
    doc_default_subjects = (
        routing_by_idx[0].all_subjects if 0 in routing_by_idx else ["Biology"]
    )
    for (chap_key, block_key), items in by_scope.items():
        seen_qnums: Dict[str, List[QuestionRecord]] = defaultdict(list)
        numeric_map: Dict[int, QuestionRecord] = {}
        scope_subjects = (
            routing_by_idx[items[0][0]].all_subjects
            if items and items[0][0] in routing_by_idx
            else doc_default_subjects
        )

        for _, q in items:
            norm_q = normalize_question_number(q.question_number)
            if not norm_q:
                continue
            seen_qnums[norm_q].append(q)
            if norm_q.isdigit():
                numeric_map[int(norm_q)] = q

        first_rec = items[0][1]
        scope_label = f"{first_rec.chapter or chap_key} / {first_rec.exercise_block or block_key}"

        # Repeated question numbers within the same (chapter, exercise_block)
        for norm_q, dup_records in seen_qnums.items():
            if len(dup_records) > 1:
                pages_all = sorted({p for r in dup_records for p in r.pages})
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=source_pdf,
                        question_number=dup_records[0].question_number,
                        pages=pages_all,
                        routed_subjects=scope_subjects,
                        category="completeness",
                        severity="High",
                        confidence=0.95,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="completeness:duplicate_qnum",
                        issue_summary=(
                            f"Question number '{dup_records[0].question_number}' appears "
                            f"{len(dup_records)} times in '{scope_label}'."
                        ),
                        evidence_text=f"Scope: {scope_label} | Found on pages {pages_all}",
                        recommended_action=(
                            "Check whether the question was split across pages or misnumbered in the PDF."
                        ),
                    )
                )

        # Missing question numbers (numbering gaps) within the same (chapter, exercise_block)
        if len(numeric_map) >= 2:
            nums_sorted = sorted(numeric_map.keys())
            min_n, max_n = nums_sorted[0], nums_sorted[-1]
            # Avoid false huge gap flags if a PDF starts at Q1 and jumps to Q501 (separate exam paper)
            if (max_n - min_n) <= max(250, len(nums_sorted) * 4):
                missing = [n for n in range(min_n, max_n + 1) if n not in numeric_map]
                if missing:
                    # Group contiguous missing ranges for readable reporting
                    ranges: List[Tuple[int, int]] = []
                    start_m = prev_m = missing[0]
                    for m in missing[1:]:
                        if m == prev_m + 1:
                            prev_m = m
                        else:
                            ranges.append((start_m, prev_m))
                            start_m = prev_m = m
                    ranges.append((start_m, prev_m))

                    for r_start, r_end in ranges:
                        prev_q = numeric_map.get(r_start - 1)
                        next_q = numeric_map.get(r_end + 1)
                        hint_pages = sorted(
                            set((prev_q.pages if prev_q else []) + (next_q.pages if next_q else []))
                        )
                        label = str(r_start) if r_start == r_end else f"{r_start}-{r_end}"
                        flags.append(
                            FlagRecord(
                                flag_id="",
                                source_pdf=source_pdf,
                                question_number=label,
                                pages=hint_pages,
                                routed_subjects=scope_subjects,
                                category="completeness",
                                severity="High",
                                confidence=0.92,
                                decision_mode="automated",
                                uncertainty_status="certain",
                                checker_name="completeness:numbering_gap",
                                issue_summary=(
                                    f"Question numbering gap detected in '{scope_label}': "
                                    f"Q{label} missing between Q{r_start - 1} and Q{r_end + 1}."
                                ),
                                evidence_text=f"Scope: {scope_label} | Surrounding pages: {hint_pages}",
                                recommended_action=(
                                    f"Inspect page(s) {hint_pages} to check if Q{label} was missed during extraction."
                                ),
                            )
                        )

    # 1g. Orphan images in outputs/<pdf_stem>/crops/ not linked to any question
    if pdf_output_dir is not None:
        crops_dir = pdf_output_dir / "crops"
        if crops_dir.exists():
            for crop_file in sorted(crops_dir.iterdir()):
                if not crop_file.is_file() or crop_file.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                if crop_file.name not in linked_crop_names:
                    page_match = re.match(r"p(\d+)_fig", crop_file.name)
                    orphan_pages = [int(page_match.group(1))] if page_match else []
                    rel_path = f"crops/{crop_file.name}"
                    flags.append(
                        FlagRecord(
                            flag_id="",
                            source_pdf=source_pdf,
                            question_number="ORPHAN_IMG",
                            pages=orphan_pages,
                            routed_subjects=doc_default_subjects,
                            category="completeness",
                            severity="Medium",
                            confidence=0.90,
                            decision_mode="automated",
                            uncertainty_status="certain",
                            checker_name="completeness:orphan_crop",
                            issue_summary=f"Orphan cropped image '{rel_path}' is not linked to any question.",
                            evidence_text=f"Unreferenced crop detected on page {orphan_pages or 'unknown'}",
                            evidence_image_path=rel_path,
                            recommended_action=(
                                "Inspect inline crop: link to its parent question if it is a diagram/option, "
                                "or ignore if it is a decorative header/theory illustration."
                            ),
                        )
                    )

    return flags


def check_general_text_quality(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
) -> List[FlagRecord]:
    """Universal deterministic text-quality checks (RapidFuzz & regex)."""
    flags: List[FlagRecord] = []
    combined = "\n".join(
        [question.question_text]
        + [o.text for o in question.options]
        + ([question.answer.solution_text] if question.answer.solution_text else [])
    )

    # 1. Broken Unicode / mojibake / control characters
    mojibake_hits = MOJIBAKE_RE.findall(combined)
    if mojibake_hits:
        unique_hits = sorted(set(mojibake_hits))[:6]
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="High",
                confidence=0.97,
                decision_mode="automated",
                uncertainty_status="certain",
                checker_name="text_quality:unicode",
                issue_summary=f"Garbled Unicode/OCR character(s) found: {unique_hits}",
                evidence_text=combined[:220],
                recommended_action="Replace corrupted characters with clean UTF-8 symbols from the source PDF.",
            )
        )

    # 2. Identical or near-identical option texts within the same question
    # (case-sensitive so taxonomy pairs like 'Mangifera indica' vs 'Mangifera Indica' are preserved,
    #  and exempting antonym/negation pairs like 'segmented' vs 'unsegmented')
    non_empty_opts = [(o.label, o.text.strip()) for o in question.options if o.text.strip()]
    for i in range(len(non_empty_opts)):
        for j in range(i + 1, len(non_empty_opts)):
            lbl_a, txt_a = non_empty_opts[i]
            lbl_b, txt_b = non_empty_opts[j]
            if _is_antonym_or_negation_pair(txt_a, txt_b):
                continue
            sim = _order_sensitive_similarity(txt_a, txt_b)
            if sim >= 0.98:
                is_exact = re.sub(r"\s+", " ", txt_a) == re.sub(r"\s+", " ", txt_b)
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="text_quality",
                        severity="High",
                        confidence=0.96 if is_exact else 0.92,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="text_quality:duplicate_options",
                        issue_summary=(
                            f"Options {lbl_a} and {lbl_b} have "
                            f"{'identical' if is_exact else 'near-identical'} text "
                            f"(similarity={sim:.2f})."
                        ),
                        evidence_text=f"{lbl_a}: '{txt_a[:100]}' vs {lbl_b}: '{txt_b[:100]}'",
                        recommended_action="Compare options against source PDF for printed/OCR duplication.",
                    )
                )

    # 3. Genuine stem truncation or dropped inline formula check
    stem = question.question_text.strip()
    trunc_reason = _detect_stem_truncation(stem)
    if trunc_reason:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="Medium",
                confidence=0.80,
                decision_mode="human_review_required",
                uncertainty_status="likely",
                checker_name="text_quality:truncated_stem",
                issue_summary=f"Possible stem truncation or missing inline content: {trunc_reason}",
                evidence_text=stem[-160:],
                recommended_action="Verify against PDF whether stem text or an inline formula was clipped.",
            )
        )

    # 4. Deterministic dropped inline vector/special symbol check (e.g., 'symbols  and', 'formula ... is  ', '()')
    sym_issue_notes = [n for n in question.detected_issues if n.startswith("dropped_special_symbol")]
    sym_reason = detect_dropped_special_symbols(combined)
    if sym_issue_notes or sym_reason:
        reason_str = (
            sym_issue_notes[0].removeprefix("dropped_special_symbol:").strip()
            if sym_issue_notes
            else (sym_reason or "")
        )
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="Medium",
                confidence=0.88,
                decision_mode="human_review_required",
                uncertainty_status="likely",
                checker_name="text_quality:dropped_special_symbol",
                issue_summary=f"Possible dropped inline special/floral symbol: {reason_str}",
                evidence_text=combined[:220],
                recommended_action=(
                    "Inspect the cropped question or run with a vision VLM to restore missing symbols (⊕, %, ⚥, floral formula)."
                ),
            )
        )

    return flags


def _build_blind_solve_prompt(question: QuestionRecord, routing: SubjectRoutingResult) -> str:
    opts_lines = "\n".join(
        f"  ({o.label}) {o.text or '[Image Option]'}" for o in question.options
    )
    return f"""Subject(s): {', '.join(routing.all_subjects)} (subtopic: {routing.biology_subtopic or 'N/A'})
Question {question.question_number}:
{question.question_text}

Options:
{opts_lines or '  (None)'}

Task 1 — Blind Solve (answer key intentionally withheld):
- Decide whether you have enough information (text + any attached crops) to solve this question reliably (`can_solve_from_given_info`).
- If yes, provide `predicted_option` (single normalized option label A/B/C/D) and `solve_confidence` (0.0–1.0).

Task 2 — Scientific / Biological Accuracy Audit:
- Check if the stem or options contain a clear biological/scientific factual falsehood or internal contradiction (`scientific_error_detected`: "yes" | "no" | "unsure").
- Only return "yes" for genuine scientific errors, not minor phrasing preferences. Return "unsure" if ambiguous."""


def _blind_solve_response_to_flags(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
    resp: BlindSolveVerificationResponse,
    model_name: str,
) -> List[FlagRecord]:
    """Convert a blind-solve response into risk-ranked FlagRecords."""
    flags: List[FlagRecord] = []
    evidence_img = question.images[0].file_path if question.images else None

    printed_ans = (
        normalize_option_label(question.answer.correct_option)
        if question.answer.correct_option
        else None
    )
    pred_ans = (
        normalize_option_label(resp.predicted_option)
        if resp.predicted_option
        else None
    )

    if resp.can_solve_from_given_info and printed_ans and pred_ans and printed_ans != pred_ans:
        if resp.solve_confidence >= 0.75:
            severity = "Critical" if resp.solve_confidence >= 0.90 else "High"
            uncertainty = "likely"
        else:
            severity = "Medium"
            uncertainty = "unsure"

        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="content_correctness",
                severity=severity,  # type: ignore[arg-type]
                confidence=resp.solve_confidence,
                decision_mode="human_review_required",
                uncertainty_status=uncertainty,  # type: ignore[arg-type]
                checker_name=f"content_correctness:blind_solve({model_name})",
                issue_summary=(
                    f"Potential answer key contradiction: printed key='{printed_ans}' vs "
                    f"blind-solve='{pred_ans}' (conf={resp.solve_confidence:.2f})."
                ),
                evidence_text=resp.solve_reasoning[:320],
                evidence_image_path=evidence_img,
                recommended_action=(
                    "Subject-matter editor must independently solve the question and verify the printed answer key."
                ),
            )
        )

    if resp.scientific_error_detected == "yes" and resp.scientific_error_summary:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="content_correctness",
                severity="High" if resp.scientific_error_confidence >= 0.75 else "Medium",
                confidence=resp.scientific_error_confidence,
                decision_mode="human_review_required",
                uncertainty_status="likely",
                checker_name=f"content_correctness:sci_audit({model_name})",
                issue_summary=f"Potential scientific error: {resp.scientific_error_summary[:160]}",
                evidence_text=resp.scientific_error_summary[:320],
                evidence_image_path=evidence_img,
                recommended_action="SME review required to confirm whether statement is scientifically flawed or intentionally distractor text.",
            )
        )
    elif resp.scientific_error_detected == "unsure" and resp.scientific_error_summary:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="content_correctness",
                severity="Low",
                confidence=min(resp.scientific_error_confidence, 0.60),
                decision_mode="human_review_required",
                uncertainty_status="unsure",
                checker_name=f"content_correctness:sci_audit({model_name})",
                issue_summary=f"Ambiguous scientific phrasing (unsure): {resp.scientific_error_summary[:150]}",
                evidence_text=resp.scientific_error_summary[:300],
                evidence_image_path=evidence_img,
                recommended_action="Quick editor check to confirm scientific clarity.",
            )
        )

    return flags


def check_content_correctness_batch(
    items: List[Tuple[QuestionRecord, SubjectRoutingResult]],
    llm_client: Optional[BaseVLMClient],
    batch_size: int = 8,
) -> List[FlagRecord]:
    """Run batched text-only blind-solve & biological accuracy audit (8 questions/call)."""
    if not items or llm_client is None:
        return []

    flags: List[FlagRecord] = []
    total_batches = (len(items) + batch_size - 1) // batch_size

    for b_idx in range(0, len(items), batch_size):
        chunk = items[b_idx : b_idx + batch_size]
        batch_num = (b_idx // batch_size) + 1
        logger.info(
            "Running blind-solve & scientific audit batch %d/%d (%d questions) via %s",
            batch_num,
            total_batches,
            len(chunk),
            llm_client.model_name,
        )

        q_blocks: List[str] = []
        lookup: Dict[str, Tuple[QuestionRecord, SubjectRoutingResult]] = {}
        for local_idx, (q, r) in enumerate(chunk, start=1):
            qid = f"{q.question_number or local_idx}#{local_idx}"
            lookup[qid] = (q, r)
            lookup[q.question_number.strip()] = (q, r)
            opts_str = " | ".join(f"({o.label}) {o.text}" for o in q.options)
            q_blocks.append(
                f"ID={qid} [Subjects: {', '.join(r.all_subjects)}]\n"
                f"Stem: {q.question_text[:600]}\n"
                f"Options: {opts_str[:500] or '(None)'}"
            )

        prompt = (
            "Independently blind-solve each STEM/Biology question below (answer keys withheld) "
            "and check for clear scientific factual errors.\n"
            "Return one entry in `results` for EACH `ID` using the exact `ID` string in `question_number`.\n"
            "Only set `scientific_error_detected='yes'` for definite scientific errors; use `'unsure'` if ambiguous.\n\n"
            + "\n\n".join(q_blocks)
        )

        try:
            batch_resp: BatchBlindSolveResponse = llm_client.generate_structured(
                prompt=prompt,
                response_model=BatchBlindSolveResponse,
                images=None,
                system_instruction=BLIND_SOLVE_SYSTEM,
            )
            for res in batch_resp.results:
                key = (res.question_number or "").strip()
                matched = lookup.get(key)
                if matched is None:
                    continue
                q, r = matched
                flags.extend(_blind_solve_response_to_flags(q, r, res, llm_client.model_name))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Batched blind-solve failed on batch %d/%d (%s): %s",
                batch_num,
                total_batches,
                llm_client.model_name,
                exc,
            )

    return flags


def check_content_correctness_llm(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
    pdf_output_dir: Optional[Path],
    vlm_client: Optional[BaseVLMClient],
    text_llm_client: Optional[BaseVLMClient],
    skip_vlm_verify: bool = False,
) -> List[FlagRecord]:
    """Single-question blind-solve & biological accuracy audit (used for visual questions)."""
    if skip_vlm_verify:
        return []
    if not question.question_text.strip() and not question.images:
        return []

    crop_paths: List[Path] = []
    if pdf_output_dir is not None:
        for img in question.images[:4]:
            candidate = pdf_output_dir / img.file_path
            if not candidate.exists():
                candidate = pdf_output_dir / "crops" / Path(img.file_path).name
            if candidate.exists():
                crop_paths.append(candidate)

    chosen_client: Optional[BaseVLMClient] = None
    images_to_send: Optional[List[Path]] = None

    if crop_paths:
        if vlm_client is not None and vlm_client.supports_vision:
            chosen_client = vlm_client
            images_to_send = crop_paths
        else:
            return []
    else:
        if routing.requires_visual:
            return []
        chosen_client = text_llm_client or vlm_client
        images_to_send = None

    if chosen_client is None:
        return []

    prompt = _build_blind_solve_prompt(question, routing)
    try:
        resp: BlindSolveVerificationResponse = chosen_client.generate_structured(
            prompt=prompt,
            response_model=BlindSolveVerificationResponse,
            images=images_to_send,
            system_instruction=BLIND_SOLVE_SYSTEM,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Blind-solve verification failed for %s Q%s (%s): %s",
            question.source_pdf,
            question.question_number,
            chosen_client.model_name,
            exc,
        )
        return []

    return _blind_solve_response_to_flags(question, routing, resp, chosen_client.model_name)


def detect_duplicate_questions(
    questions_by_pdf: Dict[str, List[QuestionRecord]],
    routing_by_pdf: Dict[str, Dict[int, SubjectRoutingResult]],
    similarity_threshold: float = 0.90,
    embedding_model_name: str = "all-MiniLM-L6-v2",
) -> Dict[str, List[FlagRecord]]:
    """Detect duplicate & near-duplicate questions BOTH within each PDF and across all PDFs.

    Uses Sentence-Transformers (`all-MiniLM-L6-v2`) cosine similarity >= 0.90 with a
    clean lexical RapidFuzz fallback if the local embedding weights cannot be loaded.
    """
    flags_by_pdf: Dict[str, List[FlagRecord]] = {pdf: [] for pdf in questions_by_pdf}

    # Flatten valid questions across all PDFs in deterministic order using full-content
    # embeddings (stripped stem + tables + all options) with boilerplate lead-ins removed.
    items: List[Tuple[str, int, QuestionRecord, str]] = []
    for pdf_name in sorted(questions_by_pdf.keys()):
        for idx, q in enumerate(questions_by_pdf[pdf_name]):
            canon, substantive_len = _canonical_question_text(q)
            # Require >= 25 chars of substantive biological/question content beyond boilerplate
            # lead-ins and match-code permutations so unrelated Match-the-Column image questions
            # never falsely collide.
            if len(canon) >= 25 and substantive_len >= 25:
                items.append((pdf_name, idx, q, canon))

    if len(items) < 2:
        return flags_by_pdf

    texts = [item[3] for item in items]
    embedder = _load_sentence_embedder(embedding_model_name)

    duplicate_pairs: List[Tuple[int, int, float, str]] = []

    if embedder is not None:
        import numpy as np

        embeddings = embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        sim_matrix = np.matmul(embeddings, embeddings.T)
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(sim_matrix[i, j])
                if sim >= similarity_threshold:
                    duplicate_pairs.append((i, j, round(min(1.0, sim), 4), "sentence_transformers"))
    else:
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                sim = _string_similarity(texts[i], texts[j])
                if sim >= similarity_threshold:
                    duplicate_pairs.append((i, j, round(min(1.0, sim), 4), "rapidfuzz_fallback"))

    for i, j, sim, engine in duplicate_pairs:
        pdf_a, idx_a, q_a, _ = items[i]
        pdf_b, idx_b, q_b, _ = items[j]
        is_cross_pdf = pdf_a != pdf_b
        scope = "Cross-PDF" if is_cross_pdf else "Within-PDF"
        severity = "High" if sim >= 0.96 else "Medium"
        decision = "automated" if sim >= 0.96 else "human_review_required"
        uncertainty = "certain" if sim >= 0.96 else "likely"

        # Add flag to both sides (or the later duplicate within the same PDF + cross-reference)
        targets = [(pdf_a, idx_a, q_a, pdf_b, q_b)]
        if is_cross_pdf:
            targets.append((pdf_b, idx_b, q_b, pdf_a, q_a))

        for own_pdf, own_idx, own_q, other_pdf, other_q in targets:
            routing = routing_by_pdf.get(own_pdf, {}).get(own_idx)
            subjects = routing.all_subjects if routing else ["Biology"]
            flags_by_pdf[own_pdf].append(
                FlagRecord(
                    flag_id="",
                    source_pdf=own_pdf,
                    question_number=own_q.question_number or "UNKNOWN",
                    pages=list(own_q.pages),
                    routed_subjects=subjects,
                    category="content_correctness",
                    severity=severity,  # type: ignore[arg-type]
                    confidence=sim,
                    decision_mode=decision,  # type: ignore[arg-type]
                    uncertainty_status=uncertainty,  # type: ignore[arg-type]
                    checker_name=f"content_correctness:duplicate({engine})",
                    issue_summary=(
                        f"{scope} near-duplicate question (cosine={sim:.2f}): matches "
                        f"{other_pdf} Q{other_q.question_number} (page {other_q.pages})."
                    ),
                    evidence_text=(
                        f"This Q{own_q.question_number}: '{own_q.question_text[:110]}' | "
                        f"Match Q{other_q.question_number}: '{other_q.question_text[:110]}'"
                    ),
                    recommended_action=(
                        "Confirm whether duplicate question should be deduplicated or kept intentionally across papers."
                    ),
                )
            )

    return flags_by_pdf


def rank_flags(flags: Sequence[FlagRecord]) -> List[FlagRecord]:
    """Deterministically sort flags by descending risk_score and assign 1-based ranks.

    Tie-break order:
      1. risk_score (descending)
      2. severity (Critical > High > Medium > Low)
      3. confidence (descending)
      4. earliest page number (ascending)
      5. question_number (natural numeric order ascending)
      6. category & issue_summary (ascending, final determinism tie-breaker)
    """
    sorted_flags = sorted(
        [f.model_copy(deep=True) for f in flags],
        key=lambda f: (
            -f.risk_score,
            -SEVERITY_ORDER.get(f.severity, 0),
            -f.confidence,
            min(f.pages) if f.pages else 999999,
            _natural_qnum_key(f.question_number),
            f.category,
            f.issue_summary,
        ),
    )
    for rank_idx, flag in enumerate(sorted_flags, start=1):
        flag.rank = rank_idx
        flag.flag_id = _deterministic_flag_id(flag, rank_idx)
    return sorted_flags


def verify_single_pdf(
    source_pdf: str,
    questions: List[QuestionRecord],
    config: PipelineConfig,
    pdf_output_dir: Optional[Path] = None,
    vlm_client: Optional[BaseVLMClient] = None,
    text_llm_client: Optional[BaseVLMClient] = None,
) -> Tuple[List[FlagRecord], Dict[int, SubjectRoutingResult]]:
    """Run Stage 1 subject routing + Stage 2 deep specialist verification for one PDF."""
    routing_by_idx: Dict[int, SubjectRoutingResult] = {}
    all_flags: List[FlagRecord] = []

    # Stage 1: Document-aware subject & question-type routing (applies document subject prior)
    routing_by_idx = route_document_questions(questions)

    # Stage 2A: Group 1 — Document & question completeness
    all_flags.extend(
        check_completeness(
            source_pdf=source_pdf,
            questions=questions,
            routing_by_idx=routing_by_idx,
            pdf_output_dir=pdf_output_dir,
        )
    )

    # Stage 2B: Per-question routed specialist dispatch
    text_blind_solve_queue: List[Tuple[QuestionRecord, SubjectRoutingResult]] = []
    for idx, question in enumerate(questions):
        routing = routing_by_idx[idx]
        subjects = set(routing.all_subjects)

        # Universal text quality checks
        all_flags.extend(check_general_text_quality(question, routing))

        # Visual specialist (always runs)
        all_flags.extend(
            check_visual_consistency(
                question=question,
                routing=routing,
                pdf_output_dir=pdf_output_dir,
                vlm_client=vlm_client,
                skip_vlm_verify=config.skip_vlm_verify,
            )
        )

        # Routed subject specialists
        if "Biology" in subjects:
            all_flags.extend(
                check_biology(
                    question=question,
                    routing=routing,
                    scispacy_model=config.scispacy_model_name,
                )
            )
        if "Chemistry" in subjects:
            all_flags.extend(check_chemistry(question=question, routing=routing))
        if "Physics" in subjects:
            all_flags.extend(check_physics_units(question=question, routing=routing))
        if "Mathematics" in subjects:
            all_flags.extend(check_math(question=question, routing=routing))

        # AI blind-solve / answer-key guessing is DISABLED by default (`skip_vlm_content_check=True`)
        # to eliminate LLM hallucination false alarms; factual verification is routed to human editors.
        if (
            not config.skip_vlm_content_check
            and config.verify_answers
            and not config.skip_vlm_verify
        ):
            has_imgs = bool(question.images) or any(bool(o.image_paths) for o in question.options)
            if has_imgs:
                all_flags.extend(
                    check_content_correctness_llm(
                        question=question,
                        routing=routing,
                        pdf_output_dir=pdf_output_dir,
                        vlm_client=vlm_client,
                        text_llm_client=text_llm_client,
                        skip_vlm_verify=config.skip_vlm_verify,
                    )
                )
            elif not routing.requires_visual and question.question_text.strip() and len(question.options) >= 2:
                text_blind_solve_queue.append((question, routing))

    # Run batched text-only blind-solve verification only when explicitly opted-in
    if (
        text_blind_solve_queue
        and not config.skip_vlm_content_check
        and config.verify_answers
        and not config.skip_vlm_verify
    ):
        batch_client = text_llm_client or vlm_client
        all_flags.extend(
            check_content_correctness_batch(
                items=text_blind_solve_queue,
                llm_client=batch_client,
                batch_size=8,
            )
        )

    return all_flags, routing_by_idx
