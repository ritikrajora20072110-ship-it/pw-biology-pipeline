"""Fast, domain-general multi-column digital PDF question & answer-key parser.

Key guarantees (100% general across unseen Biology & STEM PDFs):
1. Strict Question-Heading Gating: Questions are extracted ONLY after a proper
   heading containing 'Question' / 'Questions' (and sub-headings like 'Match the
   Column' / 'Assertion & Reason' while inside an active Questions section).
2. Preserves Match-the-Column / List-I vs List-II tables & Tabular Option Grids:
   - Match tables inside [FIG_x] boxes are serialized into `tables` (and preserved
     cleanly) without letting internal row numbers ('1., 2.') become fake questions.
   - Tabular option grids (rows a, b, c, d under headers A | B | C | D or Column-I/II)
     are reconstructed into structured OptionItems so options never come back empty.
   - Image-only options (4 diagrams labeled a, b, c, d) map crops to option_A..D.
3. Resilient Option Parsing & Cross-Page Option Stitching:
   - Accepts missing punctuation after option letters (e.g., 'b Phylum...').
   - Preserves all options when printed labels are misprinted/out-of-order
     (e.g. 'a, c, d, d') and emits 'malformed_option_labels' instead of dropping options.
   - Captures cross-page option continuations (e.g. 'c.' and 'd.' at top of page P+1).
4. Botanical Floral Formula & Unicode Subscript Escalation:
   - Detects dropped/PUA glyphs in floral formulas (⊕, %, ⚥, K(5), C(5), G_(2)) or
     chemical subscripts (N₂, CO₂) and signals lower confidence so Vision VLM fallback
     recovers exact symbols whenever a vision-capable model is available.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.layout_cropper import PageLayoutResult
from src.schemas import (
    AnswerInfo,
    AnswerKeyEntry,
    ExamMeta,
    ExtractedOptionDraft,
    ExtractedQuestionDraft,
    PageExtractionResponse,
)

logger = logging.getLogger(__name__)

# Inline theory boxes explicitly excluded from Task A MCQ extraction so fill-in-the-blank
# items never enter MCQ numbering checks or trigger false option_count=0 critical flags.
EXCLUDED_THEORY_BOX_HEADING_RE = re.compile(
    r"^(?:"
    r"ncert\s+fill[\s\-]*ups?"
    r"|fill[\s\-]*ups?(?:\s+questions?)?"
    r"|fill\s+in\s+the\s+blanks?"
    r"|maximise\s+your\s+marks"
    r"|maximize\s+your\s+marks"
    r"|concept\s+(?:application|builder|capsule|check|map)"
    r"|key\s+note|remember|quick\s+recap|mind\s+map|summary|important\s+points?"
    r"|ncert\s+(?:picks?|highlights?|booster|exemplar\s+notes?)"
    r")(?:\s*[:\-–—].*)?$",
    re.IGNORECASE,
)

# Primary heading that STARTS an actual MCQ Questions / Exercise section
PRIMARY_QUESTION_HEADING_RE = re.compile(
    r"^(?:"
    r"[A-Z0-9][A-Za-z0-9\s\-–—:&/()]{0,65}\bquestions?\b[A-Za-z0-9\s\-–—:&/()]{0,25}"
    r"|(?:NEET\s+REPLICA|JEE\s+REPLICA|PRACTICE\s+EXERCISE|EXERCISE\s*[-–—:]?\s*[0-9A-Z]*|"
    r"TOPICWISE\s+MCQs?|MULTIPLE\s+CHOICE\s+QUESTIONS?|REVIEW\s+EXERCISE|"
    r"PAST\s+YEAR\s+ARCHIVE|SELECTED\s+NEET\s+PAST\s+YEAR)"
    r"[A-Za-z0-9\s\-–—:&/()]{0,25}"
    r")$",
    re.IGNORECASE,
)

# Sub-headings allowed ONLY while already inside an active Questions section
SUB_QUESTION_HEADING_RE = re.compile(
    r"^(?:Match\s+the\s+(?:Column|Columns|Following|List)|"
    r"Assertion\s*(?:&|and)\s*Reason(?:\s*Type)?|"
    r"Statement[\s\-]*Based|"
    r"Section\s*[-–—:]?\s*[A-D1-4])$",
    re.IGNORECASE,
)

# Standalone Answer Key / Explanations heading
ANSWER_SECTION_HEADING_RE = re.compile(
    r"^[A-Z0-9][A-Za-z0-9\s\-–—:&/()]{0,55}\b(?:answer\s*keys?|explanations?|hints?\s*(?:&|and)\s*solutions?|solutions?)\b[A-Za-z0-9\s\-–—:&/()]{0,30}$",
    re.IGNORECASE,
)

EXPLANATION_HEADING_CUE_RE = re.compile(
    r"\b(?:explanations?|hints?\s*(?:&|and)\s*solutions?|solutions?)\b",
    re.IGNORECASE,
)

PAST_YEAR_SECTION_RE = re.compile(
    r"\b(?:past\s*year|previous\s*year|pyq|archive|neet\s*\d{4})\b",
    re.IGNORECASE,
)

# Answer value pattern: single letter/digit, multi-answer ('b,c' / 'b & c'), or anomalous ('None', 'Bonus', 'Dropped')
ANSWER_VALUE_PATTERN = (
    r"(?:[a-dA-D]\s*[,/&]\s*[a-dA-D](?:\s*[,/&]\s*[a-dA-D])?"
    r"|[a-dA-D1-4]|None|Bonus|Dropped|N/A)"
)

# Compact answer-key cell pairs inside tabular answer keys: "1. (d)", "2 (b,c)", "14. (None)"
COMPACT_ANSWER_CELL_RE = re.compile(
    rf"(?:^|(?<=\s))(\d{{1,3}})\.?\s*\(\s*({ANSWER_VALUE_PATTERN})\s*\)(?=\s|$)",
    re.IGNORECASE,
)

# Standalone answer-key/explanation line: "12. (d) Bryophytes..." or "14. (None)" or "14. (b,c)"
ANSWER_ENTRY_RE = re.compile(
    rf"^(?:Q\.?\s*)?(\d{{1,3}})\.\s*\(\s*({ANSWER_VALUE_PATTERN})\s*\)\s*(.*)$",
    re.DOTALL | re.IGNORECASE,
)

# Single-cell token patterns for coordinate-based Answer Key grid extraction
GRID_QNUM_TOKEN_RE = re.compile(r"^(?:Q\.?\s*)?(\d{1,3})\.?$", re.IGNORECASE)
GRID_ANS_TOKEN_RE = re.compile(rf"^\(?\s*({ANSWER_VALUE_PATTERN})\s*\)?$", re.IGNORECASE)
GRID_COMBINED_CELL_RE = re.compile(
    rf"^(?:Q\.?\s*)?(\d{{1,3}})\.?\s*(?:\(\s*({ANSWER_VALUE_PATTERN})\s*\)|[:\-]\s*({ANSWER_VALUE_PATTERN}))$",
    re.IGNORECASE,
)

# Question number start: "1. The scientific..." or "Q.12 ..."
QUESTION_START_RE = re.compile(
    r"^(?:Q(?:uestion)?\.?\s*)?(\d{1,3})\.\s+(.*)$",
    re.DOTALL,
)

# Standard punctuated option markers: "a. Foo", "(a) Foo", "A) Foo", "(1) Foo", or EOL "a."
OPTION_TOKEN_RE = re.compile(
    r"(?:^|(?<=\s)|(?<=[\.\?\:\)]))"
    r"(?:"
    r"([a-d])\.(?:\s+|$)"        # a. / b. / c. / d.
    r"|\(([a-dA-D])\)(?:\s+|$)"  # (a) / (A)
    r"|([A-D])\)(?:\s+|$)"       # A) / B)
    r"|\(([1-4])\)(?:\s+|$)"     # (1) / (2)
    r")"
)

# Resilient unpunctuated option marker at start-of-line: "b Phylum..." or "c Only A and B"
UNPUNCTUATED_SOL_OPTION_RE = re.compile(
    r"^([a-d])\s+(?=[A-Z0-9\(⊕%⚥])"
)

# Inline unpunctuated option marker after >=2 spaces (e.g. "a. Algae   b Fungi")
UNPUNCTUATED_INLINE_OPTION_RE = re.compile(
    r"(?<=\s{2})([a-d])\s+(?=[A-Z0-9\(])"
)

# Running page header/footer noise
HEADER_NOISE_RE = re.compile(
    r"^(?:PW|Mission\s+\d+\s+BIOLOGY\s*\d*|\d{1,3}|[A-Za-z\s]{2,40}\s+\d{1,3})$"
)

# Match-the-Column / List-I vs List-II table cues
MATCH_TABLE_CUE_RE = re.compile(
    r"\b(?:column[\s\-]*[i1a]|list[\s\-]*[i1a])\b",
    re.IGNORECASE,
)

# Dropped floral formula / inline vector / special-symbol detectors (triggers targeted VLM crop re-read)
PUA_OR_REPLACEMENT_RE = re.compile(r"[\ue000-\uf8ff\ufffd]")
FLORAL_FORMULA_CONTEXT_RE = re.compile(
    r"(?:floral\s+formula|\bBr\b.*\bK\s*\(|\bK\s*\(?\d+\)?\s*C\s*\(?\d+|\bG\s*[\(_]\s*\d)",
    re.IGNORECASE,
)
FLORAL_SYMBOLS_PRESENT_RE = re.compile(r"[⊕%⚥♀♂]")
DROPPED_SYMBOL_GAP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "double_space_symbol_gap",
        re.compile(
            r"\b(?:symbols?|signs?|denoted\s+by|represented\s+by)\s+[ \t]+(?:and|or|represent|denote|indicate|is|are|in|of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "double_space_formula_gap",
        re.compile(
            r"\b(?:floral\s+)?(?:formula|equation)\b[^\n]{0,45}\b(?:is|are|=)[ \t]{2,}",
            re.IGNORECASE,
        ),
    ),
    (
        "empty_symbol_brackets",
        re.compile(r"\(\s*\)|\[\s*\]"),
    ),
    (
        "dangling_formula_directive",
        re.compile(
            r"\b(?:floral\s+)?(?:formula|equation)\b[^\n]{0,45}\b(?:is|are)\s*\n\s*(?:Correct|Incorrect|Select|Choose|Which)\b",
            re.IGNORECASE,
        ),
    ),
)

# Bare punctuation '.' standing in for a missing 'c.' label between 'b.' and 'd.'
BARE_DOT_OPTION_SOL_RE = re.compile(r"^\.\s+(?=[A-Za-z0-9\(⊕%⚥])")
BARE_DOT_OPTION_INLINE_RE = re.compile(r"(?<=\s{2})\.\s+(?=[A-Za-z0-9\(⊕%⚥])")


@dataclass
class _LayoutLine:
    col: int            # 0 = left / single, 1 = right, -1 = full-width
    bbox_px: List[float]
    text: str
    raw_text: str = ""
    font_size: float = 10.0
    is_bold: bool = False
    is_figure: bool = False
    fig_id: Optional[str] = None
    table_text: Optional[str] = None
    tabular_options: List[ExtractedOptionDraft] = field(default_factory=list)


def _clean_text(text: str) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u007f]", " ", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _normalize_key_answer_value(raw_val: str) -> str:
    """Normalize Answer Key value preserving single letters, multi-answers ('B,C'), and 'None'/'Bonus'."""
    cleaned = re.sub(r"\s+", "", (raw_val or "").strip().strip("()[] .:"))
    low = cleaned.lower()
    if low in {"none", "bonus", "dropped", "n/a", "na", "null"}:
        return "None" if low == "none" else ("Bonus" if low == "bonus" else ("Dropped" if low == "dropped" else cleaned))
    if re.search(r"[,/&]", cleaned):
        parts = [p.upper() for p in re.split(r"[,/&]+", cleaned) if p]
        num_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
        parts = [num_map.get(p, p) for p in parts]
        return ",".join(parts)
    upper = cleaned.upper()
    return {"1": "A", "2": "B", "3": "C", "4": "D"}.get(upper, upper)


def _classify_exercise_block(section_name: Optional[str]) -> str:
    if section_name and PAST_YEAR_SECTION_RE.search(section_name):
        return "past_year_questions"
    return "main_practice"


def detect_dropped_special_symbols(text: str) -> Optional[str]:
    """Deterministically detect dropped inline vector/special symbols (e.g. ⊕, %, ⚥, floral formulas).

    Checks both raw uncollapsed spacing ('symbols  and', 'formula ... is  '), empty brackets,
    PUA/replacement glyphs, and floral formula context missing floral symbols.
    """
    raw = text or ""
    if PUA_OR_REPLACEMENT_RE.search(raw):
        return "PUA/replacement glyph indicates a dropped special font symbol."
    for label, pat in DROPPED_SYMBOL_GAP_PATTERNS:
        m = pat.search(raw)
        if m:
            snippet = re.sub(r"\n", " ", m.group(0)).strip()
            return f"Suspicious inline symbol gap ({label}) near {snippet!r}."
    if FLORAL_FORMULA_CONTEXT_RE.search(raw) and not FLORAL_SYMBOLS_PRESENT_RE.search(raw):
        return "Floral formula context missing botanical symmetry/sex symbols (⊕, %, ⚥)."
    return None


def _has_dropped_scientific_symbols(text: str) -> bool:
    """Return True when raw or cleaned text shows dropped inline special/floral symbols."""
    return detect_dropped_special_symbols(text) is not None


def _is_excluded_theory_box_heading(ln: _LayoutLine) -> bool:
    """Detect inline theory callout boxes (NCERT Fill-up, Maximise Your Marks, etc.)."""
    txt = ln.text.strip()
    if not txt or len(txt) > 70 or len(txt.split()) > 10:
        return False
    return bool(EXCLUDED_THEORY_BOX_HEADING_RE.match(txt))


def _is_inside_any_figure(
    bbox_px: List[float],
    fig_boxes: List[List[float]],
    margin_px: float = 4.0,
) -> bool:
    if not fig_boxes:
        return False
    cx = (bbox_px[0] + bbox_px[2]) / 2.0
    cy = (bbox_px[1] + bbox_px[3]) / 2.0
    for fb in fig_boxes:
        if (
            (fb[0] - margin_px) <= cx <= (fb[2] + margin_px)
            and (fb[1] - margin_px) <= cy <= (fb[3] + margin_px)
        ):
            return True
    return False


def _is_primary_question_heading(ln: _LayoutLine) -> bool:
    txt = ln.text.strip()
    if not txt or len(txt) > 65 or len(txt.split()) > 9:
        return False
    if txt[0].islower() or txt.endswith((".", ",", "?", ";")):
        return False
    if QUESTION_START_RE.match(txt) or OPTION_TOKEN_RE.match(txt):
        return False
    # Never classify NCERT Fill-up / Maximise Your Marks theory boxes as MCQ exercise headers
    if EXCLUDED_THEORY_BOX_HEADING_RE.match(txt):
        return False
    return bool(PRIMARY_QUESTION_HEADING_RE.match(txt))


def _is_sub_question_heading(ln: _LayoutLine) -> bool:
    txt = ln.text.strip()
    if not txt or len(txt) > 48 or txt[0].islower() or txt.endswith((".", ",", "?")):
        return False
    return bool(SUB_QUESTION_HEADING_RE.match(txt))


def _is_answer_heading(ln: _LayoutLine) -> bool:
    txt = ln.text.strip().rstrip(":")
    if not txt or len(txt) > 65 or len(txt.split()) > 9 or txt[0].islower():
        return False
    if txt.endswith((".", ",", "?")):
        return False
    if QUESTION_START_RE.match(txt) or OPTION_TOKEN_RE.match(txt):
        return False
    if ln.text.strip().endswith(":") and len(txt.split()) > 3:
        return False
    return bool(ANSWER_SECTION_HEADING_RE.match(txt))


def _group_spans_into_table_rows(
    lines_inside: List[_LayoutLine],
    row_tol_px: float = 16.0,
) -> List[List[str]]:
    """Reconstruct table rows from positioned text lines inside a detected box."""
    if not lines_inside:
        return []
    sorted_lines = sorted(lines_inside, key=lambda l: (round(l.bbox_px[1], 1), round(l.bbox_px[0], 1)))
    rows_raw: List[List[_LayoutLine]] = []
    for ln in sorted_lines:
        cy = (ln.bbox_px[1] + ln.bbox_px[3]) / 2.0
        placed = False
        for row in rows_raw:
            row_cy = sum((r.bbox_px[1] + r.bbox_px[3]) / 2.0 for r in row) / len(row)
            if abs(cy - row_cy) <= row_tol_px:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows_raw.append([ln])

    rows_text: List[List[str]] = []
    for row in rows_raw:
        row.sort(key=lambda r: r.bbox_px[0])
        rows_text.append([r.text.strip() for r in row if r.text.strip()])
    return rows_text


def _try_parse_tabular_options(rows: List[List[str]]) -> List[ExtractedOptionDraft]:
    """Parse tabular option grids (e.g., header 'A | B | C | D' with rows 'a., b., c., d.').

    Explicitly rejects Match-the-Column tables (Column-I vs Column-II where rows are A./B./C./D.
    paired with 1./2./3./4.) so Match tables stay in `tables[]` and never steal `options[]`.
    """
    if len(rows) < 3:
        return []
    if _is_match_column_table(rows):
        return []

    opt_row_re = re.compile(r"^\(?([a-dA-D])\)?\.?(?:\s+(.*))?$")
    header_cell_re = re.compile(
        r"^(?:[A-E]|I{1,3}|IV|Column[\s\-]*[I1-4A-D]+|List[\s\-]*[I1-4A-D]+|"
        r"Options?|Choices?|Parts?|Labels?|Features?|Structures?|Functions?|Class|Phylum)$",
        re.IGNORECASE,
    )
    option_rows: List[Tuple[str, List[str]]] = []
    header_cells: List[str] = []

    for r_idx, cells in enumerate(rows):
        if not cells:
            continue
        first = cells[0].strip()

        # Detect column-header row at row 0 (e.g. ['A', 'B', 'C', 'D'] or ['Column-I', 'Column-II', 'Column-III'])
        if r_idx == 0 and not option_rows and len(cells) >= 2:
            all_header_like = all(header_cell_re.match(c.strip()) for c in cells if c.strip())
            next_starts_with_opt_a = (
                len(rows) >= 2
                and bool(rows[1])
                and rows[1][0].strip().lower() in {"a", "a.", "(a)", "a)"}
            )
            if all_header_like and (
                first not in {"a.", "(a)", "a)"} or next_starts_with_opt_a
            ):
                header_cells = [c.strip() for c in cells if c.strip()]
                continue

        m = opt_row_re.match(first)
        if m and m.group(1).lower() in {"a", "b", "c", "d"} and (
            first.lower() in {"a", "b", "c", "d", "a.", "b.", "c.", "d.", "(a)", "(b)", "(c)", "(d)"}
            or first.startswith(("a.", "b.", "c.", "d.", "(a)", "(b)", "(c)", "(d)"))
        ):
            lbl = m.group(1).upper()
            rest_first = (m.group(2) or "").strip()
            vals = ([rest_first] if rest_first else []) + cells[1:]
            option_rows.append((lbl, vals))
        elif r_idx == 0 and not option_rows:
            # First row before option rows is column headers (e.g., ['Column-I', 'Column-II'])
            header_cells = [c.strip() for c in cells if c.strip()]

    # Require at least 3 distinct option rows (a, b, c, [d]) to classify as a tabular option grid
    unique_lbls = {lbl for lbl, _ in option_rows}
    if len(option_rows) < 3 or len(unique_lbls) < 3:
        return []

    parsed: List[ExtractedOptionDraft] = []
    for lbl, vals in option_rows:
        if header_cells and len(header_cells) == len(vals):
            formatted = ", ".join(f"{h}: {v}" for h, v in zip(header_cells, vals))
        elif header_cells and len(header_cells) == len(vals) + 1:
            # Header included an empty/label column header at index 0
            formatted = ", ".join(f"{h}: {v}" for h, v in zip(header_cells[1:], vals))
        else:
            formatted = " | ".join(vals)
        parsed.append(ExtractedOptionDraft(label=lbl, text=_clean_text(formatted), figure_ids=[]))
    return parsed


def _is_match_column_table(rows: List[List[str]]) -> bool:
    """Detect Match-the-Column / List-I vs List-II tables inside a [FIG_x] box."""
    if len(rows) < 2:
        return False
    joined = "\n".join(" | ".join(r) for r in rows)
    if MATCH_TABLE_CUE_RE.search(joined):
        return True
    # Also detect 2-column A/B/C/D paired with 1/2/3/4 or i/ii/iii/iv
    has_alpha = bool(re.search(r"(?:^|\|\s*)A\.", joined)) and bool(re.search(r"(?:^|\|\s*)B\.", joined))
    has_num = bool(re.search(r"(?:^|\|\s*)(?:1|I|i)\.", joined)) and bool(re.search(r"(?:^|\|\s*)(?:2|II|ii)\.", joined))
    return has_alpha and has_num


def _serialize_table_rows(rows: List[List[str]]) -> str:
    return "\n".join(" | ".join(cells) for cells in rows if cells)


def parse_answer_key_cells(
    rows: List[List[str]],
    chapter: Optional[str] = None,
    exercise_block: str = "main_practice",
    section: Optional[str] = None,
    source_page: Optional[int] = None,
) -> Tuple[List[AnswerKeyEntry], bool]:
    """Extract (question_number -> answer) pairs from visually isolated table grid cells.

    Supports both:
      - Alternating Q-row / Answer-row grids (Row 0: '1','2','3'...; Row 1: '(d)','(b)','(a)'...)
      - Adjacent-column / pair-in-cell grids (['1.', '(d)', '8.', '(a)'] or ['1. (d)', '8. (a)'])

    Returns:
        (entries, looks_scrunched) where `looks_scrunched=True` signals merged/shifted cells
        that should trigger a targeted VLM crop re-read when a vision model is available.
    """
    entries: List[AnswerKeyEntry] = []
    looks_scrunched = False
    if not rows:
        return entries, looks_scrunched

    cleaned_rows = [
        [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        for row in rows
        if any((c or "").strip() for c in row)
    ]
    if not cleaned_rows:
        return entries, looks_scrunched

    def _is_qnum_row(r: List[str]) -> bool:
        non_empty = [c for c in r if c]
        if len(non_empty) < 2:
            return False
        hits = sum(1 for c in non_empty if GRID_QNUM_TOKEN_RE.match(c))
        return hits >= max(2, int(len(non_empty) * 0.65))

    def _is_ans_row(r: List[str]) -> bool:
        non_empty = [c for c in r if c]
        if len(non_empty) < 2:
            return False
        hits = sum(1 for c in non_empty if GRID_ANS_TOKEN_RE.match(c))
        return hits >= max(2, int(len(non_empty) * 0.65))

    seen_qnums: set[str] = set()
    r_idx = 0
    while r_idx < len(cleaned_rows):
        row = cleaned_rows[r_idx]
        # Pattern 1: Alternating Q-number row followed immediately by Answer row
        if (
            r_idx + 1 < len(cleaned_rows)
            and _is_qnum_row(row)
            and _is_ans_row(cleaned_rows[r_idx + 1])
        ):
            ans_row = cleaned_rows[r_idx + 1]
            for c_idx in range(min(len(row), len(ans_row))):
                qm = GRID_QNUM_TOKEN_RE.match(row[c_idx])
                am = GRID_ANS_TOKEN_RE.match(ans_row[c_idx])
                if qm and am:
                    qnum = qm.group(1)
                    if int(qnum) > 250:
                        looks_scrunched = True
                        continue
                    seen_qnums.add(qnum)
                    entries.append(
                        AnswerKeyEntry(
                            chapter=chapter,
                            exercise_block=exercise_block,
                            section=section,
                            question_number=qnum,
                            correct_option=_normalize_key_answer_value(am.group(1)),
                            solution_text=None,
                            source_page=source_page,
                            source_type="answer_key_table",
                        )
                    )
                elif row[c_idx] and not qm and re.search(r"\d{3,}", row[c_idx]):
                    looks_scrunched = True
            r_idx += 2
            continue

        # Pattern 2: Horizontal pair-in-cell or adjacent [qnum, ans] cells on same row
        c_idx = 0
        while c_idx < len(row):
            cell = row[c_idx]
            if not cell:
                c_idx += 1
                continue

            # Detect scrunched multi-pair cell like "8 (a) 9 (c)" or "89 (a)"
            multi_hits = list(COMPACT_ANSWER_CELL_RE.finditer(cell))
            if len(multi_hits) >= 2:
                for mh in multi_hits:
                    qnum = mh.group(1)
                    if int(qnum) > 250:
                        looks_scrunched = True
                        continue
                    seen_qnums.add(qnum)
                    entries.append(
                        AnswerKeyEntry(
                            chapter=chapter,
                            exercise_block=exercise_block,
                            section=section,
                            question_number=qnum,
                            correct_option=_normalize_key_answer_value(mh.group(2)),
                            solution_text=None,
                            source_page=source_page,
                            source_type="answer_key_table",
                        )
                    )
                c_idx += 1
                continue

            m_comb = GRID_COMBINED_CELL_RE.match(cell)
            if m_comb:
                qnum = m_comb.group(1)
                raw_ans = m_comb.group(2) or m_comb.group(3) or ""
                if int(qnum) > 250:
                    looks_scrunched = True
                else:
                    seen_qnums.add(qnum)
                    entries.append(
                        AnswerKeyEntry(
                            chapter=chapter,
                            exercise_block=exercise_block,
                            section=section,
                            question_number=qnum,
                            correct_option=_normalize_key_answer_value(raw_ans),
                            solution_text=None,
                            source_page=source_page,
                            source_type="answer_key_table",
                        )
                    )
                c_idx += 1
                continue

            m_q = GRID_QNUM_TOKEN_RE.match(cell)
            if m_q and c_idx + 1 < len(row):
                m_a = GRID_ANS_TOKEN_RE.match(row[c_idx + 1])
                if m_a:
                    qnum = m_q.group(1)
                    if int(qnum) > 250:
                        looks_scrunched = True
                    else:
                        seen_qnums.add(qnum)
                        entries.append(
                            AnswerKeyEntry(
                                chapter=chapter,
                                exercise_block=exercise_block,
                                section=section,
                                question_number=qnum,
                                correct_option=_normalize_key_answer_value(m_a.group(1)),
                                solution_text=None,
                                source_page=source_page,
                                source_type="answer_key_table",
                            )
                        )
                    c_idx += 2
                    continue
            if re.search(r"\b\d{4,}\b", cell) or re.search(r"\d+\s*/\s*\d+", cell):
                looks_scrunched = True
            c_idx += 1
        r_idx += 1

    # Sanity check: detect scrunched merged question numbers (e.g. '89' when 8 & 9 are missing)
    int_nums = sorted({int(e.question_number) for e in entries if e.question_number.isdigit()})
    if len(int_nums) >= 4:
        max_n = int_nums[-1]
        if max_n > max(120, len(int_nums) * 3):
            looks_scrunched = True
    return entries, looks_scrunched


def parse_answer_key_word_boxes(
    word_boxes: List[Tuple[float, float, float, float, str]],
    chapter: Optional[str] = None,
    exercise_block: str = "main_practice",
    section: Optional[str] = None,
    source_page: Optional[int] = None,
    row_tol_px: float = 12.0,
) -> Tuple[List[AnswerKeyEntry], bool]:
    """Coordinate-aware parser for borderless multi-column Answer Key grids.

    Uses individual word bounding boxes (x1, y1, x2, y2, text) rather than flat text
    concatenation so adjacent columns (e.g., Q8 and Q9) never merge or shift answers.
    """
    if not word_boxes:
        return [], False

    # Group tokens into visual rows by vertical midpoint
    sorted_words = sorted(word_boxes, key=lambda w: (round((w[1] + w[3]) / 2.0, 1), round(w[0], 1)))
    visual_rows: List[List[Tuple[float, float, float, float, str]]] = []
    for wb in sorted_words:
        cy = (wb[1] + wb[3]) / 2.0
        placed = False
        for row in visual_rows:
            row_cy = sum((t[1] + t[3]) / 2.0 for t in row) / len(row)
            if abs(cy - row_cy) <= row_tol_px:
                row.append(wb)
                placed = True
                break
        if not placed:
            visual_rows.append([wb])

    for row in visual_rows:
        row.sort(key=lambda t: t[0])

    entries: List[AnswerKeyEntry] = []
    looks_scrunched = False
    r_idx = 0
    while r_idx < len(visual_rows):
        row = visual_rows[r_idx]
        q_tokens = [t for t in row if GRID_QNUM_TOKEN_RE.match(t[4].strip())]
        a_tokens = [t for t in row if GRID_ANS_TOKEN_RE.match(t[4].strip())]

        # Case A: Alternating Q-row followed by Answer-row (pair by nearest horizontal x-center!)
        if (
            r_idx + 1 < len(visual_rows)
            and len(q_tokens) >= 2
            and len(a_tokens) == 0
        ):
            next_row = visual_rows[r_idx + 1]
            next_ans = [t for t in next_row if GRID_ANS_TOKEN_RE.match(t[4].strip())]
            if len(next_ans) >= 2:
                # Detect scrunched horizontal Q-row (e.g. '8' and '9' merged into '89' right before '10')
                q_row_ints = [
                    int(GRID_QNUM_TOKEN_RE.match(qt[4].strip()).group(1))
                    for qt in q_tokens
                    if GRID_QNUM_TOKEN_RE.match(qt[4].strip())
                ]
                for qi in range(len(q_row_ints) - 1):
                    if q_row_ints[qi] >= q_row_ints[qi + 1]:
                        looks_scrunched = True
                        break
                used_ans: set[int] = set()
                # Estimate typical horizontal pitch between adjacent question columns
                q_xs = sorted((t[0] + t[2]) / 2.0 for t in q_tokens)
                pitches = [q_xs[i + 1] - q_xs[i] for i in range(len(q_xs) - 1) if q_xs[i + 1] - q_xs[i] > 4]
                max_dx = (min(pitches) * 0.65) if pitches else 80.0
                for qt in q_tokens:
                    q_cx = (qt[0] + qt[2]) / 2.0
                    best_i = -1
                    best_dx = max_dx
                    for ai, at in enumerate(next_ans):
                        if ai in used_ans:
                            continue
                        dx = abs(((at[0] + at[2]) / 2.0) - q_cx)
                        if dx <= best_dx:
                            best_dx = dx
                            best_i = ai
                    if best_i >= 0:
                        used_ans.add(best_i)
                        qm = GRID_QNUM_TOKEN_RE.match(qt[4].strip())
                        am = GRID_ANS_TOKEN_RE.match(next_ans[best_i][4].strip())
                        if qm and am:
                            qnum = qm.group(1)
                            if int(qnum) > 250:
                                looks_scrunched = True
                            else:
                                entries.append(
                                    AnswerKeyEntry(
                                        chapter=chapter,
                                        exercise_block=exercise_block,
                                        section=section,
                                        question_number=qnum,
                                        correct_option=_normalize_key_answer_value(am.group(1)),
                                        solution_text=None,
                                        source_page=source_page,
                                        source_type="answer_key_table",
                                    )
                                )
                    else:
                        looks_scrunched = True
                r_idx += 2
                continue

        # Case B: Horizontal pairs on the same visual row ("1. (d)   8. (a)   15. (c)")
        i = 0
        while i < len(row):
            tok = row[i][4].strip()
            m_comb = GRID_COMBINED_CELL_RE.match(tok)
            if m_comb:
                qnum = m_comb.group(1)
                raw_ans = m_comb.group(2) or m_comb.group(3) or ""
                if int(qnum) > 250:
                    looks_scrunched = True
                else:
                    entries.append(
                        AnswerKeyEntry(
                            chapter=chapter,
                            exercise_block=exercise_block,
                            section=section,
                            question_number=qnum,
                            correct_option=_normalize_key_answer_value(raw_ans),
                            solution_text=None,
                            source_page=source_page,
                            source_type="answer_key_table",
                        )
                    )
                i += 1
                continue

            m_q = GRID_QNUM_TOKEN_RE.match(tok)
            if m_q and i + 1 < len(row):
                next_tok = row[i + 1][4].strip()
                m_a = GRID_ANS_TOKEN_RE.match(next_tok)
                if m_a:
                    qnum = m_q.group(1)
                    if int(qnum) > 250:
                        looks_scrunched = True
                    else:
                        entries.append(
                            AnswerKeyEntry(
                                chapter=chapter,
                                exercise_block=exercise_block,
                                section=section,
                                question_number=qnum,
                                correct_option=_normalize_key_answer_value(m_a.group(1)),
                                solution_text=None,
                                source_page=source_page,
                                source_type="answer_key_table",
                            )
                        )
                    i += 2
                    continue
            if re.match(r"^\d{3,}$", tok) or "/" in tok:
                looks_scrunched = True
            i += 1
        r_idx += 1

    # Detect scrunched/missing numbers (e.g. 8/9 merged into 89)
    int_nums = sorted({int(e.question_number) for e in entries if e.question_number.isdigit()})
    if len(int_nums) >= 4 and int_nums[-1] > max(120, len(int_nums) * 3):
        looks_scrunched = True
    return entries, looks_scrunched


def _extract_answer_key_grid_in_bbox(
    page: Any,
    bbox_px: List[float],
    scale_x: float,
    scale_y: float,
    chapter: Optional[str],
    exercise_block: str,
    section: Optional[str],
    source_page: int,
) -> Tuple[List[AnswerKeyEntry], bool]:
    """Extract an Answer Key grid from a bounding box using PyMuPDF cell/word coordinates."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    clip = fitz.Rect(
        bbox_px[0] / max(1e-6, scale_x),
        bbox_px[1] / max(1e-6, scale_y),
        bbox_px[2] / max(1e-6, scale_x),
        bbox_px[3] / max(1e-6, scale_y),
    )

    # 1. Try visual ruled-cell detection via PyMuPDF find_tables() first
    try:
        finder = page.find_tables(clip=clip)
        if finder and getattr(finder, "tables", None):
            all_entries: List[AnswerKeyEntry] = []
            any_scrunched = False
            for tbl in finder.tables:
                rows = tbl.extract() or []
                ents, scr = parse_answer_key_cells(
                    rows=rows,
                    chapter=chapter,
                    exercise_block=exercise_block,
                    section=section,
                    source_page=source_page,
                )
                all_entries.extend(ents)
                any_scrunched = any_scrunched or scr
            if len(all_entries) >= 2:
                return all_entries, any_scrunched
    except Exception:  # noqa: BLE001
        pass

    # 2. Fallback to positioned word-box clustering strictly inside the Answer Key bbox
    try:
        raw_words = page.get_text("words", clip=clip) or []
        word_boxes = [
            (w[0] * scale_x, w[1] * scale_y, w[2] * scale_x, w[3] * scale_y, str(w[4]))
            for w in raw_words
            if len(w) >= 5 and str(w[4]).strip()
        ]
        return parse_answer_key_word_boxes(
            word_boxes=word_boxes,
            chapter=chapter,
            exercise_block=exercise_block,
            section=section,
            source_page=source_page,
        )
    except Exception:  # noqa: BLE001
        return [], True


def _extract_ordered_lines(
    page: Any,
    layout: PageLayoutResult,
) -> Tuple[List[_LayoutLine], List[List[float]]]:
    """Extract strict two-column ordered text lines, visual [FIG_x] markers, and Answer Key table bboxes.

    - On two-column pages, orders blocks strictly Left Column (top-to-bottom) -> Right Column
      (top-to-bottom) within each full-width horizontal band so adjacent columns never bleed and
      bottom-left -> top-right questions stitch cleanly.
    - Preserves Match-the-Column / List-I vs List-II table text onto its [FIG_x] entry.
    - Parses Tabular Option Grids into structured `tabular_options` on the [FIG_x] entry.
    - Returns detected Answer Key table bounding boxes separately for coordinate-based extraction.
    """
    img_w, img_h = float(layout.width), float(layout.height)
    page_rect = page.rect
    scale_x = img_w / max(1.0, float(page_rect.width))
    scale_y = img_h / max(1.0, float(page_rect.height))

    raw_text_lines: List[_LayoutLine] = []
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(s.get("text", "") for s in spans)
            cleaned = _clean_text(line_text)
            if not cleaned:
                continue
            bx1, by1, bx2, by2 = line["bbox"]
            px1, py1, px2, py2 = bx1 * scale_x, by1 * scale_y, bx2 * scale_x, by2 * scale_y
            bbox = [px1, py1, px2, py2]

            # Filter top/bottom running page headers & footers
            if (py2 <= img_h * 0.085 or py1 >= img_h * 0.915) and (
                len(cleaned) <= 45 or HEADER_NOISE_RE.match(cleaned)
            ):
                if cleaned.upper() in {"PW"} or HEADER_NOISE_RE.match(cleaned):
                    continue
            if cleaned.strip() == "PW" and py2 <= img_h * 0.10:
                continue

            max_sz = max((float(s.get("size", 10.0)) for s in spans), default=10.0)
            is_bold = any(
                (int(s.get("flags", 0)) & 16) != 0 or "bold" in str(s.get("font", "")).lower()
                for s in spans
            )
            raw_text_lines.append(
                _LayoutLine(
                    col=0,
                    bbox_px=bbox,
                    text=cleaned,
                    raw_text=line_text,
                    font_size=max_sz,
                    is_bold=is_bold,
                    is_figure=False,
                    fig_id=None,
                )
            )

    banner_fig_ids: set[str] = set()
    answer_table_fig_ids: set[str] = set()
    answer_table_bboxes: List[List[float]] = []
    match_table_by_fig: Dict[str, str] = {}
    tabular_opts_by_fig: Dict[str, List[ExtractedOptionDraft]] = {}

    for reg in layout.regions:
        fb = reg.bbox_px
        inside = [ln for ln in raw_text_lines if _is_inside_any_figure(ln.bbox_px, [fb])]
        if not inside:
            continue

        # 1. Decorative heading banner (e.g. box drawn around "Fact Based Questions" or "NCERT Fill-up")
        if (
            len(inside) <= 2
            and (fb[3] - fb[1]) <= 145
            and any(
                _is_primary_question_heading(ln)
                or _is_sub_question_heading(ln)
                or _is_answer_heading(ln)
                or _is_excluded_theory_box_heading(ln)
                for ln in inside
            )
        ):
            banner_fig_ids.add(reg.fig_id)
            continue

        # 2. Compact / alternating tabular Answer Key grid ("1. (d) 2. (b) ..." or Q-row / Ans-row)
        compact_hits = sum(len(COMPACT_ANSWER_CELL_RE.findall(ln.text)) for ln in inside)
        rows = _group_spans_into_table_rows(inside)
        grid_entries_probe, _ = parse_answer_key_cells(rows)
        if (reg.label == "table" and (compact_hits >= 3 or len(grid_entries_probe) >= 3)) or (
            compact_hits >= 5
        ):
            answer_table_fig_ids.add(reg.fig_id)
            answer_table_bboxes.append(list(fb))
            continue

        # 3. Match-the-Column / List-I vs List-II table -> MUST be checked BEFORE tabular options!
        if _is_match_column_table(rows):
            match_table_by_fig[reg.fig_id] = _serialize_table_rows(rows)
            continue

        # 4. Tabular Option Grid (rows a, b, c, d under column headers A | B | C | D)
        tab_opts = _try_parse_tabular_options(rows)
        if tab_opts:
            tabular_opts_by_fig[reg.fig_id] = tab_opts
            continue

    blocking_fig_boxes = [
        list(reg.bbox_px)
        for reg in layout.regions
        if reg.fig_id not in banner_fig_ids
    ]

    raw_items: List[_LayoutLine] = []
    for ln in raw_text_lines:
        is_heading_line = (
            _is_primary_question_heading(ln)
            or _is_sub_question_heading(ln)
            or _is_answer_heading(ln)
            or _is_excluded_theory_box_heading(ln)
        )
        if not is_heading_line and _is_inside_any_figure(ln.bbox_px, blocking_fig_boxes):
            continue
        raw_items.append(ln)

    for reg in layout.regions:
        if reg.fig_id in banner_fig_ids or reg.fig_id in answer_table_fig_ids:
            continue
        raw_items.append(
            _LayoutLine(
                col=0,
                bbox_px=list(reg.bbox_px),
                text=f"[{reg.fig_id}]",
                raw_text=f"[{reg.fig_id}]",
                is_figure=True,
                fig_id=reg.fig_id,
                table_text=match_table_by_fig.get(reg.fig_id),
                tabular_options=tabular_opts_by_fig.get(reg.fig_id, []),
            )
        )

    # Also add lightweight marker lines for Answer Key table boxes so they stay in reading order
    for tb_idx, tb in enumerate(answer_table_bboxes):
        raw_items.append(
            _LayoutLine(
                col=0,
                bbox_px=list(tb),
                text=f"__ANSWER_KEY_GRID_{tb_idx}__",
                raw_text=f"__ANSWER_KEY_GRID_{tb_idx}__",
                is_figure=False,
                fig_id=None,
            )
        )

    if not raw_items:
        return [], answer_table_bboxes

    mid_x = img_w / 2.0
    margin = img_w * 0.04
    left_cnt = sum(
        1
        for it in raw_items
        if not it.is_figure
        and not it.text.startswith("__ANSWER_KEY_GRID_")
        and it.bbox_px[2] <= mid_x + margin
        and (it.bbox_px[2] - it.bbox_px[0]) < img_w * 0.60
    )
    right_cnt = sum(
        1
        for it in raw_items
        if not it.is_figure
        and not it.text.startswith("__ANSWER_KEY_GRID_")
        and it.bbox_px[0] >= mid_x - margin
        and (it.bbox_px[2] - it.bbox_px[0]) < img_w * 0.60
    )
    is_two_col = left_cnt >= 3 and right_cnt >= 3

    ordered: List[_LayoutLine] = []
    if is_two_col:
        splitters: List[_LayoutLine] = []
        col_items: List[_LayoutLine] = []
        for it in raw_items:
            w = it.bbox_px[2] - it.bbox_px[0]
            spans_center = it.bbox_px[0] < (mid_x - img_w * 0.06) and it.bbox_px[2] > (mid_x + img_w * 0.06)
            is_wide_heading = (
                not it.is_figure
                and spans_center
                and (
                    _is_primary_question_heading(it)
                    or _is_sub_question_heading(it)
                    or _is_answer_heading(it)
                    or _is_excluded_theory_box_heading(it)
                )
            )
            is_wide_grid = it.text.startswith("__ANSWER_KEY_GRID_") and spans_center
            if is_wide_heading or is_wide_grid or (it.is_figure and w >= img_w * 0.68 and spans_center):
                it.col = -1
                splitters.append(it)
            else:
                col_items.append(it)

        splitters.sort(key=lambda x: round(x.bbox_px[1], 1))
        band_y_prev = -1.0
        for sp in splitters:
            sp_top = sp.bbox_px[1]
            band_items = [
                it for it in col_items
                if band_y_prev <= ((it.bbox_px[1] + it.bbox_px[3]) / 2.0) < sp_top
            ]
            left_b = [it for it in band_items if ((it.bbox_px[0] + it.bbox_px[2]) / 2.0) < mid_x]
            right_b = [it for it in band_items if ((it.bbox_px[0] + it.bbox_px[2]) / 2.0) >= mid_x]
            for it in left_b:
                it.col = 0
            for it in right_b:
                it.col = 1
            left_b.sort(key=lambda x: (round(x.bbox_px[1], 1), round(x.bbox_px[0], 1)))
            right_b.sort(key=lambda x: (round(x.bbox_px[1], 1), round(x.bbox_px[0], 1)))
            ordered.extend(left_b)
            ordered.extend(right_b)
            ordered.append(sp)
            band_y_prev = sp_top

        tail_items = [
            it for it in col_items
            if ((it.bbox_px[1] + it.bbox_px[3]) / 2.0) >= band_y_prev
        ]
        left_t = [it for it in tail_items if ((it.bbox_px[0] + it.bbox_px[2]) / 2.0) < mid_x]
        right_t = [it for it in tail_items if ((it.bbox_px[0] + it.bbox_px[2]) / 2.0) >= mid_x]
        for it in left_t:
            it.col = 0
        for it in right_t:
            it.col = 1
        left_t.sort(key=lambda x: (round(x.bbox_px[1], 1), round(x.bbox_px[0], 1)))
        right_t.sort(key=lambda x: (round(x.bbox_px[1], 1), round(x.bbox_px[0], 1)))
        ordered.extend(left_t)
        ordered.extend(right_t)
    else:
        raw_items.sort(key=lambda x: (round(x.bbox_px[1], 1), round(x.bbox_px[0], 1)))
        ordered.extend(raw_items)

    return ordered, answer_table_bboxes


def _find_option_markers(
    txt: str,
    already_in_options: bool,
    is_continuation: bool,
) -> List[Tuple[int, int, str]]:
    """Find option markers in a line, supporting missing punctuation & misprinted labels.

    Returns list of (start_idx, end_idx, normalized_label 'A'|'B'|'C'|'D').
    """
    hits: List[Tuple[int, int, str]] = []
    seen_starts: set[int] = set()

    # Pre-compiled guard for inline cross-references like "Both (a) and (b)", "Only (a) and (c)",
    # or biochemical pathways "(A) → (B) → (C)" that must NEVER split an option!
    inline_ref_before_re = re.compile(
        r"(?:\b(?:both|neither|either|and|or|nor|only|except|all|none|options?|statements?|"
        r"from|than|with|to|of|between|in)\s*,?\s*$|[→⇌\-]>\s*$)",
        re.IGNORECASE,
    )
    pathway_after_re = re.compile(r"^\s*(?:[→⇌]|->)")

    for m in OPTION_TOKEN_RE.finditer(txt):
        raw_lbl = next((g for g in m.groups() if g is not None), "")
        norm_lbl = {"1": "A", "2": "B", "3": "C", "4": "D"}.get(raw_lbl.upper(), raw_lbl.upper())
        if norm_lbl in {"A", "B", "C", "D"}:
            # Never split inside "Both (a) and (b)", "Only (a) and (c)", or "(A) → (B) → (C)"
            if m.start() > 0 and inline_ref_before_re.search(txt[: m.start()]):
                continue
            if pathway_after_re.match(txt[m.end() :]):
                continue
            # Avoid false match on mid-sentence "a." unless at start-of-line or preceded by punctuation/options
            if m.start() > 0 and norm_lbl == "A" and not already_in_options and not is_continuation:
                prev_ch = txt[m.start() - 1]
                if prev_ch not in {" ", "\t", ")", ".", "?", ":"}:
                    continue
            hits.append((m.start(), m.end(), norm_lbl))
            seen_starts.add(m.start())

    # Resilient rule: allow missing punctuation after option letter at start of line
    # e.g., "b Phylum..." when already inside options (or continuation)
    if (already_in_options or is_continuation) and 0 not in seen_starts:
        m_sol = UNPUNCTUATED_SOL_OPTION_RE.match(txt)
        if m_sol:
            norm_lbl = m_sol.group(1).upper()
            # Guard against English article "a " at start of line unless no options yet & looks like option
            if norm_lbl in {"B", "C", "D"}:
                hits.append((m_sol.start(), m_sol.end(), norm_lbl))
                seen_starts.add(0)

    if already_in_options or hits:
        for m_in in UNPUNCTUATED_INLINE_OPTION_RE.finditer(txt):
            if m_in.start() not in seen_starts:
                norm_lbl = m_in.group(1).upper()
                if norm_lbl in {"B", "C", "D"}:
                    hits.append((m_in.start(), m_in.end(), norm_lbl))
                    seen_starts.add(m_in.start())

    hits.sort(key=lambda x: x[0])
    return hits


def _parse_single_subcol_options(lines: List[_LayoutLine]) -> List[ExtractedOptionDraft]:
    """Parse options sequentially within a single vertical sub-column (preserving multi-line wraps)."""
    opts: List[ExtractedOptionDraft] = []
    cur: Optional[ExtractedOptionDraft] = None
    for ln in lines:
        txt = ln.text.strip()
        if not txt:
            continue
        markers = _find_option_markers(txt, already_in_options=True, is_continuation=True)
        if not markers:
            if cur is not None:
                cur.text = f"{cur.text} {txt}".strip()
            continue
        prefix = txt[: markers[0][0]].strip()
        if prefix and cur is not None:
            cur.text = f"{cur.text} {prefix}".strip()
        for idx, (st, en, lbl) in enumerate(markers):
            seg_end = markers[idx + 1][0] if idx + 1 < len(markers) else len(txt)
            seg_text = txt[en:seg_end].strip()
            opt_obj = ExtractedOptionDraft(label=lbl, text=seg_text, figure_ids=[])
            opts.append(opt_obj)
            cur = opt_obj
    return opts


def _try_parse_2x2_option_grid(opt_lines: List[_LayoutLine]) -> Optional[List[ExtractedOptionDraft]]:
    """Parse 2x2 option grids within a column (both 'a|b / c|d' and 'a|c / b|d', including wraps).

    Splits the option zone into left sub-column (top-to-bottom) and right sub-column (top-to-bottom)
    whenever option markers sit in two distinct horizontal x-clusters with overlapping y-ranges,
    then sorts canonical {A, B, C, D} options into A, B, C, D order.
    """
    text_lines = [ln for ln in opt_lines if not ln.is_figure and ln.text.strip()]
    if len(text_lines) < 4:
        return None
    # Only apply within a single column (do not split options spanning left->right page columns)
    if len({ln.col for ln in text_lines}) > 1:
        return None

    # Find lines that begin at x1 with a single option marker (2x2 positioned lines)
    marker_lines: List[Tuple[float, _LayoutLine]] = []
    for ln in text_lines:
        ms = _find_option_markers(ln.text.strip(), already_in_options=True, is_continuation=True)
        if ms and ms[0][0] == 0:
            marker_lines.append((ln.bbox_px[0], ln))
    if len(marker_lines) < 4:
        return None

    xs = sorted(x for x, _ in marker_lines)
    # Find largest horizontal gap separating left sub-column option starts from right sub-column starts
    best_gap = 0.0
    split_idx = -1
    for i in range(len(xs) - 1):
        gap = xs[i + 1] - xs[i]
        if gap > best_gap:
            best_gap = gap
            split_idx = i
    if best_gap < 40.0 or split_idx < 1 or (len(xs) - 1 - split_idx) < 2:
        return None

    sub_split_x = xs[split_idx + 1] - min(15.0, best_gap * 0.25)
    left_lines = [ln for ln in text_lines if ln.bbox_px[0] < sub_split_x]
    right_lines = [ln for ln in text_lines if ln.bbox_px[0] >= sub_split_x]
    if len(left_lines) < 2 or len(right_lines) < 2:
        return None

    # Confirm vertical overlap between left and right sub-columns (true 2x2 grid, not stacked text)
    left_y = (min(l.bbox_px[1] for l in left_lines), max(l.bbox_px[3] for l in left_lines))
    right_y = (min(l.bbox_px[1] for l in right_lines), max(l.bbox_px[3] for l in right_lines))
    if min(left_y[1], right_y[1]) <= max(left_y[0], right_y[0]):
        return None

    left_lines.sort(key=lambda l: (round(l.bbox_px[1], 1), round(l.bbox_px[0], 1)))
    right_lines.sort(key=lambda l: (round(l.bbox_px[1], 1), round(l.bbox_px[0], 1)))

    combined = _parse_single_subcol_options(left_lines) + _parse_single_subcol_options(right_lines)
    if len(combined) == 4 and {o.label for o in combined} == {"A", "B", "C", "D"}:
        order_rank = {"A": 0, "B": 1, "C": 2, "D": 3}
        combined.sort(key=lambda o: order_rank[o.label])
        return combined
    return None


def _split_stem_and_options(
    lines: List[_LayoutLine],
    is_continuation: bool = False,
) -> Tuple[str, List[str], List[ExtractedOptionDraft], List[str], List[str]]:
    """Split collected question lines into (stem, tables, options, stem_figs, notes).

    Handles:
    - Match-the-Column tables preserved in `tables`
    - Tabular option grids reconstructed directly into `options`
    - 2x2 option grids within a column (both 'a|b / c|d' and 'a|c / b|d', including wrapped lines)
    - Bare '.' marker in position 3 between 'b.' and 'd.' auto-recovered as Option C + flagged
    - Image-only options mapped to `options[i].figure_ids`
    - Misprinted/out-of-order labels (e.g., a, c, d, d) preserved with `malformed_option_labels` note
    """
    stem_chunks: List[str] = []
    tables: List[str] = []
    stem_figs: List[str] = []
    options: List[ExtractedOptionDraft] = []
    notes: List[str] = []
    current_opt: Optional[ExtractedOptionDraft] = None

    # Pre-check if the option zone forms a 2x2 multi-line sub-column grid within a single column
    first_opt_line_idx: Optional[int] = None
    for idx_l, ln in enumerate(lines):
        if ln.is_figure:
            continue
        ms = _find_option_markers(ln.text.strip(), already_in_options=False, is_continuation=is_continuation)
        if ms and (ms[0][2] == "A" or is_continuation):
            first_opt_line_idx = idx_l
            break

    grid_2x2_opts: Optional[List[ExtractedOptionDraft]] = None
    if first_opt_line_idx is not None:
        # Only attempt 2x2 grid parsing if no figures sit inside the option zone
        opt_slice = lines[first_opt_line_idx:]
        if not any(ln.is_figure for ln in opt_slice):
            grid_2x2_opts = _try_parse_2x2_option_grid(opt_slice)

    if grid_2x2_opts is not None and first_opt_line_idx is not None:
        for ln in lines[:first_opt_line_idx]:
            if ln.is_figure and ln.fig_id:
                if ln.table_text:
                    tables.append(ln.table_text)
                stem_figs.append(ln.fig_id)
            elif ln.text.strip():
                stem_chunks.append(ln.text.strip())
        options = grid_2x2_opts
    else:
        for line_i, ln in enumerate(lines):
            if ln.is_figure and ln.fig_id:
                # 1. Tabular option grid detected inside this box -> populate options directly!
                if ln.tabular_options and not options:
                    options.extend(o.model_copy(deep=True) for o in ln.tabular_options)
                    current_opt = options[-1]
                    stem_figs.append(ln.fig_id)
                    continue

                # 2. Match-the-Column / List-I vs List-II table -> preserve serialized text!
                if ln.table_text:
                    tables.append(ln.table_text)
                    stem_figs.append(ln.fig_id)
                    continue

                # 3. Image-only option crop following an empty option marker
                if current_opt is not None and not current_opt.text.strip():
                    current_opt.figure_ids.append(ln.fig_id)
                else:
                    stem_figs.append(ln.fig_id)
                continue

            txt = ln.text.strip()
            if not txt:
                continue

            markers = _find_option_markers(
                txt,
                already_in_options=bool(options),
                is_continuation=is_continuation,
            )

            # Patch #6: Recover bare punctuation '.' in position 3 between 'b.' and 'd.' as Option C
            has_future_d = any(
                (not fl.is_figure)
                and any(
                    lbl == "D"
                    for _, _, lbl in _find_option_markers(
                        fl.text.strip(), already_in_options=True, is_continuation=True
                    )
                )
                for fl in lines[line_i:]
            )
            if (
                len(options) == 2
                and options[-1].label == "B"
                and has_future_d
                and not any(lbl == "C" for _, _, lbl in markers)
            ):
                m_dot_sol = BARE_DOT_OPTION_SOL_RE.match(txt)
                if m_dot_sol and not any(st == 0 for st, _, _ in markers):
                    markers.append((m_dot_sol.start(), m_dot_sol.end(), "C"))
                    markers.sort(key=lambda x: x[0])
                    notes.append(
                        "recovered_missing_option_label: bare '.' between options B and D recovered as C"
                    )
                else:
                    raw_for_dot = ln.raw_text or txt
                    m_dot_in = BARE_DOT_OPTION_INLINE_RE.search(raw_for_dot)
                    if m_dot_in:
                        # Locate matching '. ' inside cleaned txt
                        after_snippet = _clean_text(raw_for_dot[m_dot_in.end() : m_dot_in.end() + 24])
                        dot_pos = txt.find(f". {after_snippet[:10]}") if after_snippet else -1
                        if dot_pos >= 0 and not any(st == dot_pos for st, _, _ in markers):
                            markers.append((dot_pos, dot_pos + 2, "C"))
                            markers.sort(key=lambda x: x[0])
                            notes.append(
                                "recovered_missing_option_label: bare '.' between options B and D recovered as C"
                            )

            # Filter markers so stem words aren't misread before options begin:
            filtered_markers: List[Tuple[int, int, str]] = []
            in_opts = bool(options)
            for st, en, lbl in markers:
                if not in_opts:
                    if lbl == "A" or is_continuation or (st == 0 and lbl in {"B", "C", "D"}):
                        filtered_markers.append((st, en, lbl))
                        in_opts = True
                else:
                    if len(options) + len(filtered_markers) < 5:
                        filtered_markers.append((st, en, lbl))

            if not filtered_markers:
                if current_opt is not None:
                    current_opt.text = f"{current_opt.text} {txt}".strip()
                else:
                    stem_chunks.append(txt)
                continue

            prefix = txt[: filtered_markers[0][0]].strip()
            if prefix:
                if current_opt is not None:
                    current_opt.text = f"{current_opt.text} {prefix}".strip()
                else:
                    stem_chunks.append(prefix)

            for idx, (st, en, lbl) in enumerate(filtered_markers):
                seg_end = filtered_markers[idx + 1][0] if idx + 1 < len(filtered_markers) else len(txt)
                seg_text = txt[en:seg_end].strip()
                opt_obj = ExtractedOptionDraft(label=lbl, text=seg_text, figure_ids=[])
                options.append(opt_obj)
                current_opt = opt_obj

    # Normalize inline column-major 2x2 grid order ['A', 'C', 'B', 'D'] -> ['A', 'B', 'C', 'D']
    if len(options) == 4 and [o.label for o in options] == ["A", "C", "B", "D"]:
        options = [options[0], options[2], options[1], options[3]]

    # Handle 4 image-only options (4 unattached stem_figs when options are empty and stem asks "which diagram/graph")
    if not options and len(stem_figs) == 4:
        combined_stem = " ".join(stem_chunks).lower()
        if any(k in combined_stem for k in ("which of the following", "which graph", "which diagram", "which figure", "identify the correct")):
            for lbl, fid in zip(("A", "B", "C", "D"), stem_figs):
                options.append(ExtractedOptionDraft(label=lbl, text="", figure_ids=[fid]))
            stem_figs = []

    # Check for misprinted / out-of-order / duplicate option labels (e.g. a, c, d, d)
    if len(options) >= 2 and not is_continuation:
        printed_labels = [o.label for o in options]
        expected = ["A", "B", "C", "D"][: len(options)]
        if printed_labels != expected:
            notes.append(f"malformed_option_labels: printed {printed_labels} (expected {expected})")

    stem_text = _clean_text("\n".join(stem_chunks))
    for opt in options:
        opt.text = _clean_text(opt.text)
    return stem_text, tables, options, stem_figs, notes


def _merge_bboxes_norm(lines: List[_LayoutLine], img_w: int, img_h: int) -> List[float]:
    if not lines:
        return [0.0, 0.0, 1000.0, 1000.0]
    x1 = min(ln.bbox_px[0] for ln in lines)
    y1 = min(ln.bbox_px[1] for ln in lines)
    x2 = max(ln.bbox_px[2] for ln in lines)
    y2 = max(ln.bbox_px[3] for ln in lines)
    return [
        round(1000.0 * x1 / max(1, img_w), 1),
        round(1000.0 * y1 / max(1, img_h), 1),
        round(1000.0 * x2 / max(1, img_w), 1),
        round(1000.0 * y2 / max(1, img_h), 1),
    ]


def parse_digital_page_locally(
    page: Any,
    layout: PageLayoutResult,
    active_section: Optional[str] = None,
    active_chapter: Optional[str] = None,
) -> Tuple[Optional[PageExtractionResponse], float]:
    """Deterministically parse a clean digital page into PageExtractionResponse.

    Enforces:
    - Strict exclusion of inline theory boxes ('NCERT Fill-up', 'Maximise Your Marks')
    - Strict two-column reading order (Left top-to-bottom -> Right top-to-bottom)
    - Coordinate/cell-based Answer Key grid parsing (never flat raw text concatenation)
    - Zero-option cross-page continuation capture at top of page N+1
    - Per-question dropped-symbol detection via uncollapsed raw spacing
    """
    if layout.is_scanned_likely or len(layout.embedded_text.strip()) < 60:
        return None, 0.0

    lines, answer_table_bboxes = _extract_ordered_lines(page, layout)
    if not lines:
        return None, 0.0

    page_rect = page.rect
    scale_x = float(layout.width) / max(1.0, float(page_rect.width))
    scale_y = float(layout.height) / max(1.0, float(page_rect.height))

    page_chapter = layout.detected_chapter or active_chapter
    text_lines = [
        ln for ln in lines
        if not ln.is_figure and not ln.text.startswith("__ANSWER_KEY_GRID_")
    ]

    has_primary_q_heading = any(_is_primary_question_heading(ln) for ln in text_lines)
    ans_heading_present = any(_is_answer_heading(ln) for ln in text_lines)
    ans_entry_hits = sum(1 for ln in text_lines if ANSWER_ENTRY_RE.match(ln.text))
    has_answer_grid = bool(answer_table_bboxes)

    inherited_question_mode = bool(
        active_section
        and not EXCLUDED_THEORY_BOX_HEADING_RE.match(active_section.strip())
        and (
            PRIMARY_QUESTION_HEADING_RE.match(active_section)
            or SUB_QUESTION_HEADING_RE.match(active_section)
        )
    )
    inherited_answer_mode = bool(
        active_section and ANSWER_SECTION_HEADING_RE.match(active_section.rstrip(":"))
    )

    # Reset inherited question mode when a brand-new chapter begins on a theory page
    chapter_changed = bool(
        layout.detected_chapter
        and active_chapter
        and layout.detected_chapter.lower() != active_chapter.lower()
    )
    if (
        chapter_changed
        and not has_primary_q_heading
        and not ans_heading_present
        and ans_entry_hits < 2
        and not has_answer_grid
    ):
        inherited_question_mode = False
        inherited_answer_mode = False

    # STRICT QUESTION-HEADING GATE (theory pages & standalone NCERT Fill-up pages exit here):
    if (
        not inherited_question_mode
        and not has_primary_q_heading
        and not ans_heading_present
        and ans_entry_hits < 2
        and not has_answer_grid
    ):
        return (
            PageExtractionResponse(
                page_type="theory_only",
                detected_chapter=page_chapter,
                detected_section_heading=None if chapter_changed else active_section,
                questions=[],
                answer_keys=[],
            ),
            0.96,
        )

    in_question_context = inherited_question_mode and not (
        inherited_answer_mode and not has_primary_q_heading
    )
    in_answer_context = inherited_answer_mode and not has_primary_q_heading
    in_excluded_theory_box = False
    can_continue_from_prev_page = inherited_question_mode and not in_answer_context

    first_ans_idx = next(
        (i for i, ln in enumerate(lines) if not ln.is_figure and ANSWER_ENTRY_RE.match(ln.text)),
        None,
    )
    first_q_head_idx = next(
        (i for i, ln in enumerate(lines) if not ln.is_figure and _is_primary_question_heading(ln)),
        None,
    )
    first_opt_idx = next(
        (i for i, ln in enumerate(lines) if not ln.is_figure and OPTION_TOKEN_RE.search(ln.text)),
        None,
    )
    if (
        first_ans_idx is not None
        and ans_entry_hits >= 2
        and (first_opt_idx is None or first_ans_idx < first_opt_idx)
        and (first_q_head_idx is None or first_ans_idx < first_q_head_idx)
    ):
        in_answer_context = True
        in_question_context = False

    current_section = None if chapter_changed else active_section
    current_ans_source_type: str = (
        "explanation"
        if (current_section and EXPLANATION_HEADING_CUE_RE.search(current_section))
        else "answer_key_table"
    )
    current_ans_block: str = _classify_exercise_block(current_section)
    prev_ans_q_int: Optional[int] = None

    questions_drafts: List[ExtractedQuestionDraft] = []
    answer_keys: List[AnswerKeyEntry] = []
    page_notes: List[str] = []

    current_q_num: Optional[str] = None
    current_q_lines: List[_LayoutLine] = []
    current_q_section: Optional[str] = current_section
    current_q_cont_prev = False
    current_ans: Optional[AnswerKeyEntry] = None
    has_symbol_corruption = False

    def _flush_question() -> None:
        nonlocal current_q_num, current_q_lines, current_q_section, current_q_cont_prev, has_symbol_corruption
        if current_q_num is None and not current_q_lines:
            return
        stem, tables, opts, stem_figs, notes = _split_stem_and_options(
            current_q_lines,
            is_continuation=current_q_cont_prev,
        )
        # Inspect BOTH uncollapsed raw line text (catches 'symbols  and', 'formula ... is  ')
        # and cleaned text for dropped inline special/floral symbols.
        raw_q_text = "\n".join(
            (ln.raw_text or ln.text) for ln in current_q_lines if not ln.is_figure
        )
        all_q_text = "\n".join([stem] + tables + [o.text for o in opts])
        sym_reason = detect_dropped_special_symbols(raw_q_text) or detect_dropped_special_symbols(all_q_text)
        if sym_reason:
            has_symbol_corruption = True
            notes.append(f"dropped_special_symbol: {sym_reason}")

        if stem or tables or opts or stem_figs:
            questions_drafts.append(
                ExtractedQuestionDraft(
                    chapter=page_chapter,
                    exercise_block=_classify_exercise_block(current_q_section),
                    question_number=current_q_num or "",
                    bounding_box_norm=_merge_bboxes_norm(current_q_lines, layout.width, layout.height),
                    exam_meta=ExamMeta(section=current_q_section),
                    question_text=stem,
                    tables=tables,
                    stem_figure_ids=stem_figs,
                    options=opts,
                    figure_captions=[],
                    answer=AnswerInfo(),
                    confidence=0.93 if not notes else 0.80,
                    continues_from_prev_page=current_q_cont_prev,
                    continues_to_next_page=False,
                    notes=notes,
                )
            )
        current_q_num = None
        current_q_lines = []
        current_q_cont_prev = False

    def _flush_answer() -> None:
        nonlocal current_ans
        if current_ans is not None:
            if current_ans.solution_text:
                current_ans.solution_text = _clean_text(current_ans.solution_text)
            answer_keys.append(current_ans)
            current_ans = None

    for ln in lines:
        # 0. Detected visual Answer Key grid marker -> extract via cell/word coordinates!
        if not ln.is_figure and ln.text.startswith("__ANSWER_KEY_GRID_"):
            _flush_question()
            _flush_answer()
            idx_m = re.search(r"(\d+)", ln.text)
            if idx_m:
                tb_idx = int(idx_m.group(1))
                tb_bbox = answer_table_bboxes[tb_idx]
                grid_entries, looks_scrunched = _extract_answer_key_grid_in_bbox(
                    page=page,
                    bbox_px=tb_bbox,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    chapter=page_chapter,
                    exercise_block=current_ans_block,
                    section=current_section,
                    source_page=layout.page_number,
                )
                if grid_entries:
                    answer_keys.extend(grid_entries)
                    in_answer_context = True
                    in_question_context = False
                if looks_scrunched or len(grid_entries) < 2:
                    # Record exact normalized bbox so extractor.py triggers a targeted VLM crop!
                    norm_tb = [
                        round(1000.0 * tb_bbox[0] / max(1, layout.width), 1),
                        round(1000.0 * tb_bbox[1] / max(1, layout.height), 1),
                        round(1000.0 * tb_bbox[2] / max(1, layout.width), 1),
                        round(1000.0 * tb_bbox[3] / max(1, layout.height), 1),
                    ]
                    page_notes.append(
                        f"scrunched_answer_key_grid:{norm_tb[0]},{norm_tb[1]},{norm_tb[2]},{norm_tb[3]}"
                        f"|block={current_ans_block}"
                    )
            continue

        if ln.is_figure:
            if in_question_context and not in_answer_context and not in_excluded_theory_box:
                if current_q_num is not None or current_q_lines:
                    current_q_lines.append(ln)
                elif can_continue_from_prev_page and not questions_drafts:
                    # Top-of-page figure/table continuing previous page's unfinished question
                    current_q_num = ""
                    current_q_section = current_section
                    current_q_cont_prev = True
                    current_q_lines.append(ln)
            continue

        txt = ln.text.strip()
        if not txt:
            continue

        # 1. Inline theory callout box ('NCERT Fill-up', 'Maximise Your Marks') -> EXCLUDE!
        if _is_excluded_theory_box_heading(ln):
            _flush_question()
            _flush_answer()
            in_excluded_theory_box = True
            in_question_context = False
            in_answer_context = False
            can_continue_from_prev_page = False
            continue

        # 2. Explicit Answer / Explanations section heading
        if _is_answer_heading(ln):
            _flush_question()
            _flush_answer()
            in_answer_context = True
            in_question_context = False
            in_excluded_theory_box = False
            can_continue_from_prev_page = False
            current_section = txt.rstrip(":")
            current_ans_source_type = (
                "explanation" if EXPLANATION_HEADING_CUE_RE.search(current_section) else "answer_key_table"
            )
            current_ans_block = _classify_exercise_block(current_section)
            prev_ans_q_int = None
            continue

        # 3. Primary Question / Exercise heading (excludes NCERT Fill-up / Maximise Your Marks)
        if _is_primary_question_heading(ln):
            # Inside an Answer Key / Explanations section, a Past Year sub-header switches the answer block!
            if in_answer_context and PAST_YEAR_SECTION_RE.search(txt):
                _flush_answer()
                current_ans_block = "past_year_questions"
                prev_ans_q_int = None
                continue
            _flush_question()
            _flush_answer()
            in_question_context = True
            in_answer_context = False
            in_excluded_theory_box = False
            can_continue_from_prev_page = False
            current_section = txt
            continue

        # 4. Sub-question heading (only valid once already inside a Questions section)
        if in_question_context and not in_excluded_theory_box and _is_sub_question_heading(ln):
            _flush_question()
            current_section = txt
            continue

        # 5. Printed Answer Key / Explanation entries
        if in_answer_context:
            # Check if a borderless Answer Key line has multiple compact pairs: use word boxes on this line
            cell_matches = list(COMPACT_ANSWER_CELL_RE.finditer(txt))
            if len(cell_matches) >= 2:
                _flush_question()
                _flush_answer()
                for cm in cell_matches:
                    qnum_str = cm.group(1)
                    q_int = int(qnum_str) if qnum_str.isdigit() else None
                    if (
                        prev_ans_q_int is not None
                        and q_int is not None
                        and prev_ans_q_int >= 5
                        and q_int <= 2
                        and current_ans_block == "main_practice"
                    ):
                        current_ans_block = "past_year_questions"
                    if q_int is not None:
                        prev_ans_q_int = q_int
                    answer_keys.append(
                        AnswerKeyEntry(
                            chapter=page_chapter,
                            exercise_block=current_ans_block,
                            section=current_section,
                            question_number=qnum_str,
                            correct_option=_normalize_key_answer_value(cm.group(2)),
                            solution_text=None,
                            source_page=layout.page_number,
                            source_type="answer_key_table",
                        )
                    )
                continue

        ans_m = ANSWER_ENTRY_RE.match(txt)
        if ans_m and not in_excluded_theory_box:
            _flush_question()
            _flush_answer()
            in_answer_context = True
            in_question_context = False
            qnum_str = ans_m.group(1)
            sol_rest = ans_m.group(3).strip()
            q_int = int(qnum_str) if qnum_str.isdigit() else None
            if (
                prev_ans_q_int is not None
                and q_int is not None
                and prev_ans_q_int >= 5
                and q_int <= 2
                and current_ans_block == "main_practice"
            ):
                current_ans_block = "past_year_questions"
            if q_int is not None:
                prev_ans_q_int = q_int
            entry_source_type = (
                "explanation"
                if (sol_rest or current_ans_source_type == "explanation")
                else "answer_key_table"
            )
            current_ans = AnswerKeyEntry(
                chapter=page_chapter,
                exercise_block=current_ans_block,
                section=current_section,
                question_number=qnum_str,
                correct_option=_normalize_key_answer_value(ans_m.group(2)),
                solution_text=sol_rest or None,
                source_page=layout.page_number,
                source_type=entry_source_type,  # type: ignore[arg-type]
            )
            continue

        if in_answer_context:
            if current_ans is not None:
                prev_sol = current_ans.solution_text or ""
                current_ans.solution_text = f"{prev_sol} {txt}".strip()
                current_ans.source_type = "explanation"
            continue

        if not in_question_context or in_excluded_theory_box:
            continue

        # 6. Numbered question start inside an active Questions section
        q_m = QUESTION_START_RE.match(txt)
        if q_m:
            q_num_str, q_rest = q_m.group(1), q_m.group(2).strip()
            raw_rest = ln.raw_text[q_m.start(2) :] if ln.raw_text else q_rest
            _flush_question()
            current_q_num = q_num_str
            current_q_section = current_section
            current_q_cont_prev = False
            current_q_lines = [_LayoutLine(ln.col, ln.bbox_px, q_rest, raw_text=raw_rest)]
            continue

        # 7. Unnumbered continuation fragment at top of page N+1 BEFORE first sequential question
        # Only valid when continuing an active Questions section inherited from the previous page
        # (prevents stray subtitle lines under a brand-new section heading from creating bogus stubs).
        if can_continue_from_prev_page and current_q_num is None and not questions_drafts:
            current_q_num = ""
            current_q_section = current_section
            current_q_cont_prev = True
            current_q_lines.append(ln)
            continue

        if current_q_num is not None or current_q_lines:
            current_q_lines.append(ln)

    _flush_question()
    _flush_answer()

    if questions_drafts:
        last_q = questions_drafts[-1]
        if len(last_q.options) < 4 and not answer_keys:
            last_q.continues_to_next_page = True

    if questions_drafts and answer_keys:
        page_type = "mixed_questions_and_answers"
    elif answer_keys and not questions_drafts:
        page_type = "answer_key"
    elif questions_drafts:
        page_type = "questions"
    else:
        page_type = "theory_only"

    # Keep high confidence on clean local page parse; extractor.py will perform targeted
    # per-question VLM crop re-reads ONLY on questions flagged with dropped_special_symbol
    # or scrunched Answer Key grid boxes instead of discarding the whole page!
    parser_conf = 0.94

    return (
        PageExtractionResponse(
            page_type=page_type,  # type: ignore[arg-type]
            detected_chapter=page_chapter,
            detected_section_heading=current_section,
            questions=questions_drafts,
            answer_keys=answer_keys,
            page_notes=page_notes,
        ),
        parser_conf,
    )
