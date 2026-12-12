"""Page-level multimodal VLM question extraction and [FIG_x] crop resolution."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from src.layout_cropper import PageLayoutResult
from src.local_parser import (
    EXCLUDED_THEORY_BOX_HEADING_RE,
    detect_dropped_special_symbols,
    parse_digital_page_locally,
)
from src.schemas import (
    AnswerInfo,
    AnswerKeyEntry,
    AnswerKeyGridResponse,
    ErrorRecord,
    ExtractedQuestionDraft,
    ImagePlacement,
    ImageRef,
    OptionItem,
    PageExtractionResponse,
    QuestionRecord,
    TargetedSymbolRereadResponse,
)
from src.vlm_client import BaseVLMClient

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_INSTRUCTION = (
    "You are an expert STEM and Biology exam digitization engine. "
    "You extract ONLY exam/exercise questions and printed answer keys from PDF page images "
    "into strict JSON. You exclude all standalone theory paragraphs, chapter introductions, "
    "concept summary boxes, headers, and footers. You preserve exact scientific notation, "
    "Unicode subscripts/superscripts (CO₂, H₂O, C₆H₁₂O₆, H⁺, Ca²⁺, µm, °C, →, ⇌), "
    "DNA/RNA sequences, and multi-column reading order."
)


def normalize_option_label(raw_label: str) -> str:
    """Normalize option/answer labels while preserving multi-answers ('B,C') and 'None'/'Bonus'."""
    cleaned = re.sub(r"^[\(\[\s]+|[\)\]\s\.\:]+$", "", (raw_label or "").strip())
    if not cleaned:
        return "A"
    low = cleaned.lower()
    if low in {"none", "bonus", "dropped", "n/a", "na", "null"}:
        return "None" if low == "none" else ("Bonus" if low == "bonus" else ("Dropped" if low == "dropped" else cleaned))
    # Preserve multi-answer keys like "b,c", "b & c", "a/d" -> "B,C", "A,D"
    if re.search(r"[,/&]", cleaned):
        num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        parts = [num_map.get(p.strip().upper(), p.strip().upper()) for p in re.split(r"[,/&]+", cleaned) if p.strip()]
        if parts and all(p in {"A", "B", "C", "D", "E"} for p in parts):
            return ",".join(parts)
    upper = cleaned.upper()
    if upper in {"A", "B", "C", "D", "E"}:
        return upper
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    if upper in num_map:
        return num_map[upper]
    return cleaned


def _placement_for_option(label: str) -> ImagePlacement:
    norm = normalize_option_label(label)
    mapping: Dict[str, ImagePlacement] = {
        "A": "option_A",
        "B": "option_B",
        "C": "option_C",
        "D": "option_D",
    }
    return mapping.get(norm, "stem")


def _normalize_fig_id(raw_id: str) -> str:
    """Normalize VLM figure references like '[FIG_1]', 'fig_1', 'FIG 1' -> 'FIG_1'."""
    cleaned = str(raw_id or "").strip().strip("[]() ").upper()
    cleaned = re.sub(r"\s+", "_", cleaned)
    match = re.match(r"^FIG[_-]?(\d+)$", cleaned)
    if match:
        return f"FIG_{int(match.group(1))}"
    return cleaned


def _norm_bbox_to_px(
    bbox_norm: List[float],
    page_w: int,
    page_h: int,
) -> List[float]:
    """Convert normalized 0..1000 bbox from VLM into pixel coordinates [x1, y1, x2, y2]."""
    if not bbox_norm or len(bbox_norm) != 4:
        return [0.0, 0.0, float(page_w), float(page_h)]
    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    # Handle 0..1 normalized coordinates if model emitted unit scale
    if max(x1, y1, x2, y2) <= 1.0:
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    px_x1 = max(0.0, min(float(page_w), (x1 / 1000.0) * page_w))
    px_y1 = max(0.0, min(float(page_h), (y1 / 1000.0) * page_h))
    px_x2 = max(px_x1, min(float(page_w), (x2 / 1000.0) * page_w))
    px_y2 = max(px_y1, min(float(page_h), (y2 / 1000.0) * page_h))
    return [round(px_x1, 2), round(px_y1, 2), round(px_x2, 2), round(px_y2, 2)]


def build_extraction_prompt(
    layout: PageLayoutResult,
    active_section: Optional[str] = None,
    use_vision: bool = True,
) -> str:
    """Build deterministic extraction prompt with Set-of-Mark legend and spatial layout text."""
    fig_legend_lines = [
        f"  - [{r.fig_id}] (detected type: {r.label}, bbox_px: {[round(c) for c in r.bbox_px]})"
        for r in layout.regions
    ]
    fig_legend = "\n".join(fig_legend_lines) if fig_legend_lines else "  - None detected on this page."

    layout_text = (
        layout.structured_layout_text
        if layout.structured_layout_text
        else (layout.embedded_text or "(None — scanned page)")
    )
    # Give text-only models the full spatial layout transcript; keep vision snippet concise
    max_chars = 14000 if not use_vision else 4500
    text_block = layout_text[:max_chars]
    section_hint = active_section or "None"

    source_intro = (
        f"Analyze PDF page {layout.page_number} shown in the image."
        if use_vision
        else (
            f"Analyze PDF page {layout.page_number} from the column-ordered spatial layout "
            "transcript below (each line begins with normalized [x1, y1, x2, y2] in 0..1000 "
            "coordinates, and detected diagrams/graphs/tables appear inline as [FIG_x])."
        )
    )

    return f"""{source_intro}

Available Set-of-Mark visual tags detected on this page:
{fig_legend}

Inherited section heading from previous page (if still active): {section_hint}

Spatial layout & text layer:
---
{text_block}
---

STRICT EXTRACTION RULES:
1. QUESTIONS ONLY — REQUIRE ACTUAL MCQ EXERCISE HEADING (EXCLUDE ALL THEORY & FILL-UP BOXES):
   - Extract ONLY numbered MCQs located under actual question/exercise sections (e.g., "NEET REPLICA", "Fact Based Questions", "Image Based Questions", "Conceptual Based Questions", "Selected NEET Past Year Questions", "Practice Exercise") or continuing from an active MCQ section on the previous page.
   - EXPLICITLY SKIP inline theory callout boxes such as "NCERT Fill-up", "Fill in the Blanks", "Maximise Your Marks", "Concept Builder", revision tables, and chapter theory paragraphs — NEVER include fill-in-the-blank items in `questions[]`.
   - NEVER treat labels, captions, or numbered items printed INSIDE a diagram, flowchart, graph, or Match-the-Column table image ([FIG_x]) as standalone questions! Only reference that visual via its [FIG_x] tag on the parent question.
   - If the page contains only chapter theory/revision notes/NCERT Fill-up boxes and NO MCQ exercise section, set `page_type="theory_only"` and return `"questions": []`.
2. STRICT TWO-COLUMN ORDER & 2x2 OPTION GRIDS:
   - On two-column pages, read strictly Left Column (top-to-bottom) then Right Column (top-to-bottom), stitching questions that span bottom-left -> top-right cleanly.
   - Handle 2x2 option grids within a column (both `a | b` over `c | d` and `a | c` over `b | d`) and output options in canonical A, B, C, D order.
3. ANSWER KEYS & EXPLANATIONS ARE NOT QUESTIONS:
   - If the page has an "Answer Key", "Hints & Solutions", or "Explanations" section (e.g. `1. (a) ...`, `10. (b) Metabolism...`), DO NOT put those in `questions[]`.
   - Extract EVERY answer/explanation entry strictly into `answer_keys[]` with `section`, `question_number`, `correct_option` (preserving single letters, multi-answers like `B,C`, and explicit `None`/`Bonus`), `solution_text`, and `source_type` (`"answer_key_table"` vs `"explanation"`).
   - If the page has ONLY answers/explanations, set `page_type="answer_key"` and `"questions": []`. If it has both questions and an answer/explanation section, set `page_type="mixed_questions_and_answers"`.
4. PRESERVE SCIENTIFIC FIDELITY, TABLES & RECOVERABLE OPTION LABELS:
   - Preserve exact biological terminology, binomial names, botanical floral formula symbols (⊕, %, ⚥, ♀, ♂, K(5), C(5), A(∞), G_(2)), units (µm, nm, mL, kPa, °C), arrows (→, ⇌), chemical subscripts/superscripts (CO₂, H₂O, N₂, C₆H₁₂O₆, H⁺, Ca²⁺), and DNA/RNA sequences.
   - Preserve Match-the-Column (Column-I / Column-II or List-I / List-II) table rows inside `tables[]` as pipe-separated lines AND populate tabular option grids (rows a, b, c, d under headers A | B | C | D) into `options[]` so options are never empty.
   - If printed option labels are misprinted (e.g. a, c, d, d), keep ALL 4 options and add `"malformed_option_labels"` to `notes`. If option C is printed as a bare `.` between `b.` and `d.`, recover it as option C and add `"recovered_missing_option_label"` to `notes`.
5. SET-OF-MARK IMAGE LINKING (QUESTION VISUALS ONLY):
   - Reference visuals ONLY using exact tags listed above (e.g. "FIG_1", "FIG_2") that belong to a question.
   - Put stem figures/flowcharts/graphs/tables/diagrams in `stem_figure_ids`, option visuals in `options[i].figure_ids`, and printed captions in `figure_captions`.
   - NEVER attach a theory-section diagram or an answer-explanation diagram to a question, and never invent a FIG_x ID not listed above.
6. CROSS-PAGE CONTINUATIONS (CRITICAL):
   - If the top of the page starts with leftover statements (e.g. C/D/E), `"Choose the correct answer..."`, or options (a/b/c/d) BEFORE the first numbered question, extract that fragment as the first entry in `questions[]` with `question_number=""` and `continues_from_prev_page=true` so it stitches cleanly onto the previous page's last question (even when the previous page had 0 options).
   - Set `continues_to_next_page=true` ONLY if the last question on this page is cut off mid-stem or has < 4 options continuing onto the next page.
7. BOUNDING BOXES & METADATA: Provide `bounding_box_norm` as `[x1, y1, x2, y2]` on a 0..1000 scale. Populate `exam_meta.section` with the nearest printed exercise heading (e.g., "Fact Based Questions", "Image Based Questions", "Selected NEET Past Year Questions"). Leave unprinted fields `null`.
8. CONFIDENCE: Assign `confidence` between 0.0 and 1.0 reflecting clarity and extraction certainty."""


def resolve_draft_to_record(
    draft: ExtractedQuestionDraft,
    source_pdf: str,
    layout: PageLayoutResult,
    active_section: Optional[str],
    errors_out: List[ErrorRecord],
) -> QuestionRecord:
    """Resolve a VLM ExtractedQuestionDraft and its [FIG_x] tags into a clean QuestionRecord."""
    fig_map = layout.fig_map
    caption_by_fig: Dict[str, str] = {}
    for cap in draft.figure_captions:
        norm_id = _normalize_fig_id(cap.figure_id)
        if cap.caption.strip():
            caption_by_fig[norm_id] = cap.caption.strip()

    images: List[ImageRef] = []
    seen_image_keys: set[Tuple[str, str]] = set()
    detected_issues: List[str] = list(draft.notes)

    # 1. Resolve stem figures
    for raw_fid in draft.stem_figure_ids:
        norm_id = _normalize_fig_id(raw_fid)
        region = fig_map.get(norm_id)
        if region is None:
            msg = f"Unknown stem figure reference '{raw_fid}' on page {layout.page_number}"
            detected_issues.append(msg)
            errors_out.append(
                ErrorRecord(
                    source_pdf=source_pdf,
                    page_number=layout.page_number,
                    stage="image_resolution",
                    reason=msg,
                    raw_snippet=draft.question_text[:180],
                )
            )
            continue
        key = (region.crop_rel_path, "stem")
        if key not in seen_image_keys:
            seen_image_keys.add(key)
            images.append(
                ImageRef(
                    image_id=f"p{layout.page_number:03d}_{norm_id.lower()}",
                    file_path=region.crop_rel_path,
                    placement="stem",
                    caption=caption_by_fig.get(norm_id),
                )
            )

    # 2. Resolve options & option-specific figures
    options: List[OptionItem] = []
    for opt in draft.options:
        norm_label = normalize_option_label(opt.label)
        opt_paths: List[str] = []
        placement = _placement_for_option(norm_label)
        for raw_fid in opt.figure_ids:
            norm_id = _normalize_fig_id(raw_fid)
            region = fig_map.get(norm_id)
            if region is None:
                msg = (
                    f"Unknown option {norm_label} figure reference '{raw_fid}' "
                    f"on page {layout.page_number}"
                )
                detected_issues.append(msg)
                errors_out.append(
                    ErrorRecord(
                        source_pdf=source_pdf,
                        page_number=layout.page_number,
                        stage="image_resolution",
                        reason=msg,
                        raw_snippet=opt.text[:120],
                    )
                )
                continue
            if region.crop_rel_path not in opt_paths:
                opt_paths.append(region.crop_rel_path)
            key = (region.crop_rel_path, placement)
            if key not in seen_image_keys:
                seen_image_keys.add(key)
                images.append(
                    ImageRef(
                        image_id=f"p{layout.page_number:03d}_{norm_id.lower()}",
                        file_path=region.crop_rel_path,
                        placement=placement,
                        caption=caption_by_fig.get(norm_id),
                    )
                )

        options.append(
            OptionItem(
                label=norm_label,
                text=opt.text.strip(),
                image_paths=opt_paths,
            )
        )

    # 3. Resolve standalone figure_captions whose figure was not already attached
    attached_paths = {img.file_path for img in images}
    for cap in draft.figure_captions:
        norm_id = _normalize_fig_id(cap.figure_id)
        region = fig_map.get(norm_id)
        if region is not None and region.crop_rel_path not in attached_paths:
            attached_paths.add(region.crop_rel_path)
            images.append(
                ImageRef(
                    image_id=f"p{layout.page_number:03d}_{norm_id.lower()}",
                    file_path=region.crop_rel_path,
                    placement="figure_caption",
                    caption=cap.caption.strip() or None,
                )
            )

    # 4. Inherit active section heading if not explicitly specified on this question
    exam_meta = draft.exam_meta.model_copy(deep=True)
    if not exam_meta.section and active_section:
        exam_meta.section = active_section

    bbox_px = _norm_bbox_to_px(draft.bounding_box_norm, layout.width, layout.height)

    # Propagate any page-level layout warnings (e.g., low sharpness)
    if layout.warnings:
        for warn in layout.warnings:
            if warn not in detected_issues:
                detected_issues.append(warn)

    answer = AnswerInfo(
        correct_option=normalize_option_label(draft.answer.correct_option)
        if draft.answer.correct_option
        else None,
        solution_text=(draft.answer.solution_text or "").strip() or None,
    )

    return QuestionRecord(
        source_pdf=source_pdf,
        chapter=draft.chapter or layout.detected_chapter,
        exercise_block=draft.exercise_block or (
            "past_year_questions"
            if re.search(r"\b(?:past\s*year|previous\s*year|pyq)\b", exam_meta.section or "", re.I)
            else "main_practice"
        ),
        pages=[layout.page_number],
        bounding_box=bbox_px,
        page_bounding_boxes={layout.page_number: bbox_px},
        question_number=(draft.question_number or "").strip(),
        exam_meta=exam_meta,
        question_text=draft.question_text.strip(),
        tables=list(draft.tables),
        options=options,
        images=images,
        answer=answer,
        confidence=float(draft.confidence),
        detected_issues=detected_issues,
        continues_from_prev_page=bool(draft.continues_from_prev_page),
        continues_to_next_page=bool(draft.continues_to_next_page),
    )


# Conservative domain-general cues indicating a page might contain MCQ questions or answer keys
# Note: Standalone theory-page 'NCERT Fill-up' / '___' blanks are intentionally excluded from MCQ cues.
_POSSIBLE_QUESTION_OR_KEY_CUE_RE = re.compile(
    r"(?:"
    r"\?"                                                           # Question mark
    r"|\b(?:questions?|neet\s+replica|jee\s+replica|answer\s*key|"
    r"explanations?|solutions?|hints|exercise|practice|assertion|"
    r"statement[\s\-]*[i1]|match\s+the|choose\s+the\s+correct|"
    r"select\s+the\s+(?:correct|incorrect)|identify\s+the|"
    r"which\s+of\s+the\s+following)\b"
    r"|(?:^|\s)(?:\(?[a-d]\)|[a-d]\.)\s+[A-Z]"                      # MCQ option marker
    r"|(?:^|\s)\d{1,3}\.\s*\([a-dA-D1-4]\)"                         # Answer key entry '12. (d)'
    r")",
    re.IGNORECASE,
)


def _is_excluded_theory_fillup_draft(
    draft: ExtractedQuestionDraft,
    active_section: Optional[str],
) -> bool:
    """Reject inline theory fill-in-the-blank boxes ('NCERT Fill-up', 'Maximise Your Marks')."""
    sec = (draft.exam_meta.section or active_section or "").strip()
    if sec and EXCLUDED_THEORY_BOX_HEADING_RE.match(sec):
        return True
    stem = (draft.question_text or "").strip()
    if not draft.options and "___" in stem and not draft.stem_figure_ids:
        return True
    return False


def _crop_normalized_bbox(
    rendered_image_path: Path,
    bbox_norm: List[float],
    out_path: Path,
    padding_px: int = 16,
) -> Optional[Path]:
    """Crop a tight region [x1, y1, x2, y2] (0..1000 scale) from the rendered page PNG."""
    if not rendered_image_path.exists() or len(bbox_norm) != 4:
        return None
    try:
        with Image.open(rendered_image_path) as page_img:
            w, h = page_img.size
            x1 = max(0, int((bbox_norm[0] / 1000.0) * w) - padding_px)
            y1 = max(0, int((bbox_norm[1] / 1000.0) * h) - padding_px)
            x2 = min(w, int((bbox_norm[2] / 1000.0) * w) + padding_px)
            y2 = min(h, int((bbox_norm[3] / 1000.0) * h) + padding_px)
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            page_img.crop((x1, y1, x2, y2)).save(out_path, format="PNG")
            return out_path
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to create targeted VLM crop %s: %s", out_path, exc)
        return None


def _reread_dropped_symbol_question(
    draft: ExtractedQuestionDraft,
    layout: PageLayoutResult,
    vlm_client: BaseVLMClient,
    q_idx: int,
) -> ExtractedQuestionDraft:
    """Targeted VLM crop re-read of ONLY a single question flagged with dropped special symbols."""
    if not vlm_client.supports_vision:
        return draft
    crop_out = layout.rendered_image_path.parent / f"p{layout.page_number:03d}_sym_q{q_idx:02d}.png"
    crop_path = _crop_normalized_bbox(layout.rendered_image_path, draft.bounding_box_norm, crop_out)
    if crop_path is None:
        return draft

    prompt = (
        "Transcribe this single exam question crop with 100% symbol fidelity.\n"
        "Preserve ALL special botanical/scientific symbols exactly: ⊕ (actinomorphic), % (zygomorphic), "
        "⚥ (bisexual), ♀, ♂, floral formulas like Br ⊕ ⚥ K(5) C(5) A(5) G_(2), Unicode subscripts/superscripts "
        "(CO₂, H₂O, N₂, H⁺, Ca²⁺), Greek letters (µm, α, β, Δ), and all 4 options A-D.\n"
        "Return strict JSON with `question_text` and `options`."
    )
    try:
        reread: TargetedSymbolRereadResponse = vlm_client.generate_structured(
            prompt=prompt,
            response_model=TargetedSymbolRereadResponse,
            images=[crop_path],
            system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        )
        updated = draft.model_copy(deep=True)
        if reread.question_text.strip():
            updated.question_text = reread.question_text.strip()
        if reread.options and len(reread.options) >= len(draft.options):
            # Preserve existing option figure_ids while upgrading text fidelity
            old_figs = {o.label.upper(): list(o.figure_ids) for o in draft.options}
            patched_opts = []
            for ro in reread.options:
                norm_lbl = normalize_option_label(ro.label)
                patched_opts.append(
                    ro.model_copy(
                        update={
                            "label": norm_lbl,
                            "figure_ids": ro.figure_ids or old_figs.get(norm_lbl.upper(), []),
                        }
                    )
                )
            updated.options = patched_opts
        updated.notes = [n for n in updated.notes if not n.startswith("dropped_special_symbol")]
        updated.confidence = max(updated.confidence, 0.90)
        return updated
    except Exception as exc:  # noqa: BLE001
        logger.debug("Targeted VLM symbol re-read skipped on page %d Q%s: %s", layout.page_number, draft.question_number, exc)
        return draft


def _reread_scrunched_answer_key_grid(
    bbox_norm: List[float],
    chapter: Optional[str],
    exercise_block: str,
    section: Optional[str],
    layout: PageLayoutResult,
    vlm_client: BaseVLMClient,
    grid_idx: int,
) -> List[AnswerKeyEntry]:
    """Targeted VLM crop extraction for scrunched multi-column Answer Key grids."""
    if not vlm_client.supports_vision:
        return []
    crop_out = layout.rendered_image_path.parent / f"p{layout.page_number:03d}_ansgrid_{grid_idx:02d}.png"
    crop_path = _crop_normalized_bbox(layout.rendered_image_path, bbox_norm, crop_out)
    if crop_path is None:
        return []

    prompt = (
        "Read every (question_number -> correct_option) cell in this Answer Key grid accurately.\n"
        "Do NOT merge adjacent columns (e.g. keep 8 and 9 separate). Preserve single letters (A/B/C/D), "
        "multi-answers (e.g. 'B,C'), and explicit 'None' or 'Bonus' values exactly as printed.\n"
        "Return strict JSON with `entries`."
    )
    try:
        resp: AnswerKeyGridResponse = vlm_client.generate_structured(
            prompt=prompt,
            response_model=AnswerKeyGridResponse,
            images=[crop_path],
            system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        )
        cleaned: List[AnswerKeyEntry] = []
        for e in resp.entries:
            cleaned.append(
                AnswerKeyEntry(
                    chapter=chapter,
                    exercise_block=exercise_block,
                    section=section,
                    question_number=str(e.question_number).strip(),
                    correct_option=normalize_option_label(e.correct_option) if e.correct_option else None,
                    solution_text=None,
                    source_page=layout.page_number,
                    source_type="answer_key_table",
                )
            )
        return cleaned
    except Exception as exc:  # noqa: BLE001
        logger.debug("Targeted Answer Key grid VLM crop skipped on page %d: %s", layout.page_number, exc)
        return []


def _is_definitely_pure_theory_page(layout: PageLayoutResult) -> bool:
    """Fast zero-token guard skipping digital pages with zero question/answer/option cues.

    Never skips scanned pages or pages containing even a single question cue, fill-up,
    option marker, question mark, or answer-key pattern.
    """
    if layout.is_scanned_likely:
        return False
    text = (layout.embedded_text or "").strip()
    if len(text) < 400:
        return False
    return _POSSIBLE_QUESTION_OR_KEY_CUE_RE.search(text) is None


def extract_page(
    source_pdf: str,
    layout: PageLayoutResult,
    vlm_client: BaseVLMClient,
    active_section: Optional[str] = None,
    active_chapter: Optional[str] = None,
    pdf_page: Optional[Any] = None,
    use_fast_local_parser: bool = True,
) -> Tuple[List[QuestionRecord], List[AnswerKeyEntry], Optional[str], str, List[ErrorRecord]]:
    """Run page-level extraction with full error isolation.

    Fast hybrid architecture:
    - Uses deterministic multi-column local parsing on clean digital pages.
    - Automatically escalates to Vision VLM fallback when raw PDF text drops
      botanical floral symbols / Unicode subscripts (`local_conf < 0.85`) and a
      vision-capable VLM is available, or on scanned/ambiguous pages.
    """
    errors: List[ErrorRecord] = []

    if _is_definitely_pure_theory_page(layout):
        logger.info(
            "%s page %d skipped as pure theory (zero question/option/key cues)",
            source_pdf,
            layout.page_number,
        )
        return [], [], active_section, "theory_only", errors

    use_vision = vlm_client.supports_vision
    response: Optional[PageExtractionResponse] = None

    if use_fast_local_parser and pdf_page is not None and not layout.is_scanned_likely:
        try:
            local_resp, local_conf = parse_digital_page_locally(
                page=pdf_page,
                layout=layout,
                active_section=active_section,
                active_chapter=active_chapter,
            )
            if local_resp is not None and (local_conf >= 0.85 or not use_vision):
                response = local_resp
            elif local_resp is not None and use_vision and local_conf < 0.85:
                logger.info(
                    "%s page %d escalated to Vision VLM (%s) to recover floral/scientific symbols",
                    source_pdf,
                    layout.page_number,
                    vlm_client.model_name,
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Local digital parser fallback to AI on %s page %d: %s",
                source_pdf,
                layout.page_number,
                exc,
            )

    if response is None:
        prompt = build_extraction_prompt(
            layout,
            active_section=active_section,
            use_vision=use_vision,
        )

        try:
            if not use_vision and layout.is_scanned_likely and len(layout.embedded_text.strip()) < 40:
                raise RuntimeError(
                    f"Page {layout.page_number} appears to be a scanned image with no OCR text recovered, "
                    f"and configured model '{vlm_client.model_name}' is text-only."
                )

            response = vlm_client.generate_structured(
                prompt=prompt,
                response_model=PageExtractionResponse,
                images=[layout.annotated_som_path] if use_vision else None,
                system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Extraction failed on %s page %d: %s",
                source_pdf,
                layout.page_number,
                exc,
            )
            errors.append(
                ErrorRecord(
                    source_pdf=source_pdf,
                    page_number=layout.page_number,
                    stage="vlm_extraction",
                    reason=str(exc),
                    raw_snippet=layout.embedded_text[:240],
                )
            )
            return [], [], active_section, "blank_or_unreadable", errors

    next_section = response.detected_section_heading or active_section

    if response.page_type in {"theory_only", "cover_or_toc"}:
        logger.info(
            "%s page %d classified as '%s' — skipped (questions-only Task A; theory crops excluded)",
            source_pdf,
            layout.page_number,
            response.page_type,
        )
        return [], [], next_section, response.page_type, errors

    if response.page_type == "blank_or_unreadable":
        errors.append(
            ErrorRecord(
                source_pdf=source_pdf,
                page_number=layout.page_number,
                stage="vlm_extraction",
                reason="Page reported as blank_or_unreadable by model",
                raw_snippet="; ".join(response.page_notes)[:240],
            )
        )
        return [], [], next_section, response.page_type, errors

    # Patch #5: Targeted VLM crop fallback for any scrunched Answer Key table bounding boxes
    if use_vision and response.page_notes:
        grid_idx = 0
        for pnote in response.page_notes:
            if pnote.startswith("scrunched_answer_key_grid:"):
                grid_idx += 1
                try:
                    coords_part, _, blk_part = pnote.removeprefix("scrunched_answer_key_grid:").partition("|block=")
                    bbox_vals = [float(v) for v in coords_part.split(",")]
                    vlm_entries = _reread_scrunched_answer_key_grid(
                        bbox_norm=bbox_vals,
                        chapter=response.detected_chapter or active_chapter,
                        exercise_block=blk_part or "main_practice",
                        section=next_section,
                        layout=layout,
                        vlm_client=vlm_client,
                        grid_idx=grid_idx,
                    )
                    if vlm_entries:
                        # Replace entries in the affected block with clean visual grid entries
                        replaced_qnums = {e.question_number for e in vlm_entries}
                        response.answer_keys = [
                            e for e in response.answer_keys
                            if not (
                                e.source_type == "answer_key_table"
                                and e.exercise_block == (blk_part or "main_practice")
                                and e.question_number in replaced_qnums
                            )
                        ] + vlm_entries
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Could not parse scrunched grid note %r: %s", pnote, exc)

    questions: List[QuestionRecord] = []
    if response.page_type != "answer_key":
        for q_idx, draft in enumerate(response.questions):
            # Patch #2: Exclude inline theory fill-in-the-blank boxes (NCERT Fill-up / Maximise Your Marks)
            if _is_excluded_theory_fillup_draft(draft, next_section):
                continue
            # Patch #6: Targeted VLM crop re-read ONLY on questions with dropped inline special symbols
            has_dropped_sym = any(n.startswith("dropped_special_symbol") for n in draft.notes) or (
                detect_dropped_special_symbols(draft.question_text) is not None
            )
            if has_dropped_sym and use_vision:
                draft = _reread_dropped_symbol_question(draft, layout, vlm_client, q_idx)
            try:
                record = resolve_draft_to_record(
                    draft=draft,
                    source_pdf=source_pdf,
                    layout=layout,
                    active_section=next_section,
                    errors_out=errors,
                )
                questions.append(record)
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    ErrorRecord(
                        source_pdf=source_pdf,
                        page_number=layout.page_number,
                        stage="record_validation",
                        reason=str(exc),
                        raw_snippet=draft.question_text[:200],
                    )
                )

    answer_keys: List[AnswerKeyEntry] = []
    for entry in response.answer_keys:
        copied = entry.model_copy(deep=True)
        copied.source_page = layout.page_number
        if not copied.chapter:
            copied.chapter = response.detected_chapter or active_chapter
        if not copied.section and next_section:
            copied.section = next_section
        if copied.correct_option:
            copied.correct_option = normalize_option_label(copied.correct_option)
        answer_keys.append(copied)

    return questions, answer_keys, next_section, response.page_type, errors
