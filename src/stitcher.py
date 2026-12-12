"""Cross-page question stitching and section-aware answer key/solution joining."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from src.schemas import AnswerInfo, AnswerKeyEntry, ImageRef, OptionItem, QuestionRecord

logger = logging.getLogger(__name__)


def normalize_question_number(qnum: Optional[str]) -> str:
    """Normalize question numbers: 'Q. 12.' -> '12', 'Q12(a)' -> '12a'."""
    if not qnum:
        return ""
    text = str(qnum).strip()
    text = re.sub(r"^(?:Q(?:uestion)?\.?\s*)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\.\:\)\]]+$", "", text).strip()
    text = re.sub(r"\s+", "", text)
    return text.lower()


def normalize_section_name(section: Optional[str]) -> str:
    """Normalize section labels for reliable answer-key joins."""
    if not section:
        return ""
    text = re.sub(r"[^a-z0-9]+", " ", str(section).lower()).strip()
    return text


def _join_continuation_text(prev_text: str, next_text: str) -> str:
    """Join text spanning a page break while repairing soft end-of-line hyphens."""
    left = (prev_text or "").rstrip()
    right = (next_text or "").lstrip()
    if not left:
        return right
    if not right:
        return left
    # Repair hyphenated word split across page break (e.g. "photo-" + "synthesis")
    if left.endswith("-") and not left.endswith(" -") and right[0].islower():
        return left[:-1] + right
    # Join mid-sentence without forced newline; otherwise separate cleanly
    if left[-1] in {".", "?", "!", ":"}:
        return f"{left}\n{right}"
    return f"{left} {right}"


def _should_merge(prev: QuestionRecord, curr: QuestionRecord) -> bool:
    """Decide safely whether `curr` is a cross-page continuation of `prev`.

    Includes strict guardrails to never merge two genuinely distinct questions.
    """
    prev_last_page = prev.pages[-1]
    curr_first_page = curr.pages[0]

    # Guardrail 1: Only merge consecutive pages (or same-page split continuation)
    if curr_first_page < prev_last_page or (curr_first_page - prev_last_page) > 1:
        return False

    prev_q = normalize_question_number(prev.question_number)
    curr_q = normalize_question_number(curr.question_number)

    # Guardrail 2: Never merge if `curr` carries a distinct new question number
    # (unless curr explicitly has an empty/placeholder number or repeats prev_q)
    is_placeholder_q = curr_q in {"", "cont", "contd", "continued", "continuation"}
    if curr_q and not is_placeholder_q and prev_q and curr_q != prev_q:
        return False

    # Guardrail 3: If prev already looks complete (>= 4 options and not marked continuing)
    # and curr is also complete with a stem + >= 4 options, do NOT merge.
    if (
        len(prev.options) >= 4
        and not prev.continues_to_next_page
        and not curr.continues_from_prev_page
        and bool(curr.question_text.strip())
        and len(curr.options) >= 4
    ):
        return False

    # Positive Trigger A: Explicit continuation flags from extraction
    if curr.continues_from_prev_page:
        return True

    if prev.continues_to_next_page and (is_placeholder_q or curr_q == prev_q):
        return True

    # Positive Trigger B: Unnumbered continuation fragment on the next page (page N+1)
    # Handles BOTH partial-option (1-3 options) AND zero-option (0 options) questions on page N
    # where options a-d, Statements C-D, Match tables, or "Choose the correct answer..." start at
    # the top of page N+1 before the next sequential question number!
    has_curr_continuation_content = bool(
        curr.options or curr.question_text.strip() or curr.tables or curr.images
    )
    if (
        curr_first_page == prev_last_page + 1
        and is_placeholder_q
        and has_curr_continuation_content
        and (
            len(prev.options) < 4
            or not prev.question_text.strip().endswith((".", "?", ":"))
        )
    ):
        return True

    # Positive Trigger C: Identical question number repeated across adjacent pages
    if (
        curr_first_page == prev_last_page + 1
        and prev_q
        and curr_q == prev_q
        and (len(prev.options) < 4 or len(curr.options) < 4 or not curr.question_text.strip())
    ):
        return True

    return False


def _merge_two_records(prev: QuestionRecord, curr: QuestionRecord) -> QuestionRecord:
    """Merge a cross-page continuation `curr` into `prev` deterministically."""
    merged_pages = sorted(set(prev.pages) | set(curr.pages))

    merged_page_bboxes: Dict[int, List[float]] = {
        int(k): list(v) for k, v in prev.page_bounding_boxes.items()
    }
    for page_num, bbox in curr.page_bounding_boxes.items():
        p = int(page_num)
        if p in merged_page_bboxes:
            old = merged_page_bboxes[p]
            merged_page_bboxes[p] = [
                round(min(old[0], bbox[0]), 2),
                round(min(old[1], bbox[1]), 2),
                round(max(old[2], bbox[2]), 2),
                round(max(old[3], bbox[3]), 2),
            ]
        else:
            merged_page_bboxes[p] = list(bbox)

    primary_bbox = merged_page_bboxes.get(merged_pages[0], list(prev.bounding_box))

    # Merge options by normalized label preserving order; keep misprinted duplicate labels
    # when `prev` has < 4 options and `curr` carries distinct continuation option text.
    merged_options: List[OptionItem] = [opt.model_copy(deep=True) for opt in prev.options]
    option_idx: Dict[str, int] = {
        opt.label.upper(): idx for idx, opt in enumerate(merged_options)
    }
    for opt in curr.options:
        key = opt.label.upper()
        if key in option_idx:
            target = merged_options[option_idx[key]]
            if target.text.strip() and opt.text.strip() and len(merged_options) < 4:
                merged_options.append(opt.model_copy(deep=True))
            else:
                target.text = _join_continuation_text(target.text, opt.text)
                for path in opt.image_paths:
                    if path not in target.image_paths:
                        target.image_paths.append(path)
        else:
            option_idx[key] = len(merged_options)
            merged_options.append(opt.model_copy(deep=True))

    # Merge preserved tables without duplication
    merged_tables: List[str] = list(prev.tables)
    for tbl in curr.tables:
        if tbl and tbl not in merged_tables:
            merged_tables.append(tbl)

    # Merge images deduplicating on (file_path, placement)
    merged_images: List[ImageRef] = [img.model_copy(deep=True) for img in prev.images]
    seen_imgs = {(img.file_path, img.placement) for img in merged_images}
    for img in curr.images:
        img_key = (img.file_path, img.placement)
        if img_key not in seen_imgs:
            seen_imgs.add(img_key)
            merged_images.append(img.model_copy(deep=True))

    # Merge exam_meta filling null fields from curr
    exam_meta = prev.exam_meta.model_copy(deep=True)
    if not exam_meta.exam and curr.exam_meta.exam:
        exam_meta.exam = curr.exam_meta.exam
    if not exam_meta.year and curr.exam_meta.year:
        exam_meta.year = curr.exam_meta.year
    if not exam_meta.shift and curr.exam_meta.shift:
        exam_meta.shift = curr.exam_meta.shift
    if not exam_meta.section and curr.exam_meta.section:
        exam_meta.section = curr.exam_meta.section

    # Merge answer info
    correct_opt = prev.answer.correct_option or curr.answer.correct_option
    exp_opt = prev.answer.explanation_option or curr.answer.explanation_option
    sol_text = _join_continuation_text(
        prev.answer.solution_text or "",
        curr.answer.solution_text or "",
    ) or None

    # Merge detected_issues cleanly
    merged_issues = list(prev.detected_issues)
    for issue in curr.detected_issues:
        if issue not in merged_issues:
            merged_issues.append(issue)

    merged_qnum = prev.question_number.strip() or curr.question_number.strip()
    merged_conf = round((prev.confidence + curr.confidence) / 2.0, 4)

    return QuestionRecord(
        source_pdf=prev.source_pdf,
        chapter=prev.chapter or curr.chapter,
        exercise_block=prev.exercise_block or curr.exercise_block,
        pages=merged_pages,
        bounding_box=primary_bbox,
        page_bounding_boxes=merged_page_bboxes,
        question_number=merged_qnum,
        exam_meta=exam_meta,
        question_text=_join_continuation_text(prev.question_text, curr.question_text),
        tables=merged_tables,
        options=merged_options,
        images=merged_images,
        answer=AnswerInfo(
            correct_option=correct_opt,
            explanation_option=exp_opt,
            solution_text=sol_text,
        ),
        confidence=merged_conf,
        detected_issues=merged_issues,
        continues_from_prev_page=prev.continues_from_prev_page,
        continues_to_next_page=curr.continues_to_next_page,
    )


def assign_chapters_and_exercise_blocks(
    questions: List[QuestionRecord],
) -> List[QuestionRecord]:
    """Ensure every QuestionRecord has stable `chapter` and `exercise_block` labels.

    Detects chapter/exercise boundaries from:
      1. Explicit printed chapter titles (from headers/running footers),
      2. Exercise block transitions (e.g., main practice set vs. past-year questions),
      3. Question numbering resets (e.g., Q51 -> Q1 within the same unnamed sequence).
    """
    if not questions:
        return []

    updated: List[QuestionRecord] = []
    chap_seq = 1
    current_chapter_label: Optional[str] = None
    prev_block: Optional[str] = None
    prev_q_int: Optional[int] = None
    block_reset_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    for q in questions:
        rec = q.model_copy(deep=True)

        # Normalize base exercise block from section heading if present
        sec_str = rec.exam_meta.section or ""
        if re.search(r"\b(?:past\s*year|previous\s*year|pyq|archive)\b", sec_str, re.I):
            base_block = "past_year_questions"
        elif rec.exercise_block and rec.exercise_block != "main_practice":
            base_block = rec.exercise_block
        else:
            base_block = "main_practice"

        # Detect explicit chapter title change
        raw_chap = (rec.chapter or "").strip() or None
        if raw_chap:
            if current_chapter_label is not None and raw_chap.lower() != current_chapter_label.lower():
                chap_seq += 1
                prev_q_int = None
            current_chapter_label = raw_chap

        # Parse numeric question number to detect Q51 -> Q1 numbering resets
        norm_q = normalize_question_number(rec.question_number)
        q_int = int(norm_q) if norm_q.isdigit() else None

        # Reset numeric progression whenever switching between exercise blocks
        if prev_block is not None and prev_block != base_block:
            prev_q_int = None

        # Detect transition from past_year_questions back to main_practice -> new chapter!
        if prev_block == "past_year_questions" and base_block == "main_practice":
            if not raw_chap:
                chap_seq += 1
                current_chapter_label = f"Chapter_{chap_seq}"
            elif current_chapter_label and raw_chap.lower() == current_chapter_label.lower():
                chap_seq += 1
                block_reset_counts[(raw_chap.lower(), base_block)] += 1
            prev_q_int = None
        elif (
            prev_block == base_block
            and prev_q_int is not None
            and q_int is not None
            and (
                (q_int == 1 and prev_q_int >= 3)
                or (q_int <= 3 and prev_q_int >= 5 and (prev_q_int - q_int) >= 4)
            )
        ):
            # Question numbering reset (e.g., Q51 -> Q1) inside the same block!
            if not raw_chap:
                chap_seq += 1
                current_chapter_label = f"Chapter_{chap_seq}"
            else:
                chap_key = (raw_chap.lower(), base_block)
                block_reset_counts[chap_key] += 1
            prev_q_int = None

        chap_final = current_chapter_label or f"Chapter_{chap_seq}"
        reset_idx = block_reset_counts.get((chap_final.lower(), base_block), 0)
        block_final = f"{base_block}_{reset_idx + 1}" if reset_idx > 0 else base_block

        rec.chapter = chap_final
        rec.exercise_block = block_final

        prev_block = base_block
        if q_int is not None:
            prev_q_int = q_int

        updated.append(rec)

    return updated


def stitch_questions(page_records: List[QuestionRecord]) -> List[QuestionRecord]:
    """Merge cross-page question fragments into single unified QuestionRecords."""
    if not page_records:
        return []

    stitched: List[QuestionRecord] = []
    for record in page_records:
        if stitched and _should_merge(stitched[-1], record):
            logger.debug(
                "Stitching %s Q%s across pages %s + %s",
                record.source_pdf,
                stitched[-1].question_number or record.question_number,
                stitched[-1].pages,
                record.pages,
            )
            stitched[-1] = _merge_two_records(stitched[-1], record)
        else:
            stitched.append(record.model_copy(deep=True))

    return stitched


def _normalize_ans_for_compare(opt: Optional[str]) -> str:
    if not opt:
        return ""
    cleaned = re.sub(r"\s+", "", opt.strip().strip("()[] .:")).upper()
    parts = [p for p in re.split(r"[,/&]+", cleaned) if p]
    if len(parts) > 1:
        return ",".join(sorted(parts))
    return cleaned


def attach_answer_keys(
    questions: List[QuestionRecord],
    answer_keys: List[AnswerKeyEntry],
) -> Tuple[List[QuestionRecord], int]:
    """Join chapter/block-scoped Answer Key tables and Printed Explanations onto QuestionRecords.

    Scoping precedence:
      1. (chapter, exercise_block, question_number) — isolates Chapter 1..N and main_practice vs PYQ
      2. (section, question_number) — section-aware fallback
      3. Unambiguous question_number or nearest chapter-end answer page >= max(q.pages)

    Separates `answer_key_table` entries from `explanation` entries so both `answer.correct_option`
    and `answer.explanation_option` are populated and any contradiction between the printed Answer Key
    table and Printed Explanations is deterministically surfaced.

    Returns:
        (updated_questions, count_matched)
    """
    if not questions or not answer_keys:
        return questions, 0

    def _index_bucket(
        bucket: List[AnswerKeyEntry],
    ) -> Tuple[
        Dict[Tuple[str, str, str], AnswerKeyEntry],
        Dict[Tuple[str, str], AnswerKeyEntry],
        Dict[str, List[AnswerKeyEntry]],
    ]:
        by_chap_blk: Dict[Tuple[str, str, str], AnswerKeyEntry] = {}
        by_sec: Dict[Tuple[str, str], AnswerKeyEntry] = {}
        by_qnum: Dict[str, List[AnswerKeyEntry]] = defaultdict(list)
        for entry in bucket:
            q_key = normalize_question_number(entry.question_number)
            if not q_key:
                continue
            chap_key = normalize_section_name(entry.chapter)
            blk_key = normalize_section_name(entry.exercise_block)
            sec_key = normalize_section_name(entry.section)
            if chap_key:
                by_chap_blk[(chap_key, blk_key or "main practice", q_key)] = entry
            if sec_key:
                by_sec[(sec_key, q_key)] = entry
            by_qnum[q_key].append(entry)
        return by_chap_blk, by_sec, by_qnum

    table_entries = [e for e in answer_keys if e.source_type != "explanation"]
    exp_entries = [e for e in answer_keys if e.source_type == "explanation"]

    t_chap, t_sec, t_qnum = _index_bucket(table_entries)
    e_chap, e_sec, e_qnum = _index_bucket(exp_entries)

    # Count how many questions share the same q_key across different scopes
    qnum_counts: Dict[str, int] = defaultdict(int)
    for q in questions:
        qk = normalize_question_number(q.question_number)
        if qk:
            qnum_counts[qk] += 1

    def _lookup_entry(
        rec: QuestionRecord,
        by_chap_blk: Dict[Tuple[str, str, str], AnswerKeyEntry],
        by_sec: Dict[Tuple[str, str], AnswerKeyEntry],
        by_qnum: Dict[str, List[AnswerKeyEntry]],
    ) -> Optional[AnswerKeyEntry]:
        q_key = normalize_question_number(rec.question_number)
        if not q_key:
            return None
        chap_key = normalize_section_name(rec.chapter)
        blk_key = normalize_section_name(rec.exercise_block) or "main practice"
        sec_key = normalize_section_name(rec.exam_meta.section)

        # 1. Exact (chapter, exercise_block, qnum) match
        if chap_key:
            hit = by_chap_blk.get((chap_key, blk_key, q_key))
            if hit is not None:
                return hit

        # 2. Exact (section, qnum) match
        if sec_key:
            hit = by_sec.get((sec_key, q_key))
            if hit is not None:
                return hit

        # 3. Safe fallback for unambiguous single-chapter keys or nearest chapter-end page
        candidates = by_qnum.get(q_key, [])
        if not candidates:
            return None
        if len(candidates) == 1 and (
            (not normalize_section_name(candidates[0].chapter) and not normalize_section_name(candidates[0].section))
            or qnum_counts[q_key] == 1
        ):
            return candidates[0]

        # Prefer candidates in same exercise_block whose source_page is >= question page
        same_blk = [
            c for c in candidates
            if not c.exercise_block or normalize_section_name(c.exercise_block) == blk_key
        ]
        if len(same_blk) == 1 and qnum_counts[q_key] == 1:
            return same_blk[0]
        if same_blk and rec.pages:
            q_max_page = max(rec.pages)
            following = [
                c for c in same_blk
                if c.source_page is not None and c.source_page >= q_max_page
            ]
            if following:
                following.sort(key=lambda c: c.source_page or 999999)
                # Only use nearest chapter-end key if within 15 pages of the question
                if (following[0].source_page or 999999) - q_max_page <= 15:
                    return following[0]
        return None

    matched = 0
    updated: List[QuestionRecord] = []
    for q in questions:
        rec = q.model_copy(deep=True)
        table_hit = _lookup_entry(rec, t_chap, t_sec, t_qnum)
        exp_hit = _lookup_entry(rec, e_chap, e_sec, e_qnum)

        if table_hit is not None or exp_hit is not None:
            matched += 1

        if table_hit is not None and table_hit.correct_option:
            if (
                rec.answer.correct_option
                and _normalize_ans_for_compare(rec.answer.correct_option)
                != _normalize_ans_for_compare(table_hit.correct_option)
            ):
                rec.detected_issues.append(
                    f"Answer key conflict: inline '{rec.answer.correct_option}' vs "
                    f"printed key '{table_hit.correct_option}'"
                )
            else:
                rec.answer.correct_option = table_hit.correct_option

        if exp_hit is not None:
            if exp_hit.correct_option:
                rec.answer.explanation_option = exp_hit.correct_option
                if not rec.answer.correct_option:
                    rec.answer.correct_option = exp_hit.correct_option
                elif _normalize_ans_for_compare(rec.answer.correct_option) != _normalize_ans_for_compare(
                    exp_hit.correct_option
                ):
                    conflict_msg = (
                        f"Answer key vs Explanation conflict: Answer Key '{rec.answer.correct_option}' "
                        f"vs Printed Explanation '{exp_hit.correct_option}'"
                    )
                    if conflict_msg not in rec.detected_issues:
                        rec.detected_issues.append(conflict_msg)

        for src_hit in (table_hit, exp_hit):
            if src_hit is not None and src_hit.solution_text:
                sol_clean = src_hit.solution_text.strip()
                if not rec.answer.solution_text:
                    rec.answer.solution_text = sol_clean
                elif sol_clean not in rec.answer.solution_text:
                    rec.answer.solution_text = f"{rec.answer.solution_text}\n{sol_clean}"

        updated.append(rec)

    return updated, matched
