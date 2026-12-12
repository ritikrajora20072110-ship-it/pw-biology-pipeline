"""Visual consistency specialist checker (deterministic triggers + targeted VLM check).

Covers:
- Missing required figures/graphs/diagrams (requires_visual=True with no linked crop)
- Empty option text without an attached option image
- Duplicate crop assigned to multiple options
- Missing/unreadable crop files on disk
- Targeted VLM inspection of linked cropped images vs. question text, diagram labels,
  and option-image alignment.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from src.schemas import (
    FlagRecord,
    QuestionRecord,
    SubjectRoutingResult,
    VisualVerificationResponse,
)
from src.vlm_client import BaseVLMClient

logger = logging.getLogger(__name__)

VISUAL_VERIFY_SYSTEM = (
    "You are a meticulous STEM & Biology exam quality-assurance editor verifying "
    "cropped figures and option images against extracted question text. Be conservative: "
    "if an image is ambiguous or partially unclear, answer 'unsure' instead of guessing."
)


def _resolve_crop_path(pdf_output_dir: Optional[Path], rel_path: str) -> Optional[Path]:
    if not rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if pdf_output_dir is not None:
        candidate = pdf_output_dir / p
        if candidate.exists():
            return candidate
        # Also tolerate paths stored as outputs/<stem>/crops/...
        by_name = pdf_output_dir / "crops" / p.name
        if by_name.exists():
            return by_name
        return candidate
    return p


def _build_visual_verify_prompt(question: QuestionRecord, image_labels: List[str]) -> str:
    opts_block = "\n".join(
        f"  Option {o.label}: text={o.text!r}, images={o.image_paths}"
        for o in question.options
    )
    img_block = "\n".join(f"  Image #{i + 1}: {desc}" for i, desc in enumerate(image_labels))
    return f"""Inspect the attached cropped image(s) for Question {question.question_number} and compare them against the extracted text below.

Attached images (in order):
{img_block}

Question Stem:
{question.question_text}

Options:
{opts_block or '  (No options)'}

Printed Answer: {question.answer.correct_option or 'None'}

Check carefully:
1. `diagram_matches_stem`: Does the cropped figure/graph genuinely match what the stem describes? ("yes", "no", or "unsure")
2. `missing_or_mismatched_labels`: If the stem/options refer to specific diagram labels (e.g., A, B, C, D, X, Y, P, Q), list any labels that are missing from or clearly contradict the crop.
3. `option_image_alignment_ok`: If option images are present, do they appear properly aligned to their option labels without swapped/cut-off visuals? ("yes", "no", or "unsure")
4. `misaligned_options`: List option labels whose attached image appears wrong or swapped.
5. `crop_quality_issue`: Describe if any crop is severely cut off, contains unrelated adjacent questions, or is illegible; otherwise null.
6. `confidence`: 0.0 to 1.0 reflecting your certainty."""


def check_visual_consistency(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
    pdf_output_dir: Optional[Path] = None,
    vlm_client: Optional[BaseVLMClient] = None,
    skip_vlm_verify: bool = False,
) -> List[FlagRecord]:
    """Run deterministic visual checks plus optional targeted VLM visual verification."""
    flags: List[FlagRecord] = []

    all_linked_paths: List[str] = [img.file_path for img in question.images]
    for opt in question.options:
        for p in opt.image_paths:
            if p not in all_linked_paths:
                all_linked_paths.append(p)

    primary_evidence_img: Optional[str] = all_linked_paths[0] if all_linked_paths else None

    # 1. Text references a figure/diagram/graph but NO crop is linked
    if routing.requires_visual and not all_linked_paths:
        cues = ", ".join(routing.visual_cues_found) if routing.visual_cues_found else "visual cue"
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="image_text_consistency",
                severity="Critical",
                confidence=0.95,
                decision_mode="automated",
                uncertainty_status="certain",
                checker_name="visual_checker:missing_figure",
                issue_summary=(
                    f"Question references a visual ({cues}) but no cropped image is linked."
                ),
                evidence_text=question.question_text[:220],
                evidence_image_path=None,
                recommended_action=(
                    "Inspect page(s) in source PDF, crop the missing figure/graph/option images, "
                    "and link them to this question."
                ),
            )
        )

    # 2. Option has empty text AND no linked option image
    for opt in question.options:
        if not opt.text.strip() and not opt.image_paths:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="image_text_consistency",
                    severity="Critical",
                    confidence=0.96,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="visual_checker:empty_option_visual",
                    issue_summary=(
                        f"Option {opt.label} has neither text nor an attached option image."
                    ),
                    evidence_text=f"Option {opt.label}: text='', image_paths=[]",
                    evidence_image_path=primary_evidence_img,
                    recommended_action=(
                        f"Check source PDF for Option {opt.label} — likely an uncropped image option or missed OCR text."
                    ),
                )
            )

    # 3. Duplicate crop assigned to multiple distinct options
    crop_to_options: Dict[str, List[str]] = defaultdict(list)
    for opt in question.options:
        for img_path in opt.image_paths:
            crop_to_options[img_path].append(opt.label)
    for img_path, opt_labels in crop_to_options.items():
        unique_labels = sorted(set(opt_labels))
        if len(unique_labels) > 1:
            flags.append(
                FlagRecord(
                    flag_id="",
                    source_pdf=question.source_pdf,
                    question_number=question.question_number or "UNKNOWN",
                    pages=list(question.pages),
                    routed_subjects=routing.all_subjects,
                    category="image_text_consistency",
                    severity="High",
                    confidence=0.96,
                    decision_mode="automated",
                    uncertainty_status="certain",
                    checker_name="visual_checker:duplicate_option_crop",
                    issue_summary=(
                        f"Identical crop '{img_path}' assigned to multiple options: "
                        f"{', '.join(unique_labels)}."
                    ),
                    evidence_text=f"Shared crop path: {img_path} across options {unique_labels}",
                    evidence_image_path=img_path,
                    recommended_action=(
                        "Split or re-link the distinct option images so each option points to its own crop."
                    ),
                )
            )

    # 4. Verify referenced crop files actually exist on disk (when pdf_output_dir is known)
    valid_crop_files: List[tuple[str, str, Path]] = []
    if pdf_output_dir is not None:
        img_placement_map = {img.file_path: img.placement for img in question.images}
        for rel_path in all_linked_paths:
            resolved = _resolve_crop_path(pdf_output_dir, rel_path)
            if resolved is None or not resolved.exists():
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="Critical",
                        confidence=1.0,
                        decision_mode="automated",
                        uncertainty_status="certain",
                        checker_name="visual_checker:missing_crop_file",
                        issue_summary=f"Linked crop file '{rel_path}' does not exist on disk.",
                        evidence_text=f"Expected crop at: {resolved}",
                        evidence_image_path=None,
                        recommended_action="Re-run cropping stage or repair broken image file path.",
                    )
                )
            else:
                placement = img_placement_map.get(rel_path, "stem")
                valid_crop_files.append((rel_path, placement, resolved))

    # 5. Targeted VLM visual consistency inspection (image-text & option-image alignment)
    if (
        not skip_vlm_verify
        and vlm_client is not None
        and vlm_client.supports_vision
        and valid_crop_files
    ):
        image_paths = [item[2] for item in valid_crop_files[:6]]
        image_descs = [f"{item[0]} (placement={item[1]})" for item in valid_crop_files[:6]]
        prompt = _build_visual_verify_prompt(question, image_descs)

        try:
            vres: VisualVerificationResponse = vlm_client.generate_structured(
                prompt=prompt,
                response_model=VisualVerificationResponse,
                images=image_paths,
                system_instruction=VISUAL_VERIFY_SYSTEM,
            )

            if vres.diagram_matches_stem == "no":
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="High",
                        confidence=vres.confidence,
                        decision_mode="human_review_required",
                        uncertainty_status="likely",
                        checker_name="visual_checker:vlm",
                        issue_summary="Cropped figure appears inconsistent with the question stem.",
                        evidence_text=vres.reasoning[:300],
                        evidence_image_path=valid_crop_files[0][0],
                        recommended_action="Compare linked crop against source PDF page and re-link if swapped.",
                    )
                )
            elif vres.diagram_matches_stem == "unsure":
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="Medium",
                        confidence=min(vres.confidence, 0.65),
                        decision_mode="human_review_required",
                        uncertainty_status="unsure",
                        checker_name="visual_checker:vlm",
                        issue_summary="VLM is unsure whether the linked figure matches the question stem.",
                        evidence_text=vres.reasoning[:300],
                        evidence_image_path=valid_crop_files[0][0],
                        recommended_action="Human editor should visually confirm figure-to-question pairing.",
                    )
                )

            if vres.missing_or_mismatched_labels:
                labels_str = ", ".join(vres.missing_or_mismatched_labels[:8])
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="High",
                        confidence=vres.confidence,
                        decision_mode="human_review_required",
                        uncertainty_status="likely",
                        checker_name="visual_checker:vlm_labels",
                        issue_summary=f"Diagram label mismatch — missing/unclear labels: {labels_str}",
                        evidence_text=vres.reasoning[:300],
                        evidence_image_path=valid_crop_files[0][0],
                        recommended_action="Inspect crop edges for clipped labels or wrong figure attachment.",
                    )
                )

            if vres.option_image_alignment_ok == "no" or vres.misaligned_options:
                bad_opts = ", ".join(vres.misaligned_options) or "unspecified"
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="High",
                        confidence=vres.confidence,
                        decision_mode="human_review_required",
                        uncertainty_status="likely",
                        checker_name="visual_checker:vlm_options",
                        issue_summary=f"Option-image alignment issue detected on option(s): {bad_opts}",
                        evidence_text=vres.reasoning[:300],
                        evidence_image_path=valid_crop_files[0][0],
                        recommended_action="Verify each option image belongs to its assigned A/B/C/D label.",
                    )
                )

            if vres.crop_quality_issue:
                flags.append(
                    FlagRecord(
                        flag_id="",
                        source_pdf=question.source_pdf,
                        question_number=question.question_number or "UNKNOWN",
                        pages=list(question.pages),
                        routed_subjects=routing.all_subjects,
                        category="image_text_consistency",
                        severity="Medium",
                        confidence=vres.confidence,
                        decision_mode="human_review_required",
                        uncertainty_status="likely",
                        checker_name="visual_checker:vlm_quality",
                        issue_summary=f"Crop quality issue: {vres.crop_quality_issue[:140]}",
                        evidence_text=vres.reasoning[:260],
                        evidence_image_path=valid_crop_files[0][0],
                        recommended_action="Re-crop figure with adjusted bounding box padding from source page.",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VLM visual verification skipped for %s Q%s due to error: %s",
                question.source_pdf,
                question.question_number,
                exc,
            )

    return flags
