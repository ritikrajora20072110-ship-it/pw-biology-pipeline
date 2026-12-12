#!/usr/bin/env python3
"""Single CLI entry point for the Biology & STEM PDF Parsing & Verification Pipeline.

Usage:
    python run_pipeline.py --input ./data --output ./outputs
    python run_pipeline.py --input ./data --output ./outputs --skip-vlm-verify
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import PipelineConfig, configure_logging
from src.extractor import extract_page
from src.layout_cropper import (
    LayoutCropper,
    promote_question_crops,
    prune_recurring_decorative_crops,
)
from src.report_builder import build_reports
from src.schemas import (
    AnswerKeyEntry,
    ErrorRecord,
    FlagRecord,
    QuestionRecord,
    RunMetrics,
    SubjectRoutingResult,
)
from src.stitcher import (
    assign_chapters_and_exercise_blocks,
    attach_answer_keys,
    stitch_questions,
)
from src.verifier import detect_duplicate_questions, rank_flags, verify_single_pdf
from src.vlm_client import (
    BaseVLMClient,
    UsageSnapshot,
    create_optional_text_llm_client,
    create_visual_verify_client,
    create_vlm_client,
)

logger = logging.getLogger("run_pipeline")


class PipelineCancelledError(Exception):
    """Raised when a running pipeline job is cooperatively stopped by the user."""


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise PipelineCancelledError("Pipeline stopped by user.")


def _cleanup_stale_outputs(output_dir: Path, active_stems: set[str]) -> int:
    """Remove previously saved per-PDF output folders not belonging to the current run."""
    removed = 0
    if not output_dir.exists():
        return 0
    for child in list(output_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name not in active_stems:
            try:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
                logger.info("Removed previous output folder: %s", child.name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not remove stale output folder %s: %s", child, exc)
    return removed


def _write_jsonl(path: Path, records: List[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            if hasattr(rec, "model_dump_json"):
                line = rec.model_dump_json()
            else:
                line = json.dumps(rec, ensure_ascii=False)
            fh.write(line + "\n")


def _write_json_array(path: Path, records: List[object]) -> None:
    """Write a pretty-printed JSON array alongside JSONL for convenient inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        rec.model_dump(mode="json") if hasattr(rec, "model_dump") else rec
        for rec in records
    ]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_existing_extracted_jsonl(path: Path) -> List[QuestionRecord]:
    questions: List[QuestionRecord] = []
    if not path.exists():
        return questions
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                questions.append(QuestionRecord.model_validate_json(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid JSONL line %d in %s: %s", line_no, path, exc)
    return questions


def _discover_pdfs(input_dir: Path) -> List[Path]:
    """Return all PDF files in input_dir sorted deterministically in alphabetical order."""
    if not input_dir.exists():
        return []
    pdfs = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".pdf"
    ]
    return sorted(pdfs, key=lambda p: p.name.lower())


def _extract_single_pdf(
    pdf_path: Path,
    pdf_output_dir: Path,
    cropper: LayoutCropper,
    vlm_client: BaseVLMClient,
    config: PipelineConfig,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[List[QuestionRecord], List[ErrorRecord], int, int, int, int]:
    """Run Task A extraction (render, crop, SoM VLM extract, stitch, attach keys).

    Returns:
        (stitched_questions, errors, pages_total, pages_processed, pages_failed, crops_saved)
    """
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    source_pdf = pdf_path.name
    pdf_output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = pdf_output_dir / "crops"
    # Clear stale crops from previous runs so outputs remain 100% deterministic & questions-only
    if crops_dir.exists():
        shutil.rmtree(crops_dir, ignore_errors=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    errors: List[ErrorRecord] = []
    raw_questions: List[QuestionRecord] = []
    all_answer_keys: List[AnswerKeyEntry] = []
    pages_processed = 0
    pages_failed = 0
    crops_saved = 0
    active_section: Optional[str] = None
    active_chapter: Optional[str] = None
    crop_dhashes: Dict[str, int] = {}
    dhash_pages: Dict[int, set[int]] = {}

    doc = fitz.open(str(pdf_path))
    pages_total = len(doc)
    try:
        for page_idx in range(pages_total):
            _check_cancelled(cancel_event)
            page_num = page_idx + 1
            try:
                page = doc.load_page(page_idx)
                layout = cropper.process_page(
                    pdf_page=page,
                    page_number=page_num,
                    pdf_output_dir=pdf_output_dir,
                )
                _check_cancelled(cancel_event)
                if layout.detected_chapter:
                    active_chapter = layout.detected_chapter
                for reg in layout.regions:
                    crop_dhashes[reg.crop_rel_path] = reg.dhash
                    dhash_pages.setdefault(reg.dhash, set()).add(page_num)

                page_qs, page_keys, active_section, page_type, page_errors = extract_page(
                    source_pdf=source_pdf,
                    layout=layout,
                    vlm_client=vlm_client,
                    active_section=active_section,
                    active_chapter=active_chapter,
                    pdf_page=page,
                    use_fast_local_parser=config.use_fast_local_parser,
                )
                # Promote ONLY question-relevant crops into outputs/<stem>/crops/
                # (theory pages, cover pages, and answer-key-only pages emit zero crops)
                page_crops = promote_question_crops(
                    layout=layout,
                    questions=page_qs,
                    page_type=page_type,
                    pdf_output_dir=pdf_output_dir,
                )
                crops_saved += page_crops

                logger.info(
                    "%s page %d/%d [%s]: %d questions, %d answer keys, %d question crops",
                    source_pdf,
                    page_num,
                    pages_total,
                    page_type,
                    len(page_qs),
                    len(page_keys),
                    page_crops,
                )

                raw_questions.extend(page_qs)
                all_answer_keys.extend(page_keys)
                errors.extend(page_errors)
                if any(e.stage == "vlm_extraction" for e in page_errors):
                    pages_failed += 1
                else:
                    pages_processed += 1
            except PipelineCancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                pages_failed += 1
                logger.exception(
                    "Unhandled error on %s page %d — isolating and continuing",
                    source_pdf,
                    page_num,
                )
                errors.append(
                    ErrorRecord(
                        source_pdf=source_pdf,
                        page_number=page_num,
                        stage="page_processing",
                        reason=str(exc),
                        raw_snippet="",
                    )
                )
    finally:
        doc.close()
        if not config.keep_work_dir:
            work_dir = pdf_output_dir / ".work"
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)

    # Stitch cross-page questions, assign chapter/exercise blocks, prune recurring logos, & attach keys
    stitched = stitch_questions(raw_questions)
    scoped = assign_chapters_and_exercise_blocks(stitched)
    final_questions, keys_matched = attach_answer_keys(scoped, all_answer_keys)
    pruned = prune_recurring_decorative_crops(
        pdf_output_dir=pdf_output_dir,
        crop_dhashes=crop_dhashes,
        dhash_pages=dhash_pages,
        questions=final_questions,
        min_repeat_pages=4,
    )
    crops_saved = max(0, crops_saved - pruned)
    logger.info(
        "%s: extracted %d page fragments -> %d stitched questions (%d answer keys joined, %d crops saved, %d recurring logos pruned)",
        source_pdf,
        len(raw_questions),
        len(final_questions),
        keys_matched,
        crops_saved,
        pruned,
    )

    return final_questions, errors, pages_total, pages_processed, pages_failed, crops_saved


def run_batch_pipeline(
    config: PipelineConfig,
    verify_only: bool = False,
    cancel_event: Optional[threading.Event] = None,
    clean_stale_outputs: bool = False,
) -> List[RunMetrics]:
    """Execute the full pipeline across all PDFs in config.input_dir."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _check_cancelled(cancel_event)

    vlm_client: Optional[BaseVLMClient] = None
    visual_verify_client: Optional[BaseVLMClient] = None
    text_llm_client: Optional[BaseVLMClient] = None
    cropper: Optional[LayoutCropper] = None

    if not verify_only:
        vlm_client = create_vlm_client(config)
        cropper = LayoutCropper(config)
    elif not config.skip_vlm_verify:
        vlm_client = create_vlm_client(config)

    if not config.skip_vlm_verify:
        visual_verify_client = create_visual_verify_client(config, vlm_client)
        if not config.skip_vlm_content_check and config.verify_answers:
            text_llm_client = create_optional_text_llm_client(config)
            if text_llm_client is not None:
                logger.info(
                    "Configured optional text verifier: %s",
                    text_llm_client.model_name,
                )

    # Discover inputs (PDFs in normal mode, or extracted folders in --verify-only mode)
    pdf_targets: List[Tuple[str, Optional[Path], Path]] = []
    if verify_only:
        for child in sorted(config.output_dir.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and (child / "extracted.jsonl").exists():
                pdf_targets.append((f"{child.name}.pdf", None, child))
    else:
        for pdf_path in _discover_pdfs(config.input_dir):
            pdf_targets.append((pdf_path.name, pdf_path, config.output_dir / pdf_path.stem))

    if not pdf_targets:
        logger.warning(
            "No input PDFs found in %s. Place PDF files in %s and re-run.",
            config.input_dir,
            config.input_dir,
        )
        return []

    # Remove old previously-saved PDF report folders when running fresh extraction
    if clean_stale_outputs and not verify_only:
        active_stems = {out_dir.name for _, _, out_dir in pdf_targets}
        _cleanup_stale_outputs(config.output_dir, active_stems)

    # Pass 1: Per-PDF crash-isolated extraction + single-PDF verification
    questions_by_pdf: Dict[str, List[QuestionRecord]] = {}
    routing_by_pdf: Dict[str, Dict[int, SubjectRoutingResult]] = {}
    flags_by_pdf: Dict[str, List[FlagRecord]] = {}
    errors_by_pdf: Dict[str, List[ErrorRecord]] = {}
    output_dir_by_pdf: Dict[str, Path] = {}
    stats_by_pdf: Dict[str, dict] = {}

    for source_pdf, pdf_path, pdf_output_dir in pdf_targets:
        _check_cancelled(cancel_event)
        start_time = time.perf_counter()
        if vlm_client is not None:
            vlm_client.reset_usage()
        if visual_verify_client is not None and visual_verify_client is not vlm_client:
            visual_verify_client.reset_usage()
        if text_llm_client is not None:
            text_llm_client.reset_usage()

        logger.info("=== Processing %s ===", source_pdf)
        pdf_output_dir.mkdir(parents=True, exist_ok=True)
        output_dir_by_pdf[source_pdf] = pdf_output_dir
        pdf_errors: List[ErrorRecord] = []

        try:
            if verify_only:
                questions = _load_existing_extracted_jsonl(pdf_output_dir / "extracted.jsonl")
                # Backfill chapter & exercise_block boundaries for previously extracted JSONL files
                if questions and all(not (q.chapter or "").strip() for q in questions):
                    questions = assign_chapters_and_exercise_blocks(questions)
                # Preserve existing extraction metrics & error log instead of zeroing them out
                prev_metrics_path = pdf_output_dir / "run_metrics.json"
                prev_metrics: dict = {}
                if prev_metrics_path.exists():
                    try:
                        prev_metrics = json.loads(prev_metrics_path.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        prev_metrics = {}
                pages_total = int(
                    prev_metrics.get("pages_total")
                    or max((max(q.pages) for q in questions), default=0)
                )
                pages_processed = int(prev_metrics.get("pages_processed") or pages_total)
                pages_failed = int(prev_metrics.get("pages_failed") or 0)
                crops_dir = pdf_output_dir / "crops"
                crops_saved = (
                    sum(1 for p in crops_dir.glob("*") if p.is_file())
                    if crops_dir.exists()
                    else 0
                )
                err_log_path = pdf_output_dir / "error_log.jsonl"
                if err_log_path.exists():
                    for line in err_log_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            try:
                                pdf_errors.append(ErrorRecord.model_validate_json(line))
                            except Exception:  # noqa: BLE001
                                pass
                prior_usage = UsageSnapshot(
                    calls=int(prev_metrics.get("vlm_calls", 0)),
                    input_tokens=int(prev_metrics.get("input_tokens", 0)),
                    output_tokens=int(prev_metrics.get("output_tokens", 0)),
                    estimated_cost_usd=float(prev_metrics.get("estimated_cost_usd", 0.0)),
                )
            else:
                prior_usage = UsageSnapshot()
                assert pdf_path is not None and cropper is not None and vlm_client is not None
                (
                    questions,
                    pdf_errors,
                    pages_total,
                    pages_processed,
                    pages_failed,
                    crops_saved,
                ) = _extract_single_pdf(
                    pdf_path=pdf_path,
                    pdf_output_dir=pdf_output_dir,
                    cropper=cropper,
                    vlm_client=vlm_client,
                    config=config,
                    cancel_event=cancel_event,
                )
                _check_cancelled(cancel_event)
                # Persist Task A extracted JSONL AND pretty-printed JSON array
                _write_jsonl(pdf_output_dir / "extracted.jsonl", questions)
                _write_json_array(pdf_output_dir / "extracted.json", questions)

            # Persist error log deterministically (zero silent drops)
            _write_jsonl(pdf_output_dir / "error_log.jsonl", pdf_errors)

            _check_cancelled(cancel_event)
            # Task B (single-PDF): Stage 1 Subject Routing + Stage 2 Deep Verification
            pdf_flags, routing_map = verify_single_pdf(
                source_pdf=source_pdf,
                questions=questions,
                config=config,
                pdf_output_dir=pdf_output_dir,
                vlm_client=visual_verify_client or vlm_client,
                text_llm_client=text_llm_client,
            )

            usage = prior_usage
            if vlm_client is not None:
                usage = usage.merge(vlm_client.get_usage())
            if visual_verify_client is not None and visual_verify_client is not vlm_client:
                usage = usage.merge(visual_verify_client.get_usage())
            if text_llm_client is not None:
                usage = usage.merge(text_llm_client.get_usage())

            questions_by_pdf[source_pdf] = questions
            routing_by_pdf[source_pdf] = routing_map
            flags_by_pdf[source_pdf] = pdf_flags
            errors_by_pdf[source_pdf] = pdf_errors
            stats_by_pdf[source_pdf] = {
                "runtime_seconds": time.perf_counter() - start_time,
                "pages_total": pages_total,
                "pages_processed": pages_processed,
                "pages_failed": pages_failed,
                "crops_saved": crops_saved,
                "usage": usage,
            }
        except PipelineCancelledError:
            # Remove incomplete partial folder from cancelled extraction so stale broken reports aren't left behind
            if not verify_only and pdf_output_dir.exists():
                shutil.rmtree(pdf_output_dir, ignore_errors=True)
            raise
        except Exception as exc:  # noqa: BLE001
            # Crash isolation: one broken PDF never stops remaining PDFs
            logger.exception("Fatal error processing PDF %s — isolating and continuing", source_pdf)
            pdf_errors.append(
                ErrorRecord(
                    source_pdf=source_pdf,
                    page_number=None,
                    stage="pdf_level",
                    reason=str(exc),
                    raw_snippet="",
                )
            )
            _write_jsonl(pdf_output_dir / "error_log.jsonl", pdf_errors)
            questions_by_pdf[source_pdf] = []
            routing_by_pdf[source_pdf] = {}
            flags_by_pdf[source_pdf] = []
            errors_by_pdf[source_pdf] = pdf_errors
            stats_by_pdf[source_pdf] = {
                "runtime_seconds": time.perf_counter() - start_time,
                "pages_total": 0,
                "pages_processed": 0,
                "pages_failed": 1,
                "crops_saved": 0,
                "usage": UsageSnapshot(),
            }

    # Pass 2: Within-PDF and Cross-PDF semantic duplicate detection (all-MiniLM-L6-v2)
    _check_cancelled(cancel_event)
    dup_start = time.perf_counter()
    dup_flags_by_pdf = detect_duplicate_questions(
        questions_by_pdf=questions_by_pdf,
        routing_by_pdf=routing_by_pdf,
        similarity_threshold=config.duplicate_similarity_threshold,
        embedding_model_name=config.embedding_model_name,
    )
    dup_elapsed_per_pdf = (time.perf_counter() - dup_start) / max(1, len(questions_by_pdf))

    # Pass 3: Deterministic ranking, sync QA issues onto QuestionRecords, HTML/CSV reports & metrics
    all_metrics: List[RunMetrics] = []
    for source_pdf in sorted(questions_by_pdf.keys(), key=lambda s: s.lower()):
        pdf_output_dir = output_dir_by_pdf[source_pdf]
        combined_flags = flags_by_pdf[source_pdf] + dup_flags_by_pdf.get(source_pdf, [])
        ranked_flags = rank_flags(combined_flags)

        # Sync per-question QA issues into QuestionRecord.detected_issues (Task A #7)
        # so extracted.json / extracted.jsonl are self-contained with all noticed problems.
        flags_by_qnum: Dict[str, List[str]] = {}
        for f in ranked_flags:
            qkey = f.question_number.strip().lower()
            if qkey and qkey not in {"orphan_img", "missing", "unknown"}:
                entry = f"[{f.severity}/{f.category}] {f.issue_summary}"
                flags_by_qnum.setdefault(qkey, [])
                if entry not in flags_by_qnum[qkey]:
                    flags_by_qnum[qkey].append(entry)

        updated_qs = questions_by_pdf[source_pdf]
        if updated_qs:
            for q in updated_qs:
                qkey = q.question_number.strip().lower()
                # Preserve non-QA extraction notes and append deduplicated QA summaries
                base_notes = [n for n in q.detected_issues if not n.startswith("[")]
                q.detected_issues = base_notes + flags_by_qnum.get(qkey, [])
            _write_jsonl(pdf_output_dir / "extracted.jsonl", updated_qs)
            _write_json_array(pdf_output_dir / "extracted.json", updated_qs)

        sev_counts = Counter(f.severity for f in ranked_flags)
        st = stats_by_pdf[source_pdf]
        usage: UsageSnapshot = st["usage"]
        total_runtime = round(st["runtime_seconds"] + dup_elapsed_per_pdf, 3)

        metrics = RunMetrics(
            source_pdf=source_pdf,
            runtime_seconds=total_runtime,
            pages_total=st["pages_total"],
            pages_processed=st["pages_processed"],
            pages_failed=st["pages_failed"],
            questions_extracted=len(questions_by_pdf[source_pdf]),
            crops_saved=st["crops_saved"],
            flags_total=len(ranked_flags),
            flags_by_severity={
                "Critical": sev_counts.get("Critical", 0),
                "High": sev_counts.get("High", 0),
                "Medium": sev_counts.get("Medium", 0),
                "Low": sev_counts.get("Low", 0),
            },
            vlm_provider=config.vlm_provider,
            vlm_model=config.vlm_model,
            text_verifier_model=config.openai_text_model,
            vlm_calls=usage.calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            estimated_cost_usd=usage.estimated_cost_usd,
        )

        # Write run_metrics.json
        (pdf_output_dir / "run_metrics.json").write_text(
            metrics.model_dump_json(indent=2),
            encoding="utf-8",
        )

        # Build self-contained report.html and companion report.csv
        build_reports(
            source_pdf=source_pdf,
            questions=questions_by_pdf[source_pdf],
            ranked_flags=ranked_flags,
            routing_by_idx=routing_by_pdf[source_pdf],
            pdf_output_dir=pdf_output_dir,
            templates_dir=config.templates_dir,
            metrics=metrics,
            errors=errors_by_pdf[source_pdf],
        )

        all_metrics.append(metrics)

    return all_metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Biology & STEM PDF Parsing, Subject-Aware Verification, "
            "and Editor Review Report Pipeline"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./data"),
        help="Input directory containing PDF files (processed alphabetically). Default: ./data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./outputs"),
        help="Output directory for per-PDF JSONL, crops, reports, and metrics. Default: ./outputs",
    )
    parser.add_argument(
        "--skip-vlm-verify",
        action="store_true",
        help="Skip VLM visual-label verification calls during QA.",
    )
    parser.add_argument(
        "--skip-vlm-content-check",
        action="store_true",
        default=True,
        help="Disable LLM/VLM answer-key guessing & biological judging (ENABLED by default to prevent AI hallucination false alarms).",
    )
    parser.add_argument(
        "--verify-answers",
        action="store_true",
        help="Explicitly opt-in to experimental LLM blind-solve answer verification (OFF by default).",
    )
    parser.add_argument(
        "--use-paddleocr-fallback",
        action="store_true",
        default=None,
        help="Enable optional PaddleOCR / PP-Structure fallback for blurry or skewed scanned pages.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Page render resolution in DPI (recommended 200-300). Default: 250",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default=None,
        help="Override configured VLM model name (e.g. gemini-2.5-flash or gemini-2.5-pro).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip extraction and re-run verification + report generation on existing extracted.jsonl files.",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep temporary rendered page PNGs and Set-of-Mark overlays inside outputs/<pdf_stem>/.work/.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)

    config = PipelineConfig.from_env(
        input_dir=args.input,
        output_dir=args.output,
        skip_vlm_verify=args.skip_vlm_verify,
        skip_vlm_content_check=(not args.verify_answers) and args.skip_vlm_content_check,
        verify_answers=args.verify_answers,
        use_paddleocr_fallback=args.use_paddleocr_fallback,
        render_dpi=args.dpi,
        vlm_model=args.vlm_model,
    )
    config.keep_work_dir = args.keep_work_dir

    metrics_list = run_batch_pipeline(config=config, verify_only=args.verify_only)
    if not metrics_list:
        return 0

    print("\n" + "=" * 88)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 88)
    header = f"{'PDF':<28} {'Pages':>7} {'Qs':>5} {'Crops':>6} {'Flags':>6} {'Crit':>5} {'Time(s)':>8} {'Cost($)':>9}"
    print(header)
    print("-" * 88)
    for m in metrics_list:
        print(
            f"{m.source_pdf[:27]:<28} "
            f"{m.pages_processed:>3}/{m.pages_total:<3} "
            f"{m.questions_extracted:>5} "
            f"{m.crops_saved:>6} "
            f"{m.flags_total:>6} "
            f"{m.flags_by_severity.get('Critical', 0):>5} "
            f"{m.runtime_seconds:>8.2f} "
            f"{m.estimated_cost_usd:>9.4f}"
        )
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
