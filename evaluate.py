#!/usr/bin/env python3
"""Task C Evaluation Harness — compares pipeline outputs against hand-checked ground truth.

Computes:
1. Extraction accuracy (%) separately for question_text, options, and answer
2. Image-linking accuracy (%) — exact match on right question AND right slot
3. Verification layer precision, recall, and F1 (overall & by check category)
4. Per-PDF runtime, token usage, and estimated USD cost (from run_metrics.json)
5. Aggregated top failure modes ready to paste into evaluation/evaluation_note_template.md

Usage:
    python evaluate.py --ground-truth evaluation/eval_ground_truth.json --outputs ./outputs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.extractor import normalize_option_label
from src.schemas import QuestionRecord
from src.stitcher import normalize_question_number


def _normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text).strip())
    return cleaned


def _text_similarity(a: str, b: str) -> float:
    na, nb = _normalize_text(a), _normalize_text(b)
    if na == nb:
        return 1.0
    if not na or not nb:
        return 0.0
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(na, nb)) / 100.0
    except ImportError:
        import difflib

        return difflib.SequenceMatcher(None, na, nb).ratio()


def _load_extracted_records(jsonl_path: Path) -> Dict[str, QuestionRecord]:
    """Load extracted.jsonl indexed by normalized question_number."""
    records: Dict[str, QuestionRecord] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            rec = QuestionRecord.model_validate_json(raw)
            key = normalize_question_number(rec.question_number)
            if key:
                records[key] = rec
    return records


def _load_report_flags(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path, dtype=str).fillna("")
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _extract_image_slots(rec: QuestionRecord) -> Set[Tuple[str, str]]:
    """Return set of (placement, crop_basename) pairs linked on a QuestionRecord."""
    slots: Set[Tuple[str, str]] = set()
    for img in rec.images:
        slots.add((img.placement, Path(img.file_path).name))
    for opt in rec.options:
        placement = f"option_{normalize_option_label(opt.label)}"
        for p in opt.image_paths:
            slots.add((placement, Path(p).name))
    return slots


def _options_match(
    gt_options: List[Dict[str, Any]],
    pred_rec: QuestionRecord,
    text_threshold: float,
) -> Tuple[bool, str]:
    """Compare ground truth options against predicted OptionItems."""
    if len(gt_options) != len(pred_rec.options):
        return False, f"option_count_mismatch(gt={len(gt_options)}, pred={len(pred_rec.options)})"

    pred_by_label = {
        normalize_option_label(o.label): o for o in pred_rec.options
    }
    for gt_opt in gt_options:
        lbl = normalize_option_label(str(gt_opt.get("label", "")))
        pred_opt = pred_by_label.get(lbl)
        if pred_opt is None:
            return False, f"missing_option_label({lbl})"
        gt_txt = _normalize_text(gt_opt.get("text", ""))
        pred_txt = _normalize_text(pred_opt.text)
        if gt_txt or pred_txt:
            sim = _text_similarity(gt_txt, pred_txt)
            if sim < text_threshold:
                return False, f"option_text_mismatch({lbl}, sim={sim:.2f})"
    return True, "ok"


def _image_links_match(
    gt_images: List[Dict[str, Any]],
    pred_rec: QuestionRecord,
) -> Tuple[bool, str]:
    """Exact match on right question AND right slot (stem vs specific option).

    If ground truth specifies `file_name` / `file_path`, requires both slot AND
    basename match; if ground truth only specifies `placement` (and optional `count`),
    verifies exact slot-set match.
    """
    pred_slots_with_file = _extract_image_slots(pred_rec)
    pred_slot_counts = Counter(slot for slot, _ in pred_slots_with_file)

    if not gt_images:
        if not pred_slots_with_file:
            return True, "ok"
        return False, f"spurious_image_linked({sorted(pred_slot_counts.keys())})"

    gt_has_filenames = any(
        bool(item.get("file_name") or item.get("file_path")) for item in gt_images
    )
    if gt_has_filenames:
        gt_pairs: Set[Tuple[str, str]] = set()
        for item in gt_images:
            slot = str(item["placement"])
            fname = Path(str(item.get("file_name") or item.get("file_path"))).name
            gt_pairs.add((slot, fname))
        if gt_pairs == pred_slots_with_file:
            return True, "ok"
        missing = gt_pairs - pred_slots_with_file
        extra = pred_slots_with_file - gt_pairs
        if missing and extra:
            return False, "wrong_image_slot_or_file"
        if missing:
            return False, "missing_expected_image_link"
        return False, "extra_image_link"

    gt_slot_counts = Counter(str(item["placement"]) for item in gt_images)
    if gt_slot_counts == pred_slot_counts:
        return True, "ok"
    if not pred_slot_counts:
        return False, "missing_expected_image_link"
    return False, f"image_slot_mismatch(gt={dict(gt_slot_counts)}, pred={dict(pred_slot_counts)})"


def evaluate_pipeline(
    ground_truth_path: Path,
    outputs_dir: Path,
    text_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Run full Task C evaluation against ground truth JSON and outputs directory."""
    gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    pdf_entries: List[Dict[str, Any]] = gt_data.get("pdfs", [])

    total_gt_questions = 0
    matched_questions_found = 0
    stem_correct = 0
    options_correct = 0
    answer_eligible = 0
    answer_correct = 0

    image_eval_total = 0
    image_links_exact = 0

    failure_counter: Counter[str] = Counter()

    # Verification precision/recall counters
    ver_tp = 0
    ver_fp = 0
    ver_fn = 0
    ver_by_category: Dict[str, Counter[str]] = {}

    per_pdf_rows: List[Dict[str, Any]] = []
    runtime_cost_rows: List[Dict[str, Any]] = []

    for pdf_entry in pdf_entries:
        source_pdf = str(pdf_entry["source_pdf"])
        pdf_stem = Path(source_pdf).stem
        pdf_out_dir = outputs_dir / pdf_stem

        pred_records = _load_extracted_records(pdf_out_dir / "extracted.jsonl")
        flags_df = _load_report_flags(pdf_out_dir / "report.csv")

        # Load run_metrics.json if present
        metrics_path = pdf_out_dir / "run_metrics.json"
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            runtime_cost_rows.append(
                {
                    "source_pdf": source_pdf,
                    "pages_processed": m.get("pages_processed", 0),
                    "questions_extracted": m.get("questions_extracted", 0),
                    "runtime_seconds": round(float(m.get("runtime_seconds", 0.0)), 2),
                    "input_tokens": int(m.get("input_tokens", 0)),
                    "output_tokens": int(m.get("output_tokens", 0)),
                    "estimated_cost_usd": round(float(m.get("estimated_cost_usd", 0.0)), 4),
                }
            )

        pdf_gt_qs = pdf_entry.get("questions", [])
        pdf_q_total = len(pdf_gt_qs)
        pdf_stem_ok = 0
        pdf_opt_ok = 0
        pdf_ans_total = 0
        pdf_ans_ok = 0
        pdf_img_total = 0
        pdf_img_ok = 0

        for gt_q in pdf_gt_qs:
            total_gt_questions += 1
            qnum_raw = str(gt_q["question_number"])
            q_key = normalize_question_number(qnum_raw)
            pred = pred_records.get(q_key)

            gt_images = gt_q.get("images", [])
            has_gt_images = bool(gt_images)
            image_eval_total += 1
            pdf_img_total += 1

            gt_ans_raw = gt_q.get("correct_option")
            if gt_ans_raw is not None and str(gt_ans_raw).strip():
                answer_eligible += 1
                pdf_ans_total += 1

            if pred is None:
                failure_counter["missed_question_not_extracted"] += 1
                if has_gt_images:
                    failure_counter["missing_expected_image_link"] += 1
                continue

            matched_questions_found += 1

            # 1a. Question stem text accuracy
            stem_sim = _text_similarity(gt_q.get("question_text", ""), pred.question_text)
            if stem_sim >= text_threshold:
                stem_correct += 1
                pdf_stem_ok += 1
            else:
                failure_counter["question_text_mismatch_or_ocr_error"] += 1

            # 1b. Options accuracy
            opt_ok, opt_reason = _options_match(
                gt_q.get("options", []), pred, text_threshold=text_threshold
            )
            if opt_ok:
                options_correct += 1
                pdf_opt_ok += 1
            else:
                failure_counter[opt_reason.split("(")[0]] += 1

            # 1c. Answer accuracy (among questions with ground truth printed answer)
            if gt_ans_raw is not None and str(gt_ans_raw).strip():
                gt_ans = normalize_option_label(str(gt_ans_raw))
                pred_ans = (
                    normalize_option_label(pred.answer.correct_option)
                    if pred.answer.correct_option
                    else ""
                )
                if pred_ans == gt_ans:
                    answer_correct += 1
                    pdf_ans_ok += 1
                elif not pred_ans:
                    failure_counter["missing_answer_key_join"] += 1
                else:
                    failure_counter["wrong_answer_key_extracted"] += 1

            # 2. Image-linking exact accuracy (right question + right slot)
            img_ok, img_reason = _image_links_match(gt_images, pred)
            if img_ok:
                image_links_exact += 1
                pdf_img_ok += 1
            else:
                failure_counter[img_reason.split("(")[0]] += 1

        # 3. Verification Precision & Recall (scoped to evaluated ground-truth questions)
        gt_q_keys = {normalize_question_number(str(q["question_number"])) for q in pdf_gt_qs}
        gt_issues_set: Set[Tuple[str, str]] = set()
        for issue in pdf_entry.get("ground_truth_issues", []):
            iq = normalize_question_number(str(issue["question_number"]))
            icat = str(issue["category"]).strip()
            gt_issues_set.add((iq, icat))

        pred_issues_set: Set[Tuple[str, str]] = set()
        if not flags_df.empty and "question_number" in flags_df.columns:
            for _, row in flags_df.iterrows():
                pq = normalize_question_number(str(row["question_number"]))
                pcat = str(row.get("category", "")).strip()
                # Evaluate flags targeting the annotated sample (plus orphan/gap alerts if in GT)
                if pq in gt_q_keys or (pq, pcat) in gt_issues_set:
                    pred_issues_set.add((pq, pcat))

        pdf_tp_set = gt_issues_set & pred_issues_set
        pdf_fp_set = pred_issues_set - gt_issues_set
        pdf_fn_set = gt_issues_set - pred_issues_set

        ver_tp += len(pdf_tp_set)
        ver_fp += len(pdf_fp_set)
        ver_fn += len(pdf_fn_set)

        for _, cat in pdf_tp_set:
            ver_by_category.setdefault(cat, Counter())["tp"] += 1
        for _, cat in pdf_fp_set:
            ver_by_category.setdefault(cat, Counter())["fp"] += 1
            failure_counter[f"verifier_false_positive:{cat}"] += 1
        for _, cat in pdf_fn_set:
            ver_by_category.setdefault(cat, Counter())["fn"] += 1
            failure_counter[f"verifier_missed_issue:{cat}"] += 1

        per_pdf_rows.append(
            {
                "source_pdf": source_pdf,
                "gt_questions": pdf_q_total,
                "stem_acc_pct": round(100.0 * pdf_stem_ok / max(1, pdf_q_total), 2),
                "options_acc_pct": round(100.0 * pdf_opt_ok / max(1, pdf_q_total), 2),
                "answer_acc_pct": round(100.0 * pdf_ans_ok / max(1, pdf_ans_total), 2)
                if pdf_ans_total
                else None,
                "image_link_acc_pct": round(100.0 * pdf_img_ok / max(1, pdf_img_total), 2),
            }
        )

    precision = ver_tp / (ver_tp + ver_fp) if (ver_tp + ver_fp) > 0 else 0.0
    recall = ver_tp / (ver_tp + ver_fn) if (ver_tp + ver_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    category_breakdown: List[Dict[str, Any]] = []
    for cat in ("completeness", "text_quality", "image_text_consistency", "content_correctness"):
        c = ver_by_category.get(cat, Counter())
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        category_breakdown.append(
            {
                "category": cat,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision_pct": round(100.0 * p, 2),
                "recall_pct": round(100.0 * r, 2),
            }
        )

    summary: Dict[str, Any] = {
        "ground_truth_pdfs": len(pdf_entries),
        "ground_truth_questions": total_gt_questions,
        "questions_matched": matched_questions_found,
        "meets_task_c_minimum": len(pdf_entries) >= 2 and total_gt_questions >= 40,
        "extraction_accuracy": {
            "question_text_pct": round(100.0 * stem_correct / max(1, total_gt_questions), 2),
            "options_pct": round(100.0 * options_correct / max(1, total_gt_questions), 2),
            "answer_pct": round(100.0 * answer_correct / max(1, answer_eligible), 2)
            if answer_eligible
            else None,
            "answer_evaluated_count": answer_eligible,
        },
        "image_linking_accuracy_pct": round(
            100.0 * image_links_exact / max(1, image_eval_total), 2
        ),
        "verification": {
            "tp": ver_tp,
            "fp": ver_fp,
            "fn": ver_fn,
            "precision_pct": round(100.0 * precision, 2),
            "recall_pct": round(100.0 * recall, 2),
            "f1_pct": round(100.0 * f1, 2),
            "by_category": category_breakdown,
        },
        "per_pdf_accuracy": per_pdf_rows,
        "runtime_and_cost": runtime_cost_rows,
        "top_failure_modes": [
            {"failure_mode": mode, "count": cnt}
            for mode, cnt in failure_counter.most_common(10)
        ],
    }
    return summary


def format_markdown_report(summary: Dict[str, Any]) -> str:
    """Format Task C metrics as paste-ready Markdown tables for evaluation_note_template.md."""
    ext = summary["extraction_accuracy"]
    ver = summary["verification"]

    lines = [
        "## Automated Task C Evaluation Summary",
        "",
        f"- **PDFs Evaluated:** {summary['ground_truth_pdfs']}",
        f"- **Ground-Truth Questions Evaluated:** {summary['ground_truth_questions']} "
        f"(meets >=40 across >=2 PDFs: `{'YES' if summary['meets_task_c_minimum'] else 'NO — expand ground truth'}`)",
        "",
        "### 1. Extraction & Image-Linking Accuracy",
        "",
        "| Metric | Accuracy (%) | Notes |",
        "| --- | ---: | --- |",
        f"| Question Text Extraction | {ext['question_text_pct']:.2f}% | Matched >= 0.95 normalized similarity |",
        f"| Options Extraction | {ext['options_pct']:.2f}% | Exact count, labels & option texts |",
        f"| Answer Key / Solution Join | {ext['answer_pct']:.2f}% | Evaluated on {ext['answer_evaluated_count']} answered questions |"
        if ext["answer_pct"] is not None
        else "| Answer Key / Solution Join | N/A | No ground-truth answers supplied |",
        f"| **Image-Linking Accuracy** | **{summary['image_linking_accuracy_pct']:.2f}%** | Exact match on question AND slot (stem vs option) |",
        "",
        "### 2. Verification Layer Precision & Recall",
        "",
        "| Category | TP | FP | FN | Precision (%) | Recall (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ver["by_category"]:
        lines.append(
            f"| `{row['category']}` | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{row['precision_pct']:.2f}% | {row['recall_pct']:.2f}% |"
        )
    lines.append(
        f"| **Overall** | **{ver['tp']}** | **{ver['fp']}** | **{ver['fn']}** | "
        f"**{ver['precision_pct']:.2f}%** | **{ver['recall_pct']:.2f}%** |"
    )

    if summary["runtime_and_cost"]:
        lines.extend(
            [
                "",
                "### 3. Runtime, Token Usage & Cost per PDF",
                "",
                "| PDF | Pages | Questions | Runtime (s) | Input Tokens | Output Tokens | Est. Cost (USD) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rc in summary["runtime_and_cost"]:
            lines.append(
                f"| {rc['source_pdf']} | {rc['pages_processed']} | {rc['questions_extracted']} | "
                f"{rc['runtime_seconds']:.2f} | {rc['input_tokens']} | {rc['output_tokens']} | "
                f"${rc['estimated_cost_usd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "### 4. Aggregated Top Failure Modes",
            "",
            "| Rank | Failure Mode | Count |",
            "| ---: | --- | ---: |",
        ]
    )
    if summary["top_failure_modes"]:
        for idx, item in enumerate(summary["top_failure_modes"], start=1):
            lines.append(f"| {idx} | `{item['failure_mode']}` | {item['count']} |")
    else:
        lines.append("| 1 | None (100% match on evaluated set) | 0 |")

    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task C Evaluation Harness for Biology & STEM PDF Pipeline"
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="Path to hand-checked ground truth JSON (e.g. evaluation/eval_ground_truth.json)",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=Path("./outputs"),
        help="Path to pipeline outputs directory. Default: ./outputs",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=0.95,
        help="Normalized string similarity threshold for text match. Default: 0.95",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full evaluation metrics JSON.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to save paste-ready Markdown summary tables.",
    )
    args = parser.parse_args(argv)

    if not args.ground_truth.exists():
        print(f"ERROR: Ground truth file not found: {args.ground_truth}", file=sys.stderr)
        return 1

    summary = evaluate_pipeline(
        ground_truth_path=args.ground_truth,
        outputs_dir=args.outputs,
        text_threshold=args.text_threshold,
    )
    md_report = format_markdown_report(summary)
    print(md_report)

    if not summary["meets_task_c_minimum"]:
        print(
            "NOTE: Task C requires >= 40 hand-checked questions across >= 2 PDFs. "
            f"Current ground truth contains {summary['ground_truth_questions']} question(s) "
            f"across {summary['ground_truth_pdfs']} PDF(s).",
            file=sys.stderr,
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON metrics to {args.json_out}")

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_report, encoding="utf-8")
        print(f"Saved Markdown tables to {args.markdown_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
