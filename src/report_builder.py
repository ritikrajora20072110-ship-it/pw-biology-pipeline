"""Risk-ranked HTML (Jinja2) and companion CSV (Pandas) report generator."""

from __future__ import annotations

import base64
import logging
import mimetypes
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.schemas import (
    ErrorRecord,
    FlagRecord,
    QuestionRecord,
    RunMetrics,
    SubjectRoutingResult,
)

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "rank",
    "flag_id",
    "source_pdf",
    "question_number",
    "pages",
    "routed_subjects",
    "category",
    "severity",
    "confidence",
    "risk_score",
    "decision_mode",
    "uncertainty_status",
    "checker_name",
    "issue_summary",
    "evidence_text",
    "evidence_image_path",
    "recommended_action",
]


def _embed_image_data_uri(
    pdf_output_dir: Path,
    rel_image_path: Optional[str],
) -> Optional[str]:
    """Read a cropped image from disk and encode it as a self-contained data URI."""
    if not rel_image_path:
        return None
    candidate = Path(rel_image_path)
    if not candidate.is_absolute():
        candidate = pdf_output_dir / rel_image_path
        if not candidate.exists():
            candidate = pdf_output_dir / "crops" / Path(rel_image_path).name
    if not candidate.exists() or not candidate.is_file():
        return None
    try:
        mime, _ = mimetypes.guess_type(str(candidate))
        mime = mime or "image/png"
        b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not embed image %s: %s", candidate, exc)
        return None


def build_reports(
    source_pdf: str,
    questions: List[QuestionRecord],
    ranked_flags: List[FlagRecord],
    routing_by_idx: Dict[int, SubjectRoutingResult],
    pdf_output_dir: Path,
    templates_dir: Path,
    metrics: Optional[RunMetrics] = None,
    errors: Optional[List[ErrorRecord]] = None,
) -> tuple[Path, Path]:
    """Generate self-contained report.html and companion report.csv in pdf_output_dir."""
    pdf_output_dir.mkdir(parents=True, exist_ok=True)
    html_path = pdf_output_dir / "report.html"
    csv_path = pdf_output_dir / "report.csv"

    # 1. Build companion CSV via Pandas
    csv_rows: List[Dict[str, Any]] = []
    for f in ranked_flags:
        csv_rows.append(
            {
                "rank": f.rank,
                "flag_id": f.flag_id,
                "source_pdf": f.source_pdf,
                "question_number": f.question_number,
                "pages": ",".join(str(p) for p in f.pages),
                "routed_subjects": "; ".join(f.routed_subjects),
                "category": f.category,
                "severity": f.severity,
                "confidence": round(f.confidence, 4),
                "risk_score": round(f.risk_score, 2),
                "decision_mode": f.decision_mode,
                "uncertainty_status": f.uncertainty_status,
                "checker_name": f.checker_name,
                "issue_summary": f.issue_summary,
                "evidence_text": f.evidence_text,
                "evidence_image_path": f.evidence_image_path or "",
                "recommended_action": f.recommended_action,
            }
        )

    df = pd.DataFrame(csv_rows, columns=CSV_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # 2. Compute dashboard summary statistics for HTML template
    severity_counts = Counter(f.severity for f in ranked_flags)
    category_counts = Counter(f.category for f in ranked_flags)
    decision_counts = Counter(f.decision_mode for f in ranked_flags)
    unsure_count = sum(1 for f in ranked_flags if f.uncertainty_status == "unsure")

    primary_subject_counts = Counter(
        r.primary_subject for r in routing_by_idx.values()
    )
    all_subject_counts = Counter(
        subj for r in routing_by_idx.values() for subj in r.all_subjects
    )
    bio_subtopic_counts = Counter(
        r.biology_subtopic
        for r in routing_by_idx.values()
        if r.biology_subtopic is not None
    )
    format_counts = Counter(r.question_format for r in routing_by_idx.values())

    # Prepare enriched flag view models with inline embedded data URIs
    enriched_flags: List[Dict[str, Any]] = []
    for f in ranked_flags:
        data_uri = _embed_image_data_uri(pdf_output_dir, f.evidence_image_path)
        enriched_flags.append(
            {
                "flag": f,
                "pages_display": ", ".join(str(p) for p in f.pages) if f.pages else "—",
                "subjects_display": ", ".join(f.routed_subjects) if f.routed_subjects else "—",
                "confidence_pct": int(round(f.confidence * 100)),
                "image_data_uri": data_uri,
            }
        )

    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html.j2")
    rendered_html = template.render(
        source_pdf=source_pdf,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        total_questions=len(questions),
        total_flags=len(ranked_flags),
        severity_counts={
            "Critical": severity_counts.get("Critical", 0),
            "High": severity_counts.get("High", 0),
            "Medium": severity_counts.get("Medium", 0),
            "Low": severity_counts.get("Low", 0),
        },
        category_counts={
            "completeness": category_counts.get("completeness", 0),
            "text_quality": category_counts.get("text_quality", 0),
            "image_text_consistency": category_counts.get("image_text_consistency", 0),
            "content_correctness": category_counts.get("content_correctness", 0),
        },
        automated_count=decision_counts.get("automated", 0),
        human_review_count=decision_counts.get("human_review_required", 0),
        unsure_count=unsure_count,
        primary_subject_counts=dict(sorted(primary_subject_counts.items())),
        all_subject_counts=dict(sorted(all_subject_counts.items())),
        bio_subtopic_counts=dict(sorted(bio_subtopic_counts.items())),
        format_counts=dict(sorted(format_counts.items())),
        flags=enriched_flags,
        metrics=metrics,
        errors=errors or [],
    )
    html_path.write_text(rendered_html, encoding="utf-8")
    logger.info("Generated reports for %s -> %s and %s", source_pdf, html_path, csv_path)
    return html_path, csv_path
