#!/usr/bin/env python3
"""Bonus A: Reusable Theory Content Extraction Workflow (3-5 Biology Theory Pages).

Extracts headings, subheadings, paragraphs, bullet lists, tables, diagrams, and captions
in true multi-column reading order, preserves scientific notation and page references,
saves cropped theory visuals, and flags uncertain/incomplete blocks.

Usage:
    python bonus/extract_theory.py \
        --pdf "./data/chapter.pdf" \
        --pages 1-4 \
        --output "./outputs/chapter/theory"
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, configure_logging
from src.extractor import _normalize_fig_id, _norm_bbox_to_px
from src.layout_cropper import LayoutCropper
from src.vlm_client import create_vlm_client

logger = logging.getLogger("bonus.extract_theory")


class TheoryBlockDraft(BaseModel):
    """Single theory element returned by the model in reading order."""

    block_type: Literal[
        "heading",
        "subheading",
        "paragraph",
        "bullet_list",
        "table",
        "diagram",
        "callout_box",
    ] = "paragraph"
    bounding_box_norm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1000.0, 1000.0])
    text: str = ""
    table_rows: List[List[str]] = Field(default_factory=list)
    figure_id: Optional[str] = None
    caption: Optional[str] = None
    confidence: float = Field(default=0.88, ge=0.0, le=1.0)
    uncertain_or_incomplete: bool = False
    issue_note: Optional[str] = None

    @field_validator("table_rows", mode="before")
    @classmethod
    def _coerce_rows(cls, v: object) -> object:
        return [] if v is None else v

    @field_validator("text", mode="before")
    @classmethod
    def _coerce_text(cls, v: object) -> str:
        return "" if v is None else str(v)

    @field_validator("bounding_box_norm", mode="before")
    @classmethod
    def _coerce_bbox(cls, v: object) -> object:
        if not v or not isinstance(v, list) or len(v) != 4:
            return [0.0, 0.0, 1000.0, 1000.0]
        return v


class TheoryPageResponse(BaseModel):
    """Structured theory extraction output for one PDF page."""

    blocks: List[TheoryBlockDraft] = Field(default_factory=list)
    page_warnings: List[str] = Field(default_factory=list)

    @field_validator("blocks", "page_warnings", mode="before")
    @classmethod
    def _coerce_lists(cls, v: object) -> object:
        return [] if v is None else v


class TheoryBlockRecord(BaseModel):
    """Final persisted theory record with resolved local crop path and page reference."""

    source_pdf: str
    page_number: int
    reading_order_index: int
    block_type: str
    bounding_box: List[float]
    text: str = ""
    table_rows: List[List[str]] = Field(default_factory=list)
    image_path: Optional[str] = None
    caption: Optional[str] = None
    confidence: float
    uncertain_or_incomplete: bool = False
    issue_note: Optional[str] = None


def _parse_page_spec(spec: str, max_pages: int) -> List[int]:
    """Parse page specification such as '1-4' or '1,2,4' into sorted 1-based page numbers."""
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start_p, end_p = int(start_s.strip()), int(end_s.strip())
            for p in range(max(1, start_p), min(max_pages, end_p) + 1):
                pages.add(p)
        else:
            p = int(part)
            if 1 <= p <= max_pages:
                pages.add(p)
    return sorted(pages)


def extract_theory_pages(
    pdf_path: Path,
    page_spec: str,
    output_dir: Path,
    config: PipelineConfig,
) -> List[TheoryBlockRecord]:
    """Extract structured theory content + cropped diagrams from specified PDF pages."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir, ignore_errors=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    cropper = LayoutCropper(config)
    vlm_client = create_vlm_client(config)
    use_vision = vlm_client.supports_vision

    doc = fitz.open(str(pdf_path))
    pages = _parse_page_spec(page_spec, len(doc))
    all_records: List[TheoryBlockRecord] = []
    reading_idx = 0

    try:
        for page_num in pages:
            page = doc.load_page(page_num - 1)
            layout = cropper.process_page(
                pdf_page=page,
                page_number=page_num,
                pdf_output_dir=output_dir,
            )
            fig_legend = "\n".join(
                f"  - [{r.fig_id}] ({r.label}, bbox={[round(c) for c in r.bbox_px]})"
                for r in layout.regions
            ) or "  - None"

            layout_text = (layout.structured_layout_text or layout.embedded_text)[:14000]
            prompt = f"""Extract all educational THEORY content from page {page_num} in exact reading order (left column top-to-bottom, then right column top-to-bottom for multi-column pages).

Exclude exercise/practice questions (keep only headings, subheadings, paragraphs, bullet points, callout boxes, tables, and diagrams with captions).

Detected visuals on page:
{fig_legend}

Page spatial layout text:
---
{layout_text}
---

Rules:
1. Preserve exact scientific terminology, binomial names, units (µm, °C, kPa), arrows (→), and chemical sub/superscripts (CO₂, H₂O, H⁺).
2. For tables, populate `table_rows` as a 2D array of strings (header row first) AND attach the matching `figure_id` if a table visual tag exists.
3. For diagrams/figures, set `block_type="diagram"`, `figure_id` to the exact `FIG_x` tag, and preserve its printed `caption`.
4. Set `uncertain_or_incomplete=true` with a concise `issue_note` if any content is cut off across page edges, blurry, or structurally ambiguous."""

            resp = vlm_client.generate_structured(
                prompt=prompt,
                response_model=TheoryPageResponse,
                images=[layout.annotated_som_path] if use_vision else None,
                system_instruction=(
                    "You are a scientific textbook digitization engine extracting structured "
                    "Biology theory content in reading order as strict JSON."
                ),
            )

            fig_map = layout.fig_map
            for draft in resp.blocks:
                reading_idx += 1
                img_rel: Optional[str] = None
                issue_note = draft.issue_note
                uncertain = draft.uncertain_or_incomplete

                if draft.figure_id:
                    norm_id = _normalize_fig_id(draft.figure_id)
                    region = fig_map.get(norm_id)
                    if region and region.crop_abs_path.exists():
                        dest = crops_dir / Path(region.crop_rel_path).name
                        shutil.copy2(region.crop_abs_path, dest)
                        img_rel = region.crop_rel_path
                    else:
                        uncertain = True
                        issue_note = (issue_note or "") + f" Unresolved figure tag '{draft.figure_id}'."

                bbox_px = _norm_bbox_to_px(draft.bounding_box_norm, layout.width, layout.height)
                all_records.append(
                    TheoryBlockRecord(
                        source_pdf=pdf_path.name,
                        page_number=page_num,
                        reading_order_index=reading_idx,
                        block_type=draft.block_type,
                        bounding_box=bbox_px,
                        text=draft.text.strip(),
                        table_rows=draft.table_rows,
                        image_path=img_rel,
                        caption=(draft.caption or "").strip() or None,
                        confidence=draft.confidence,
                        uncertain_or_incomplete=uncertain,
                        issue_note=(issue_note or "").strip() or None,
                    )
                )
    finally:
        doc.close()
        shutil.rmtree(output_dir / ".work", ignore_errors=True)

    # Save structured JSON, JSONL, and a comparison summary markdown
    (output_dir / "theory_extracted.json").write_text(
        json.dumps([r.model_dump() for r in all_records], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "theory_extracted.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_records:
            fh.write(r.model_dump_json() + "\n")

    by_type: Dict[str, int] = {}
    for r in all_records:
        by_type[r.block_type] = by_type.get(r.block_type, 0) + 1
    flagged = [r for r in all_records if r.uncertain_or_incomplete]
    linked_imgs = [r for r in all_records if r.image_path]

    summary_md = [
        f"# Bonus A — Theory Extraction Comparison ({pdf_path.name})",
        "",
        f"- **Pages Extracted:** `{page_spec}` ({len(pages)} pages)",
        f"- **Total Theory Blocks:** {len(all_records)}",
        f"- **Linked Figures / Tables Cropped:** {len(linked_imgs)}",
        f"- **Flagged Uncertain / Incomplete Blocks:** {len(flagged)}",
        "",
        "## Block Type Breakdown",
        "",
        "| Block Type | Count |",
        "| --- | ---: |",
    ]
    for bt, cnt in sorted(by_type.items()):
        summary_md.append(f"| `{bt}` | {cnt} |")
    summary_md.extend(
        [
            "",
            "## Flagged Uncertain or Incomplete Items",
            "",
            *(
                [f"- Page {r.page_number} (`{r.block_type}`): {r.issue_note or 'Low certainty'}" for r in flagged]
                if flagged
                else ["- None flagged automatically."]
            ),
            "",
            "## Manual Page-by-Page Comparison Notes (What Worked vs. What Did Not)",
            "",
            "- **Worked well:** *(e.g., heading hierarchy, bullet preservation, taxonomic table rows, figure linking)*",
            "- **Needs improvement:** *(e.g., decorative callout box boundaries, inline italic formatting)*",
        ]
    )
    (output_dir / "theory_comparison_note.md").write_text(
        "\n".join(summary_md) + "\n", encoding="utf-8"
    )
    logger.info("Bonus A theory extraction saved %d blocks -> %s", len(all_records), output_dir)
    return all_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Bonus A: Biology Theory Content Extractor")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to Biology chapter PDF")
    parser.add_argument("--pages", type=str, default="1-4", help="Page range (e.g. 1-4 or 1,2,3)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for theory JSON & crops")
    args = parser.parse_args()

    configure_logging()
    config = PipelineConfig.from_env()
    extract_theory_pages(args.pdf, args.pages, args.output, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
