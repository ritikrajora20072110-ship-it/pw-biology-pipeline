"""Page rendering (PyMuPDF), visual layout detection (DocLayout-YOLO + fallbacks),
deterministic cropping (Pillow), and Set-of-Mark annotation ([FIG_1], [FIG_2], ...).
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

from src.config import PipelineConfig

logger = logging.getLogger(__name__)

# Visual class names returned by DocLayout-YOLO (DocStructBench) and PaddleOCR PP-Structure
VISUAL_CLASS_NAMES = {
    "figure",
    "table",
    "isolate_formula",
    "chart",
    "graph",
    "diagram",
    "picture",
    "image",
    "equation",
}

# High-contrast Set-of-Mark box colors (RGB)
SOM_PALETTE: List[Tuple[int, int, int]] = [
    (220, 38, 38),    # Red
    (37, 99, 235),    # Blue
    (5, 150, 105),    # Emerald
    (217, 119, 6),    # Amber
    (124, 58, 237),   # Violet
    (219, 39, 119),   # Pink
    (8, 145, 178),    # Cyan
]


@dataclass
class DetectedRegion:
    """Single detected figure/graph/table region on a page."""

    fig_id: str                # e.g., "FIG_1"
    label: str                 # e.g., "figure", "table", "isolate_formula"
    bbox_px: List[float]       # [x1, y1, x2, y2] in rendered page pixels
    confidence: float
    crop_rel_path: str         # e.g., "crops/p001_fig01.png"
    crop_abs_path: Path
    dhash: int = 0             # 64-bit perceptual hash for recurring logo filtering


@dataclass
class PageLayoutResult:
    """Artifacts and layout metadata produced for one rendered PDF page."""

    page_number: int
    width: int
    height: int
    rendered_image_path: Path
    annotated_som_path: Path
    embedded_text: str
    is_scanned_likely: bool
    sharpness_score: float
    structured_layout_text: str = ""
    detected_chapter: Optional[str] = None
    regions: List[DetectedRegion] = field(default_factory=list)
    layout_engine_used: str = "doclayout_yolo"
    warnings: List[str] = field(default_factory=list)

    @property
    def fig_map(self) -> Dict[str, DetectedRegion]:
        return {r.fig_id: r for r in self.regions}


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0 else 0.0


def _deduplicate_boxes(
    boxes: List[Tuple[List[float], str, float]],
    iou_threshold: float = 0.70,
) -> List[Tuple[List[float], str, float]]:
    """Non-maximum suppression preserving highest-confidence non-overlapping boxes."""
    sorted_boxes = sorted(boxes, key=lambda item: item[2], reverse=True)
    kept: List[Tuple[List[float], str, float]] = []
    for bbox, label, conf in sorted_boxes:
        if any(_compute_iou(bbox, existing[0]) >= iou_threshold for existing in kept):
            continue
        kept.append((bbox, label, conf))
    return kept


def _sort_boxes_deterministically(
    boxes: List[Tuple[List[float], str, float]],
    page_height: int,
) -> List[Tuple[List[float], str, float]]:
    """Deterministic top-to-bottom, left-to-right ordering using quantized y-bands."""
    band_size = max(30, int(page_height * 0.03))
    return sorted(
        boxes,
        key=lambda item: (
            int(item[0][1] // band_size),
            round(item[0][0], 1),
            round(item[0][1], 1),
        ),
    )


def _estimate_sharpness(image: Image.Image) -> float:
    """Estimate image sharpness via edge-filter variance (no OpenCV required)."""
    gray = image.convert("L")
    # Resize for fast, resolution-invariant sharpness check
    small = gray.resize((min(800, gray.width), min(1100, gray.height)))
    edges = small.filter(ImageFilter.FIND_EDGES)
    stat = ImageStat.Stat(edges)
    return round(float(stat.var[0]), 2)


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) via Pillow."""
    resized = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = (
        list(resized.get_flattened_data())
        if hasattr(resized, "get_flattened_data")
        else list(resized.getdata())
    )
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Bit-level Hamming distance between two 64-bit perceptual hashes."""
    return int((h1 ^ h2).bit_count())


# Generic book/publisher running headers that are NOT chapter names
_GENERIC_RUNNING_HEADER_RE = re.compile(
    r"^(?:pw|mission\s+\d+.*|biology|chemistry|physics|mathematics|ncert|module\s*\d*|"
    r"class\s+[xvi\d]+.*|neet.*|jee.*|page\s*\d*)$",
    re.IGNORECASE,
)


def extract_running_chapter_title(
    pdf_page: Any,
    scale_y: float,
    img_h: int,
) -> Optional[str]:
    """Infer chapter title from top/bottom running headers/footers or chapter titles.

    Examples: 'Plant Kingdom 31' -> 'Plant Kingdom', 'Chapter 3: Plant Kingdom' -> 'Plant Kingdom'.
    Ignores publisher/book headers like 'Mission 100 BIOLOGY 32' or 'PW'.
    """
    try:
        blocks = pdf_page.get_text("dict").get("blocks", [])
    except Exception:  # noqa: BLE001
        return None

    for blk in blocks:
        if blk.get("type", 0) != 0:
            continue
        for line in blk.get("lines", []):
            spans = line.get("spans", [])
            txt = " ".join("".join(s.get("text", "") for s in spans).split()).strip()
            if not txt or len(txt) < 4 or len(txt) > 70:
                continue
            by1 = line["bbox"][1] * scale_y
            by2 = line["bbox"][3] * scale_y
            in_margin = by2 <= img_h * 0.095 or by1 >= img_h * 0.905

            # Explicit "Chapter N: Title" anywhere in top 25%
            chap_m = re.match(
                r"^(?:Chapter|Unit)\s*[-–—:]?\s*\d+\s*[:\-–—]?\s*(.+)$",
                txt,
                re.IGNORECASE,
            )
            if chap_m and by2 <= img_h * 0.25:
                cand = chap_m.group(1).strip(" -–—:0123456789")
                if len(cand) >= 4 and not _GENERIC_RUNNING_HEADER_RE.match(cand):
                    return cand

            if in_margin:
                # Running header/footer like "The Living World 5" or "31 Plant Kingdom"
                stripped = re.sub(r"^\d{1,4}\s+|\s+\d{1,4}$", "", txt).strip()
                stripped = re.sub(r"\bPW\b", "", stripped).strip(" -–—:|")
                if (
                    len(stripped) >= 4
                    and stripped[0].isupper()
                    and not _GENERIC_RUNNING_HEADER_RE.match(stripped)
                    and not re.search(r"\b(?:question|answer|explanation|solution|table|figure)\b", stripped, re.I)
                ):
                    return stripped
    return None


def prune_recurring_decorative_crops(
    pdf_output_dir: Path,
    crop_dhashes: Dict[str, int],
    dhash_pages: Dict[int, Set[int]],
    questions: List[Any],
    min_repeat_pages: int = 4,
    max_hamming: int = 4,
) -> int:
    """Delete unlinked decorative logos/badges whose perceptual hash repeats across >3 pages.

    Returns the number of recurring decorative crops removed.
    """
    if not crop_dhashes or not dhash_pages:
        return 0

    # Cluster near-identical perceptual hashes (Hamming <= max_hamming)
    clusters: List[Tuple[int, Set[int]]] = []
    for h, pages in dhash_pages.items():
        placed = False
        for rep_h, rep_pages in clusters:
            if hamming_distance(h, rep_h) <= max_hamming:
                rep_pages.update(pages)
                placed = True
                break
        if not placed:
            clusters.append((h, set(pages)))

    recurring_reps = [rep_h for rep_h, pages in clusters if len(pages) >= min_repeat_pages]
    if not recurring_reps:
        return 0

    linked_paths: Set[str] = set()
    for q in questions:
        for img in getattr(q, "images", []):
            linked_paths.add(img.file_path)
        for opt in getattr(q, "options", []):
            for p in getattr(opt, "image_paths", []):
                linked_paths.add(p)

    removed = 0
    for rel_path, h in list(crop_dhashes.items()):
        if rel_path in linked_paths:
            continue
        if any(hamming_distance(h, rep) <= max_hamming for rep in recurring_reps):
            target = pdf_output_dir / rel_path
            if target.exists():
                try:
                    target.unlink()
                    removed += 1
                    logger.info(
                        "Pruned recurring decorative badge/logo crop '%s' (repeated across >3 pages)",
                        rel_path,
                    )
                except Exception:  # noqa: BLE001
                    pass
    return removed


def _merge_nearby_rects(
    rects: List[List[float]],
    gap_px: float = 18.0,
) -> List[List[float]]:
    """Cluster nearby vector-drawing rectangles into figure bounding boxes."""
    if not rects:
        return []
    merged = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        next_merged: List[List[float]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = list(merged[i])
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                if not (
                    cur[2] + gap_px < other[0]
                    or other[2] + gap_px < cur[0]
                    or cur[3] + gap_px < other[1]
                    or other[3] + gap_px < cur[1]
                ):
                    cur = [
                        min(cur[0], other[0]),
                        min(cur[1], other[1]),
                        max(cur[2], other[2]),
                        max(cur[3], other[3]),
                    ]
                    used[j] = True
                    changed = True
            next_merged.append(cur)
        merged = next_merged
    return merged


def sort_blocks_two_column(
    items: List[Dict[str, Any]],
    img_w: float,
    splitter_width_ratio: float = 0.68,
) -> List[Dict[str, Any]]:
    """Order page blocks strictly as Left Column (top-to-bottom) -> Right Column (top-to-bottom).

    Full-width horizontal splitters (explicit headers or page-wide banners >= 68% page width)
    partition the page into horizontal bands; within each band, ALL left-column items come
    top-to-bottom followed by ALL right-column items top-to-bottom so adjacent columns never
    interleave and bottom-left -> top-right questions stitch contiguously.
    """
    if not items:
        return []

    mid_x = float(img_w) / 2.0
    margin = float(img_w) * 0.04
    left_blocks = [
        it for it in items
        if it["bbox"][2] <= mid_x + margin and (it["bbox"][2] - it["bbox"][0]) < img_w * 0.62
    ]
    right_blocks = [
        it for it in items
        if it["bbox"][0] >= mid_x - margin and (it["bbox"][2] - it["bbox"][0]) < img_w * 0.62
    ]
    is_two_column = len(left_blocks) >= 3 and len(right_blocks) >= 3

    if not is_two_column:
        return sorted(items, key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))

    splitters: List[Dict[str, Any]] = []
    col_items: List[Dict[str, Any]] = []
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        w = x2 - x1
        spans_center = x1 < (mid_x - img_w * 0.06) and x2 > (mid_x + img_w * 0.06)
        if it.get("is_splitter") or (w >= img_w * splitter_width_ratio and spans_center):
            splitters.append(it)
        else:
            col_items.append(it)

    splitters.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
    ordered: List[Dict[str, Any]] = []
    band_y_prev = -1.0

    for sp in splitters:
        sp_top = sp["bbox"][1]
        band = [
            it for it in col_items
            if band_y_prev <= ((it["bbox"][1] + it["bbox"][3]) / 2.0) < sp_top
        ]
        left_b = [it for it in band if ((it["bbox"][0] + it["bbox"][2]) / 2.0) < mid_x]
        right_b = [it for it in band if ((it["bbox"][0] + it["bbox"][2]) / 2.0) >= mid_x]
        left_b.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
        right_b.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
        ordered.extend(left_b)
        ordered.extend(right_b)
        ordered.append(sp)
        band_y_prev = sp_top

    tail = [
        it for it in col_items
        if ((it["bbox"][1] + it["bbox"][3]) / 2.0) >= band_y_prev
    ]
    left_t = [it for it in tail if ((it["bbox"][0] + it["bbox"][2]) / 2.0) < mid_x]
    right_t = [it for it in tail if ((it["bbox"][0] + it["bbox"][2]) / 2.0) >= mid_x]
    left_t.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
    right_t.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
    ordered.extend(left_t)
    ordered.extend(right_t)
    return ordered


def _build_column_aware_layout_text(
    page: Any,
    regions: List[DetectedRegion],
    scale_x: float,
    scale_y: float,
    img_w: int,
    img_h: int,
    ocr_blocks_px: Optional[List[Tuple[float, float, float, float, str]]] = None,
) -> str:
    """Build a strict multi-column reading-order layout transcript with inline [FIG_x] markers.

    On two-column pages, orders blocks strictly Left Column (top-to-bottom) -> Right Column
    (top-to-bottom) within each horizontal band so adjacent columns never interleave and
    questions spanning bottom-left -> top-right stitch cleanly.
    """
    items: List[Dict[str, Any]] = []
    if ocr_blocks_px:
        for px1, py1, px2, py2, txt in ocr_blocks_px:
            clean = " ".join(txt.split()).strip()
            if clean:
                items.append(
                    {
                        "kind": "text",
                        "bbox": [
                            max(0.0, px1),
                            max(0.0, py1),
                            min(float(img_w), px2),
                            min(float(img_h), py2),
                        ],
                        "text": clean,
                    }
                )
    else:
        try:
            for blk in page.get_text("blocks"):
                if len(blk) < 5:
                    continue
                bx1, by1, bx2, by2, raw_txt = blk[0], blk[1], blk[2], blk[3], str(blk[4])
                txt = " ".join(raw_txt.split()).strip()
                if not txt:
                    continue
                px1 = max(0.0, bx1 * scale_x)
                py1 = max(0.0, by1 * scale_y)
                px2 = min(float(img_w), bx2 * scale_x)
                py2 = min(float(img_h), by2 * scale_y)
                items.append(
                    {
                        "kind": "text",
                        "bbox": [px1, py1, px2, py2],
                        "text": txt,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to extract text blocks for spatial layout: %s", exc)

    for reg in regions:
        items.append(
            {
                "kind": "figure",
                "bbox": list(reg.bbox_px),
                "text": f"[{reg.fig_id}] (visual {reg.label}, crop={reg.crop_rel_path})",
            }
        )

    if not items:
        return ""

    def _norm_box(b: List[float]) -> List[int]:
        return [
            int(round(1000.0 * b[0] / max(1, img_w))),
            int(round(1000.0 * b[1] / max(1, img_h))),
            int(round(1000.0 * b[2] / max(1, img_w))),
            int(round(1000.0 * b[3] / max(1, img_h))),
        ]

    ordered = sort_blocks_two_column(items, img_w=float(img_w))
    mid_x = float(img_w) / 2.0
    lines: List[str] = []
    prev_col_tag: Optional[str] = None
    for it in ordered:
        x1, _, x2, _ = it["bbox"]
        w = x2 - x1
        cx = (x1 + x2) / 2.0
        if w >= img_w * 0.68:
            col_tag = "FULL-WIDTH"
        elif cx < mid_x:
            col_tag = "LEFT COLUMN (read top-to-bottom)"
        else:
            col_tag = "RIGHT COLUMN (read top-to-bottom)"
        if col_tag != prev_col_tag:
            lines.append(f"--- {col_tag} ---")
            prev_col_tag = col_tag
        lines.append(f"{_norm_box(it['bbox'])} {it['text']}")

    return "\n".join(lines)


def promote_question_crops(
    layout: PageLayoutResult,
    questions: List[Any],
    page_type: str,
    pdf_output_dir: Path,
) -> int:
    """Copy ONLY question-relevant crops from .work/candidates/ into outputs/<stem>/crops/.

    Theory pages, cover pages, and answer-key-only pages NEVER emit crops into `crops/`.
    On question pages, all crops linked to extracted questions are promoted, plus any
    substantial unlinked crop located strictly inside the vertical question area (so
    genuinely missed question diagrams remain detectable as orphan crops).
    """
    if not layout.regions:
        return 0
    if page_type in {"theory_only", "cover_or_toc", "answer_key", "blank_or_unreadable"}:
        return 0
    if not questions:
        return 0

    crops_dir = pdf_output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    linked_rel_paths: Set[str] = set()
    q_y_mins: List[float] = []
    q_y_maxs: List[float] = []
    for q in questions:
        for img in getattr(q, "images", []):
            linked_rel_paths.add(img.file_path)
        for opt in getattr(q, "options", []):
            for p in getattr(opt, "image_paths", []):
                linked_rel_paths.add(p)
        bbox = getattr(q, "bounding_box", None)
        if bbox and len(bbox) == 4 and (bbox[3] > bbox[1]):
            q_y_mins.append(float(bbox[1]))
            q_y_maxs.append(float(bbox[3]))

    q_top = min(q_y_mins) if q_y_mins else 0.0
    q_bottom = max(q_y_maxs) if q_y_maxs else float(layout.height)

    from src.subject_router import route_question

    has_unlinked_visual_need = any(
        route_question(q).requires_visual and not getattr(q, "images", [])
        for q in questions
    )

    promoted = 0
    for region in layout.regions:
        if not region.crop_abs_path.exists():
            continue

        is_linked = region.crop_rel_path in linked_rel_paths
        # Only keep an unlinked crop if a question on this page actually references a
        # visual that wasn't linked (so genuine missed question diagrams are preserved
        # for orphan-crop QA, while decorative boxes/theory illustrations are excluded).
        rx1, ry1, rx2, ry2 = region.bbox_px
        in_question_zone = (
            has_unlinked_visual_need
            and page_type == "questions"
            and (ry2 - ry1) >= 50
            and (rx2 - rx1) >= 70
            and ry1 >= max(0.0, q_top - 40.0)
            and ry2 <= min(float(layout.height), q_bottom + 40.0)
        )

        if is_linked or in_question_zone:
            dest = crops_dir / Path(region.crop_rel_path).name
            shutil.copy2(region.crop_abs_path, dest)
            region.crop_abs_path = dest
            promoted += 1

    return promoted


class LayoutCropper:
    """Handles PDF rendering, layout detection, deterministic cropping, and SoM annotation."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._yolo_model: Any = None
        self._yolo_attempted: bool = False
        self._paddle_engine: Any = None
        self._paddle_attempted: bool = False
        self._rapidocr_engine: Any = None
        self._rapidocr_attempted: bool = False

    def _load_rapidocr(self) -> Optional[Any]:
        """Lazy-load lightweight ONNX PaddleOCR engine (rapidocr-onnxruntime) for scanned pages."""
        if self._rapidocr_attempted:
            return self._rapidocr_engine
        self._rapidocr_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr_engine = RapidOCR()
            logger.info("Initialized RapidOCR (ONNX PaddleOCR) for scanned-page text recovery")
            return self._rapidocr_engine
        except Exception as exc:  # noqa: BLE001
            logger.debug("RapidOCR not available (%s)", exc)
            self._rapidocr_engine = None
            return None

    def _ocr_with_rapidocr(
        self,
        image_path: Path,
    ) -> Tuple[List[Tuple[float, float, float, float, str]], str]:
        """Run local ONNX PaddleOCR on scanned pages to extract positioned text blocks."""
        engine = self._load_rapidocr()
        if engine is None:
            return [], ""
        try:
            result, _ = engine(str(image_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("RapidOCR failed on %s: %s", image_path.name, exc)
            return [], ""
        blocks: List[Tuple[float, float, float, float, str]] = []
        lines: List[str] = []
        for entry in result or []:
            if not entry or len(entry) < 2:
                continue
            pts, text = entry[0], str(entry[1]).strip()
            if not text:
                continue
            xs = [float(pt[0]) for pt in pts]
            ys = [float(pt[1]) for pt in pts]
            blocks.append((min(xs), min(ys), max(xs), max(ys), text))
            lines.append(text)
        return blocks, "\n".join(lines)

    def _load_doclayout_yolo(self) -> Optional[Any]:
        """Lazy-load DocLayout-YOLO with clean fallback if package/weights unavailable."""
        if self._yolo_attempted:
            return self._yolo_model
        self._yolo_attempted = True
        try:
            from doclayout_yolo import YOLOv10
        except ImportError:
            logger.warning(
                "doclayout-yolo is not installed; falling back to PyMuPDF native visual "
                "region detection. Install via: pip install doclayout-yolo"
            )
            return None

        model_ref = self.config.doclayout_model
        try:
            model_path = Path(model_ref)
            if model_path.exists():
                self._yolo_model = YOLOv10(str(model_path))
                return self._yolo_model

            # Download weights from HuggingFace Hub if model_ref is a repo id
            if "/" in model_ref and not model_ref.endswith(".pt"):
                from huggingface_hub import hf_hub_download

                weights_path = hf_hub_download(
                    repo_id=model_ref,
                    filename="doclayout_yolo_docstructbench_imgsz1024.pt",
                )
                self._yolo_model = YOLOv10(weights_path)
            else:
                self._yolo_model = YOLOv10(model_ref)
            logger.info("Loaded DocLayout-YOLO model from %s", model_ref)
            return self._yolo_model
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not load DocLayout-YOLO weights (%s): %s. "
                "Falling back to PyMuPDF native visual detection.",
                model_ref,
                exc,
            )
            self._yolo_model = None
            return None

    def _load_paddleocr(self) -> Optional[Any]:
        """Lazy-load optional PaddleOCR / PP-Structure fallback engine."""
        if not self.config.use_paddleocr_fallback:
            return None
        if self._paddle_attempted:
            return self._paddle_engine
        self._paddle_attempted = True
        try:
            from paddleocr import PPStructure

            self._paddle_engine = PPStructure(show_log=False, layout=True, table=True)
            logger.info("Initialized PaddleOCR PP-Structure fallback engine")
            return self._paddle_engine
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "PaddleOCR fallback enabled but unavailable (%s); continuing without it.",
                exc,
            )
            self._paddle_engine = None
            return None

    def _detect_with_doclayout_yolo(
        self,
        image_path: Path,
        img_w: int,
        img_h: int,
    ) -> Optional[List[Tuple[List[float], str, float]]]:
        model = self._load_doclayout_yolo()
        if model is None:
            return None

        results = model.predict(
            str(image_path),
            imgsz=1024,
            conf=self.config.doclayout_conf,
            verbose=False,
        )
        raw_boxes: List[Tuple[List[float], str, float]] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            for coords, cls_id, conf in zip(xyxy_list, cls_list, conf_list):
                label = str(names.get(int(cls_id), "figure")).strip().lower()
                if label not in VISUAL_CLASS_NAMES:
                    continue
                x1 = max(0.0, min(float(coords[0]), float(img_w)))
                y1 = max(0.0, min(float(coords[1]), float(img_h)))
                x2 = max(0.0, min(float(coords[2]), float(img_w)))
                y2 = max(0.0, min(float(coords[3]), float(img_h)))
                if (
                    (x2 - x1) >= self.config.min_crop_size_px
                    and (y2 - y1) >= self.config.min_crop_size_px
                ):
                    raw_boxes.append(([x1, y1, x2, y2], label, float(conf)))
        return raw_boxes

    def _detect_with_pymupdf_fallback(
        self,
        page: Any,
        scale_x: float,
        scale_y: float,
        img_w: int,
        img_h: int,
    ) -> List[Tuple[List[float], str, float]]:
        """Extract visual bounding boxes directly from embedded PDF images & drawings."""
        boxes: List[Tuple[List[float], str, float]] = []

        # 1. Embedded raster images on the page
        try:
            for info in page.get_image_info(xrefs=True):
                bbox = info.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x1 = max(0.0, bbox[0] * scale_x)
                y1 = max(0.0, bbox[1] * scale_y)
                x2 = min(float(img_w), bbox[2] * scale_x)
                y2 = min(float(img_h), bbox[3] * scale_y)
                w, h = x2 - x1, y2 - y1
                # Ignore full-page scanned background images (>92% page area) and tiny icons
                area_ratio = (w * h) / max(1.0, float(img_w * img_h))
                if (
                    w >= self.config.min_crop_size_px
                    and h >= self.config.min_crop_size_px
                    and area_ratio < 0.90
                ):
                    boxes.append(([x1, y1, x2, y2], "figure", 0.85))
        except Exception as exc:  # noqa: BLE001
            logger.debug("PyMuPDF get_image_info fallback error: %s", exc)

        # 2. Vector drawings clustered into candidate diagram/graph boxes
        try:
            draw_rects: List[List[float]] = []
            for drawing in page.get_drawings():
                rect = drawing.get("rect")
                if rect is None:
                    continue
                x1 = max(0.0, rect.x0 * scale_x)
                y1 = max(0.0, rect.y0 * scale_y)
                x2 = min(float(img_w), rect.x1 * scale_x)
                y2 = min(float(img_h), rect.y1 * scale_y)
                w, h = x2 - x1, y2 - y1
                # Skip thin page-width horizontal rules or tiny bullets
                if w > img_w * 0.85 and h < 12:
                    continue
                if w < 6 and h < 6:
                    continue
                if (w * h) / max(1.0, float(img_w * img_h)) > 0.85:
                    continue
                draw_rects.append([x1, y1, x2, y2])

            for cluster in _merge_nearby_rects(draw_rects, gap_px=18.0):
                w = cluster[2] - cluster[0]
                h = cluster[3] - cluster[1]
                area_ratio = (w * h) / max(1.0, float(img_w * img_h))
                if w >= 60 and h >= 50 and area_ratio < 0.75:
                    boxes.append((cluster, "figure", 0.70))
        except Exception as exc:  # noqa: BLE001
            logger.debug("PyMuPDF vector drawing fallback error: %s", exc)

        return boxes

    def _detect_with_paddleocr(
        self,
        image_path: Path,
        img_w: int,
        img_h: int,
    ) -> Tuple[List[Tuple[List[float], str, float]], str]:
        """Optional PaddleOCR PP-Structure fallback for blurry/skewed scanned pages."""
        engine = self._load_paddleocr()
        if engine is None:
            return [], ""
        try:
            results = engine(str(image_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("PaddleOCR inference failed on %s: %s", image_path.name, exc)
            return [], ""

        boxes: List[Tuple[List[float], str, float]] = []
        ocr_lines: List[str] = []
        for item in results or []:
            item_type = str(item.get("type", "")).strip().lower()
            bbox = item.get("bbox")
            if item_type in VISUAL_CLASS_NAMES and bbox and len(bbox) == 4:
                x1 = max(0.0, min(float(bbox[0]), float(img_w)))
                y1 = max(0.0, min(float(bbox[1]), float(img_h)))
                x2 = max(0.0, min(float(bbox[2]), float(img_w)))
                y2 = max(0.0, min(float(bbox[3]), float(img_h)))
                if (
                    (x2 - x1) >= self.config.min_crop_size_px
                    and (y2 - y1) >= self.config.min_crop_size_px
                ):
                    boxes.append(([x1, y1, x2, y2], item_type, 0.75))
            res_content = item.get("res")
            if isinstance(res_content, list):
                for line in res_content:
                    if isinstance(line, dict) and line.get("text"):
                        ocr_lines.append(str(line["text"]))
        return boxes, "\n".join(ocr_lines)

    def _render_som_overlay(
        self,
        base_image: Image.Image,
        regions: List[DetectedRegion],
        output_path: Path,
    ) -> None:
        """Draw Set-of-Mark boxes and [FIG_x] badges onto a temporary image for VLM."""
        annotated = base_image.copy().convert("RGB")
        draw = ImageDraw.Draw(annotated)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=22)
        except Exception:  # noqa: BLE001
            font = ImageFont.load_default()

        for idx, region in enumerate(regions):
            color = SOM_PALETTE[idx % len(SOM_PALETTE)]
            x1, y1, x2, y2 = region.bbox_px
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)

            tag = f"[{region.fig_id}]"
            text_bbox = draw.textbbox((0, 0), tag, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            pad = 4
            tag_x1 = max(0.0, x1)
            tag_y1 = max(0.0, y1 - th - 2 * pad)
            tag_x2 = min(float(annotated.width), tag_x1 + tw + 2 * pad)
            tag_y2 = tag_y1 + th + 2 * pad

            draw.rectangle([tag_x1, tag_y1, tag_x2, tag_y2], fill=color)
            draw.text((tag_x1 + pad, tag_y1 + pad), tag, fill=(255, 255, 255), font=font)

        annotated.save(output_path, format="PNG")

    def process_page(
        self,
        pdf_page: Any,
        page_number: int,
        pdf_output_dir: Path,
    ) -> PageLayoutResult:
        """Render page, detect visual blocks, crop candidate visuals, and generate SoM image.

        Candidate crops are staged in `.work/candidates/` and promoted to `crops/` only
        after page extraction confirms they belong to questions (excluding theory pages).
        """
        crops_dir = pdf_output_dir / "crops"
        work_dir = pdf_output_dir / ".work"
        candidates_dir = work_dir / "candidates"
        crops_dir.mkdir(parents=True, exist_ok=True)
        candidates_dir.mkdir(parents=True, exist_ok=True)

        # 1. Render page via PyMuPDF at configured DPI (default 250)
        zoom = self.config.render_dpi / 72.0
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        matrix = fitz.Matrix(zoom, zoom)
        pix = pdf_page.get_pixmap(matrix=matrix, alpha=False)
        rendered_path = work_dir / f"page_{page_number:03d}.png"
        pix.save(str(rendered_path))

        img_w, img_h = pix.width, pix.height
        page_rect = pdf_page.rect
        scale_x = img_w / max(1.0, float(page_rect.width))
        scale_y = img_h / max(1.0, float(page_rect.height))

        # 2. Extract embedded text and assess scan/blur characteristics
        embedded_text = (pdf_page.get_text("text") or "").strip()
        is_scanned_likely = len(embedded_text) < 40

        warnings: List[str] = []
        with Image.open(rendered_path) as raw_img:
            page_img = raw_img.convert("RGB")
            sharpness = _estimate_sharpness(page_img)

            # 3. Run layout detection (DocLayout-YOLO primary -> PyMuPDF/PaddleOCR fallbacks)
            engine_used = "doclayout_yolo"
            raw_boxes = self._detect_with_doclayout_yolo(rendered_path, img_w, img_h)

            if raw_boxes is None:
                engine_used = "pymupdf_fallback"
                raw_boxes = self._detect_with_pymupdf_fallback(
                    pdf_page, scale_x, scale_y, img_w, img_h
                )
            elif not raw_boxes and not is_scanned_likely:
                # Supplement with PyMuPDF embedded raster crops if YOLO saw zero regions
                native_boxes = self._detect_with_pymupdf_fallback(
                    pdf_page, scale_x, scale_y, img_w, img_h
                )
                if native_boxes:
                    raw_boxes = native_boxes
                    engine_used = "doclayout_yolo+pymupdf_supplement"

            # Optional PaddleOCR fallback or automatic local RapidOCR for scanned/blurry pages
            ocr_blocks_px: List[Tuple[float, float, float, float, str]] = []
            if self.config.use_paddleocr_fallback and (
                is_scanned_likely or sharpness < self.config.blur_variance_threshold
            ):
                paddle_boxes, paddle_text = self._detect_with_paddleocr(
                    rendered_path, img_w, img_h
                )
                if paddle_boxes and not raw_boxes:
                    raw_boxes = paddle_boxes
                    engine_used = f"{engine_used}+paddleocr"
                if paddle_text and len(paddle_text) > len(embedded_text):
                    embedded_text = paddle_text

            if is_scanned_likely and len(embedded_text) < 40:
                rapid_blocks, rapid_text = self._ocr_with_rapidocr(rendered_path)
                if rapid_text:
                    ocr_blocks_px = rapid_blocks
                    embedded_text = rapid_text
                    engine_used = f"{engine_used}+rapidocr"

            if sharpness < self.config.blur_variance_threshold:
                warnings.append(
                    f"Low page sharpness detected (score={sharpness}); possible blurry scan."
                )

            # 4. Filter tiny decorative logos/icons in top/bottom 8% margins & tiny artifacts
            filtered_boxes: List[Tuple[List[float], str, float]] = []
            page_area = max(1.0, float(img_w * img_h))
            for bbox, label, conf in raw_boxes:
                bx1, by1, bx2, by2 = bbox
                bw, bh = bx2 - bx1, by2 - by1
                area_ratio = (bw * bh) / page_area
                in_header_margin = by2 <= img_h * 0.085
                in_footer_margin = by1 >= img_h * 0.915
                if (in_header_margin or in_footer_margin) and area_ratio < 0.03:
                    continue
                if area_ratio < 0.0035 and min(bw, bh) < 52:
                    continue
                filtered_boxes.append((bbox, label, conf))

            clean_boxes = _sort_boxes_deterministically(
                _deduplicate_boxes(filtered_boxes, iou_threshold=0.70),
                page_height=img_h,
            )

            # 5. Crop each visual cleanly from UNANNOTATED page image with small padding
            regions: List[DetectedRegion] = []
            pad = self.config.crop_padding_px
            for idx, (bbox, label, conf) in enumerate(clean_boxes, start=1):
                x1 = max(0, int(round(bbox[0])) - pad)
                y1 = max(0, int(round(bbox[1])) - pad)
                x2 = min(img_w, int(round(bbox[2])) + pad)
                y2 = min(img_h, int(round(bbox[3])) + pad)
                if (x2 - x1) < self.config.min_crop_size_px or (
                    y2 - y1
                ) < self.config.min_crop_size_px:
                    continue

                crop_filename = f"p{page_number:03d}_fig{idx:02d}.png"
                crop_abs_path = candidates_dir / crop_filename
                crop_rel_path = f"crops/{crop_filename}"
                cropped_img = page_img.crop((x1, y1, x2, y2))
                cropped_img.save(crop_abs_path, format="PNG")
                crop_hash = compute_dhash(cropped_img)

                regions.append(
                    DetectedRegion(
                        fig_id=f"FIG_{idx}",
                        label=label,
                        bbox_px=[float(x1), float(y1), float(x2), float(y2)],
                        confidence=round(float(conf), 4),
                        crop_rel_path=crop_rel_path,
                        crop_abs_path=crop_abs_path,
                        dhash=crop_hash,
                    )
                )

            # 6. Render temporary Set-of-Mark annotated image for VLM
            som_path = work_dir / f"page_{page_number:03d}_som.png"
            if regions:
                self._render_som_overlay(page_img, regions, som_path)
            else:
                page_img.save(som_path, format="PNG")

        structured_layout_text = _build_column_aware_layout_text(
            page=pdf_page,
            regions=regions,
            scale_x=scale_x,
            scale_y=scale_y,
            img_w=img_w,
            img_h=img_h,
            ocr_blocks_px=ocr_blocks_px or None,
        )
        detected_chapter = extract_running_chapter_title(pdf_page, scale_y, img_h)

        return PageLayoutResult(
            page_number=page_number,
            width=img_w,
            height=img_h,
            rendered_image_path=rendered_path,
            annotated_som_path=som_path,
            embedded_text=embedded_text,
            is_scanned_likely=is_scanned_likely,
            sharpness_score=sharpness,
            structured_layout_text=structured_layout_text,
            detected_chapter=detected_chapter,
            regions=regions,
            layout_engine_used=engine_used,
            warnings=warnings,
        )
