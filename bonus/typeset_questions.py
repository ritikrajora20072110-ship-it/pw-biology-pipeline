#!/usr/bin/env python3
"""Bonus B: Automated Typesetting & Adobe InDesign ExtendScript Generator.

Reads Task A structured output (`extracted.json` or `extracted.jsonl` + `crops/`) and
automatically typesets a representative sample of 10 questions with zero manual
copy-pasting, producing:
  1. `typeset_indesign.jsx`            — Runnable Adobe InDesign ExtendScript creating
                                         an A4 2-column styled document with Paragraph
                                         Styles, anchored cropped images, keep-together
                                         pagination, and Answer Key section.
  2. `typeset_source.html`             — Editable print-styled HTML/CSS source template.
  3. `typeset_sample_10_questions.pdf` — Print-ready formatted sample PDF generated
                                         automatically via PyMuPDF Story.

Usage:
    python bonus/typeset_questions.py \
        --input "outputs/<pdf_stem>/extracted.json" \
        --limit 10 \
        --output "outputs/<pdf_stem>/typeset"
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import QuestionRecord


def _load_questions(input_path: Path) -> List[QuestionRecord]:
    raw = input_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if input_path.suffix.lower() == ".json":
        data = json.loads(raw)
        return [QuestionRecord.model_validate(item) for item in data]
    return [
        QuestionRecord.model_validate_json(line)
        for line in raw.splitlines()
        if line.strip()
    ]


def _select_representative_sample(
    questions: List[QuestionRecord],
    limit: int = 10,
) -> List[QuestionRecord]:
    """Select a diverse, high-quality sample prioritizing image-based + complete MCQs."""
    with_images = [q for q in questions if q.images or any(o.image_paths for o in q.options)]
    mcqs_with_ans = [
        q for q in questions
        if q not in with_images and len(q.options) >= 4 and q.answer.correct_option
    ]
    mcqs_other = [
        q for q in questions
        if q not in with_images and q not in mcqs_with_ans and len(q.options) >= 4
    ]
    remaining = [
        q for q in questions
        if q not in with_images and q not in mcqs_with_ans and q not in mcqs_other
    ]

    ordered = with_images + mcqs_with_ans + mcqs_other + remaining
    selected = ordered[:limit]
    # Restore natural page & question order for clean editorial reading flow
    selected.sort(key=lambda q: (q.pages[0], int(q.question_number) if q.question_number.isdigit() else 9999))
    return selected


def _resolve_crop(pdf_output_dir: Path, rel_path: str) -> Optional[Path]:
    candidate = pdf_output_dir / rel_path
    if candidate.exists():
        return candidate
    fallback = pdf_output_dir / "crops" / Path(rel_path).name
    return fallback if fallback.exists() else None


def _img_data_uri(img_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(img_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_indesign_jsx(
    questions: List[QuestionRecord],
    pdf_output_dir: Path,
    source_title: str,
) -> str:
    """Generate a complete, zero-manual-edit Adobe InDesign ExtendScript (.jsx)."""
    payload_items: List[Dict[str, object]] = []
    for idx, q in enumerate(questions, start=1):
        stem_imgs: List[str] = []
        for img in q.images:
            if img.placement in {"stem", "figure_caption"}:
                resolved = _resolve_crop(pdf_output_dir, img.file_path)
                if resolved:
                    stem_imgs.append(str(resolved.resolve()))
        opts_payload = []
        for opt in q.options:
            opt_imgs = []
            for p in opt.image_paths:
                resolved = _resolve_crop(pdf_output_dir, p)
                if resolved:
                    opt_imgs.append(str(resolved.resolve()))
            opts_payload.append(
                {"label": opt.label, "text": opt.text, "images": opt_imgs}
            )
        payload_items.append(
            {
                "display_num": idx,
                "orig_qnum": q.question_number or str(idx),
                "section": q.exam_meta.section or "Practice Questions",
                "stem": q.question_text,
                "stem_images": stem_imgs,
                "options": opts_payload,
                "correct_option": q.answer.correct_option or "",
                "solution": q.answer.solution_text or "",
            }
        )

    data_json = json.dumps(payload_items, indent=2, ensure_ascii=False)
    safe_title = json.dumps(source_title, ensure_ascii=False)

    return f"""// ============================================================================
// Bonus B — Adobe InDesign Automated Biology Question Typesetter (ExtendScript)
// Generated programmatically from Task A structured JSON output.
// Run via: File -> Scripts -> Scripts Panel -> typeset_indesign.jsx
// ============================================================================
#target indesign

(function () {{
    var DOC_TITLE = {safe_title};
    var QUESTIONS = {data_json};

    var doc = app.documents.add();
    doc.documentPreferences.pageWidth = "210mm";
    doc.documentPreferences.pageHeight = "297mm";
    doc.documentPreferences.facingPages = false;

    var mp = doc.pages[0].marginPreferences;
    mp.top = "18mm";
    mp.bottom = "18mm";
    mp.left = "15mm";
    mp.right = "15mm";
    mp.columnCount = 2;
    mp.columnGutter = "7mm";

    function ensureStyle(name, props) {{
        var st;
        try {{
            st = doc.paragraphStyles.itemByName(name);
            st.name;
        }} catch (e) {{
            st = doc.paragraphStyles.add({{ name: name }});
        }}
        for (var k in props) {{
            if (props.hasOwnProperty(k)) {{
                try {{ st[k] = props[k]; }} catch (err) {{}}
            }}
        }}
        return st;
    }}

    var styleTitle = ensureStyle("PW_DocTitle", {{
        pointSize: 15,
        leading: 19,
        spaceAfter: 4,
        justification: Justification.CENTER_ALIGN,
        spanColumnType: SpanColumnTypeOptions.SPAN_COLUMNS,
        spanSplitColumnCount: SpanColumnCountOptions.ALL
    }});
    var styleSection = ensureStyle("PW_SectionHeading", {{
        pointSize: 10.5,
        leading: 14,
        spaceBefore: 6,
        spaceAfter: 3,
        keepWithNext: 2
    }});
    var styleStem = ensureStyle("PW_QuestionStem", {{
        pointSize: 9.5,
        leading: 12.5,
        spaceBefore: 5,
        spaceAfter: 2,
        keepLinesTogether: true,
        keepWithNext: 1
    }});
    var styleOption = ensureStyle("PW_OptionItem", {{
        pointSize: 9,
        leading: 11.5,
        leftIndent: 4,
        spaceAfter: 1.5,
        keepLinesTogether: true
    }});
    var styleAnswer = ensureStyle("PW_AnswerKey", {{
        pointSize: 8.5,
        leading: 11,
        spaceBefore: 2,
        spaceAfter: 2
    }});

    function makeFrameOnPage(page) {{
        var bounds = [
            page.marginPreferences.top,
            page.marginPreferences.left,
            doc.documentPreferences.pageHeight - page.marginPreferences.bottom,
            doc.documentPreferences.pageWidth - page.marginPreferences.right
        ];
        var tf = page.textFrames.add({{ geometricBounds: bounds }});
        tf.textFramePreferences.textColumnCount = 2;
        tf.textFramePreferences.textColumnGutter = 7;
        return tf;
    }}

    var currentFrame = makeFrameOnPage(doc.pages[0]);
    var story = currentFrame.parentStory;

    function appendParagraph(text, style) {{
        var ip = story.insertionPoints[-1];
        ip.contents = text + "\\r";
        story.paragraphs[-2].appliedParagraphStyle = style;
    }}

    function placeAnchoredImage(filePath, maxWidthMm) {{
        var f = new File(filePath);
        if (!f.exists) return;
        try {{
            var ip = story.insertionPoints[-1];
            var rect = ip.rectangles.add();
            rect.geometricBounds = [0, 0, 34, maxWidthMm];
            rect.place(f);
            rect.fit(FitOptions.PROPORTIONALLY);
            rect.fit(FitOptions.FRAME_TO_CONTENT);
            story.insertionPoints[-1].contents = "\\r";
        }} catch (err) {{}}
    }}

    // Document Header
    appendParagraph(DOC_TITLE + " — Automated Typeset Sample (" + QUESTIONS.length + " Questions)", styleTitle);

    var lastSection = "";
    for (var i = 0; i < QUESTIONS.length; i++) {{
        var q = QUESTIONS[i];
        if (q.section && q.section !== lastSection) {{
            appendParagraph(q.section, styleSection);
            lastSection = q.section;
        }}
        appendParagraph("Q" + q.orig_qnum + ". " + q.stem, styleStem);
        for (var s = 0; s < q.stem_images.length; s++) {{
            placeAnchoredImage(q.stem_images[s], 78);
        }}
        for (var j = 0; j < q.options.length; j++) {{
            var opt = q.options[j];
            appendParagraph("(" + opt.label + ") " + opt.text, styleOption);
            for (var oi = 0; oi < opt.images.length; oi++) {{
                placeAnchoredImage(opt.images[oi], 60);
            }}
        }}
    }}

    // Printed Answer Key & Solutions Section
    appendParagraph("Answer Key & Solutions", styleSection);
    for (var k = 0; k < QUESTIONS.length; k++) {{
        var aq = QUESTIONS[k];
        if (aq.correct_option || aq.solution) {{
            var line = "Q" + aq.orig_qnum + ": (" + (aq.correct_option || "—") + ")";
            if (aq.solution) line += " " + aq.solution;
            appendParagraph(line, styleAnswer);
        }}
    }}

    // Auto-flow overset text across additional A4 pages cleanly
    while (currentFrame.overflows) {{
        var newPage = doc.pages.add();
        var nextFrame = makeFrameOnPage(newPage);
        currentFrame.nextTextFrame = nextFrame;
        currentFrame = nextFrame;
    }}

    alert("Automated typesetting complete: " + QUESTIONS.length + " questions across " + doc.pages.length + " page(s).");
}})();
"""


def _build_print_html(
    questions: List[QuestionRecord],
    pdf_output_dir: Path,
    source_title: str,
) -> str:
    """Build editable print-ready HTML/CSS source for automated PDF typesetting."""
    blocks: List[str] = []
    last_section = ""

    for idx, q in enumerate(questions, start=1):
        sec = q.exam_meta.section or "Practice Questions"
        if sec != last_section:
            blocks.append(f'<h2 class="sec-heading">{html.escape(sec)}</h2>')
            last_section = sec

        stem_imgs_html: List[str] = []
        for img in q.images:
            if img.placement in {"stem", "figure_caption"}:
                resolved = _resolve_crop(pdf_output_dir, img.file_path)
                if resolved:
                    uri = _img_data_uri(resolved)
                    cap = f'<div class="fig-cap">{html.escape(img.caption)}</div>' if img.caption else ""
                    stem_imgs_html.append(
                        f'<div class="fig-wrap"><img src="{uri}" alt="{html.escape(img.image_id)}" />{cap}</div>'
                    )

        opts_html: List[str] = []
        for opt in q.options:
            opt_imgs = []
            for p in opt.image_paths:
                resolved = _resolve_crop(pdf_output_dir, p)
                if resolved:
                    opt_imgs.append(f'<img class="opt-img" src="{_img_data_uri(resolved)}" />')
            opts_html.append(
                f'<div class="opt"><strong>({html.escape(opt.label)})</strong> '
                f'{html.escape(opt.text)}{"".join(opt_imgs)}</div>'
            )

        qnum_label = html.escape(q.question_number or str(idx))
        blocks.append(
            f'<div class="q-block">'
            f'  <div class="q-stem"><strong>Q{qnum_label}.</strong> {html.escape(q.question_text)}</div>'
            f'  {"".join(stem_imgs_html)}'
            f'  <div class="opt-list">{"".join(opts_html)}</div>'
            f'</div>'
        )

    # Answer key block
    ans_rows: List[str] = []
    for idx, q in enumerate(questions, start=1):
        if q.answer.correct_option or q.answer.solution_text:
            qnum_label = html.escape(q.question_number or str(idx))
            corr = html.escape(q.answer.correct_option or "—")
            sol = f" — {html.escape(q.answer.solution_text)}" if q.answer.solution_text else ""
            ans_rows.append(f'<div class="ans-item"><strong>Q{qnum_label}: ({corr})</strong>{sol}</div>')

    ans_section = (
        f'<div class="ans-section"><h2 class="sec-heading">Answer Key &amp; Solutions</h2>{"".join(ans_rows)}</div>'
        if ans_rows
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{html.escape(source_title)} — Automated Typeset Sample</title>
<style>
  @page {{ size: A4; margin: 16mm 14mm; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.5pt;
    line-height: 1.42;
    color: #111827;
    margin: 0;
  }}
  .doc-banner {{
    border-bottom: 2px solid #1e3a8a;
    padding-bottom: 6pt;
    margin-bottom: 10pt;
  }}
  .doc-banner h1 {{
    margin: 0;
    font-size: 13.5pt;
    color: #1e3a8a;
    font-family: Helvetica, Arial, sans-serif;
  }}
  .doc-banner .meta {{
    font-size: 8pt;
    color: #4b5563;
    font-family: Helvetica, Arial, sans-serif;
    margin-top: 2pt;
  }}
  .sec-heading {{
    font-family: Helvetica, Arial, sans-serif;
    font-size: 10pt;
    color: #ffffff;
    background-color: #1e3a8a;
    padding: 3pt 7pt;
    margin: 10pt 0 7pt 0;
    border-radius: 2pt;
  }}
  .q-block {{
    margin-bottom: 9pt;
    padding-bottom: 6pt;
    border-bottom: 0.5pt solid #e5e7eb;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .q-stem {{ margin-bottom: 4pt; }}
  .fig-wrap {{
    margin: 5pt 0;
    text-align: center;
  }}
  .fig-wrap img {{
    max-width: 88%;
    max-height: 155pt;
    border: 0.5pt solid #cbd5e1;
    padding: 2pt;
  }}
  .fig-cap {{
    font-size: 8pt;
    color: #4b5563;
    font-style: italic;
    margin-top: 2pt;
  }}
  .opt-list {{ margin-left: 10pt; }}
  .opt {{ margin-bottom: 2pt; }}
  .opt-img {{ max-width: 110pt; max-height: 80pt; display: block; margin-top: 2pt; }}
  .ans-section {{
    margin-top: 12pt;
    padding-top: 6pt;
    border-top: 1.5pt solid #1e3a8a;
  }}
  .ans-item {{
    font-size: 8.5pt;
    margin-bottom: 3pt;
  }}
</style>
</head>
<body>
  <div class="doc-banner">
    <h1>{html.escape(source_title)} — Typeset Sample ({len(questions)} Questions)</h1>
    <div class="meta">Automatically typeset from Task A structured JSON &bull; Scientific notation &amp; cropped diagrams preserved</div>
  </div>
  {"".join(blocks)}
  {ans_section}
</body>
</html>
"""


def _render_pdf_with_pymupdf(html_content: str, output_pdf: Path) -> int:
    """Render clean two-column A4 formatted PDF using PyMuPDF's native Story engine."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    story = fitz.Story(html=html_content)
    mediabox = fitz.paper_rect("a4")  # 595 x 842 pt
    margin_x = 38
    margin_top = 44
    margin_bottom = 44
    gutter = 16
    col_w = (mediabox.width - 2 * margin_x - gutter) / 2.0

    left_col = fitz.Rect(margin_x, margin_top, margin_x + col_w, mediabox.height - margin_bottom)
    right_col = fitz.Rect(
        margin_x + col_w + gutter, margin_top, mediabox.width - margin_x, mediabox.height - margin_bottom
    )
    columns = [left_col, right_col]

    writer = fitz.DocumentWriter(str(output_pdf))
    more = True
    page_count = 0
    while more:
        page_count += 1
        dev = writer.begin_page(mediabox)
        for col_rect in columns:
            more, _ = story.place(col_rect)
            story.draw(dev)
            if not more:
                break
        writer.end_page()
    writer.close()

    # Stamp clean running page numbers onto every page
    doc = fitz.open(str(output_pdf))
    for i, page in enumerate(doc, start=1):
        footer = f"Automated Typeset Sample — Page {i} of {len(doc)}"
        page.insert_text(
            fitz.Point(mediabox.width / 2 - 75, mediabox.height - 20),
            footer,
            fontsize=8,
            color=(0.4, 0.45, 0.52),
        )
    temp_out = output_pdf.with_suffix(".tmp.pdf")
    doc.save(str(temp_out))
    doc.close()
    temp_out.replace(output_pdf)
    return page_count


def typeset_sample(
    input_path: Path,
    output_dir: Path,
    limit: int = 10,
) -> Dict[str, str]:
    """Generate InDesign .jsx script, editable HTML source, and sample 2-column A4 PDF."""
    questions = _load_questions(input_path)
    if not questions:
        raise ValueError(f"No questions found in {input_path}")

    sample = _select_representative_sample(questions, limit=limit)
    pdf_output_dir = input_path.parent
    source_title = Path(sample[0].source_pdf).stem

    output_dir.mkdir(parents=True, exist_ok=True)
    jsx_path = output_dir / "typeset_indesign.jsx"
    html_path = output_dir / "typeset_source.html"
    pdf_path = output_dir / f"typeset_sample_{len(sample)}_questions.pdf"

    jsx_code = _build_indesign_jsx(sample, pdf_output_dir, source_title)
    jsx_path.write_text(jsx_code, encoding="utf-8")

    html_code = _build_print_html(sample, pdf_output_dir, source_title)
    html_path.write_text(html_code, encoding="utf-8")

    pages_rendered = _render_pdf_with_pymupdf(html_code, pdf_path)
    print(
        f"Typeset {len(sample)} questions across {pages_rendered} A4 page(s):\n"
        f"  - Adobe InDesign Script: {jsx_path}\n"
        f"  - Editable HTML Source : {html_path}\n"
        f"  - Sample Formatted PDF : {pdf_path}"
    )
    return {
        "jsx": str(jsx_path),
        "html": str(html_path),
        "pdf": str(pdf_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bonus B: Automated Typesetting & Adobe InDesign Script Generator"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to Task A extracted.json or extracted.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (defaults to <input_dir>/typeset)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of questions to typeset (default: 10)",
    )
    args = parser.parse_args()
    out_dir = args.output or (args.input.parent / "typeset")
    typeset_sample(args.input, out_dir, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
