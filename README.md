# Biology & STEM PDF Parsing, Subject-Aware Verification & Evaluation Pipeline

A reliable, deterministic, one-command pipeline and local Web Studio for extracting structured MCQ questions and cropped visual assets from image-heavy Biology & STEM PDFs, running two-stage subject-aware verification with zero AI answer-guessing hallucinations, generating risk-ranked HTML/CSV review reports for human editors, and measuring quality via a CLI evaluation harness.

---

## Architecture Overview

```text
PDFs in ./data/ (sorted alphabetically)
   │
   ▼
[Task A: Questions-Only Extraction]
 1. PyMuPDF (250 DPI PNG + native text/span/word/table coordinates)
 2. DocLayout-YOLO (+ PyMuPDF vector/image heuristics & optional PaddleOCR fallback)
    • Strict two-column reading order: Left Column (top→bottom) → Right Column (top→bottom)
    • Filters header/footer badges (top/bottom 8.5%) and recurring logos (>3 pages via Pillow dHash)
 3. Pillow: deterministic unannotated crops -> outputs/<pdf_stem>/crops/p{page:03d}_fig{idx:02d}.png
            Set-of-Mark overlays ([FIG_1], [FIG_2], ...) for Vision VLM pages & targeted crop re-reads
 4. Fast Hybrid Parser (src/local_parser.py) + Local Ollama (qwen2.5:7b) / Optional Gemini Vision (temperature=0)
    • Excludes theory pages & inline theory boxes ('NCERT Fill-up', 'Maximise Your Marks')
    • Preserves Match-the-Column tables (tables[]), tabular option grids, 2×2 option grids & image options
    • Recovers bare '.' option C markers (a., b., ., d.) and flags/re-reads dropped special symbols (⊕, %, ⚥)
    • Parses multi-column Answer Key grids via cell/word coordinates (+ targeted VLM crop on scrunched grids)
 5. Cross-Page Stitcher & Chapter/Block Scoping (src/stitcher.py)
    • Stitches partial-option AND zero-option questions spanning page breaks (pages: [N, N+1])
    • Detects chapter & exercise_block boundaries (main_practice vs. past_year_questions, Q51→Q1 resets)
    • Joins Answer Key tables & Printed Explanations strictly by (chapter, exercise_block, question_number)
    -> outputs/<pdf_stem>/extracted.json + extracted.jsonl + error_log.jsonl
   │
   ▼
[Task B: Subject-Aware Routing → Specialist Verification → Risk-Ranked Reporting]
 Stage 1: Document-Aware Subject & Question-Type Router (src/subject_router.py)
          • Classifies using question_text + tables + options with a document-level majority subject prior
          • Stem-only visual-reference triggers requiring explicit visual nouns alongside "shown"
 Stage 2: Deep Specialist Verification Dispatch (src/verifier.py + src/specialists/)
          • Completeness: (chapter, exercise_block)-scoped numbering gaps/duplicates, option counts,
            malformed/duplicate option labels, empty stems, orphan crops
          • Text Quality: scispaCy/spaCy + Biopython (DNA/RNA/peptides), ChemPy (formulas/subscripts),
            Pint (SI units), SymPy (ratios/expressions), genuine stem truncation, case-sensitive &
            antonym-aware duplicate options, bare '.' recovery flags, dropped special symbols
          • Image-Text Consistency: missing required figures, empty option visuals, duplicate option
            crops, broken crop paths + targeted VLM visual inspection when a vision model is enabled
          • Content Correctness (100% deterministic — zero AI answer guessing by default):
            - Answer Key vs. Printed Explanations cross-check (flags mismatches automatically)
            - Anomalous printed answer keys ('None', 'Bonus', 'Dropped', multi-answers like 'b,c')
            - Malformed Match-the-Column option codes (repeated left-column keys like 'B-(II), B-(III)')
            - Full-content within-PDF & cross-PDF semantic duplicate detection (sentence-transformers
              all-MiniLM-L6-v2 over stripped_stem + tables + options, cosine >= 0.90)
          • Factual / biological accuracy disputes are intentionally routed to human editors
            (--skip-vlm-content-check enabled by default) to prevent AI hallucination false alarms.
 Stage 3: Deterministic Risk Scoring (Critical=100, High=70, Medium=40, Low=15) × confidence
          -> Self-contained outputs/<pdf_stem>/report.html (inline base64 cropped evidence images)
          -> Companion outputs/<pdf_stem>/report.csv + run_metrics.json
   │
   ▼
[Task C: CLI Evaluation Harness (evaluate.py)]
 Compares ./outputs against hand-checked ground truth (>= 40 questions across >= 2 PDFs)
 -> Extraction accuracy (text, options, answer), exact image-linking accuracy,
    verification precision/recall/F1, runtime/cost per PDF, and top failure modes.
```

---

## JSON Data Format & Cropped Image Linking

Every processed PDF generates both `outputs/<pdf_stem>/extracted.json` (pretty-printed JSON array) and `outputs/<pdf_stem>/extracted.jsonl` (one `QuestionRecord` per line).

### How Cropped Images Are Created & Connected to JSON
1. **Detection & Cropping (`src/layout_cropper.py`):** PyMuPDF renders each page at 250 DPI, DocLayout-YOLO (plus native vector/image detection) locates figures, graphs, diagrams, and tables, and Pillow saves clean, unannotated PNG crops into `outputs/<pdf_stem>/crops/p{page:03d}_fig{idx:02d}.png`. Decorative header/footer logos and perceptual-hash (`dHash`) badges repeated across `> 3` pages are excluded.
2. **Linking (`src/extractor.py`):** Each visual region is anchored via a deterministic `[FIG_x]` tag during extraction and resolved back to its relative crop path in **two fields** on every `QuestionRecord`:
   - `images[]` — lists every linked crop with its exact `placement` (`"stem"`, `"option_A"`, `"option_B"`, `"option_C"`, `"option_D"`, or `"figure_caption"`) and optional `caption`.
   - `options[i].image_paths[]` — lists relative crop paths directly attached to option `A`, `B`, `C`, or `D`.

```json
{
  "source_pdf": "chapter.pdf",
  "chapter": "Plant Kingdom",
  "exercise_block": "main_practice",
  "pages": [6],
  "question_number": "12",
  "exam_meta": { "exam": "NEET", "year": null, "shift": null, "section": "Image Based Questions" },
  "question_text": "Identify the parts labelled A and B in the given diagram.",
  "tables": [],
  "options": [
    { "label": "A", "text": "Stroma", "image_paths": [] },
    { "label": "B", "text": "", "image_paths": ["crops/p006_fig02.png"] }
  ],
  "images": [
    { "image_id": "p006_fig_1", "file_path": "crops/p006_fig01.png", "placement": "stem", "caption": null },
    { "image_id": "p006_fig_2", "file_path": "crops/p006_fig02.png", "placement": "option_B", "caption": null }
  ],
  "answer": { "correct_option": "A", "explanation_option": "A", "solution_text": "..." },
  "confidence": 0.93,
  "detected_issues": []
}
```

---

## Repository Structure

```text
pw-biology-pipeline/
├── app.py                          # Local FastAPI Web Studio (http://127.0.0.1:8000)
├── run_pipeline.py                 # Single CLI entry point for batch PDF processing
├── evaluate.py                     # Task C CLI evaluation runner (metrics vs. ground truth)
├── requirements.txt
├── .env.example                    # Local Ollama & optional Gemini configuration template
├── README.md
├── AI_LOG.md
├── data/                           # Place confidential PDFs here (.gitignored)
├── outputs/                        # Generated per-PDF outputs (.gitignored)
│   └── <pdf_stem>/
│       ├── extracted.json          # Pretty-printed JSON array of QuestionRecords
│       ├── extracted.jsonl         # One QuestionRecord JSON object per line
│       ├── crops/                  # Clean cropped figures, graphs, and option images
│       ├── report.html             # Risk-ranked HTML editor review report (embedded crops)
│       ├── report.csv              # Companion risk-ranked CSV spreadsheet
│       ├── error_log.jsonl         # Structured log of skipped/failed items (zero silent drops)
│       └── run_metrics.json        # Runtime, volume, token counts, and estimated USD cost
├── bonus/
│   ├── extract_theory.py           # Bonus A: Theory page structured extractor
│   └── typeset_questions.py        # Bonus B: Adobe InDesign ExtendScript (.jsx) + A4 PDF typesetter
├── evaluation/
│   └── evaluation_note_template.md # Task C 2-page evaluation summary template
├── src/
│   ├── config.py                   # PipelineConfig, risk weights, env loading
│   ├── schemas.py                  # Strict Pydantic v2 models (QuestionRecord, FlagRecord, etc.)
│   ├── vlm_client.py               # Modular LLM/VLM client (Local Ollama, Google Gemini)
│   ├── layout_cropper.py           # PyMuPDF rendering, DocLayout-YOLO, 2-col ordering, dHash logo pruning
│   ├── local_parser.py             # Fast digital multi-column parser (tables, 2×2 options, key grids)
│   ├── extractor.py                # Page orchestration, Set-of-Mark linking, targeted symbol/key crop re-reads
│   ├── stitcher.py                 # Cross-page stitching (incl. 0-option), chapter/block scoping & key joins
│   ├── subject_router.py           # Stage 1 document-aware Subject & Question-Type Router
│   ├── specialists/
│   │   ├── biology_checker.py      # scispaCy/spaCy terminology + Biopython sequence checks
│   │   ├── chemistry_checker.py    # ChemPy formula, subscript & reaction checks
│   │   ├── physics_unit_checker.py # Pint SI unit integrity checks
│   │   ├── math_checker.py         # SymPy algebraic & genetics ratio checks
│   │   └── visual_checker.py       # Stem-only missing-figure checks + targeted VLM alignment
│   ├── verifier.py                 # All 4 verification groups, cross-PDF duplicates, deterministic ranking
│   └── report_builder.py           # Jinja2 HTML + Pandas CSV report generator
├── templates/
│   ├── dashboard.html              # 3-tab Local Web Studio UI
│   └── report.html.j2              # Self-contained risk-ranked HTML review report template
└── tests/
    └── test_pipeline_smoke.py      # 23 offline smoke & regression tests
```

---

## Setup & Installation

```bash
cd pw-biology-pipeline

# 1. Create and activate a virtual environment (Python 3.10–3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. (Recommended) Local AI via Ollama — $0.00 cost, zero rate limits, 100% private
# brew install ollama
# ollama serve
# ollama pull qwen2.5:7b

# 4. (Optional) Install scispaCy biomedical model or PaddleOCR scan fallback
# pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
# pip install paddlepaddle paddleocr

# 5. Configure environment variables
cp .env.example .env
# Default .env uses Local Ollama (qwen2.5:7b). Optionally set GEMINI_API_KEY for Gemini vision.
```

---

## Local Web Frontend Studio (`app.py`)

Launch the local browser interface (binds strictly to `127.0.0.1` so PDFs never leave your machine unless you opt into Gemini):

```bash
python app.py --open
# Opens http://127.0.0.1:8000
```

**Web Studio Features (3 Clean Tabs):**
- **1. Upload & Run:** Drag-and-drop PDF upload into `./data/`, live execution console, **Run Pipeline on All PDFs**, cooperative **Stop Pipeline** button (`POST /api/run/stop`), and Local Ollama / Google Gemini configuration modal.
  - Automatically clears stale previous-run folders from `./outputs/` whenever a fresh run starts, and automatically resets & reloads **Question Explorer** and **Risk-Ranked QA** with the newly completed PDF's data as soon as the run finishes.
- **2. Question Explorer:** Interactive per-question cards displaying routed subjects, chapter/block metadata, preserved Match-the-Column tables, linked cropped figures/options (with click-to-zoom lightbox), printed answers, and one-click **Open `report.html`**, **Download JSON**, **JSONL**, and **CSV** buttons.
- **3. Risk-Ranked QA:** Filterable severity/category/decision-mode review table with inline cropped evidence thumbnails and `error_log.jsonl` viewer.

---

## Running via CLI (`run_pipeline.py`)

Place PDFs into `./data/` (gitignored), then run:

```bash
# Full end-to-end run (Extraction + Subject-Aware Verification + HTML/CSV Reports + Metrics)
# Note: --skip-vlm-content-check is enabled by default so factual/biological judgment is
# routed to human editors while structural, duplicate, and key-vs-explanation checks run deterministically.
python run_pipeline.py --input ./data --output ./outputs

# Fast offline dry-run (also skips VLM visual-label verification calls)
python run_pipeline.py --input ./data --output ./outputs --skip-vlm-verify

# Enable PaddleOCR / PP-Structure fallback for blurry/skewed scanned pages
python run_pipeline.py --input ./data --output ./outputs --use-paddleocr-fallback

# Re-run verification and HTML/CSV report generation on existing extracted.jsonl files
python run_pipeline.py --output ./outputs --verify-only --skip-vlm-verify
```

---

## Automated Checks vs. Human Editor Judgment

| Mode | What Runs |
| --- | --- |
| **Automated (100% Deterministic)** | Chapter/block-scoped numbering gaps & duplicate question numbers, option counts, malformed option labels (`a, c, d, d`), orphan crops, missing required figures, duplicate option crops, Answer Key vs. Printed Explanation contradictions, exact case-sensitive duplicate options, malformed Match-the-Column codes (`B-(II), B-(III)`), high-confidence full-content duplicates (`>= 0.96`), DNA/RNA sequence corruption (Biopython), formula OCR corruption (ChemPy), SI unit corruption (Pint), and garbled Unicode. |
| **Human Review Required (SME Judgment)** | **Factual & biological correctness** (intentionally routed to human editors via `--skip-vlm-content-check` default to avoid AI hallucinations), anomalous printed keys (`None`, `Bonus`, multi-answers `b,c`), auto-recovered bare `.` Option C labels, dropped special/floral symbols (`⊕`, `%`, `⚥`), genuine stem truncations, VLM visual alignment alerts, near-duplicates (`0.90–0.96`), and any item explicitly marked **UNSURE**. |

---

## Optional Bonus Workflows & Task C Evaluation

### Bonus A — Theory Content Extraction (`bonus/extract_theory.py`)
```bash
python bonus/extract_theory.py --pdf "./data/<chapter>.pdf" --pages 1-4 --output "./outputs/<pdf_stem>/theory"
```

### Bonus B — Automated Typesetting & Adobe InDesign Script (`bonus/typeset_questions.py`)
```bash
python bonus/typeset_questions.py --input "outputs/<pdf_stem>/extracted.json" --limit 10 --output "outputs/<pdf_stem>/typeset"
```
Outputs `typeset_indesign.jsx`, `typeset_source.html`, and a print-ready 2-column A4 `typeset_sample_10_questions.pdf`.

### Task C — CLI Evaluation Harness (`evaluate.py`)
Populate a hand-checked ground truth JSON (`>= 40` questions across `>= 2` PDFs) and run:

```bash
python evaluate.py \
  --ground-truth evaluation/eval_ground_truth.json \
  --outputs ./outputs \
  --json-out evaluation/eval_summary.json \
  --markdown-out evaluation/eval_summary.md
```

---

## Privacy, Security & External API Disclosure

> **Never commit confidential PDFs (`data/`), generated artifacts (`outputs/`), or API keys (`.env`).** All three are excluded in `.gitignore`.

| Component | Mode | Data Transmitted Externally | Notes |
| --- | --- | --- | --- |
| **Local AI — Ollama (`qwen2.5:7b`)** | Default (`VLM_PROVIDER=ollama`) | **None** (100% on-device `127.0.0.1:11434`) | Zero cost, zero external data transfer |
| **Google Gemini API (`google-genai`)** | Optional (`VLM_PROVIDER=gemini`) | Rendered Set-of-Mark page PNGs or targeted question/key-grid crops + layout text | Only used if `VLM_PROVIDER=gemini` & `GEMINI_API_KEY` are configured |
| **HuggingFace Hub** | One-time weight download only | Model weight downloads (`DocLayout-YOLO`, `all-MiniLM-L6-v2`) — **no PDF content is ever uploaded** | Cached locally (`local_files_only=True`) |
| **PyMuPDF, RapidOCR, Pillow, RapidFuzz, spaCy/scispaCy, Biopython, ChemPy, Pint, SymPy, Jinja2, Pandas** | 100% Local | **None** | Always runs locally |

---

## Running Tests

```bash
pytest tests/test_pipeline_smoke.py -v
```
Runs all **23 offline smoke and regression tests** covering schemas, risk scoring, document-prior subject routing, cross-page & zero-option stitching, Match/tabular/2×2 option parsing, coordinate Answer Key grids, bare `.` Option C recovery, dropped special symbols, recurring logo pruning, deterministic `content_correctness`, HTML/CSV report generation, Web Studio API & stop controls, and Task C evaluation.
