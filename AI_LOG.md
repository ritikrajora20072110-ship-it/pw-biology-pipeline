# AI Development & Experiment Log (`AI_LOG.md`)

Use this log to transparently document AI tools, prompts, model configurations, discovered failure modes, and manual engineering interventions throughout development and evaluation.

---

## 1. Tools, Models & Environment

| Component | Model / Package | Purpose | Notes |
| --- | --- | --- | --- |
| Primary Extraction & Verification API | `openai/gpt-oss-120b` (Groq) / `gemini-2.5-flash` (`google-genai`) | Page-level structured JSON extraction + blind-solve verification | API-only, `temperature=0.0`, strict Pydantic JSON schema |
| Local Layout Detector | `DocLayout-YOLO` (`DocStructBench`) | Bounding boxes for figures, graphs, tables | Graceful fallback to PyMuPDF native image/vector extraction |
| Local Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Within-PDF & cross-PDF duplicate detection (`>= 0.90`) | Graceful RapidFuzz fallback offline |
| Domain Specialists | `scispaCy`, `Biopython`, `ChemPy`, `Pint`, `SymPy` | Biology, Chemistry, Units, Math deterministic QA | Dispatched via Stage 1 `subject_router.py` |

---

## 2. Key Prompt Design Decisions

### Prompt 1 — Page-Level Set-of-Mark Extraction (`src/extractor.py`)
- **Objective:** Extract questions only (strictly excluding standalone theory prose), preserve multi-column reading order, maintain Unicode scientific symbols (`CO₂`, `H⁺`, `µm`), and link `[FIG_x]` tags to exact stem/option slots.
- **Guardrails added:**
  - Instruct VLM to reference ONLY `[FIG_x]` tags visibly drawn on the Set-of-Mark image.
  - Validate every `[FIG_x]` against `layout.fig_map`; log hallucinated references into `error_log.jsonl` and `detected_issues`.
  - Separate printed answer-key tables into `answer_keys[]` for deterministic section-aware stitching in `src/stitcher.py`.

### Prompt 2 — Targeted Visual Verification (`src/specialists/visual_checker.py`)
- **Objective:** Inspect clean cropped images alongside extracted stem/options to catch swapped figures, clipped diagram labels, or option-image misalignments.
- **Guardrails added:** Explicitly allow `"unsure"` responses and route all VLM visual alerts to `human_review_required`.

### Prompt 3 — Independent Blind-Solve Audit (`src/verifier.py`)
- **Objective:** Catch answer key contradictions without confirmation bias.
- **Guardrails added:** Printed `answer.correct_option` is **withheld** from the prompt; contradictions are computed programmatically by comparing `predicted_option != printed_option`.

---

## 3. Real Account of an AI Model Failure & How We Caught It

During our live end-to-end run on `NEET Biology Final RTP PDF_Chapter-1 to 5_1.pdf` using `openai/gpt-oss-120b` over Groq, two distinct AI output failures surfaced immediately:

1. **Dropped Cross-Page Continuation (Page 6 → Page 7, Q18):** Question 18 began at the bottom of Page 6 with statements A–D and continued at the top of Page 7 with unnumbered statement E and options `(a)–(d)`. The extraction model omitted the unnumbered top-of-page fragment on Page 7 instead of marking it `continues_from_prev_page=true`, leaving Q18 with zero options. **How we caught it:** Our deterministic verification layer (`completeness:option_count`) immediately promoted Q18 to **Rank #1 Critical (`risk_score = 85.0`)** in `report.html` and `report.csv` (`Question has only 0 option(s)`). Inspecting `extracted.json` against pages 6–7 confirmed the dropped continuation, and we strengthened Rule 5 of `build_extraction_prompt()` in `src/extractor.py` to explicitly require extracting unnumbered top-of-page statement/option continuations with `question_number=""` and `continues_from_prev_page=true`.
2. **Schema-Breaking `null` Objects (Page 8):** On Page 8 (`mixed_questions_and_answers`), the LLM emitted `"answer": null` instead of `{}` for questions without inline answers, triggering strict Pydantic v2 validation errors (`Input should be an object`). **How we caught it:** Because every page is wrapped in crash-isolated `try/except` with zero silent drops, `error_log.jsonl` captured the exact Pydantic stack trace for Page 8 without aborting Page 9. We then added defensive `@field_validator(..., mode="before")` coercions in `src/schemas.py` so `null` objects/lists cleanly default while keeping strict downstream typing.

---

## 4. Iteration & Failure Log (Fill During Remaining Real-PDF Runs)

| Date | PDF / Sample | Stage | Failure Observed | Root Cause | Fix Applied | Verified? |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-11 | `NEET Biology Final RTP PDF_Chapter-1 to 5_1.pdf` | Extraction / Cropping | Theory-page diagrams and tiny `PW` header logos saved in `crops/` | Crops written before page-type classification | Staged candidate crops in `.work/candidates/`, filtered `<1.5%` margin logos, and promoted only question visuals | [x] |
| 2026-12-11 | `NEET Biology Final RTP PDF_Chapter-1 to 5_1.pdf` | Stitching | Q18 split across pages 6–7 lost options `(a)–(d)` | Model skipped unnumbered top-of-page continuation on page 7 | Caught as Rank #1 Critical by `completeness:option_count`; updated prompt Rule 5 | [x] |
| 2026-12-11 | `NEET Biology Final RTP PDF_Chapter-1 to 5_1.pdf` | Validation | Page 8 failed Pydantic validation (`answer: null`) | Model emitted `null` instead of empty object | Added `mode="before"` null-to-default validators in `src/schemas.py` | [x] |
| 2026-12-11 | `NEET Biology Final RTP PDF_Chapter-1 to 5_1.pdf` | API Client | Groq 8,000 TPM rate limits (`HTTP 429`) & placeholder Gemini key (`HTTP 400`) | Verbose JSON schema + short backoff + placeholder key | Minified schema (~3x smaller), parsed `Retry-After` up to 6 retries, ignored placeholder keys | [x] |

---

## 5. Human Review Calibration Notes

*(Record observations from human editor review of `report.html` / `report.csv`: which automated checks were 100% trustworthy, which `"unsure"` flags saved editor time, and any remaining edge cases.)*
