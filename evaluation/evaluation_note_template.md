# Task C Evaluation Note — Biology & STEM PDF Pipeline

**Date:** YYYY-MM-DD  
**Evaluator:** <Name>  
**Pipeline Version / Model Config:** `VLM_PROVIDER=gemini`, `VLM_MODEL=gemini-2.5-flash`, `RENDER_DPI=250`, `EMBEDDING_MODEL=all-MiniLM-L6-v2`  
**Evaluation Set:** `<N >= 40>` hand-checked questions across `<M >= 2>` unseen PDFs (`<pdf_1>`, `<pdf_2>`, ...)

---

## 1. Executive Summary

- **Headline Extraction Quality:** Question text `<X%>`, options `<Y%>`, answer-key joins `<Z%>`.
- **Image-Linking Precision (Question + Exact Slot):** `<W%>` across stem diagrams, graphs, and image-based options.
- **Verification Layer Performance:** Precision `<P%>`, Recall `<R%>`, F1 `<F1%>`.
- **Operational Efficiency:** Average `<T>s` and `$<C>` per PDF (`<N>` pages total).
- **Readiness Assessment:** *(Summarize what editors can trust autonomously vs. what remains in the Human Review Required queue.)*

---

## 2. Quantitative Metrics (Paste Output of `evaluate.py`)

### 2.1 Extraction & Image-Linking Accuracy

| Metric | Accuracy (%) | Evaluated Count | Notes |
| --- | ---: | ---: | --- |
| Question Text Extraction | | | >= 0.95 normalized similarity |
| Options Extraction | | | Exact count, labels & option text |
| Answer Key / Solution Join | | | Section + question number join |
| **Image-Linking Accuracy** | | | Exact match on right question AND right slot |

### 2.2 Verification Layer Precision & Recall

| Category | TP | FP | FN | Precision (%) | Recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `completeness` | | | | | |
| `text_quality` | | | | | |
| `image_text_consistency` | | | | | |
| `content_correctness` | | | | | |
| **Overall** | | | | | |

### 2.3 Runtime, Token Usage & Cost per PDF

| PDF | Pages | Questions | Runtime (s) | Input Tokens | Output Tokens | Est. Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<pdf_1>` | | | | | | |
| `<pdf_2>` | | | | | | |
| **Total / Avg** | | | | | | |

---

## 3. Top Failure Modes & Root-Cause Analysis

| Rank | Failure Mode | Frequency | Example (PDF / Q#) | Root Cause | Concrete Fix |
| ---: | --- | ---: | --- | --- | --- |
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |

### Key Qualitative Observations
1. **Layout & Set-of-Mark Cropping:** *(How well did DocLayout-YOLO isolate multi-column diagrams, graphs, and option images? Any merged/clipped boxes?)*
2. **Cross-Page Stitching & Answer Keys:** *(Did multi-page questions merge cleanly without accidental over-merging? Were section-end answer keys joined accurately?)*
3. **Subject-Aware Routing & Specialist Checkers:** *(Which specialist checks — scispaCy, Biopython, ChemPy, Pint, SymPy, VLM visual/blind-solve — yielded the highest signal-to-noise ratio?)*
4. **False Positives & Calibration:** *(Did `"unsure"` tagging prevent overconfident false alarms for human editors?)*

---

## 4. Prioritized Next-Iteration Improvements

1. **High Impact / Low Effort:** *(e.g., tune `DOCLAYOUT_CONF`, refine crop padding for tight option grids)*
2. **Medium Effort:** *(e.g., enable `--use-paddleocr-fallback` on blurry scanned pages, add higher-DPI retry for dense tables)*
3. **Longer-Term:** *(e.g., fine-tune DocLayout-YOLO on custom Indian competitive exam option-image grids, benchmark fully local `Qwen2.5-VL` parity vs. Gemini)*
