"""End-to-end offline smoke & unit tests for the Biology & STEM PDF Pipeline.

Covers:
- Strict Pydantic schemas and risk_score calculation (Critical=100, High=70, Medium=40, Low=15)
- Stage 1 Subject & Question-Type Router (primary/secondary subjects, Biology subtopics, visual cues)
- Set-of-Mark [FIG_x] resolution back to clean local crop paths + hallucinated tag logging
- Cross-page stitching (with guardrails against accidental merging) + section-aware answer key joins
- All 5 specialist checkers (Biology, Chemistry, Physics/Units, Math, Visual)
- Full verifier orchestration (4 groups, orphan crops, numbering gaps, cross-PDF duplicates, ranking)
- Jinja2 report.html (with inline embedded base64 crop images) & Pandas report.csv generation
- Task C evaluate.py metrics computation
- OpenAICompatibleClient text-only safety guard (e.g., openai/gpt-oss-120b)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest
from PIL import Image

from evaluate import evaluate_pipeline, format_markdown_report
from src.config import PipelineConfig
from src.extractor import resolve_draft_to_record
from src.layout_cropper import DetectedRegion, PageLayoutResult
from src.report_builder import build_reports
from src.schemas import (
    AnswerInfo,
    AnswerKeyEntry,
    ErrorRecord,
    ExamMeta,
    ExtractedOptionDraft,
    ExtractedQuestionDraft,
    FlagRecord,
    ImageRef,
    OptionItem,
    QuestionRecord,
    RunMetrics,
)
from src.specialists.biology_checker import check_biology
from src.specialists.chemistry_checker import check_chemistry
from src.specialists.math_checker import check_math
from src.specialists.physics_unit_checker import check_physics_units
from src.specialists.visual_checker import check_visual_consistency
from src.stitcher import attach_answer_keys, stitch_questions
from src.subject_router import route_question
from src.verifier import detect_duplicate_questions, rank_flags, verify_single_pdf
from src.vlm_client import OpenAICompatibleClient

TEMPLATES_DIR = PROJECT_ROOT / "templates"


def _make_dummy_png(path: Path, color: tuple[int, int, int] = (34, 139, 34)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (120, 80), color=color)
    img.save(path, format="PNG")
    return path


# ==============================================================================
# 1. Schema & Risk Scoring Tests
# ==============================================================================


def test_question_record_and_flag_risk_scoring() -> None:
    q = QuestionRecord(
        source_pdf="bio_test.pdf",
        pages=[2, 1, 2],
        bounding_box=[10, 20, 400, 500],
        question_number="12",
        exam_meta=ExamMeta(exam="NEET", year=2024, section="Botany"),
        question_text="In photosynthesis, 6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂ occurs in chloroplasts.",
        options=[
            OptionItem(label="(a)", text="Stroma"),
            OptionItem(label="(b)", text="Thylakoid"),
            OptionItem(label="(c)", text="Matrix"),
            OptionItem(label="(d)", text="Cytoplasm"),
        ],
        answer=AnswerInfo(correct_option="(b)", solution_text="Light reaction occurs in thylakoids."),
        confidence=0.92,
    )
    assert q.pages == [1, 2]
    assert q.options[0].label == "a"
    assert q.answer.correct_option == "b"

    crit = FlagRecord(
        flag_id="F1",
        source_pdf="bio_test.pdf",
        question_number="12",
        pages=[1],
        routed_subjects=["Biology"],
        category="image_text_consistency",
        severity="Critical",
        confidence=0.90,
        decision_mode="automated",
        issue_summary="Missing required figure",
        recommended_action="Crop figure",
    )
    high = FlagRecord(
        flag_id="F2",
        source_pdf="bio_test.pdf",
        question_number="12",
        pages=[1],
        routed_subjects=["Biology"],
        category="text_quality",
        severity="High",
        confidence=0.80,
        decision_mode="automated",
        issue_summary="OCR typo",
        recommended_action="Fix typo",
    )
    med = FlagRecord(
        flag_id="F3",
        source_pdf="bio_test.pdf",
        question_number="12",
        pages=[1],
        routed_subjects=["Biology"],
        category="text_quality",
        severity="Medium",
        confidence=0.50,
        decision_mode="human_review_required",
        uncertainty_status="unsure",
        issue_summary="Uncertain wording",
        recommended_action="Editor check",
    )
    low = FlagRecord(
        flag_id="F4",
        source_pdf="bio_test.pdf",
        question_number="12",
        pages=[1],
        routed_subjects=["Biology"],
        category="text_quality",
        severity="Low",
        confidence=1.0,
        decision_mode="automated",
        issue_summary="Plain ASCII subscript",
        recommended_action="Format subscript",
    )

    assert crit.risk_score == 90.0   # 100 * 0.90
    assert high.risk_score == 56.0   # 70 * 0.80
    assert med.risk_score == 20.0    # 40 * 0.50
    assert low.risk_score == 15.0    # 15 * 1.0

    ranked = rank_flags([low, med, crit, high])
    assert [f.severity for f in ranked] == ["Critical", "High", "Medium", "Low"]
    assert [f.rank for f in ranked] == [1, 2, 3, 4]


# ==============================================================================
# 2. Stage 1 Subject & Question-Type Router Tests
# ==============================================================================


def test_subject_router_multidisciplinary_biology_question() -> None:
    q = QuestionRecord(
        source_pdf="cell_bio.pdf",
        pages=[3],
        question_number="5",
        question_text=(
            "Study the given diagram of a chloroplast (diameter 5 µm). "
            "During photosynthesis 6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂, identify labelled parts A and B "
            "and compute the phenotypic ratio 9:3:3:1."
        ),
        options=[
            OptionItem(label="A", text="Stroma and Grana"),
            OptionItem(label="B", text="Grana and Stroma"),
            OptionItem(label="C", text="Matrix and Cristae"),
            OptionItem(label="D", text="Cristae and Matrix"),
        ],
    )
    routing = route_question(q)
    assert routing.primary_subject == "Biology"
    assert "Chemistry" in routing.secondary_subjects
    assert "Physics" in routing.secondary_subjects
    assert "Mathematics" in routing.secondary_subjects
    assert routing.requires_visual is True
    assert routing.question_format == "stem_diagram_or_graph"
    assert "biology_checker" in routing.routed_checkers
    assert "chemistry_checker" in routing.routed_checkers
    assert "physics_unit_checker" in routing.routed_checkers
    assert "math_checker" in routing.routed_checkers


def test_subject_router_formats_and_subtopics() -> None:
    ar_q = QuestionRecord(
        source_pdf="gen.pdf",
        pages=[1],
        question_number="1",
        question_text=(
            "Assertion (A): DNA replication is semi-conservative.\n"
            "Reason (R): Each daughter DNA molecule has one parental strand and one newly synthesized strand."
        ),
        options=[
            OptionItem(label="A", text="Both A and R are true and R explains A"),
            OptionItem(label="B", text="Both A and R are true but R does not explain A"),
            OptionItem(label="C", text="A is true but R is false"),
            OptionItem(label="D", text="A is false but R is true"),
        ],
    )
    ar_route = route_question(ar_q)
    assert ar_route.primary_subject == "Biology"
    assert ar_route.biology_subtopic == "genetics_molecular"
    assert ar_route.question_format == "assertion_reason"

    img_opt_q = QuestionRecord(
        source_pdf="eco.pdf",
        pages=[2],
        question_number="2",
        question_text="Which pyramid correctly represents biomass in an aquatic ecosystem?",
        options=[
            OptionItem(label="A", text="", image_paths=["crops/p002_fig01.png"]),
            OptionItem(label="B", text="", image_paths=["crops/p002_fig02.png"]),
            OptionItem(label="C", text="", image_paths=["crops/p002_fig03.png"]),
            OptionItem(label="D", text="", image_paths=["crops/p002_fig04.png"]),
        ],
    )
    img_route = route_question(img_opt_q)
    assert img_route.biology_subtopic == "ecology"
    assert img_route.question_format == "image_options"
    assert img_route.requires_visual is True


# ==============================================================================
# 3. Cross-Page Stitching & Answer-Key Joining Tests
# ==============================================================================


def test_cross_page_stitching_and_guardrails() -> None:
    part1 = QuestionRecord(
        source_pdf="chapter.pdf",
        pages=[1],
        bounding_box=[50, 700, 500, 950],
        question_number="7",
        exam_meta=ExamMeta(section="Section A"),
        question_text="Which enzyme catalyzes carbon fixation during photo-",
        options=[
            OptionItem(label="A", text="RuBisCO"),
            OptionItem(label="B", text="Hexokinase"),
        ],
        images=[ImageRef(image_id="p001_fig_1", file_path="crops/p001_fig01.png", placement="stem")],
        continues_to_next_page=True,
        confidence=0.90,
    )
    part2 = QuestionRecord(
        source_pdf="chapter.pdf",
        pages=[2],
        bounding_box=[50, 40, 500, 220],
        question_number="",
        question_text="synthesis in C3 plants?",
        options=[
            OptionItem(label="C", text="DNA polymerase"),
            OptionItem(label="D", text="ATP synthase"),
        ],
        continues_from_prev_page=True,
        continues_to_next_page=False,
        confidence=0.86,
    )
    distinct_q8 = QuestionRecord(
        source_pdf="chapter.pdf",
        pages=[2],
        bounding_box=[50, 260, 500, 500],
        question_number="8",
        exam_meta=ExamMeta(section="Section A"),
        question_text="Which blood group is the universal donor?",
        options=[
            OptionItem(label="A", text="AB+"),
            OptionItem(label="B", text="O-"),
            OptionItem(label="C", text="A+"),
            OptionItem(label="D", text="B-"),
        ],
        confidence=0.95,
    )

    stitched = stitch_questions([part1, part2, distinct_q8])
    assert len(stitched) == 2

    q7 = stitched[0]
    assert q7.question_number == "7"
    assert q7.pages == [1, 2]
    assert set(q7.page_bounding_boxes.keys()) == {1, 2}
    assert "photosynthesis in C3 plants?" in q7.question_text
    assert [o.label for o in q7.options] == ["A", "B", "C", "D"]
    assert len(q7.images) == 1
    assert q7.continues_to_next_page is False

    # Answer key join by (section, question_number)
    keys = [
        AnswerKeyEntry(section="Section A", question_number="7", correct_option="A", solution_text="RuBisCO fixes CO₂."),
        AnswerKeyEntry(section="Section A", question_number="8", correct_option="B", solution_text="O- lacks A, B, Rh antigens."),
    ]
    joined, count = attach_answer_keys(stitched, keys)
    assert count == 2
    assert joined[0].answer.correct_option == "A"
    assert "RuBisCO" in (joined[0].answer.solution_text or "")
    assert joined[1].answer.correct_option == "B"


# ==============================================================================
# 4. Set-of-Mark [FIG_x] Resolution Test
# ==============================================================================


def test_som_fig_resolution_and_unknown_tag_logging(tmp_path: Path) -> None:
    crop_path = _make_dummy_png(tmp_path / "crops" / "p001_fig01.png")
    layout = PageLayoutResult(
        page_number=1,
        width=1000,
        height=1400,
        rendered_image_path=tmp_path / "page.png",
        annotated_som_path=tmp_path / "page_som.png",
        embedded_text="",
        is_scanned_likely=False,
        sharpness_score=500.0,
        regions=[
            DetectedRegion(
                fig_id="FIG_1",
                label="figure",
                bbox_px=[100.0, 200.0, 500.0, 600.0],
                confidence=0.94,
                crop_rel_path="crops/p001_fig01.png",
                crop_abs_path=crop_path,
            )
        ],
    )
    draft = ExtractedQuestionDraft(
        question_number="1",
        bounding_box_norm=[50, 100, 900, 600],
        question_text="Identify the organelle shown in the figure.",
        stem_figure_ids=["[FIG_1]", "FIG_99"],  # FIG_99 is hallucinated
        options=[
            ExtractedOptionDraft(label="(a)", text="Chloroplast"),
            ExtractedOptionDraft(label="(b)", text="Mitochondria"),
            ExtractedOptionDraft(label="(c)", text="Nucleus"),
            ExtractedOptionDraft(label="(d)", text="Golgi body"),
        ],
    )
    errors: list[ErrorRecord] = []
    rec = resolve_draft_to_record(draft, "test.pdf", layout, "Botany", errors)

    assert len(rec.images) == 1
    assert rec.images[0].file_path == "crops/p001_fig01.png"
    assert rec.images[0].placement == "stem"
    assert len(errors) == 1
    assert "FIG_99" in errors[0].reason


# ==============================================================================
# 5. Domain Specialists Unit Tests
# ==============================================================================


def test_domain_specialists_catch_corruptions(tmp_path: Path) -> None:
    # Biology: OCR digit damage + invalid DNA base 'X'
    bio_q = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[1],
        question_number="1",
        question_text="In mitoch0ndria, the DNA template strand 5'-ATGXCTAG-3' is transcribed.",
        options=[
            OptionItem(label="A", text="Option A"),
            OptionItem(label="B", text="Option B"),
            OptionItem(label="C", text="Option C"),
            OptionItem(label="D", text="Option D"),
        ],
    )
    bio_flags = check_biology(bio_q, route_question(bio_q))
    assert any("mitoch0ndria" in f.issue_summary for f in bio_flags)
    assert any("DNA sequence" in f.issue_summary for f in bio_flags)

    # Chemistry: OCR zero-for-O + superscript-as-subscript + unbalanced reaction
    chem_q = QuestionRecord(
        source_pdf="chem.pdf",
        pages=[1],
        question_number="2",
        question_text="Photosynthesis converts C02 and H²O: 6CO₂ + 2H₂O → C₆H₁₂O₆ + 6O₂.",
        options=[
            OptionItem(label="A", text="True"),
            OptionItem(label="B", text="False"),
            OptionItem(label="C", text="Sometimes"),
            OptionItem(label="D", text="None"),
        ],
    )
    chem_flags = check_chemistry(chem_q, route_question(chem_q))
    assert any("C02" in f.issue_summary for f in chem_flags)
    assert any("H²O" in f.issue_summary for f in chem_flags)
    assert any("Unbalanced" in f.issue_summary for f in chem_flags)

    # Physics / Scientific Units: 'um' instead of 'µm', 'oC' instead of '°C'
    unit_q = QuestionRecord(
        source_pdf="unit.pdf",
        pages=[1],
        question_number="3",
        question_text="A bacterial cell of length 2.5 um grows optimally at 37 oC.",
        options=[
            OptionItem(label="A", text="Mesophile"),
            OptionItem(label="B", text="Thermophile"),
            OptionItem(label="C", text="Psychrophile"),
            OptionItem(label="D", text="Halophile"),
        ],
    )
    unit_flags = check_physics_units(unit_q, route_question(unit_q))
    assert any("um" in f.issue_summary for f in unit_flags)
    assert any("oC" in f.issue_summary for f in unit_flags)

    # Math: malformed genetics ratio + unbalanced parentheses
    math_q = QuestionRecord(
        source_pdf="math.pdf",
        pages=[1],
        question_number="4",
        question_text="In a dihybrid cross (p^2 + 2pq + q^2 = 1, the expected ratio is 9:3::1.",
        options=[
            OptionItem(label="A", text="Mendelian"),
            OptionItem(label="B", text="Epistasis"),
            OptionItem(label="C", text="Linkage"),
            OptionItem(label="D", text="Codominance"),
        ],
    )
    math_flags = check_math(math_q, route_question(math_q))
    assert any("ratio" in f.issue_summary.lower() for f in math_flags)
    assert any("bracket" in f.issue_summary.lower() for f in math_flags)

    # Visual: missing required figure + duplicate option crop
    vis_q = QuestionRecord(
        source_pdf="vis.pdf",
        pages=[1],
        question_number="5",
        question_text="Identify parts A and B in the given figure below.",
        options=[
            OptionItem(label="A", text="Stroma"),
            OptionItem(label="B", text="Grana"),
            OptionItem(label="C", text="Matrix"),
            OptionItem(label="D", text="Cristae"),
        ],
    )
    vis_flags = check_visual_consistency(vis_q, route_question(vis_q), pdf_output_dir=tmp_path, skip_vlm_verify=True)
    assert any(f.severity == "Critical" and f.category == "image_text_consistency" for f in vis_flags)


# ==============================================================================
# 6. End-to-End Verification, Cross-PDF Duplicates, HTML/CSV Reports & Evaluator
# ==============================================================================


def test_end_to_end_verification_reports_and_evaluation(tmp_path: Path) -> None:
    pdf_a = "biology_set_a.pdf"
    pdf_b = "biology_set_b.pdf"
    out_a = tmp_path / "outputs" / "biology_set_a"
    out_b = tmp_path / "outputs" / "biology_set_b"

    # Create real crop images (one linked, one orphan)
    _make_dummy_png(out_a / "crops" / "p001_fig01.png", color=(16, 185, 129))
    _make_dummy_png(out_a / "crops" / "p001_fig02.png", color=(239, 68, 68))  # orphan crop!

    # Q1 (clean with linked stem crop), Q3 (gap Q2!), Q4 (missing figure + duplicate of pdf_b Q1)
    qs_a = [
        QuestionRecord(
            source_pdf=pdf_a,
            pages=[1],
            question_number="1",
            question_text="Identify the chloroplast structure shown in the given diagram.",
            options=[
                OptionItem(label="A", text="Stroma"),
                OptionItem(label="B", text="Thylakoid"),
                OptionItem(label="C", text="Cristae"),
                OptionItem(label="D", text="Matrix"),
            ],
            images=[ImageRef(image_id="p001_fig_1", file_path="crops/p001_fig01.png", placement="stem")],
            answer=AnswerInfo(correct_option="A"),
        ),
        QuestionRecord(
            source_pdf=pdf_a,
            pages=[1],
            question_number="3",  # creates numbering gap for Q2
            question_text="Which organelle produces ATP via oxidative phosphorylation in eukaryotic cells?",
            options=[
                OptionItem(label="A", text="Mitochondria"),
                OptionItem(label="B", text="Ribosome"),
                OptionItem(label="C", text="Lysosome"),
                OptionItem(label="D", text="Vacuole"),
            ],
            answer=AnswerInfo(correct_option="A"),
        ),
        QuestionRecord(
            source_pdf=pdf_a,
            pages=[2],
            question_number="4",
            question_text="Observe the given graph below showing enzyme kinetics at 37 oC.",
            options=[
                OptionItem(label="A", text="Competitive inhibition"),
                OptionItem(label="B", text="Non-competitive inhibition"),
                OptionItem(label="C", text="Allosteric activation"),
            ],  # only 3 options + missing required graph + 'oC' unit corruption
            answer=AnswerInfo(correct_option="A"),
        ),
    ]

    qs_b = [
        QuestionRecord(
            source_pdf=pdf_b,
            pages=[1],
            question_number="1",
            question_text="Which organelle produces ATP via oxidative phosphorylation in eukaryotic cells?",
            options=[
                OptionItem(label="A", text="Mitochondria"),
                OptionItem(label="B", text="Ribosome"),
                OptionItem(label="C", text="Lysosome"),
                OptionItem(label="D", text="Vacuole"),
            ],
            answer=AnswerInfo(correct_option="A"),
        ),
    ]

    config = PipelineConfig(
        input_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        templates_dir=TEMPLATES_DIR,
        skip_vlm_verify=True,
    )

    flags_a, route_a = verify_single_pdf(pdf_a, qs_a, config, pdf_output_dir=out_a)
    flags_b, route_b = verify_single_pdf(pdf_b, qs_b, config, pdf_output_dir=out_b)

    # Cross-PDF duplicate detection (force fast lexical fallback in smoke test via bogus offline model name
    # OR let default run — using lexical fallback ensures zero network dependency during pytest!)
    dup_flags = detect_duplicate_questions(
        questions_by_pdf={pdf_a: qs_a, pdf_b: qs_b},
        routing_by_pdf={pdf_a: route_a, pdf_b: route_b},
        similarity_threshold=0.90,
        embedding_model_name="__offline_smoke_test_fallback__",
    )
    assert len(dup_flags[pdf_a]) >= 1
    assert len(dup_flags[pdf_b]) >= 1
    assert "Cross-PDF" in dup_flags[pdf_a][0].issue_summary

    ranked_a = rank_flags(flags_a + dup_flags[pdf_a])
    ranked_b = rank_flags(flags_b + dup_flags[pdf_b])

    # Confirm descending risk_score order
    risk_scores = [f.risk_score for f in ranked_a]
    assert risk_scores == sorted(risk_scores, reverse=True)
    # Confirm orphan crop and numbering gap were flagged
    assert any("Orphan cropped image" in f.issue_summary for f in ranked_a)
    assert any("numbering gap" in f.issue_summary.lower() for f in ranked_a)

    # Persist extracted.jsonl + run_metrics.json + HTML/CSV reports
    for out_dir, pdf_name, qs, ranked, rmap in (
        (out_a, pdf_a, qs_a, ranked_a, route_a),
        (out_b, pdf_b, qs_b, ranked_b, route_b),
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "extracted.jsonl").write_text(
            "\n".join(q.model_dump_json() for q in qs) + "\n",
            encoding="utf-8",
        )
        metrics = RunMetrics(
            source_pdf=pdf_name,
            runtime_seconds=1.25,
            pages_total=2,
            pages_processed=2,
            questions_extracted=len(qs),
            crops_saved=2 if pdf_name == pdf_a else 0,
            flags_total=len(ranked),
            flags_by_severity={"Critical": 1, "High": 2, "Medium": 1, "Low": 0},
        )
        (out_dir / "run_metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
        html_path, csv_path = build_reports(
            source_pdf=pdf_name,
            questions=qs,
            ranked_flags=ranked,
            routing_by_idx=rmap,
            pdf_output_dir=out_dir,
            templates_dir=TEMPLATES_DIR,
            metrics=metrics,
        )
        assert html_path.exists()
        assert csv_path.exists()

    # Verify HTML embeds cropped evidence image as inline data URI & CSV loads cleanly via Pandas
    html_text = (out_a / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "Autonomous Checks vs. Human Editor Judgment" in html_text

    df = pd.read_csv(out_a / "report.csv")
    assert len(df) == len(ranked_a)
    assert list(df["rank"]) == list(range(1, len(ranked_a) + 1))

    # Test Task C evaluate.py end-to-end
    gt_payload = {
        "pdfs": [
            {
                "source_pdf": pdf_a,
                "questions": [
                    {
                        "question_number": "1",
                        "question_text": qs_a[0].question_text,
                        "options": [{"label": o.label, "text": o.text} for o in qs_a[0].options],
                        "images": [{"placement": "stem", "file_name": "p001_fig01.png"}],
                        "correct_option": "A",
                    },
                    {
                        "question_number": "3",
                        "question_text": qs_a[1].question_text,
                        "options": [{"label": o.label, "text": o.text} for o in qs_a[1].options],
                        "images": [],
                        "correct_option": "A",
                    },
                ],
                "ground_truth_issues": [
                    {"question_number": "3", "category": "content_correctness"},
                ],
            },
            {
                "source_pdf": pdf_b,
                "questions": [
                    {
                        "question_number": "1",
                        "question_text": qs_b[0].question_text,
                        "options": [{"label": o.label, "text": o.text} for o in qs_b[0].options],
                        "images": [],
                        "correct_option": "A",
                    },
                ],
                "ground_truth_issues": [
                    {"question_number": "1", "category": "content_correctness"},
                ],
            },
        ]
    }
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt_payload), encoding="utf-8")

    summary = evaluate_pipeline(gt_path, tmp_path / "outputs")
    assert summary["extraction_accuracy"]["question_text_pct"] == 100.0
    assert summary["extraction_accuracy"]["options_pct"] == 100.0
    assert summary["extraction_accuracy"]["answer_pct"] == 100.0
    assert summary["image_linking_accuracy_pct"] == 100.0
    assert summary["verification"]["tp"] == 2
    assert summary["verification"]["recall_pct"] == 100.0

    md_out = format_markdown_report(summary)
    assert "Extraction & Image-Linking Accuracy" in md_out
    assert "Verification Layer Precision & Recall" in md_out


# ==============================================================================
# 7. Text-Only OpenAI-Compatible Safety Guard Test (openai/gpt-oss-120b)
# ==============================================================================


def test_openai_compatible_text_only_guard(tmp_path: Path) -> None:
    client = OpenAICompatibleClient(
        api_key="dummy-key",
        base_url="https://example.invalid/v1",
        model_name="openai/gpt-oss-120b",
    )
    assert client.supports_vision is False
    img_path = _make_dummy_png(tmp_path / "img.png")
    with pytest.raises(ValueError, match="text-only"):
        client.generate_structured(
            prompt="Inspect image",
            response_model=AnswerInfo,
            images=[img_path],
        )


# ==============================================================================
# 8. Local Web Frontend & FastAPI Endpoints Smoke Test
# ==============================================================================


def test_web_frontend_api_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app import create_app

    web_app = create_app(base_dir=tmp_path)
    client = TestClient(web_app)

    # 1. Dashboard HTML & health check
    assert client.get("/api/health").json() == {"status": "ok"}
    dash_resp = client.get("/")
    assert dash_resp.status_code == 200
    assert "Biology &amp; STEM PDF Pipeline Studio" in dash_resp.text
    # Verify removed run-option checkboxes, OpenAI UI inputs, and Tab 4 are absent & Stop button exists
    assert "optSkipVlmVerify" not in dash_resp.text
    assert "optVerifyOnly" not in dash_resp.text
    assert "optVerifyAnswers" not in dash_resp.text
    assert "optPaddle" not in dash_resp.text
    assert "cfgOpenaiKey" not in dash_resp.text
    assert "tab-eval" not in dash_resp.text
    assert "btnStopPipeline" in dash_resp.text

    # Stop endpoint returns clean status when idle
    stop_resp = client.post("/api/run/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["stopped"] is False

    # Stale output cleanup removes old PDFs (e.g. '4', '5') while keeping active run folder
    from run_pipeline import _cleanup_stale_outputs

    stale_4 = tmp_path / "outputs" / "4"
    stale_5 = tmp_path / "outputs" / "5"
    active_out = tmp_path / "outputs" / "current_bio"
    for d in (stale_4, stale_5, active_out):
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.html").write_text("<html></html>", encoding="utf-8")
    removed_cnt = _cleanup_stale_outputs(tmp_path / "outputs", {"current_bio"})
    assert removed_cnt == 2
    assert not stale_4.exists() and not stale_5.exists()
    assert active_out.exists()
    # Clean up active_out so subsequent output count assertion below stays exact
    assert client.delete("/api/outputs/current_bio").status_code == 200

    # 2. Config update saves to .env and masks secrets
    cfg_post = client.post(
        "/api/config",
        json={
            "vlm_provider": "gemini",
            "vlm_model": "gemini-2.5-flash",
            "gemini_api_key": "AIzaSyTestSecretKey1234",
            "openai_text_model": "openai/gpt-oss-120b",
        },
    )
    assert cfg_post.status_code == 200
    cfg_data = cfg_post.json()["config"]
    assert cfg_data["has_gemini_key"] is True
    assert "AIzaSyTestSecretKey1234" not in json.dumps(cfg_data)
    assert cfg_data["openai_text_model"] == "openai/gpt-oss-120b"

    # 3. PDF upload, list, validation, and delete
    bad_up = client.post(
        "/api/pdfs/upload",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert bad_up.status_code == 400

    up = client.post(
        "/api/pdfs/upload",
        files=[("files", ("chapter_bio.pdf", b"%PDF-1.4\n%EOF\n", "application/pdf"))],
    )
    assert up.status_code == 200
    assert "chapter_bio.pdf" in up.json()["uploaded"]
    assert len(client.get("/api/pdfs").json()["pdfs"]) == 1

    assert client.delete("/api/pdfs/chapter_bio.pdf").status_code == 200
    assert len(client.get("/api/pdfs").json()["pdfs"]) == 0

    # 4. Seed sample output and verify Explorer, QA, Crops, Report HTML & Task C Evaluation API
    out_dir = tmp_path / "outputs" / "demo_bio"
    _make_dummy_png(out_dir / "crops" / "p001_fig01.png")
    sample_q = QuestionRecord(
        source_pdf="demo_bio.pdf",
        pages=[1],
        question_number="1",
        question_text="Identify the chloroplast part shown in the given diagram.",
        options=[
            OptionItem(label="A", text="Stroma"),
            OptionItem(label="B", text="Grana"),
            OptionItem(label="C", text="Matrix"),
            OptionItem(label="D", text="Cristae"),
        ],
        images=[ImageRef(image_id="p001_fig_1", file_path="crops/p001_fig01.png", placement="stem")],
        answer=AnswerInfo(correct_option="A"),
    )
    (out_dir / "extracted.jsonl").write_text(sample_q.model_dump_json() + "\n", encoding="utf-8")
    metrics = RunMetrics(
        source_pdf="demo_bio.pdf",
        runtime_seconds=0.8,
        pages_total=1,
        pages_processed=1,
        questions_extracted=1,
        crops_saved=1,
        flags_total=0,
        flags_by_severity={"Critical": 0, "High": 0, "Medium": 0, "Low": 0},
    )
    (out_dir / "run_metrics.json").write_text(metrics.model_dump_json(), encoding="utf-8")
    build_reports(
        source_pdf="demo_bio.pdf",
        questions=[sample_q],
        ranked_flags=[],
        routing_by_idx={0: route_question(sample_q)},
        pdf_output_dir=out_dir,
        templates_dir=TEMPLATES_DIR,
        metrics=metrics,
    )

    assert len(client.get("/api/outputs").json()["outputs"]) == 1
    summary_resp = client.get("/api/outputs/demo_bio/summary")
    assert summary_resp.status_code == 200
    summary_json = summary_resp.json()
    assert len(summary_json["questions"]) == 1
    assert summary_json["questions"][0]["routing"]["primary_subject"] == "Biology"

    assert client.get("/api/outputs/demo_bio/crops/p001_fig01.png").status_code == 200
    assert client.get("/api/outputs/demo_bio/report.html").status_code == 200
    assert client.get("/api/outputs/demo_bio/download/extracted.jsonl").status_code == 200
    # Blocked non-allowlisted download
    assert client.get("/api/outputs/demo_bio/download/.env").status_code == 403

    # 5. Upload ground truth JSON and trigger evaluation API
    gt_json = json.dumps(
        {
            "pdfs": [
                {
                    "source_pdf": "demo_bio.pdf",
                    "questions": [
                        {
                            "question_number": "1",
                            "question_text": sample_q.question_text,
                            "options": [{"label": o.label, "text": o.text} for o in sample_q.options],
                            "images": [{"placement": "stem", "file_name": "p001_fig01.png"}],
                            "correct_option": "A",
                        }
                    ],
                    "ground_truth_issues": [],
                }
            ]
        }
    ).encode("utf-8")
    gt_up = client.post(
        "/api/evaluation/upload",
        files={"file": ("gt_test.json", gt_json, "application/json")},
    )
    assert gt_up.status_code == 200
    ev_resp = client.post("/api/evaluation/run", json={"ground_truth_file": "gt_test.json"})
    assert ev_resp.status_code == 200
    assert ev_resp.json()["summary"]["extraction_accuracy"]["question_text_pct"] == 100.0
    assert ev_resp.json()["summary"]["image_linking_accuracy_pct"] == 100.0


# ==============================================================================
# 9. Regression Tests for All 8 Extractor, Router, and Verifier Edge Cases
# ==============================================================================


def _four_opts(prefix: str = "Choice") -> list[OptionItem]:
    return [
        OptionItem(label="A", text=f"{prefix} alpha"),
        OptionItem(label="B", text=f"{prefix} beta"),
        OptionItem(label="C", text=f"{prefix} gamma"),
        OptionItem(label="D", text=f"{prefix} delta"),
    ]


def test_regression_1_chapter_and_exercise_block_scoping(tmp_path: Path) -> None:
    """Edge Case 1: Numbering checks scope by (chapter, exercise_block), not subsection title."""
    from src.stitcher import assign_chapters_and_exercise_blocks

    raw_qs = [
        # Chapter 1 continuous main_practice across 4 different subsection titles (Q1..Q6)
        QuestionRecord(source_pdf="bio5.pdf", pages=[5], question_number="1", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Taxonomic unit of classification is", options=_four_opts("Q1")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[5], question_number="2", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Binomial nomenclature was introduced by", options=_four_opts("Q2")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[6], question_number="3", exam_meta=ExamMeta(section="Image Based Questions"), question_text="Herbarium sheets serve as taxonomic aids for", options=_four_opts("Q3")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[6], question_number="4", exam_meta=ExamMeta(section="Match the Column"), question_text="Botanical gardens preserve living specimens of", options=_four_opts("Q4")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[6], question_number="5", exam_meta=ExamMeta(section="Conceptual Based Questions"), question_text="Keys are analytical taxonomic aids based on", options=_four_opts("Q5")),
        # Chapter 1 PYQ block resets cleanly to Q1..Q2
        QuestionRecord(source_pdf="bio5.pdf", pages=[8], question_number="1", exam_meta=ExamMeta(section="Selected NEET Past Year Questions"), question_text="ICBN stands for international code of", options=_four_opts("PYQ1")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[8], question_number="2", exam_meta=ExamMeta(section="Selected NEET Past Year Questions"), question_text="Species is considered as the lowest category in", options=_four_opts("PYQ2")),
        # Chapter 2 main_practice resets cleanly to Q1..Q3 (PYQ -> main_practice boundary)
        QuestionRecord(source_pdf="bio5.pdf", pages=[16], question_number="1", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Five kingdom classification was proposed by", options=_four_opts("C2Q1")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[16], question_number="2", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Methanogens belong to archaebacteria living in", options=_four_opts("C2Q2")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[17], question_number="3", exam_meta=ExamMeta(section="Conceptual Based Questions"), question_text="Cyanobacteria perform oxygenic photosynthesis in", options=_four_opts("C2Q3")),
        # Chapter 3 direct reset Q51 -> Q1 within main_practice (no PYQ in between)
        QuestionRecord(source_pdf="bio5.pdf", pages=[19], question_number="4", exam_meta=ExamMeta(section="Conceptual Based Questions"), question_text="Viroids contain free infectious RNA without", options=_four_opts("C2Q4")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[19], question_number="5", exam_meta=ExamMeta(section="Conceptual Based Questions"), question_text="Lichens are symbiotic associations between", options=_four_opts("C2Q5")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[31], question_number="1", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Phycoerythrin is the major pigment found in", options=_four_opts("C3Q1")),
        QuestionRecord(source_pdf="bio5.pdf", pages=[31], question_number="2", exam_meta=ExamMeta(section="Fact Based Questions"), question_text="Bryophytes are amphibians of the plant kingdom", options=_four_opts("C3Q2")),
    ]

    scoped = assign_chapters_and_exercise_blocks(raw_qs)
    assert scoped[0].chapter == scoped[4].chapter
    assert scoped[0].exercise_block == "main_practice"
    assert scoped[5].exercise_block == "past_year_questions"
    assert scoped[7].chapter != scoped[0].chapter
    assert scoped[12].chapter != scoped[7].chapter

    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path, skip_vlm_verify=True)
    flags, _ = verify_single_pdf("bio5.pdf", scoped, cfg)
    assert not any(f.checker_name == "completeness:duplicate_qnum" for f in flags)
    assert not any(f.checker_name == "completeness:numbering_gap" for f in flags)

    # Confirm a REAL duplicate question number inside the same (chapter, exercise_block) IS caught
    dup_q = scoped[8].model_copy(deep=True)
    dup_q.pages = [18]
    flags_with_dup, _ = verify_single_pdf("bio5.pdf", scoped + [dup_q], cfg)
    assert any(f.checker_name == "completeness:duplicate_qnum" and f.question_number == "2" for f in flags_with_dup)


def test_regression_2_match_table_tabular_options_and_image_options() -> None:
    """Edge Case 2: Preserve Match-the-Column tables, tabular option grids, and 4 image options."""
    from src.local_parser import (
        _LayoutLine,
        _is_match_column_table,
        _serialize_table_rows,
        _split_stem_and_options,
        _try_parse_tabular_options,
    )

    # 2a. Match-the-Column table preservation (must NOT be misclassified as tabular options!)
    match_rows = [
        ["Column-I", "Column-II"],
        ["A. Mango", "1. Poaceae"],
        ["B. Wheat", "2. Anacardiaceae"],
        ["C. Housefly", "3. Muscidae"],
        ["D. Man", "4. Hominidae"],
    ]
    assert _is_match_column_table(match_rows) is True
    assert _try_parse_tabular_options(match_rows) == []
    serialized = _serialize_table_rows(match_rows)
    assert "Column-I | Column-II" in serialized
    assert "A. Mango | 1. Poaceae" in serialized

    # Inline "Both (a) and (b)" and pathway "(A) → (B)" must NOT split option text into bogus extra options
    both_lines = [
        _LayoutLine(col=0, bbox_px=[40, 100, 280, 120], text="Which kingdom contains unicellular eukaryotes?"),
        _LayoutLine(col=0, bbox_px=[40, 130, 280, 148], text="a. Monera"),
        _LayoutLine(col=0, bbox_px=[40, 155, 280, 173], text="b. Protista"),
        _LayoutLine(col=0, bbox_px=[40, 180, 280, 198], text="c. Fungi"),
        _LayoutLine(col=0, bbox_px=[40, 205, 280, 223], text="d. Both (a) and (b)"),
    ]
    _, _, both_opts, _, both_notes = _split_stem_and_options(both_lines)
    assert [o.label for o in both_opts] == ["A", "B", "C", "D"]
    assert both_opts[3].text == "Both (a) and (b)"
    assert not any("malformed_option_labels" in n for n in both_notes)

    # 2b. Tabular option grid (rows a, b, c, d under headers A | B | C | D)
    opt_grid_rows = [
        ["A", "B", "C", "D"],
        ["a.", "2", "1", "4", "3"],
        ["b.", "1", "2", "3", "4"],
        ["c.", "4", "3", "2", "1"],
        ["d.", "3", "4", "1", "2"],
    ]
    parsed_opts = _try_parse_tabular_options(opt_grid_rows)
    assert parsed_opts is not None and len(parsed_opts) == 4
    assert [o.label for o in parsed_opts] == ["A", "B", "C", "D"]
    assert "A: 2" in parsed_opts[0].text and "B: 1" in parsed_opts[0].text

    # 2c. Image-only options (4 unattached diagram crops mapped to options A..D)
    img_lines = [
        _LayoutLine(col=0, bbox_px=[10, 10, 400, 40], text="Which diagram correctly represents diplontic life cycle?"),
        _LayoutLine(col=0, bbox_px=[10, 50, 180, 150], text="[FIG_1]", is_figure=True, fig_id="FIG_1"),
        _LayoutLine(col=0, bbox_px=[200, 50, 380, 150], text="[FIG_2]", is_figure=True, fig_id="FIG_2"),
        _LayoutLine(col=0, bbox_px=[10, 160, 180, 260], text="[FIG_3]", is_figure=True, fig_id="FIG_3"),
        _LayoutLine(col=0, bbox_px=[200, 160, 380, 260], text="[FIG_4]", is_figure=True, fig_id="FIG_4"),
    ]
    stem, tables, opts, stem_figs, _ = _split_stem_and_options(img_lines)
    assert len(opts) == 4
    assert [o.figure_ids for o in opts] == [["FIG_1"], ["FIG_2"], ["FIG_3"], ["FIG_4"]]
    assert stem_figs == []


def test_regression_3_resilient_options_cross_page_stitch_and_floral_symbols(tmp_path: Path) -> None:
    """Edge Case 3: Unpunctuated options, misprinted labels, cross-page c/d stitch, & floral symbol fallback."""
    from src.local_parser import _LayoutLine, _has_dropped_scientific_symbols, _split_stem_and_options

    # 3a. Missing punctuation after option letter ('b Phylum...')
    unpunct_lines = [
        _LayoutLine(col=0, bbox_px=[10, 10, 400, 30], text="Water vascular system is a characteristic of"),
        _LayoutLine(col=0, bbox_px=[10, 35, 400, 55], text="a. Phylum Arthropoda"),
        _LayoutLine(col=0, bbox_px=[10, 60, 400, 80], text="b Phylum Echinodermata"),
        _LayoutLine(col=0, bbox_px=[10, 85, 400, 105], text="c Phylum Mollusca"),
        _LayoutLine(col=0, bbox_px=[10, 110, 400, 130], text="d Phylum Annelida"),
    ]
    _, _, unpunct_opts, _, _ = _split_stem_and_options(unpunct_lines)
    assert len(unpunct_opts) == 4
    assert unpunct_opts[1].label == "B" and "Echinodermata" in unpunct_opts[1].text

    # 3b. Misprinted option labels (a, c, d, d): keep all 4 options and flag malformed_option_labels
    misprint_lines = [
        _LayoutLine(col=0, bbox_px=[10, 10, 400, 30], text="Which plant group has dominant gametophyte?"),
        _LayoutLine(col=0, bbox_px=[10, 35, 400, 55], text="a. Bryophyta"),
        _LayoutLine(col=0, bbox_px=[10, 60, 400, 80], text="c. Pteridophyta"),
        _LayoutLine(col=0, bbox_px=[10, 85, 400, 105], text="d. Gymnosperms"),
        _LayoutLine(col=0, bbox_px=[10, 110, 400, 130], text="d. Angiosperms"),
    ]
    _, _, misprint_opts, _, notes = _split_stem_and_options(misprint_lines)
    assert len(misprint_opts) == 4
    assert [o.label for o in misprint_opts] == ["A", "C", "D", "D"]
    assert any("malformed_option_labels" in n for n in notes)

    q_misprint = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[1],
        question_number="1",
        question_text="Which plant group has dominant gametophyte?",
        options=[OptionItem(label=o.label, text=o.text) for o in misprint_opts],
        detected_issues=notes,
    )
    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path, skip_vlm_verify=True)
    m_flags, _ = verify_single_pdf("bio.pdf", [q_misprint], cfg)
    assert any(f.checker_name == "completeness:malformed_option_labels" for f in m_flags)
    assert not any(f.checker_name == "completeness:option_count" for f in m_flags)

    # 3c. Cross-page stitching: a & b at bottom of page 1, c & d at top of page 2
    p1 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[1],
        question_number="12",
        question_text="Stomata in dicot leaves are surrounded by",
        options=[
            OptionItem(label="A", text="Bean-shaped guard cells"),
            OptionItem(label="B", text="Dumbbell-shaped guard cells"),
        ],
        continues_to_next_page=True,
    )
    p2 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[2],
        question_number="",
        question_text="",
        options=[
            OptionItem(label="C", text="Bulliform cells"),
            OptionItem(label="D", text="Companion cells"),
        ],
        continues_from_prev_page=True,
    )
    stitched = stitch_questions([p1, p2])
    assert len(stitched) == 1
    assert stitched[0].pages == [1, 2]
    assert [o.label for o in stitched[0].options] == ["A", "B", "C", "D"]

    # 3d. Dropped botanical floral formula symbol detection triggers Vision VLM escalation
    assert _has_dropped_scientific_symbols("Floral formula of Fabaceae is\nCorrect statements are") is True
    assert _has_dropped_scientific_symbols("K(5) C(5) \uf0b7 G(2)") is True
    assert _has_dropped_scientific_symbols("Floral formula ⊕ ⚥ K(5) C(5) A(5) G(2)") is False


def test_regression_4_recurring_logo_dhash_pruning(tmp_path: Path) -> None:
    """Edge Case 4: Identical perceptual-hash decorative logos repeated across >3 pages are pruned."""
    from src.layout_cropper import compute_dhash, prune_recurring_decorative_crops

    out_dir = tmp_path / "out_logo"
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Create a distinctive recurring brand-logo image repeated across 5 pages
    logo_img = Image.new("RGB", (64, 64), (255, 255, 255))
    for x in range(10, 54):
        for y in range(10, 30):
            logo_img.putpixel((x, y), (20, 40, 200))

    # Create a distinct biological diagram image (unique to page 2)
    diag_img = Image.new("RGB", (120, 120), (240, 255, 240))
    for x in range(20, 100):
        for y in range(20, 100):
            if (x - 60) ** 2 + (y - 60) ** 2 < 900:
                diag_img.putpixel((x, y), (10, 140, 30))

    crop_dhashes: dict[str, int] = {}
    dhash_pages: dict[int, set[int]] = {}
    for pg in range(1, 6):
        rel = f"crops/p{pg:03d}_fig01.png"
        logo_img.save(out_dir / rel, format="PNG")
        h = compute_dhash(logo_img)
        crop_dhashes[rel] = h
        dhash_pages.setdefault(h, set()).add(pg)

    diag_rel = "crops/p002_fig02.png"
    diag_img.save(out_dir / diag_rel, format="PNG")
    dh = compute_dhash(diag_img)
    crop_dhashes[diag_rel] = dh
    dhash_pages.setdefault(dh, set()).add(2)

    q1 = QuestionRecord(
        source_pdf="logo_test.pdf",
        pages=[2],
        question_number="1",
        question_text="Identify the organelle shown in the given diagram.",
        options=_four_opts("Org"),
        images=[ImageRef(image_id="p002_fig_2", file_path=diag_rel, placement="stem")],
    )

    pruned = prune_recurring_decorative_crops(
        pdf_output_dir=out_dir,
        crop_dhashes=crop_dhashes,
        dhash_pages=dhash_pages,
        questions=[q1],
        min_repeat_pages=4,
    )
    assert pruned == 5
    assert (out_dir / diag_rel).exists()
    for pg in range(1, 6):
        assert not (out_dir / f"crops/p{pg:03d}_fig01.png").exists()


def test_regression_5_subject_router_tables_no_combination_and_doc_prior() -> None:
    """Edge Case 5: Classify stem+tables+options, drop 'combination' Math trigger, apply doc prior."""
    from src.subject_router import route_document_questions

    # 'combination' in a Match-the-Column Biology question MUST NOT route to Mathematics!
    match_q = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[6],
        question_number="13",
        question_text="Match the columns and find out the correct combination:",
        tables=["Column-I: (a) Chloroplast (b) Mitochondria | Column-II: (1) Photosynthesis (2) Respiration"],
        options=[
            OptionItem(label="A", text="a-1, b-2"),
            OptionItem(label="B", text="a-2, b-1"),
            OptionItem(label="C", text="a-1, b-1"),
            OptionItem(label="D", text="a-2, b-2"),
        ],
    )
    r_match = route_question(match_q)
    assert r_match.primary_subject == "Biology"
    assert "Mathematics" not in r_match.all_subjects

    # Genuine math question still routes to Mathematics
    math_q = QuestionRecord(
        source_pdf="math.pdf",
        pages=[1],
        question_number="1",
        question_text="Compute the probability using nCr and factorial of permutations in a matrix integral.",
        options=_four_opts("Val"),
    )
    assert route_question(math_q).primary_subject == "Mathematics"

    # Document-level prior keeps weakly-scored ambiguous question in majority subject (Biology),
    # while still allowing strong Chemistry/Physics evidence to override.
    bio_qs = [
        QuestionRecord(
            source_pdf="neet_bio.pdf",
            pages=[1],
            question_number=str(i),
            question_text=f"In chloroplast and mitochondria of plant cells, enzyme {i} drives photosynthesis.",
            options=_four_opts(f"Bio{i}"),
        )
        for i in range(1, 9)
    ]
    weak_ambiguous = QuestionRecord(
        source_pdf="neet_bio.pdf",
        pages=[2],
        question_number="9",
        question_text="Water moves under higher osmotic pressure from one region to another.",
        options=[
            OptionItem(label="A", text="High to low"),
            OptionItem(label="B", text="Low to high"),
            OptionItem(label="C", text="Equilibrium"),
            OptionItem(label="D", text="Zero"),
        ],
    )
    strong_physics = QuestionRecord(
        source_pdf="neet_bio.pdf",
        pages=[2],
        question_number="10",
        question_text=(
            "Calculate the velocity, acceleration, momentum, torque, electric field, magnetic field, "
            "and kinetic energy of a charge moving at 10 m/s in a capacitor with resistance 5 Ω."
        ),
        options=_four_opts("Phys"),
    )
    doc_routes = route_document_questions(bio_qs + [weak_ambiguous, strong_physics])
    assert doc_routes[8].primary_subject == "Biology"
    assert doc_routes[9].primary_subject == "Physics"


def test_regression_6_full_content_duplicate_detection_boilerplate_stripping() -> None:
    """Edge Case 6: Strip Match-the-Column boilerplate and embed stem + tables + options."""
    m1 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[6],
        question_number="13",
        question_text="Match the columns and find out the correct combination:",
        tables=["Column-I: (a) Mango (b) Wheat (c) Housefly | Column-II: (1) Poaceae (2) Anacardiaceae (3) Muscidae"],
        options=[
            OptionItem(label="A", text="a-2, b-1, c-3"),
            OptionItem(label="B", text="a-1, b-2, c-3"),
            OptionItem(label="C", text="a-3, b-2, c-1"),
            OptionItem(label="D", text="a-2, b-3, c-1"),
        ],
    )
    m2 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[17],
        question_number="28",
        question_text="Match the columns and find out the correct combination:",
        tables=["Column-I: (a) Diatoms (b) Dinoflagellates (c) Slime moulds | Column-II: (1) Red tide (2) Silica walls (3) Plasmodium"],
        options=[
            OptionItem(label="A", text="a-2, b-1, c-3"),
            OptionItem(label="B", text="a-1, b-2, c-3"),
            OptionItem(label="C", text="a-3, b-2, c-1"),
            OptionItem(label="D", text="a-2, b-3, c-1"),
        ],
    )
    # Image-only Match questions with code-only options and empty tables must also NOT false-collide
    img_m1 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[32],
        question_number="24",
        question_text="Match List-I with List-II and choose the correct answer:",
        tables=[],
        options=m1.options,
    )
    img_m2 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[56],
        question_number="25",
        question_text="Match List-I with List-II and choose the correct answer:",
        tables=[],
        options=m2.options,
    )
    # Truly identical biological Match question MUST be caught!
    m1_dup = m1.model_copy(deep=True)
    m1_dup.question_number = "99"
    m1_dup.pages = [70]

    qs = [m1, m2, img_m1, img_m2, m1_dup]
    rmap = {i: route_question(q) for i, q in enumerate(qs)}
    dup_flags = detect_duplicate_questions(
        questions_by_pdf={"bio.pdf": qs},
        routing_by_pdf={"bio.pdf": rmap},
        similarity_threshold=0.90,
        embedding_model_name="__offline_smoke_test_fallback__",
    )["bio.pdf"]

    # Exactly one duplicate pair: m1 (Q13) <-> m1_dup (Q99); zero false collisions on m2/img_m1/img_m2
    assert len(dup_flags) == 1
    assert dup_flags[0].question_number == "13"
    assert "Q99" in dup_flags[0].issue_summary


def test_regression_7_truncated_stem_indian_mcq_vs_real_truncation(tmp_path: Path) -> None:
    """Edge Case 7: Don't flag Indian MCQ sentence-completion stems; DO flag genuine truncation."""
    from src.verifier import check_general_text_quality

    valid_stems = [
        "Cellular level of body organisation is found in",
        "The ubiquitous prokaryotes responsible for the formation of curd are",
        "Oxygenic photosynthesis takes place in",
        "Taxonomic hierarchy refers to",
        "Oxygen is not produced during photosynthesis by",
        "The cell wall of fungi is composed of :-",
        "The position of floral parts over thalamus in mustard plant is-",
        "The part of the virus which gives it hereditary integrity is",
        "Select the option which represents labeled parts (A, B, C and D) correctly.",
    ]
    for idx, stem in enumerate(valid_stems, start=1):
        q = QuestionRecord(
            source_pdf="bio.pdf",
            pages=[1],
            question_number=str(idx),
            question_text=stem,
            options=_four_opts(f"V{idx}"),
        )
        flags = check_general_text_quality(q, route_question(q))
        assert not any(f.checker_name == "text_quality:truncated_stem" for f in flags), (
            f"False truncated_stem on valid stem: {stem!r}"
        )

    broken_stems = [
        "D. Floral formula of Fabaceae is\nCorrect statements are",
        "Which enzyme catalyzes carbon fixation during photo-",
        "Select the (incorrect statement about bryophytes",
        "unique feature of bryophytes that differentiates them is",
        "Identify the following animals and the classes to which they belong.\nChelone,",
    ]
    for idx, stem in enumerate(broken_stems, start=100):
        q = QuestionRecord(
            source_pdf="bio.pdf",
            pages=[2],
            question_number=str(idx),
            question_text=stem,
            options=_four_opts(f"B{idx}"),
        )
        flags = check_general_text_quality(q, route_question(q))
        assert any(f.checker_name == "text_quality:truncated_stem" for f in flags), (
            f"Missed genuine truncated_stem on: {stem!r}"
        )


def test_regression_8_missing_figure_duplicate_options_and_answer_key_checks(tmp_path: Path) -> None:
    """Edge Case 8: Stem-only visual triggers, case/antonym option duplicates, & VLM/answer-key checks."""
    from run_pipeline import _build_arg_parser
    from src.verifier import check_general_text_quality

    # 8a. --skip-vlm-verify defaults to False in both PipelineConfig and CLI parser
    assert PipelineConfig().skip_vlm_verify is False
    parsed_args = _build_arg_parser().parse_args([])
    assert parsed_args.skip_vlm_verify is False

    # 8b. visual_checker:missing_figure must NOT trigger on biological 'shown in/by' or option text
    non_visual_qs = [
        QuestionRecord(
            source_pdf="bio.pdf",
            pages=[31],
            question_number="4",
            question_text="The diplontic life-cycle is shown in seed-bearing plants like gymnosperms.",
            options=_four_opts("NV1"),
        ),
        QuestionRecord(
            source_pdf="bio.pdf",
            pages=[32],
            question_number="5",
            question_text="Incomplete dominance is not shown by Pisum sativum in monohybrid crosses.",
            options=_four_opts("NV2"),
        ),
        QuestionRecord(
            source_pdf="bio.pdf",
            pages=[33],
            question_number="6",
            question_text="Which statement about chloroplast structure is correct?",
            options=[
                OptionItem(label="A", text="As shown in the given diagram it has double membrane"),
                OptionItem(label="B", text="Contains circular DNA"),
                OptionItem(label="C", text="Contains 70S ribosomes"),
                OptionItem(label="D", text="Site of photosynthesis"),
            ],
        ),
    ]
    for q in non_visual_qs:
        r = route_question(q)
        assert r.requires_visual is False, f"False visual trigger on Q{q.question_number}: {r.visual_cues_found}"
        vflags = check_visual_consistency(q, r, pdf_output_dir=tmp_path, skip_vlm_verify=True)
        assert not any(f.checker_name == "visual_checker:missing_figure" for f in vflags)

    # Genuine visual reference in stem WITH no linked figure MUST still trigger Critical missing_figure
    real_missing = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[34],
        question_number="7",
        question_text="Identify labelled parts A and B shown in the given diagram.",
        options=_four_opts("Vis"),
    )
    r_vis = route_question(real_missing)
    assert r_vis.requires_visual is True
    vflags_real = check_visual_consistency(real_missing, r_vis, pdf_output_dir=tmp_path, skip_vlm_verify=True)
    assert any(f.checker_name == "visual_checker:missing_figure" and f.severity == "Critical" for f in vflags_real)

    # 8c. text_quality:duplicate_options: case-sensitive & exempts antonym/negation pairs
    taxonomy_q = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[8],
        question_number="1",
        question_text="Select the correctly written scientific name of Mango.",
        options=[
            OptionItem(label="A", text="Mangifera Indica Linn."),
            OptionItem(label="B", text="mangifera indica"),
            OptionItem(label="C", text="Mangifera indica"),
            OptionItem(label="D", text="Mangifera Indica"),
        ],
    )
    antonym_q = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[60],
        question_number="21",
        question_text="Which characteristic best describes phylum Platyhelminthes?",
        options=[
            OptionItem(label="A", text="Triploblastic, segmented body and bilaterally symmetrical"),
            OptionItem(label="B", text="Diploblastic, radially symmetrical body with absent coelom"),
            OptionItem(label="C", text="Diploblastic, radially symmetrical body with present coelom"),
            OptionItem(label="D", text="Triploblastic, unsegmented body and bilaterally symmetrical"),
        ],
    )
    assert not any(
        f.checker_name == "text_quality:duplicate_options"
        for f in check_general_text_quality(taxonomy_q, route_question(taxonomy_q))
    )
    assert not any(
        f.checker_name == "text_quality:duplicate_options"
        for f in check_general_text_quality(antonym_q, route_question(antonym_q))
    )

    # Genuine identical printed options 'a' and 'd' + invalid printed answer key 'None' MUST be surfaced!
    buggy_printed_q = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[40],
        question_number="14",
        question_text="Which unicellular alga is rich in proteins and used as space food?",
        options=[
            OptionItem(label="A", text="Chlorella"),
            OptionItem(label="B", text="Spirogyra"),
            OptionItem(label="C", text="Volvox"),
            OptionItem(label="D", text="Chlorella"),
        ],
        answer=AnswerInfo(correct_option="None"),
    )
    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path, skip_vlm_verify=True)
    bug_flags, _ = verify_single_pdf("bio.pdf", [buggy_printed_q], cfg)
    assert any(
        f.checker_name == "text_quality:duplicate_options" and "A" in f.issue_summary and "D" in f.issue_summary
        for f in bug_flags
    )
    assert any(
        f.checker_name == "content_correctness:anomalous_answer_key"
        and f.severity == "High"
        and f.decision_mode == "human_review_required"
        and "None" in f.issue_summary
        for f in bug_flags
    )


# ==============================================================================
# 10. Regression Tests for All 6 Audit Patches (Zero-Hallucination & Generalizable)
# ==============================================================================


def test_patch_1_deterministic_content_correctness_no_ai_guessing(tmp_path: Path) -> None:
    """Patch 1: Disable AI answer guessing; verify deterministic content_correctness & docs."""
    from run_pipeline import _build_arg_parser
    from src.vlm_client import BaseVLMClient

    # 1a. --skip-vlm-content-check defaults to True (never calls AI answer-key guessing by default)
    assert PipelineConfig().skip_vlm_content_check is True
    assert PipelineConfig().verify_answers is False
    cli_args = _build_arg_parser().parse_args([])
    assert cli_args.skip_vlm_content_check is True
    assert cli_args.verify_answers is False

    class _FailIfCalledLLM(BaseVLMClient):
        supports_vision = False

        def __init__(self) -> None:
            super().__init__(provider_name="mock", model_name="mock-text")

        def generate_structured(self, prompt, response_model, images=None, system_instruction=None):
            raise AssertionError("AI answer-key guessing must NOT be called by default!")

    # 1b. Answer Key vs. Printed Explanations cross-check
    q_mismatch = QuestionRecord(
        source_pdf="bio_audit.pdf",
        chapter="Chapter 1",
        exercise_block="main_practice",
        pages=[5],
        question_number="14",
        question_text="Which plastid stores starch granules in potato tubers?",
        options=[
            OptionItem(label="A", text="Amyloplast"),
            OptionItem(label="B", text="Elaioplast"),
            OptionItem(label="C", text="Aleuroplast"),
            OptionItem(label="D", text="Chromoplast"),
        ],
    )
    joined_qs, matched = attach_answer_keys(
        [q_mismatch],
        [
            AnswerKeyEntry(
                chapter="Chapter 1",
                exercise_block="main_practice",
                question_number="14",
                correct_option="A",
                source_type="answer_key_table",
            ),
            AnswerKeyEntry(
                chapter="Chapter 1",
                exercise_block="main_practice",
                question_number="14",
                correct_option="B",
                solution_text="Elaioplast stores oils and fats.",
                source_type="explanation",
            ),
        ],
    )
    assert matched == 1
    assert joined_qs[0].answer.correct_option == "A"
    assert joined_qs[0].answer.explanation_option == "B"

    # 1c. Anomalous keys ('None', 'Bonus', 'b,c') + malformed Match code ('B-(II), B-(III)')
    q_anomalous_multi = QuestionRecord(
        source_pdf="bio_audit.pdf",
        chapter="Chapter 1",
        exercise_block="main_practice",
        pages=[6],
        question_number="15",
        question_text="Match Column-I with Column-II and choose the correct option.",
        options=[
            OptionItem(label="A", text="A-(I), B-(II), C-(IV), B-(III)"),  # malformed repeated key 'B'!
            OptionItem(label="B", text="A-(II), B-(I), C-(III), D-(IV)"),
            OptionItem(label="C", text="A-(III), B-(IV), C-(I), D-(II)"),
            OptionItem(label="D", text="A-(IV), B-(III), C-(II), D-(I)"),
        ],
        answer=AnswerInfo(correct_option="b,c"),
    )
    q_bonus = QuestionRecord(
        source_pdf="bio_audit.pdf",
        chapter="Chapter 1",
        exercise_block="main_practice",
        pages=[7],
        question_number="16",
        question_text="Which cell organelle contains hydrolytic enzymes active at acidic pH?",
        options=_four_opts("Lys"),
        answer=AnswerInfo(correct_option="Bonus"),
    )

    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path)  # default skip_vlm_content_check=True
    flags, _ = verify_single_pdf(
        "bio_audit.pdf",
        joined_qs + [q_anomalous_multi, q_bonus],
        cfg,
        vlm_client=_FailIfCalledLLM(),
        text_llm_client=_FailIfCalledLLM(),
    )

    assert any(
        f.checker_name == "content_correctness:key_vs_explanation_mismatch"
        and f.severity == "High"
        and f.decision_mode == "automated"
        and f.question_number == "14"
        for f in flags
    )
    assert any(
        f.checker_name == "content_correctness:anomalous_answer_key"
        and f.severity == "High"
        and f.decision_mode == "human_review_required"
        and f.question_number == "15"
        and "b,c" in f.issue_summary
        for f in flags
    )
    assert any(
        f.checker_name == "content_correctness:anomalous_answer_key"
        and f.severity == "High"
        and f.decision_mode == "human_review_required"
        and f.question_number == "16"
        and "Bonus" in f.issue_summary
        for f in flags
    )
    assert any(
        f.checker_name == "content_correctness:malformed_match_code"
        and f.severity == "High"
        and f.decision_mode == "automated"
        and f.question_number == "15"
        and "B" in f.issue_summary
        for f in flags
    )

    # 1d. Report template & README explicitly state factual verification is routed to human editors
    tpl_text = (TEMPLATES_DIR / "report.html.j2").read_text(encoding="utf-8")
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "skip-vlm-content-check" in tpl_text
    assert "human subject-matter editors" in tpl_text.lower()
    assert "skip-vlm-content-check" in readme_text


def test_patch_2_exclude_ncert_fillup_and_maximise_your_marks(tmp_path: Path) -> None:
    """Patch 2: Exclude inline theory boxes ('NCERT Fill-up', 'Maximise Your Marks') from MCQs."""
    import pymupdf as fitz

    from src.local_parser import parse_digital_page_locally

    doc = fitz.open()
    # Page 1: Theory page containing ONLY an NCERT Fill-up box & Maximise Your Marks box
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 80), "NCERT Fill-up", fontsize=14)
    p1.insert_text((50, 110), "1. The powerhouse of the cell is ________.", fontsize=11)
    p1.insert_text((50, 135), "2. Photosynthesis occurs inside ________.", fontsize=11)
    p1.insert_text((50, 180), "Maximise Your Marks", fontsize=14)
    p1.insert_text((50, 210), "1. Remember that prokaryotic cells lack a true membrane-bound nucleus.", fontsize=11)

    layout1 = PageLayoutResult(
        page_number=1,
        width=595,
        height=842,
        rendered_image_path=tmp_path / "p1.png",
        annotated_som_path=tmp_path / "p1_som.png",
        embedded_text=p1.get_text("text"),
        is_scanned_likely=False,
        sharpness_score=500.0,
    )
    resp1, _ = parse_digital_page_locally(p1, layout1)
    assert resp1 is not None
    assert resp1.page_type == "theory_only"
    assert resp1.questions == []

    # Page 2: Mixed page with NCERT Fill-up at top followed by NEET REPLICA actual MCQs
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 70), "NCERT Fill-up", fontsize=14)
    p2.insert_text((50, 95), "1. Ribosomes are the site of ________ synthesis.", fontsize=11)
    p2.insert_text((50, 150), "NEET REPLICA", fontsize=15)
    p2.insert_text((50, 180), "1. Which organelle is called the powerhouse of the cell?", fontsize=11)
    p2.insert_text((50, 200), "a. Mitochondria", fontsize=11)
    p2.insert_text((50, 220), "b. Ribosome", fontsize=11)
    p2.insert_text((50, 240), "c. Lysosome", fontsize=11)
    p2.insert_text((50, 260), "d. Golgi body", fontsize=11)

    layout2 = PageLayoutResult(
        page_number=2,
        width=595,
        height=842,
        rendered_image_path=tmp_path / "p2.png",
        annotated_som_path=tmp_path / "p2_som.png",
        embedded_text=p2.get_text("text"),
        is_scanned_likely=False,
        sharpness_score=500.0,
    )
    resp2, _ = parse_digital_page_locally(p2, layout2)
    doc.close()
    assert resp2 is not None
    assert len(resp2.questions) == 1
    assert resp2.questions[0].question_number == "1"
    assert "powerhouse" in resp2.questions[0].question_text
    assert len(resp2.questions[0].options) == 4


def test_patch_3_strict_two_column_order_and_2x2_option_grids(tmp_path: Path) -> None:
    """Patch 3: Strict Left->Right column order, bottom-left->top-right stitch, & 2x2 option grids."""
    import pymupdf as fitz

    from src.layout_cropper import sort_blocks_two_column
    from src.local_parser import _LayoutLine, _split_stem_and_options, parse_digital_page_locally

    # 3a. Strict Left Column (top-to-bottom) -> Right Column (top-to-bottom) block sorting
    interleaved_blocks = [
        {"bbox": [320, 100, 560, 130], "text": "R1: c. Bryophyta"},
        {"bbox": [40, 100, 270, 130], "text": "L1: 1. First left question"},
        {"bbox": [320, 140, 560, 170], "text": "R2: d. Pteridophyta"},
        {"bbox": [40, 200, 270, 230], "text": "L2: a. Algae"},
        {"bbox": [320, 220, 560, 250], "text": "R3: 2. Right question"},
        {"bbox": [40, 240, 270, 270], "text": "L3: b. Fungi"},
    ]
    ordered = sort_blocks_two_column(interleaved_blocks, img_w=600.0)
    assert [b["text"][:2] for b in ordered] == ["L1", "L2", "L3", "R1", "R2", "R3"]

    # 3b. End-to-end 2-column PyMuPDF page where Q1 spans bottom-left (a, b) -> top-right (c, d)
    #     AND raw stream emits options out of geometric y-order
    doc = fitz.open()
    page = doc.new_page(width=600, height=840)
    page.insert_text((200, 60), "Fact Based Questions", fontsize=14)
    # Deliberately write right column FIRST and options BEFORE stem in PDF stream to prove y/col sorting!
    page.insert_text((320, 120), "c. Bryophyta", fontsize=11)
    page.insert_text((320, 140), "d. Pteridophyta", fontsize=11)
    page.insert_text((320, 180), "2. Which pigment is present in red algae?", fontsize=11)
    page.insert_text((320, 200), "a. Phycoerythrin", fontsize=11)
    page.insert_text((320, 220), "b. Fucoxanthin", fontsize=11)
    page.insert_text((320, 240), "c. Chlorophyll b", fontsize=11)
    page.insert_text((320, 260), "d. Xanthophyll", fontsize=11)
    # Left column: write options a, b BEFORE stem in raw stream, but at LOWER y (below stem)!
    page.insert_text((40, 740), "a. Algae", fontsize=11)
    page.insert_text((40, 760), "b. Fungi", fontsize=11)
    page.insert_text((40, 700), "1. Which group has dominant gametophyte?", fontsize=11)
    page.insert_text((40, 120), "Fact Based Questions", fontsize=10)  # filler left count
    page.insert_text((40, 680), "Consider plant life cycles carefully.", fontsize=10)

    layout = PageLayoutResult(
        page_number=1,
        width=600,
        height=840,
        rendered_image_path=tmp_path / "p_2col.png",
        annotated_som_path=tmp_path / "p_2col_som.png",
        embedded_text=page.get_text("text"),
        is_scanned_likely=False,
        sharpness_score=500.0,
    )
    resp, _ = parse_digital_page_locally(page, layout)
    doc.close()
    assert resp is not None
    assert len(resp.questions) == 2
    assert resp.questions[0].question_number == "1"
    assert [o.label for o in resp.questions[0].options] == ["A", "B", "C", "D"]
    assert "Algae" in resp.questions[0].options[0].text
    assert "Pteridophyta" in resp.questions[0].options[3].text

    # 3c. 2x2 option grid within one column: BOTH row-major (a|b over c|d with wrapped line)
    #     AND column-major (a|c over b|d) normalize cleanly to ['A', 'B', 'C', 'D']!
    row_major_lines = [
        _LayoutLine(col=0, bbox_px=[40, 100, 280, 120], text="Which statement is correct?"),
        _LayoutLine(col=0, bbox_px=[40, 130, 150, 148], text="a. Primary root"),
        _LayoutLine(col=0, bbox_px=[175, 130, 280, 148], text="b. Adventitious"),
        _LayoutLine(col=0, bbox_px=[52, 150, 150, 166], text="from radicle"),       # wrap under 'a'!
        _LayoutLine(col=0, bbox_px=[187, 150, 280, 166], text="from stem nodes"),   # wrap under 'b'!
        _LayoutLine(col=0, bbox_px=[40, 175, 150, 193], text="c. Fibrous root"),
        _LayoutLine(col=0, bbox_px=[175, 175, 280, 193], text="d. Prop root"),
    ]
    _, _, rm_opts, _, rm_notes = _split_stem_and_options(row_major_lines)
    assert [o.label for o in rm_opts] == ["A", "B", "C", "D"]
    assert "radicle" in rm_opts[0].text and "stem nodes" in rm_opts[1].text
    assert not any("malformed_option_labels" in n for n in rm_notes)

    col_major_lines = [
        _LayoutLine(col=0, bbox_px=[40, 100, 280, 120], text="Select the vascular plant group:"),
        _LayoutLine(col=0, bbox_px=[40, 130, 150, 148], text="a. Algae"),
        _LayoutLine(col=0, bbox_px=[175, 130, 280, 148], text="c. Bryophyta"),
        _LayoutLine(col=0, bbox_px=[40, 155, 150, 173], text="b. Fungi"),
        _LayoutLine(col=0, bbox_px=[175, 155, 280, 173], text="d. Pteridophyta"),
    ]
    _, _, cm_opts, _, cm_notes = _split_stem_and_options(col_major_lines)
    assert [o.label for o in cm_opts] == ["A", "B", "C", "D"]
    assert cm_opts[1].text == "Fungi" and cm_opts[2].text == "Bryophyta"
    assert not any("malformed_option_labels" in n for n in cm_notes)


def test_patch_4_zero_option_cross_page_stitching() -> None:
    """Patch 4: Stitch questions with 0 options on page N and options/statements on page N+1."""
    # Case A: Stem + diagram on page 10 (0 options), options a-d at top of page 11
    q15_p10 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[10],
        bounding_box=[40, 620, 280, 810],
        question_number="15",
        question_text="Identify the floral diagram shown in the given figure.",
        options=[],
        images=[ImageRef(image_id="p010_fig_1", file_path="crops/p010_fig01.png", placement="stem")],
        continues_to_next_page=False,  # even without explicit flag, 0 options + unnumbered p11 must stitch!
    )
    q15_p11 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[11],
        bounding_box=[40, 50, 280, 180],
        question_number="",
        question_text="",
        options=[
            OptionItem(label="A", text="Fabaceae"),
            OptionItem(label="B", text="Solanaceae"),
            OptionItem(label="C", text="Liliaceae"),
            OptionItem(label="D", text="Brassicaceae"),
        ],
        continues_from_prev_page=False,
    )
    # Case B: Statements A-B + Match table on page 11 (0 options), Statements C-D + lead-in + options on page 12
    q16_p11 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[11],
        bounding_box=[40, 650, 280, 810],
        question_number="16",
        question_text="Consider the following statements:\nA. Bryophytes lack true roots.\nB. Mosses have protonema stage.",
        tables=["Column-I: (a) Marchantia | Column-II: (1) Liverwort"],
        options=[],
        continues_to_next_page=True,
    )
    q16_p12 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[12],
        bounding_box=[40, 50, 280, 220],
        question_number="",
        question_text="C. Gemmae are asexual buds.\nD. Sporophyte is dependent.\nChoose the correct answer from the options given below:",
        options=[
            OptionItem(label="A", text="Only A and B"),
            OptionItem(label="B", text="Only B and C"),
            OptionItem(label="C", text="A, B, C and D"),
            OptionItem(label="D", text="Only C and D"),
        ],
        continues_from_prev_page=True,
    )
    q17_p12 = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[12],
        bounding_box=[40, 260, 280, 420],
        question_number="17",
        question_text="Which pteridophyte is heterosporous?",
        options=_four_opts("Pter"),
    )

    stitched = stitch_questions([q15_p10, q15_p11, q16_p11, q16_p12, q17_p12])
    assert len(stitched) == 3

    assert stitched[0].question_number == "15"
    assert stitched[0].pages == [10, 11]
    assert len(stitched[0].options) == 4
    assert len(stitched[0].images) == 1

    assert stitched[1].question_number == "16"
    assert stitched[1].pages == [11, 12]
    assert "A. Bryophytes" in stitched[1].question_text and "C. Gemmae" in stitched[1].question_text
    assert len(stitched[1].tables) == 1
    assert len(stitched[1].options) == 4
    assert stitched[1].continues_to_next_page is False

    assert stitched[2].question_number == "17"
    assert stitched[2].pages == [12]


def test_patch_5_coordinate_answer_key_grid_and_chapter_block_scoping(tmp_path: Path) -> None:
    """Patch 5: Coordinate/cell Answer Key grid parsing, VLM fallback, & chapter/block scoping."""
    from src.extractor import _reread_scrunched_answer_key_grid
    from src.local_parser import parse_answer_key_cells, parse_answer_key_word_boxes
    from src.schemas import AnswerKeyGridResponse
    from src.vlm_client import BaseVLMClient

    # 5a. Alternating Q-row / Answer-row multi-column table (keeps Q8 & Q9 separate, preserves b,c & None)
    grid_rows = [
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
        ["(d)", "(b)", "(a)", "(c)", "(b,c)", "(a)", "(d)", "(c)", "(b)", "(None)"],
    ]
    entries, scrunched = parse_answer_key_cells(
        grid_rows, chapter="Chapter 2", exercise_block="main_practice", source_page=22
    )
    assert scrunched is False
    ans_map = {e.question_number: e.correct_option for e in entries}
    assert len(ans_map) == 10
    assert ans_map["8"] == "C" and ans_map["9"] == "B"
    assert ans_map["5"] == "B,C" and ans_map["10"] == "None"
    assert all(e.source_type == "answer_key_table" for e in entries)

    # 5b. Coordinate-based word-box parser on borderless tight columns (no column shifting!)
    word_boxes = [
        (20, 10, 40, 24, "8"), (55, 10, 75, 24, "9"), (90, 10, 115, 24, "10"),
        (18, 30, 42, 44, "(a)"), (53, 30, 77, 44, "(d)"), (88, 30, 118, 44, "(Bonus)"),
    ]
    w_entries, w_scrunched = parse_answer_key_word_boxes(
        word_boxes, chapter="Chapter 2", exercise_block="past_year_questions", source_page=23
    )
    assert w_scrunched is False
    w_map = {e.question_number: e.correct_option for e in w_entries}
    assert w_map == {"8": "A", "9": "D", "10": "Bonus"}

    # Scrunched merged token ('89') flags looks_scrunched=True -> targeted VLM crop fallback
    bad_words = [(20, 10, 45, 24, "89"), (20, 30, 45, 44, "(a)"), (60, 10, 80, 24, "10"), (60, 30, 80, 44, "(b)")]
    _, is_bad = parse_answer_key_word_boxes(bad_words)
    assert is_bad is True

    # Verify targeted VLM crop fallback reads ONLY the cropped Answer Key bbox
    page_png = _make_dummy_png(tmp_path / "page_grid.png")
    layout = PageLayoutResult(
        page_number=23,
        width=120,
        height=80,
        rendered_image_path=page_png,
        annotated_som_path=page_png,
        embedded_text="",
        is_scanned_likely=False,
        sharpness_score=500.0,
    )

    class _MockVisionGridVLM(BaseVLMClient):
        supports_vision = True

        def __init__(self) -> None:
            super().__init__(provider_name="mock", model_name="mock-vision")

        def generate_structured(self, prompt, response_model, images=None, system_instruction=None):
            assert images and len(images) == 1 and images[0].exists()
            return AnswerKeyGridResponse(
                entries=[
                    AnswerKeyEntry(question_number="8", correct_option="a"),
                    AnswerKeyEntry(question_number="9", correct_option="d"),
                ]
            )

    recovered_grid = _reread_scrunched_answer_key_grid(
        bbox_norm=[100, 100, 900, 900],
        chapter="Chapter 2",
        exercise_block="main_practice",
        section="Answer Key",
        layout=layout,
        vlm_client=_MockVisionGridVLM(),
        grid_idx=1,
    )
    assert {e.question_number: e.correct_option for e in recovered_grid} == {"8": "A", "9": "D"}
    assert all(e.chapter == "Chapter 2" and e.exercise_block == "main_practice" for e in recovered_grid)

    # 5c. Strict (chapter, exercise_block) Answer Key join prevents cross-chapter/block leakage
    qs_scoped = [
        QuestionRecord(source_pdf="b.pdf", chapter="Chapter 1", exercise_block="main_practice", pages=[5], question_number="1", question_text="Ch1 main Q1", options=_four_opts("C1M")),
        QuestionRecord(source_pdf="b.pdf", chapter="Chapter 1", exercise_block="past_year_questions", pages=[8], question_number="1", question_text="Ch1 PYQ Q1", options=_four_opts("C1P")),
        QuestionRecord(source_pdf="b.pdf", chapter="Chapter 2", exercise_block="main_practice", pages=[16], question_number="1", question_text="Ch2 main Q1", options=_four_opts("C2M")),
    ]
    scoped_keys = [
        AnswerKeyEntry(chapter="Chapter 1", exercise_block="main_practice", question_number="1", correct_option="A"),
        AnswerKeyEntry(chapter="Chapter 1", exercise_block="past_year_questions", question_number="1", correct_option="C"),
        AnswerKeyEntry(chapter="Chapter 2", exercise_block="main_practice", question_number="1", correct_option="D"),
    ]
    joined, cnt = attach_answer_keys(qs_scoped, scoped_keys)
    assert cnt == 3
    assert [q.answer.correct_option for q in joined] == ["A", "C", "D"]


def test_patch_6_recover_bare_dot_option_c_and_dropped_special_symbols(tmp_path: Path) -> None:
    """Patch 6: Recover bare '.' between b. and d. as Option C; detect & VLM re-read dropped symbols."""
    from src.extractor import _reread_dropped_symbol_question
    from src.local_parser import _LayoutLine, _split_stem_and_options, detect_dropped_special_symbols
    from src.schemas import TargetedSymbolRereadResponse
    from src.vlm_client import BaseVLMClient

    # 6a. Bare '.' in position 3 between b. and d. -> recovered as Option C + Medium malformed_option_label flag
    dot_lines = [
        _LayoutLine(col=0, bbox_px=[40, 100, 280, 120], text="Which plant group produces naked seeds?"),
        _LayoutLine(col=0, bbox_px=[40, 130, 280, 148], text="a. Bryophyta"),
        _LayoutLine(col=0, bbox_px=[40, 155, 280, 173], text="b. Pteridophyta"),
        _LayoutLine(col=0, bbox_px=[40, 180, 280, 198], text=". Gymnosperms", raw_text=". Gymnosperms"),
        _LayoutLine(col=0, bbox_px=[40, 205, 280, 223], text="d. Angiosperms"),
    ]
    stem, _, opts, _, notes = _split_stem_and_options(dot_lines)
    assert len(opts) == 4
    assert [o.label for o in opts] == ["A", "B", "C", "D"]
    assert opts[2].text == "Gymnosperms"
    assert any(n.startswith("recovered_missing_option_label") for n in notes)

    q_dot = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[31],
        question_number="9",
        question_text=stem,
        options=[OptionItem(label=o.label, text=o.text) for o in opts],
        detected_issues=notes,
    )
    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path, skip_vlm_verify=True)
    dot_flags, _ = verify_single_pdf("bio.pdf", [q_dot], cfg)
    assert any(
        f.checker_name == "text_quality:malformed_option_label"
        and f.severity == "Medium"
        for f in dot_flags
    )
    assert not any(f.checker_name == "completeness:option_count" for f in dot_flags)

    # 6b. Deterministic dropped special-symbol detection ('symbols  and', 'formula ... is  ', '()')
    assert detect_dropped_special_symbols("The symbols  and  represent actinomorphic and bisexual flowers.") is not None
    assert detect_dropped_special_symbols("The floral formula of Solanaceae is  ") is not None
    assert detect_dropped_special_symbols("Actinomorphic ( ) flower with superior ovary") is not None
    assert detect_dropped_special_symbols("Normal biology stem about photosynthesis in chloroplasts.") is None

    q_dropped_sym = QuestionRecord(
        source_pdf="bio.pdf",
        pages=[77],
        question_number="42",
        question_text="In a floral diagram, the symbols  and  indicate actinomorphic bisexual flowers.",
        options=_four_opts("Sym"),
    )
    sym_flags, _ = verify_single_pdf("bio.pdf", [q_dropped_sym], cfg)
    assert any(f.checker_name == "text_quality:dropped_special_symbol" for f in sym_flags)

    # 6c. Targeted VLM crop re-read patches ONLY the affected question with exact symbols (⊕, %, ⚥)
    page_png = _make_dummy_png(tmp_path / "page_sym.png")
    layout = PageLayoutResult(
        page_number=77,
        width=120,
        height=80,
        rendered_image_path=page_png,
        annotated_som_path=page_png,
        embedded_text="",
        is_scanned_likely=False,
        sharpness_score=500.0,
    )
    draft_sym = ExtractedQuestionDraft(
        question_number="42",
        bounding_box_norm=[100, 100, 900, 900],
        question_text="The symbols  and  indicate actinomorphic bisexual flowers.",
        options=[
            ExtractedOptionDraft(label="A", text="K(5) C(5)"),
            ExtractedOptionDraft(label="B", text="K(4) C(4)"),
            ExtractedOptionDraft(label="C", text="P(3+3)"),
            ExtractedOptionDraft(label="D", text="K(5) C1+2+(2)"),
        ],
        notes=["dropped_special_symbol: double_space_symbol_gap"],
    )

    class _MockVisionSymVLM(BaseVLMClient):
        supports_vision = True
        calls_made = 0

        def __init__(self) -> None:
            super().__init__(provider_name="mock", model_name="mock-vision")

        def generate_structured(self, prompt, response_model, images=None, system_instruction=None):
            self.calls_made += 1
            assert images and len(images) == 1 and images[0].exists()
            return TargetedSymbolRereadResponse(
                question_text="The symbols ⊕ and ⚥ indicate actinomorphic bisexual flowers.",
                options=[
                    ExtractedOptionDraft(label="A", text="⊕ ⚥ K(5) C(5) A(5) G_(2)"),
                    ExtractedOptionDraft(label="B", text="% ⚥ K(4) C(4) A(2+4) G_(2)"),
                    ExtractedOptionDraft(label="C", text="⊕ ⚥ P(3+3) A(3+3) G_(3)"),
                    ExtractedOptionDraft(label="D", text="% ⚥ K(5) C1+2+(2) A(9)+1 G_1"),
                ],
            )

    mock_vlm = _MockVisionSymVLM()
    patched = _reread_dropped_symbol_question(draft_sym, layout, mock_vlm, q_idx=0)
    assert mock_vlm.calls_made == 1
    assert "⊕" in patched.question_text and "⚥" in patched.question_text
    assert "⊕ ⚥ K(5)" in patched.options[0].text
    assert not any(n.startswith("dropped_special_symbol") for n in patched.notes)
