"""Strict Pydantic v2 schemas for extraction, routing, verification, and error logs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import SEVERITY_WEIGHTS

ImagePlacement = Literal[
    "stem",
    "option_A",
    "option_B",
    "option_C",
    "option_D",
    "figure_caption",
]

SubjectName = Literal["Biology", "Chemistry", "Physics", "Mathematics"]

BiologySubtopic = Literal[
    "genetics_molecular",
    "physiology",
    "ecology",
    "anatomy_morphology",
    "cell_microbiology",
    "evolution_taxonomy",
    "biotechnology",
    "general_biology",
]

QuestionFormat = Literal[
    "text_only",
    "stem_diagram_or_graph",
    "image_options",
    "assertion_reason",
    "match_the_following",
]

FlagCategory = Literal[
    "completeness",
    "text_quality",
    "image_text_consistency",
    "content_correctness",
]

SeverityLevel = Literal["Critical", "High", "Medium", "Low"]
DecisionMode = Literal["automated", "human_review_required"]
UncertaintyStatus = Literal["certain", "likely", "unsure"]


# ==============================================================================
# Part 1 — Extraction Schemas
# ==============================================================================


class ExamMeta(BaseModel):
    """Exam metadata printed alongside a question (all fields nullable)."""

    exam: Optional[str] = None
    year: Optional[str] = None
    shift: Optional[str] = None
    section: Optional[str] = None

    @field_validator("year", mode="before")
    @classmethod
    def _coerce_year_to_str(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None


class OptionItem(BaseModel):
    """Single answer option supporting text-only, image-only, or mixed content."""

    label: str = Field(..., description="Option identifier such as A, B, C, D")
    text: str = Field(default="", description="Option text preserving scientific symbols")
    image_paths: List[str] = Field(
        default_factory=list,
        description="Relative crop paths attached to this option",
    )

    @field_validator("label", mode="before")
    @classmethod
    def _clean_label(cls, value: object) -> str:
        text = str(value or "").strip()
        return text.strip("()[] .:")


class ImageRef(BaseModel):
    """Reference to a locally cropped figure, graph, or option visual."""

    image_id: str = Field(..., description="Deterministic figure ID (e.g. FIG_1 or p001_fig01)")
    file_path: str = Field(..., description="Relative path to clean unannotated crop")
    placement: ImagePlacement = Field(..., description="Where this visual belongs")
    caption: Optional[str] = Field(default=None, description="Printed caption if present")


class AnswerInfo(BaseModel):
    """Printed answer key and/or explanation linked to a question.

    Accepts single option letters ('A'-'D'), multi-answers ('B,C'), and explicit
    anomalous printed keys ('None', 'Bonus', 'Dropped').
    """

    correct_option: Optional[str] = None
    explanation_option: Optional[str] = Field(
        default=None,
        description="Answer letter parsed from printed Explanations/Solutions for cross-checking against Answer Key",
    )
    solution_text: Optional[str] = None

    @field_validator("correct_option", "explanation_option", mode="before")
    @classmethod
    def _clean_correct_option(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().strip("()[] .:")
        return cleaned if cleaned else None


class QuestionRecord(BaseModel):
    """Canonical structured question record serialized into extracted.jsonl / extracted.json."""

    source_pdf: str
    chapter: Optional[str] = Field(
        default=None,
        description="Detected chapter title or sequence identifier (e.g. 'Plant Kingdom')",
    )
    exercise_block: str = Field(
        default="main_practice",
        description="Exercise block grouping (e.g. 'main_practice', 'past_year_questions')",
    )
    pages: List[int] = Field(..., min_length=1)
    bounding_box: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0],
        description="Merged bounding box [x1, y1, x2, y2] on primary page",
    )
    page_bounding_boxes: Dict[int, List[float]] = Field(
        default_factory=dict,
        description="Per-page bounding boxes when question spans multiple pages",
    )
    question_number: str = Field(default="")
    exam_meta: ExamMeta = Field(default_factory=ExamMeta)
    question_text: str = Field(default="")
    tables: List[str] = Field(
        default_factory=list,
        description="Preserved Match-the-Column / List-I vs List-II or embedded table texts",
    )
    options: List[OptionItem] = Field(default_factory=list)
    images: List[ImageRef] = Field(default_factory=list)
    answer: AnswerInfo = Field(default_factory=AnswerInfo)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    detected_issues: List[str] = Field(default_factory=list)
    continues_from_prev_page: bool = False
    continues_to_next_page: bool = False

    @field_validator("pages")
    @classmethod
    def _sort_unique_pages(cls, values: List[int]) -> List[int]:
        cleaned = sorted({int(p) for p in values if int(p) > 0})
        if not cleaned:
            raise ValueError("pages must contain at least one positive 1-based page number")
        return cleaned

    @field_validator("bounding_box")
    @classmethod
    def _validate_bbox(cls, values: List[float]) -> List[float]:
        if len(values) != 4:
            raise ValueError("bounding_box must have exactly 4 coordinates [x1, y1, x2, y2]")
        return [round(float(v), 2) for v in values]

    @model_validator(mode="after")
    def _populate_page_bboxes(self) -> "QuestionRecord":
        if not self.page_bounding_boxes and self.pages:
            self.page_bounding_boxes = {self.pages[0]: list(self.bounding_box)}
        return self


# ==============================================================================
# Structured VLM Page Extraction Response Schemas
# ==============================================================================


class ExtractedOptionDraft(BaseModel):
    """Option schema returned directly by the VLM before [FIG_x] resolution."""

    label: str
    text: str = ""
    figure_ids: List[str] = Field(default_factory=list)


class ExtractedFigureCaptionDraft(BaseModel):
    """Figure caption attached to a [FIG_x] tag on the page."""

    figure_id: str
    caption: str = ""


class ExtractedQuestionDraft(BaseModel):
    """Raw single-page question returned by the VLM or local digital parser."""

    chapter: Optional[str] = None
    exercise_block: Optional[str] = None
    question_number: str = ""
    bounding_box_norm: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 1000.0, 1000.0],
        description="Normalized [x1, y1, x2, y2] in 0..1000 page coordinates",
    )
    exam_meta: ExamMeta = Field(default_factory=ExamMeta)
    question_text: str = ""
    tables: List[str] = Field(default_factory=list)
    stem_figure_ids: List[str] = Field(default_factory=list)
    options: List[ExtractedOptionDraft] = Field(default_factory=list)
    figure_captions: List[ExtractedFigureCaptionDraft] = Field(default_factory=list)
    answer: AnswerInfo = Field(default_factory=AnswerInfo)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    continues_from_prev_page: bool = False
    continues_to_next_page: bool = False
    notes: List[str] = Field(default_factory=list)

    @field_validator("exam_meta", mode="before")
    @classmethod
    def _coerce_null_exam_meta(cls, v: object) -> object:
        return {} if v is None else v

    @field_validator("answer", mode="before")
    @classmethod
    def _coerce_null_answer(cls, v: object) -> object:
        return {} if v is None else v

    @field_validator("tables", "stem_figure_ids", "options", "figure_captions", "notes", mode="before")
    @classmethod
    def _coerce_null_lists(cls, v: object) -> object:
        return [] if v is None else v

    @field_validator("bounding_box_norm", mode="before")
    @classmethod
    def _coerce_null_bbox(cls, v: object) -> object:
        if not v or not isinstance(v, list) or len(v) != 4:
            return [0.0, 0.0, 1000.0, 1000.0]
        return v

    @field_validator("question_number", "question_text", mode="before")
    @classmethod
    def _coerce_null_str(cls, v: object) -> str:
        return "" if v is None else str(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_null_conf(cls, v: object) -> float:
        return 0.85 if v is None else float(v)

    @field_validator("continues_from_prev_page", "continues_to_next_page", mode="before")
    @classmethod
    def _coerce_null_bool(cls, v: object) -> bool:
        return False if v is None else bool(v)


class AnswerKeyEntry(BaseModel):
    """Printed answer key or explanation entry extracted from answer-key/solution pages."""

    chapter: Optional[str] = None
    exercise_block: Optional[str] = None
    section: Optional[str] = None
    question_number: str
    correct_option: Optional[str] = None
    solution_text: Optional[str] = None
    source_page: Optional[int] = None
    source_type: Literal["answer_key_table", "explanation", "inline"] = "answer_key_table"


class AnswerKeyGridResponse(BaseModel):
    """Structured VLM response for targeted visual extraction of an Answer Key grid crop."""

    entries: List[AnswerKeyEntry] = Field(default_factory=list)

    @field_validator("entries", mode="before")
    @classmethod
    def _coerce_null_entries(cls, v: object) -> object:
        return [] if v is None else v


class TargetedSymbolRereadResponse(BaseModel):
    """Structured VLM response for targeted re-read of a single question with dropped special symbols."""

    question_text: str = ""
    options: List[ExtractedOptionDraft] = Field(default_factory=list)

    @field_validator("options", mode="before")
    @classmethod
    def _coerce_null_opts(cls, v: object) -> object:
        return [] if v is None else v


class PageExtractionResponse(BaseModel):
    """Top-level structured output returned by the VLM for a single PDF page."""

    page_type: Literal[
        "questions",
        "answer_key",
        "mixed_questions_and_answers",
        "theory_only",
        "cover_or_toc",
        "blank_or_unreadable",
    ] = "questions"
    detected_chapter: Optional[str] = None
    detected_section_heading: Optional[str] = None
    questions: List[ExtractedQuestionDraft] = Field(default_factory=list)
    answer_keys: List[AnswerKeyEntry] = Field(default_factory=list)
    page_notes: List[str] = Field(default_factory=list)

    @field_validator("questions", "answer_keys", "page_notes", mode="before")
    @classmethod
    def _coerce_null_page_lists(cls, v: object) -> object:
        return [] if v is None else v


# ==============================================================================
# Part 2 — Routing & Verification Schemas
# ==============================================================================


class SubjectRoutingResult(BaseModel):
    """Stage 1 classification determining which specialist checkers run."""

    primary_subject: SubjectName
    secondary_subjects: List[SubjectName] = Field(default_factory=list)
    biology_subtopic: Optional[BiologySubtopic] = None
    question_format: QuestionFormat = "text_only"
    requires_visual: bool = False
    visual_cues_found: List[str] = Field(default_factory=list)
    routing_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    routed_checkers: List[str] = Field(default_factory=list)

    @property
    def all_subjects(self) -> List[str]:
        subjects = [self.primary_subject]
        for sec in self.secondary_subjects:
            if sec not in subjects:
                subjects.append(sec)
        return subjects


class FlagRecord(BaseModel):
    """Prioritized verification issue reported to human editors."""

    flag_id: str
    source_pdf: str
    question_number: str
    pages: List[int] = Field(default_factory=list)
    routed_subjects: List[str] = Field(default_factory=list)
    category: FlagCategory
    severity: SeverityLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(default=0.0, ge=0.0, le=100.0)
    rank: int = Field(default=0, ge=0)
    decision_mode: DecisionMode
    uncertainty_status: UncertaintyStatus = "certain"
    checker_name: str = ""
    issue_summary: str
    evidence_text: str = ""
    evidence_image_path: Optional[str] = None
    recommended_action: str

    @model_validator(mode="after")
    def _compute_risk_score(self) -> "FlagRecord":
        weight = SEVERITY_WEIGHTS[self.severity]
        self.risk_score = round(weight * float(self.confidence), 2)
        return self


class ErrorRecord(BaseModel):
    """Structured error entry persisted in error_log.jsonl (zero silent drops)."""

    source_pdf: str
    page_number: Optional[int] = None
    stage: str
    reason: str
    raw_snippet: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RunMetrics(BaseModel):
    """Runtime, volume, token, and estimated USD cost metrics per PDF."""

    source_pdf: str
    runtime_seconds: float
    pages_total: int = 0
    pages_processed: int = 0
    pages_failed: int = 0
    questions_extracted: int = 0
    crops_saved: int = 0
    flags_total: int = 0
    flags_by_severity: Dict[str, int] = Field(default_factory=dict)
    vlm_provider: str = "gemini"
    vlm_model: str = "gemini-2.5-flash"
    text_verifier_model: Optional[str] = None
    vlm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


# ==============================================================================
# VLM Verification Structured Response Schemas
# ==============================================================================


class VisualVerificationResponse(BaseModel):
    """Structured response from VLM visual consistency inspection."""

    diagram_matches_stem: Literal["yes", "no", "unsure"] = "unsure"
    missing_or_mismatched_labels: List[str] = Field(default_factory=list)
    option_image_alignment_ok: Literal["yes", "no", "unsure"] = "yes"
    misaligned_options: List[str] = Field(default_factory=list)
    crop_quality_issue: Optional[str] = None
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    reasoning: str = ""


class BlindSolveVerificationResponse(BaseModel):
    """Structured response from blind-solve & scientific accuracy check."""

    can_solve_from_given_info: bool = True
    predicted_option: Optional[str] = None
    solve_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    solve_reasoning: str = ""
    scientific_error_detected: Literal["yes", "no", "unsure"] = "no"
    scientific_error_summary: str = ""
    scientific_error_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class BatchBlindSolveItem(BlindSolveVerificationResponse):
    """Single question result inside a batched blind-solve API call."""

    question_number: str = ""


class BatchBlindSolveResponse(BaseModel):
    """Batched blind-solve verification response (reduces API calls & TPM usage ~6x)."""

    results: List[BatchBlindSolveItem] = Field(default_factory=list)

    @field_validator("results", mode="before")
    @classmethod
    def _coerce_null_results(cls, v: object) -> object:
        return [] if v is None else v
