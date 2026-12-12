"""Central configuration, risk weights, pricing table, and environment loading."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Optional

from dotenv import load_dotenv

# Risk scoring weights required by specification
SEVERITY_WEIGHTS: Dict[str, int] = {
    "Critical": 100,
    "High": 70,
    "Medium": 40,
    "Low": 15,
}

# Tie-breaking rank precedence (higher number = higher priority)
SEVERITY_ORDER: Dict[str, int] = {
    "Critical": 4,
    "High": 3,
    "Medium": 2,
    "Low": 1,
}

# Approximate token pricing in USD per 1,000,000 tokens (input, output)
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-preview": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-pro-preview": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}

# Known text-only model identifiers (never send image payloads to these)
TEXT_ONLY_MODEL_PATTERNS: tuple[str, ...] = (
    "gpt-oss-120b",
    "gpt-oss-20b",
    "deepseek-r1",
    "llama-3.3-70b",
    "qwen3-32b",
    "o1-mini",
    "o3-mini",
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _clean_secret(value: Optional[str]) -> Optional[str]:
    """Return None for empty or template placeholder API key values."""
    if not value:
        return None
    stripped = value.strip()
    lower = stripped.lower()
    if not stripped or (lower.startswith("your_") and lower.endswith("_here")):
        return None
    return stripped


def _infer_openai_base_url(api_key: Optional[str], base_url: Optional[str]) -> Optional[str]:
    """Infer OpenAI-compatible base URL when key prefix identifies a known host (e.g. Groq)."""
    cleaned = (base_url or "").strip()
    if cleaned:
        return cleaned
    if api_key and api_key.startswith("gsk_"):
        return "https://api.groq.com/openai/v1"
    if api_key and api_key.startswith("sk-or-"):
        return "https://openrouter.ai/api/v1"
    return None


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    provider: str = "gemini",
) -> float:
    """Estimate API cost in USD for a given model and token counts ($0.00 for local Ollama)."""
    if provider == "ollama" or not model_name:
        return 0.0
    normalized = model_name.strip().lower()
    in_rate, out_rate = (0.15, 0.60)  # conservative default
    for key, rates in MODEL_PRICING_PER_1M.items():
        if key in normalized:
            in_rate, out_rate = rates
            break
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 6)


def is_text_only_model(model_name: str) -> bool:
    """Return True if the configured model is known to be text-only."""
    lower = (model_name or "").strip().lower()
    return any(pattern in lower for pattern in TEXT_ONLY_MODEL_PATTERNS)


@dataclass
class PipelineConfig:
    """Runtime settings for extraction, verification, and reporting."""

    input_dir: Path = field(default_factory=lambda: Path("./data"))
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    templates_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "templates"
    )

    # Rendering & Layout Detection
    render_dpi: int = 250
    crop_padding_px: int = 12
    min_crop_size_px: int = 24
    doclayout_model: str = "juliozhao/DocLayout-YOLO-DocStructBench"
    doclayout_conf: float = 0.25
    use_paddleocr_fallback: bool = False
    blur_variance_threshold: float = 120.0
    keep_work_dir: bool = False

    # VLM / LLM Configuration (supports Local Ollama, Gemini, or OpenAI-compatible)
    vlm_provider: Literal["ollama", "gemini", "openai_compatible"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"
    gemini_api_key: Optional[str] = None
    vlm_model: str = "qwen2.5:7b"

    # OpenAI-compatible provider (e.g. Groq openai/gpt-oss-120b)
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_text_model: Optional[str] = None

    temperature: float = 0.0
    max_retries: int = 3
    request_timeout_s: float = 180.0

    # Execution Flags
    # AI answer-key guessing / biological judging is DISABLED by default
    # (`skip_vlm_content_check=True`, `verify_answers=False`) to eliminate LLM hallucination
    # false alarms. Task B `content_correctness` is satisfied via 100% deterministic checks
    # (Answer Key vs Explanation cross-check, anomalous keys, exact duplicate options,
    # malformed match codes, and full-content semantic duplicate questions).
    skip_vlm_verify: bool = False
    skip_vlm_content_check: bool = True
    verify_answers: bool = False
    use_fast_local_parser: bool = True

    # Verification Thresholds & Models
    embedding_model_name: str = "all-MiniLM-L6-v2"
    duplicate_similarity_threshold: float = 0.90
    scispacy_model_name: str = "en_core_sci_sm"
    low_extraction_confidence_threshold: float = 0.65

    @classmethod
    def from_env(
        cls,
        input_dir: Optional[Path | str] = None,
        output_dir: Optional[Path | str] = None,
        skip_vlm_verify: bool = False,
        skip_vlm_content_check: bool = True,
        verify_answers: bool = False,
        use_paddleocr_fallback: Optional[bool] = None,
        render_dpi: Optional[int] = None,
        vlm_model: Optional[str] = None,
        env_file: Optional[Path | str] = None,
    ) -> "PipelineConfig":
        """Build a PipelineConfig by loading .env and applying CLI overrides."""
        load_dotenv(dotenv_path=env_file, override=True)

        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
        gemini_key = _clean_secret(os.getenv("GEMINI_API_KEY"))
        openai_key = _clean_secret(os.getenv("OPENAI_API_KEY"))
        openai_base_url = _infer_openai_base_url(openai_key, os.getenv("OPENAI_BASE_URL"))
        openai_text_model = (os.getenv("OPENAI_TEXT_MODEL") or "").strip() or None
        if openai_key and not openai_text_model and openai_key.startswith("gsk_"):
            openai_text_model = "openai/gpt-oss-120b"

        raw_provider = os.getenv("VLM_PROVIDER", "ollama").strip().lower()
        if raw_provider in {"ollama", "gemini", "openai_compatible"}:
            provider: Literal["ollama", "gemini", "openai_compatible"] = raw_provider  # type: ignore[assignment]
        else:
            provider = "ollama"

        if provider == "gemini" and not gemini_key and openai_key:
            provider = "openai_compatible"

        env_vlm_model = (vlm_model or os.getenv("VLM_MODEL", "")).strip()
        if provider == "ollama":
            if not env_vlm_model or env_vlm_model.lower().startswith(("gemini", "openai/")):
                env_vlm_model = ollama_model
        elif provider == "openai_compatible":
            if not env_vlm_model or env_vlm_model.lower().startswith("gemini"):
                env_vlm_model = openai_text_model or "openai/gpt-oss-120b"
        else:
            env_vlm_model = env_vlm_model or "gemini-2.5-flash"

        paddle_flag = (
            use_paddleocr_fallback
            if use_paddleocr_fallback is not None
            else _env_bool("USE_PADDLEOCR_FALLBACK", False)
        )

        return cls(
            input_dir=Path(input_dir) if input_dir is not None else Path("./data"),
            output_dir=Path(output_dir) if output_dir is not None else Path("./outputs"),
            render_dpi=render_dpi if render_dpi is not None else _env_int("RENDER_DPI", 250),
            doclayout_model=os.getenv(
                "DOCLAYOUT_YOLO_MODEL", "juliozhao/DocLayout-YOLO-DocStructBench"
            ).strip(),
            doclayout_conf=_env_float("DOCLAYOUT_CONF", 0.25),
            use_paddleocr_fallback=paddle_flag,
            vlm_provider=provider,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            gemini_api_key=gemini_key,
            vlm_model=env_vlm_model,
            openai_api_key=openai_key,
            openai_base_url=openai_base_url,
            openai_text_model=openai_text_model,
            temperature=0.0,  # Enforce determinism
            skip_vlm_verify=skip_vlm_verify,
            skip_vlm_content_check=skip_vlm_content_check and not verify_answers,
            verify_answers=verify_answers and not skip_vlm_content_check,
            use_fast_local_parser=_env_bool("USE_FAST_LOCAL_PARSER", True),
            embedding_model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
            duplicate_similarity_threshold=_env_float(
                "DUPLICATE_SIMILARITY_THRESHOLD", 0.90
            ),
            scispacy_model_name=os.getenv("SCISPACY_MODEL", "en_core_sci_sm").strip(),
        )


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured, readable console logging and quiet noisy HTTP/HF loggers."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for noisy_logger in (
        "httpx",
        "httpx2",
        "httpcore",
        "httpcore2",
        "huggingface_hub",
        "huggingface_hub.utils._http",
        "urllib3",
        "filelock",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.ERROR)
