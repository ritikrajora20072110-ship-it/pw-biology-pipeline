"""Modular API-only VLM / LLM client abstraction with token and cost tracking.

Supports:
1. GeminiVLMClient (google-genai SDK) — multimodal VLM API
2. OpenAICompatibleClient (httpx) — OpenAI-compatible APIs (Groq openai/gpt-oss-120b,
   OpenRouter, Together, OpenAI) with automatic HTTP 429 Retry-After handling
"""

from __future__ import annotations

import abc
import base64
import json
import logging
import mimetypes
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Type, TypeVar

from PIL import Image
from pydantic import BaseModel

from src.config import PipelineConfig, estimate_cost_usd, is_text_only_model

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class UsageSnapshot:
    """Cumulative API call, token, and cost counters."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        model_name: str,
        provider: str,
    ) -> None:
        self.calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.estimated_cost_usd = round(
            self.estimated_cost_usd
            + estimate_cost_usd(model_name, input_tokens, output_tokens, provider),
            6,
        )

    def merge(self, other: "UsageSnapshot") -> "UsageSnapshot":
        return UsageSnapshot(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            estimated_cost_usd=round(
                self.estimated_cost_usd + other.estimated_cost_usd, 6
            ),
        )


def _extract_json_payload(raw_text: str) -> str:
    """Extract a clean JSON object string from raw LLM output."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response received from model")

    # Strip fenced markdown blocks if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    # Otherwise extract outermost JSON object boundaries
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def _parse_duration_seconds(raw: Optional[str]) -> float:
    """Parse Groq/OpenAI reset duration strings like '14.2s', '1m2.5s', '450ms'."""
    if not raw:
        return 0.0
    text = str(raw).strip().lower()
    total = 0.0
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|m|s)", text):
        num = float(val)
        if unit == "m":
            total += num * 60.0
        elif unit == "ms":
            total += num / 1000.0
        else:
            total += num
    if total == 0.0:
        try:
            total = float(text)
        except ValueError:
            return 0.0
    return max(0.0, min(65.0, total))


def _parse_retry_after_seconds(resp: Any, default_wait: float) -> float:
    """Parse server-provided Retry-After header or Groq 'try again in X.Xs' message."""
    header_val = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if header_val:
        parsed = _parse_duration_seconds(header_val)
        if parsed > 0:
            return max(1.0, min(65.0, parsed + 0.8))
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b", resp.text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if match.group(2).lower() == "ms":
            val = val / 1000.0
        return max(1.0, min(65.0, val + 1.0))
    return default_wait


def _compact_schema_str(response_model: Type[BaseModel]) -> str:
    """Return an ultra-compact JSON shape guide to cut TPM usage by ~60%."""
    name = response_model.__name__
    if name == "PageExtractionResponse":
        return (
            '{"page_type":"questions|answer_key|mixed_questions_and_answers|theory_only|cover_or_toc|blank_or_unreadable",'
            '"detected_section_heading":"str|null",'
            '"questions":[{"question_number":"str","bounding_box_norm":[x1,y1,x2,y2],'
            '"exam_meta":{"exam":null,"year":null,"shift":null,"section":"str|null"},'
            '"question_text":"str","stem_figure_ids":["FIG_1"],'
            '"options":[{"label":"A","text":"str","figure_ids":[]}],'
            '"figure_captions":[{"figure_id":"FIG_1","caption":"str"}],'
            '"answer":{"correct_option":null,"solution_text":null},'
            '"confidence":0.9,"continues_from_prev_page":false,"continues_to_next_page":false,"notes":[]}],'
            '"answer_keys":[{"section":"str|null","question_number":"str","correct_option":"A","solution_text":"str|null"}],'
            '"page_notes":[]}'
        )
    if name == "BatchBlindSolveResponse":
        return (
            '{"results":[{"question_number":"str","can_solve_from_given_info":true,'
            '"predicted_option":"A|B|C|D|null","solve_confidence":0.9,"solve_reasoning":"short",'
            '"scientific_error_detected":"no|yes|unsure","scientific_error_summary":"","scientific_error_confidence":0.5}]}'
        )
    if name == "BlindSolveVerificationResponse":
        return (
            '{"can_solve_from_given_info":true,"predicted_option":"A|B|C|D|null",'
            '"solve_confidence":0.9,"solve_reasoning":"short",'
            '"scientific_error_detected":"no|yes|unsure","scientific_error_summary":"","scientific_error_confidence":0.5}'
        )

    raw = response_model.model_json_schema()

    def _strip_descriptions(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_descriptions(v)
                for k, v in obj.items()
                if k not in {"description", "title"}
            }
        if isinstance(obj, list):
            return [_strip_descriptions(x) for x in obj]
        return obj

    return json.dumps(_strip_descriptions(raw), separators=(",", ":"))


def _image_to_data_uri(image_path: Path) -> str:
    """Encode an image file as a base64 data URI."""
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    raw_bytes = image_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


class BaseVLMClient(abc.ABC):
    """Provider-agnostic interface for multimodal extraction and verification."""

    def __init__(self, provider_name: str, model_name: str, temperature: float = 0.0) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self.temperature = temperature
        self._usage = UsageSnapshot()

    @property
    @abc.abstractmethod
    def supports_vision(self) -> bool:
        """Whether this client accepts image inputs."""

    def reset_usage(self) -> None:
        """Reset per-PDF token and call counters."""
        self._usage = UsageSnapshot()

    def get_usage(self) -> UsageSnapshot:
        """Return a copy of the current usage counters."""
        return UsageSnapshot(
            calls=self._usage.calls,
            input_tokens=self._usage.input_tokens,
            output_tokens=self._usage.output_tokens,
            estimated_cost_usd=self._usage.estimated_cost_usd,
        )

    @abc.abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        images: Optional[List[Path]] = None,
        system_instruction: Optional[str] = None,
    ) -> T:
        """Invoke the model and parse structured JSON strictly into response_model."""


class GeminiVLMClient(BaseVLMClient):
    """Google GenAI SDK multimodal client with deterministic structured output."""

    def __init__(
        self,
        api_key: Optional[str],
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            provider_name="gemini",
            model_name=model_name,
            temperature=temperature,
        )
        self._api_key = api_key
        self._max_retries = max(1, max_retries)
        self._client: Any = None

    @property
    def supports_vision(self) -> bool:
        return True

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY or OPENAI_API_KEY to .env."
            )
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Run: pip install google-genai"
            ) from exc

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        images: Optional[List[Path]] = None,
        system_instruction: Optional[str] = None,
    ) -> T:
        from google.genai import types

        client = self._ensure_client()
        contents: List[Any] = []
        opened_images: List[Image.Image] = []

        try:
            for img_path in images or []:
                img = Image.open(img_path).convert("RGB")
                opened_images.append(img)
                contents.append(img)
            contents.append(prompt)

            gen_config = types.GenerateContentConfig(
                temperature=self.temperature,
                response_mime_type="application/json",
                response_schema=response_model,
                system_instruction=system_instruction,
            )

            last_err: Optional[Exception] = None
            max_attempts = max(self._max_retries, 5)
            for attempt in range(1, max_attempts + 1):
                try:
                    response = client.models.generate_content(
                        model=self.model_name,
                        contents=contents,
                        config=gen_config,
                    )

                    usage = getattr(response, "usage_metadata", None)
                    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                    self._usage.add(in_tok, out_tok, self.model_name, self.provider_name)

                    parsed = getattr(response, "parsed", None)
                    if isinstance(parsed, response_model):
                        return parsed

                    raw_text = getattr(response, "text", None) or ""
                    json_str = _extract_json_payload(raw_text)
                    return response_model.model_validate_json(json_str)

                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    err_str = str(exc)
                    is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str.upper()
                    if attempt < max_attempts and (is_rate_limit or attempt < self._max_retries):
                        if is_rate_limit:
                            m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", err_str, re.I)
                            backoff = min(62.0, float(m.group(1)) + 1.5) if m else min(35.0, 5.0 * attempt)
                            logger.info(
                                "Gemini rate-limit pacing (attempt %d/%d) — waiting %.1fs...",
                                attempt,
                                max_attempts,
                                backoff,
                            )
                        else:
                            backoff = 2.0 ** (attempt - 1)
                            logger.warning(
                                "Gemini call failed (attempt %d/%d): %s — retrying in %.1fs",
                                attempt,
                                max_attempts,
                                exc,
                                backoff,
                            )
                        time.sleep(backoff)
                    else:
                        break

            raise RuntimeError(f"Gemini structured call failed after retries: {last_err}") from last_err
        finally:
            for img in opened_images:
                try:
                    img.close()
                except Exception:  # noqa: BLE001
                    pass


class OpenAICompatibleClient(BaseVLMClient):
    """OpenAI-compatible REST client via httpx.

    Works with hosted or local OpenAI-compatible endpoints (Groq, OpenRouter,
    Together, vLLM, Fireworks, OpenAI). Automatically respects text-only models
    like `openai/gpt-oss-120b` so images are never sent to text-only endpoints.
    """

    def __init__(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
        model_name: str,
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(
            provider_name="openai_compatible",
            model_name=model_name,
            temperature=temperature,
        )
        self._api_key = api_key
        self._base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self._max_retries = max(1, max_retries)
        self._timeout_s = timeout_s
        self._vision_capable = not is_text_only_model(model_name)
        # Proactive TPM pacing state populated from provider x-ratelimit-* headers
        self._rl_limit_tokens: Optional[int] = None
        self._rl_remaining_tokens: Optional[int] = None
        self._rl_reset_at: float = 0.0

    def _pace_if_needed(self, estimated_tokens: int) -> None:
        """Proactively wait if provider headers show remaining TPM < next request size."""
        if self._rl_remaining_tokens is None or self._rl_limit_tokens is None:
            return
        now = time.monotonic()
        if now >= self._rl_reset_at:
            self._rl_remaining_tokens = self._rl_limit_tokens
            return
        needed = min(int(estimated_tokens * 1.15), int(self._rl_limit_tokens * 0.9))
        if self._rl_remaining_tokens < needed:
            wait_s = max(0.5, min(62.0, self._rl_reset_at - now + 0.6))
            logger.info(
                "API TPM quota pacing (%d/%d tokens left on %s): pausing %.1fs before next request...",
                self._rl_remaining_tokens,
                self._rl_limit_tokens,
                self.model_name,
                wait_s,
            )
            time.sleep(wait_s)
            self._rl_remaining_tokens = self._rl_limit_tokens

    def _update_rate_limit_headers(self, headers: Any) -> None:
        try:
            lim = headers.get("x-ratelimit-limit-tokens")
            rem = headers.get("x-ratelimit-remaining-tokens")
            rst = headers.get("x-ratelimit-reset-tokens")
            if lim is not None:
                self._rl_limit_tokens = int(lim)
            if rem is not None:
                self._rl_remaining_tokens = int(rem)
            if rst is not None:
                self._rl_reset_at = time.monotonic() + _parse_duration_seconds(rst)
        except Exception:  # noqa: BLE001
            pass

    @property
    def supports_vision(self) -> bool:
        return self._vision_capable

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        images: Optional[List[Path]] = None,
        system_instruction: Optional[str] = None,
    ) -> T:
        import httpx

        if not self._api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured for OpenAICompatibleClient."
            )
        if images and not self.supports_vision:
            raise ValueError(
                f"Model '{self.model_name}' is text-only and cannot accept image inputs. "
                "Use a vision-capable API model (e.g. Gemini) for direct image payloads."
            )

        schema_json = _compact_schema_str(response_model)
        schema_prompt = (
            f"{prompt}\n\n"
            "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
            f"{schema_json}"
        )

        messages: List[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        if images:
            content_parts: List[dict[str, Any]] = [
                {"type": "text", "text": schema_prompt}
            ]
            for img_path in images:
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _image_to_data_uri(img_path)},
                    }
                )
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": schema_prompt})

        endpoint = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_completion_tokens": 8192,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        # Reasoning models like openai/gpt-oss-120b finish faster & avoid truncation with low effort
        if "gpt-oss" in self.model_name.lower():
            payload["reasoning_effort"] = "low"

        last_err: Optional[Exception] = None
        max_attempts = max(self._max_retries, 6)
        est_prompt_tokens = max(250, (len(schema_prompt) + len(system_instruction or "")) // 3)
        for attempt in range(1, max_attempts + 1):
            try:
                self._pace_if_needed(est_prompt_tokens)
                with httpx.Client(timeout=self._timeout_s) as client:
                    resp = client.post(endpoint, headers=headers, json=payload)
                    self._update_rate_limit_headers(resp.headers)
                    if resp.status_code == 400:
                        err_text = resp.text.lower()
                        retried = False
                        if "reasoning_effort" in err_text and "reasoning_effort" in payload:
                            payload.pop("reasoning_effort", None)
                            retried = True
                        if "max_completion_tokens" in err_text and "max_completion_tokens" in payload:
                            payload["max_tokens"] = payload.pop("max_completion_tokens")
                            retried = True
                        if "response_format" in err_text and "response_format" in payload:
                            payload.pop("response_format", None)
                            retried = True
                        if retried:
                            resp = client.post(endpoint, headers=headers, json=payload)
                            self._update_rate_limit_headers(resp.headers)
                    if resp.status_code == 429:
                        wait_s = _parse_retry_after_seconds(resp, default_wait=min(30.0, 4.0 * attempt))
                        last_err = RuntimeError(f"HTTP 429: {resp.text[:350]}")
                        if attempt < max_attempts:
                            logger.info(
                                "API rate-limit pacing on %s (free-tier TPM cap, retry %d/%d) — waiting %.1fs...",
                                self.model_name,
                                attempt,
                                max_attempts,
                                wait_s,
                            )
                            time.sleep(wait_s)
                            continue
                        raise last_err
                    if resp.status_code >= 400:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                    data = resp.json()

                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens", 0) or 0)
                out_tok = int(usage.get("completion_tokens", 0) or 0)
                self._usage.add(in_tok, out_tok, self.model_name, self.provider_name)

                msg = data["choices"][0]["message"]
                raw_content = msg.get("content") or ""
                if not raw_content.strip():
                    raise ValueError(
                        "Model returned empty JSON content (finish_reason="
                        f"{data['choices'][0].get('finish_reason')})"
                    )
                json_str = _extract_json_payload(raw_content)
                return response_model.model_validate_json(json_str)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self._max_retries:
                    backoff = 2.0 ** (attempt - 1)
                    logger.warning(
                        "OpenAI-compatible call failed (attempt %d/%d): %s — retrying in %.1fs",
                        attempt,
                        max_attempts,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                else:
                    break

        raise RuntimeError(
            f"OpenAI-compatible call failed after retries: {last_err}"
        ) from last_err


OLLAMA_VISION_PATTERNS: tuple[str, ...] = (
    "llava",
    "vision",
    "vl",
    "minicpm-v",
    "bakllava",
    "moondream",
    "gemma3",
)


class OllamaClient(BaseVLMClient):
    """100% local Ollama client (e.g. qwen2.5:7b, llama3.2) — zero API keys, zero rate limits."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "qwen2.5:7b",
        temperature: float = 0.0,
        max_retries: int = 2,
        timeout_s: float = 180.0,
    ) -> None:
        super().__init__(
            provider_name="ollama",
            model_name=model_name,
            temperature=temperature,
        )
        self._base_url = base_url.rstrip("/")
        self._max_retries = max(1, max_retries)
        self._timeout_s = timeout_s
        lower = model_name.lower()
        self._vision_capable = any(tok in lower for tok in OLLAMA_VISION_PATTERNS)

    @property
    def supports_vision(self) -> bool:
        return self._vision_capable

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        images: Optional[List[Path]] = None,
        system_instruction: Optional[str] = None,
    ) -> T:
        import httpx

        if images and not self.supports_vision:
            raise ValueError(
                f"Local Ollama model '{self.model_name}' is text-only. "
                "Use a vision Ollama tag (e.g. qwen2.5vl) for direct image payloads."
            )

        schema_json = _compact_schema_str(response_model)
        schema_prompt = (
            f"{prompt}\n\n"
            "Respond ONLY with a single valid JSON object matching this exact structure:\n"
            f"{schema_json}"
        )

        messages: List[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        user_msg: dict[str, Any] = {"role": "user", "content": schema_prompt}
        if images:
            user_msg["images"] = [
                base64.b64encode(p.read_bytes()).decode("ascii") for p in images
            ]
        messages.append(user_msg)

        endpoint = f"{self._base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "num_ctx": 8192,
            },
            "messages": messages,
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                with httpx.Client(timeout=self._timeout_s) as client:
                    resp = client.post(endpoint, json=payload)
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:400]}")
                    data = resp.json()

                in_tok = int(data.get("prompt_eval_count", 0) or 0)
                out_tok = int(data.get("eval_count", 0) or 0)
                self._usage.add(in_tok, out_tok, self.model_name, self.provider_name)

                raw_content = (data.get("message") or {}).get("content") or ""
                json_str = _extract_json_payload(raw_content)
                return response_model.model_validate_json(json_str)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self._max_retries:
                    logger.warning(
                        "Local Ollama call failed (attempt %d/%d): %s — retrying...",
                        attempt,
                        self._max_retries,
                        exc,
                    )
                    time.sleep(1.0)
                else:
                    break

        raise RuntimeError(
            f"Local Ollama call failed (ensure `ollama serve` is running): {last_err}"
        ) from last_err


def create_vlm_client(config: PipelineConfig) -> BaseVLMClient:
    """Instantiate the primary model client (Local Ollama, Gemini, or OpenAI-compatible)."""
    if config.vlm_provider == "ollama":
        return OllamaClient(
            base_url=config.ollama_base_url,
            model_name=config.vlm_model or config.ollama_model,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_s=config.request_timeout_s,
        )
    if config.vlm_provider == "openai_compatible":
        model = config.openai_text_model or config.vlm_model
        return OpenAICompatibleClient(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model_name=model,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_s=config.request_timeout_s,
        )
    return GeminiVLMClient(
        api_key=config.gemini_api_key,
        model_name=config.vlm_model,
        temperature=config.temperature,
        max_retries=config.max_retries,
    )


def create_visual_verify_client(
    config: PipelineConfig,
    primary_client: Optional[BaseVLMClient],
) -> Optional[BaseVLMClient]:
    """Return a vision-capable client for checking cropped question diagrams.

    In Hybrid mode (Local Ollama extraction + Gemini key configured), escalates ONLY
    cropped question images to Gemini vision for diagram-label & option-image QA.
    """
    if primary_client is not None and primary_client.supports_vision:
        return primary_client
    if config.gemini_api_key:
        model = config.vlm_model if config.vlm_model.lower().startswith("gemini") else "gemini-2.5-flash"
        return GeminiVLMClient(
            api_key=config.gemini_api_key,
            model_name=model,
            temperature=config.temperature,
            max_retries=config.max_retries,
        )
    return primary_client


def create_optional_text_llm_client(config: PipelineConfig) -> Optional[BaseVLMClient]:
    """Instantiate an optional OpenAI-compatible text LLM only when openai_compatible is active.

    When VLM_PROVIDER='gemini', all extraction, visual checks, and blind-solve checks
    stay on Gemini so an exhausted Groq/OpenAI key never interferes.
    """
    if config.vlm_provider != "openai_compatible":
        return None
    if not (config.openai_text_model and config.openai_api_key):
        return None
    return OpenAICompatibleClient(
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
        model_name=config.openai_text_model,
        temperature=config.temperature,
        max_retries=config.max_retries,
        timeout_s=config.request_timeout_s,
    )
