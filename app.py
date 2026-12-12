#!/usr/bin/env python3
"""Local Web Frontend & REST API for the Biology & STEM PDF Pipeline.

Launch with:
    python app.py
    python app.py --port 8000 --open

Binds to 127.0.0.1 (localhost only) by default so confidential PDFs and API keys
never leave your machine unless you explicitly configure a cloud VLM provider.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd
from dotenv import dotenv_values, set_key
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from evaluate import evaluate_pipeline, format_markdown_report
from run_pipeline import PipelineCancelledError, run_batch_pipeline
from src.config import PipelineConfig, configure_logging
from src.schemas import ErrorRecord, QuestionRecord
from src.subject_router import route_document_questions, route_question

PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_DOWNLOAD_FILES = {
    "extracted.json",
    "extracted.jsonl",
    "report.html",
    "report.csv",
    "error_log.jsonl",
    "run_metrics.json",
}


class ConfigUpdateRequest(BaseModel):
    """Settings saved locally to .env via the web UI (blank secrets are preserved)."""

    vlm_provider: Optional[str] = None
    vlm_model: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_text_model: Optional[str] = None
    render_dpi: Optional[int] = Field(default=None, ge=100, le=600)
    use_paddleocr_fallback: Optional[bool] = None


class PipelineRunRequest(BaseModel):
    """Run options submitted from the UI Run Pipeline form."""

    skip_vlm_verify: bool = False
    skip_vlm_content_check: bool = True
    verify_answers: bool = False
    verify_only: bool = False
    use_paddleocr_fallback: bool = False
    render_dpi: int = Field(default=250, ge=100, le=600)
    vlm_model: Optional[str] = None


class EvalRunRequest(BaseModel):
    """Task C evaluation trigger parameters."""

    ground_truth_file: str = "eval_ground_truth.json"
    text_threshold: float = Field(default=0.95, ge=0.5, le=1.0)


class _RingBufferLogHandler(logging.Handler):
    """Thread-safe log handler capturing recent pipeline logs for the live UI console."""

    def __init__(self, max_lines: int = 400) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._lines: Deque[str] = deque(maxlen=max_lines)
        self.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with self._lock:
            self._lines.append(msg)

    def get_lines(self) -> List[str]:
        with self._lock:
            return list(self._lines)

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()


class _JobManager:
    """Manages a single background pipeline run with live status, stop control & log streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.state: str = "idle"  # idle | running | stopping | stopped | completed | failed
        self.started_at: Optional[str] = None
        self.finished_at: Optional[str] = None
        self._start_perf: Optional[float] = None
        self.elapsed_seconds: float = 0.0
        self.metrics: List[Dict[str, Any]] = []
        self.error: Optional[str] = None
        self.log_handler = _RingBufferLogHandler(max_lines=500)

    def start_run(
        self,
        config: PipelineConfig,
        verify_only: bool,
        clean_stale_outputs: bool = True,
    ) -> None:
        with self._lock:
            if self.state in {"running", "stopping"}:
                raise HTTPException(
                    status_code=409,
                    detail="A pipeline run is already in progress. Stop it or wait for it to finish.",
                )
            self._cancel_event = threading.Event()
            self.state = "running"
            self.started_at = datetime.now(timezone.utc).isoformat()
            self.finished_at = None
            self._start_perf = time.perf_counter()
            self.elapsed_seconds = 0.0
            self.metrics = []
            self.error = None
            self.log_handler.clear()

        thread = threading.Thread(
            target=self._worker,
            args=(config, verify_only, clean_stale_outputs, self._cancel_event),
            daemon=True,
        )
        thread.start()

    def stop_run(self) -> Dict[str, Any]:
        with self._lock:
            if self.state not in {"running", "stopping"}:
                return {"stopped": False, "message": "No active pipeline run to stop."}
            self._cancel_event.set()
            self.state = "stopping"
        logging.getLogger("web_app").warning(
            "Stop requested by user — halting pipeline cleanly after current page..."
        )
        return {"stopped": True, "message": "Stop signal sent — halting pipeline."}

    def _worker(
        self,
        config: PipelineConfig,
        verify_only: bool,
        clean_stale_outputs: bool,
        cancel_event: threading.Event,
    ) -> None:
        root_logger = logging.getLogger()
        root_logger.addHandler(self.log_handler)
        try:
            results = run_batch_pipeline(
                config=config,
                verify_only=verify_only,
                cancel_event=cancel_event,
                clean_stale_outputs=clean_stale_outputs,
            )
            with self._lock:
                self.metrics = [m.model_dump() for m in results]
                self.state = "completed"
                self.finished_at = datetime.now(timezone.utc).isoformat()
                if self._start_perf is not None:
                    self.elapsed_seconds = round(time.perf_counter() - self._start_perf, 2)
        except PipelineCancelledError:
            logging.getLogger("web_app").warning("Pipeline stopped by user.")
            with self._lock:
                self.state = "stopped"
                self.error = None
                self.finished_at = datetime.now(timezone.utc).isoformat()
                if self._start_perf is not None:
                    self.elapsed_seconds = round(time.perf_counter() - self._start_perf, 2)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("web_app").exception("Background pipeline run failed")
            with self._lock:
                self.error = str(exc)
                self.state = "failed"
                self.finished_at = datetime.now(timezone.utc).isoformat()
                if self._start_perf is not None:
                    self.elapsed_seconds = round(time.perf_counter() - self._start_perf, 2)
        finally:
            root_logger.removeHandler(self.log_handler)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = self.elapsed_seconds
            if self.state in {"running", "stopping"} and self._start_perf is not None:
                elapsed = round(time.perf_counter() - self._start_perf, 2)
            return {
                "state": self.state,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_seconds": elapsed,
                "metrics": list(self.metrics),
                "error": self.error,
                "logs": self.log_handler.get_lines(),
            }


def _safe_resolve_child(base_dir: Path, *parts: str) -> Path:
    """Resolve child path under base_dir while blocking directory traversal."""
    base_resolved = base_dir.resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(status_code=400, detail="Invalid path")
    return target


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return cleaned


def _mask_secret(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    v = value.strip()
    lower = v.lower()
    if not v or (lower.startswith("your_") and lower.endswith("_here")):
        return None
    if len(v) <= 8:
        return "••••"
    return f"{v[:4]}••••{v[-4:]}"


def create_app(base_dir: Optional[Path] = None) -> FastAPI:
    """Create the FastAPI application bound to a project directory."""
    root = (base_dir or PROJECT_ROOT).resolve()
    data_dir = root / "data"
    outputs_dir = root / "outputs"
    eval_dir = root / "evaluation"
    templates_dir = PROJECT_ROOT / "templates"
    env_path = root / ".env"

    data_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    jobs = _JobManager()

    app = FastAPI(
        title="Biology & STEM PDF Pipeline Studio",
        version="1.0.0",
    )

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        dashboard_file = templates_dir / "dashboard.html"
        if not dashboard_file.exists():
            raise HTTPException(status_code=500, detail="dashboard.html template missing")
        return HTMLResponse(dashboard_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Config (.env) Endpoints (never returns raw API keys)
    # ------------------------------------------------------------------

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        file_vals = dotenv_values(env_path) if env_path.exists() else {}

        def _val(key: str, default: str = "") -> str:
            raw = file_vals.get(key)
            if raw is None:
                raw = os.getenv(key)
            return str(raw).strip() if raw is not None else default

        gemini_key = _val("GEMINI_API_KEY")
        openai_key = _val("OPENAI_API_KEY")
        has_gemini = _mask_secret(gemini_key) is not None
        has_openai = _mask_secret(openai_key) is not None

        openai_base = _val("OPENAI_BASE_URL", "")
        if not openai_base and has_openai and openai_key.startswith("gsk_"):
            openai_base = "https://api.groq.com/openai/v1"

        openai_model = _val("OPENAI_TEXT_MODEL", "")
        if not openai_model and has_openai and openai_key.startswith("gsk_"):
            openai_model = "openai/gpt-oss-120b"

        provider = _val("VLM_PROVIDER", "ollama") or "ollama"
        if provider == "gemini" and not has_gemini and has_openai:
            provider = "openai_compatible"

        ollama_base = _val("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ollama_model = _val("OLLAMA_MODEL", "qwen2.5:7b")

        vlm_model = _val("VLM_MODEL", ollama_model) or ollama_model
        if provider == "ollama" and vlm_model.lower().startswith(("gemini", "openai/")):
            vlm_model = ollama_model
        elif provider == "openai_compatible" and vlm_model.lower().startswith("gemini"):
            vlm_model = openai_model or "openai/gpt-oss-120b"

        return {
            "env_file_exists": env_path.exists(),
            "vlm_provider": provider,
            "vlm_model": vlm_model,
            "ollama_base_url": ollama_base,
            "ollama_model": ollama_model,
            "render_dpi": int(_val("RENDER_DPI", "250") or "250"),
            "use_paddleocr_fallback": _val("USE_PADDLEOCR_FALLBACK", "false").lower() == "true",
            "has_gemini_key": has_gemini,
            "gemini_key_masked": _mask_secret(gemini_key),
            "has_openai_key": has_openai,
            "openai_key_masked": _mask_secret(openai_key),
            "openai_base_url": openai_base,
            "openai_text_model": openai_model,
        }

    @app.post("/api/config")
    def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
        if not env_path.exists():
            example = root / ".env.example"
            if example.exists():
                env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                env_path.write_text("", encoding="utf-8")

        existing = dotenv_values(env_path) if env_path.exists() else {}
        # Clear template placeholder Gemini key so it never causes 400 API_KEY_INVALID
        if _mask_secret(existing.get("GEMINI_API_KEY")) is None and not (req.gemini_api_key or "").strip():
            set_key(str(env_path), "GEMINI_API_KEY", "")
            os.environ["GEMINI_API_KEY"] = ""

        effective_openai_key = (req.openai_api_key or "").strip() or (existing.get("OPENAI_API_KEY") or "").strip()
        inferred_base = req.openai_base_url
        if (inferred_base is None or not inferred_base.strip()) and effective_openai_key.startswith("gsk_"):
            inferred_base = "https://api.groq.com/openai/v1"

        updates: Dict[str, Optional[str]] = {
            "VLM_PROVIDER": req.vlm_provider,
            "VLM_MODEL": req.vlm_model,
            "OLLAMA_BASE_URL": req.ollama_base_url,
            "OLLAMA_MODEL": req.ollama_model,
            "OPENAI_BASE_URL": inferred_base,
            "OPENAI_TEXT_MODEL": req.openai_text_model,
        }
        if req.render_dpi is not None:
            updates["RENDER_DPI"] = str(req.render_dpi)
        if req.use_paddleocr_fallback is not None:
            updates["USE_PADDLEOCR_FALLBACK"] = "true" if req.use_paddleocr_fallback else "false"
        if req.gemini_api_key and req.gemini_api_key.strip():
            updates["GEMINI_API_KEY"] = req.gemini_api_key.strip()
        if req.openai_api_key and req.openai_api_key.strip():
            updates["OPENAI_API_KEY"] = req.openai_api_key.strip()

        for key, value in updates.items():
            if value is not None:
                set_key(str(env_path), key, value)
                os.environ[key] = value

        return {"saved": True, "config": get_config()}

    @app.post("/api/config/test")
    def test_api_connection() -> Dict[str, Any]:
        """Run a lightweight live connectivity check against the active API provider."""
        from src.vlm_client import create_vlm_client

        cfg = PipelineConfig.from_env(
            input_dir=data_dir,
            output_dir=outputs_dir,
            env_file=env_path if env_path.exists() else None,
        )

        class _PingResponse(BaseModel):
            ok: bool

        try:
            client = create_vlm_client(cfg)
            res = client.generate_structured(
                prompt='Return JSON: {"ok": true}',
                response_model=_PingResponse,
                images=None,
                system_instruction="Respond with valid JSON only.",
            )
            return {
                "ok": bool(res.ok),
                "provider": client.provider_name,
                "model": client.model_name,
                "supports_vision": client.supports_vision,
                "message": (
                    f"Connected to {client.provider_name} ({client.model_name}) — HTTP 200 OK!"
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "provider": cfg.vlm_provider,
                "model": cfg.vlm_model,
                "message": str(exc),
            }

    # ------------------------------------------------------------------
    # Input PDF Management (data/)
    # ------------------------------------------------------------------

    @app.get("/api/pdfs")
    def list_input_pdfs() -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for p in sorted(data_dir.iterdir(), key=lambda x: x.name.lower()):
            if p.is_file() and p.suffix.lower() == ".pdf":
                stat = p.stat()
                items.append(
                    {
                        "name": p.name,
                        "stem": p.stem,
                        "size_kb": round(stat.st_size / 1024.0, 1),
                        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
                            "%Y-%m-%d %H:%M UTC"
                        ),
                    }
                )
        return {"pdfs": items}

    @app.post("/api/pdfs/upload")
    async def upload_pdfs(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
        saved: List[str] = []
        for uf in files:
            safe_name = _sanitize_filename(uf.filename or "")
            if not safe_name.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Only PDF files are allowed (got '{safe_name}').",
                )
            dest = _safe_resolve_child(data_dir, safe_name)
            content = await uf.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{safe_name}' is empty.")
            dest.write_bytes(content)
            saved.append(safe_name)
        return {"uploaded": saved, "pdfs": list_input_pdfs()["pdfs"]}

    @app.delete("/api/pdfs/{filename}")
    def delete_input_pdf(filename: str) -> Dict[str, Any]:
        safe_name = _sanitize_filename(filename)
        target = _safe_resolve_child(data_dir, safe_name)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"PDF '{safe_name}' not found")
        target.unlink()
        return {"deleted": safe_name}

    # ------------------------------------------------------------------
    # Pipeline Execution Endpoints
    # ------------------------------------------------------------------

    @app.post("/api/run")
    def trigger_pipeline_run(req: PipelineRunRequest) -> Dict[str, Any]:
        cfg = PipelineConfig.from_env(
            input_dir=data_dir,
            output_dir=outputs_dir,
            skip_vlm_verify=req.skip_vlm_verify,
            skip_vlm_content_check=(not req.verify_answers) and req.skip_vlm_content_check,
            verify_answers=req.verify_answers,
            use_paddleocr_fallback=req.use_paddleocr_fallback,
            render_dpi=req.render_dpi,
            vlm_model=req.vlm_model or None,
            env_file=env_path if env_path.exists() else None,
        )
        cfg.templates_dir = templates_dir
        # Clear previously saved output folders when running fresh extraction so old PDFs never accumulate
        jobs.start_run(
            config=cfg,
            verify_only=req.verify_only,
            clean_stale_outputs=not req.verify_only,
        )
        return {"started": True, "status": jobs.snapshot()}

    @app.post("/api/run/stop")
    def stop_pipeline_run() -> Dict[str, Any]:
        res = jobs.stop_run()
        return {**res, "status": jobs.snapshot()}

    @app.get("/api/run/status")
    def get_run_status() -> Dict[str, Any]:
        return jobs.snapshot()

    # ------------------------------------------------------------------
    # Outputs Browser, Crops & Downloads
    # ------------------------------------------------------------------

    @app.get("/api/outputs")
    def list_outputs() -> Dict[str, Any]:
        folders: List[Dict[str, Any]] = []
        for child in sorted(outputs_dir.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            metrics_path = child / "run_metrics.json"
            metrics_data: Optional[Dict[str, Any]] = None
            if metrics_path.exists():
                try:
                    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    metrics_data = None
            folders.append(
                {
                    "pdf_stem": child.name,
                    "source_pdf": (metrics_data or {}).get("source_pdf", f"{child.name}.pdf"),
                    "has_report_html": (child / "report.html").exists(),
                    "has_report_csv": (child / "report.csv").exists(),
                    "has_extracted_jsonl": (child / "extracted.jsonl").exists(),
                    "has_error_log": (child / "error_log.jsonl").exists(),
                    "metrics": metrics_data,
                }
            )
        return {"outputs": folders}

    @app.delete("/api/outputs/{pdf_stem}")
    def delete_output_folder(pdf_stem: str) -> Dict[str, Any]:
        import shutil

        safe_stem = _sanitize_filename(pdf_stem)
        stem_dir = _safe_resolve_child(outputs_dir, safe_stem)
        if not stem_dir.exists() or not stem_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Output folder '{safe_stem}' not found")
        shutil.rmtree(stem_dir, ignore_errors=True)
        return {"deleted": safe_stem}

    @app.get("/api/outputs/{pdf_stem}/summary")
    def get_output_summary(pdf_stem: str) -> Dict[str, Any]:
        stem_dir = _safe_resolve_child(outputs_dir, _sanitize_filename(pdf_stem))
        if not stem_dir.exists() or not stem_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Output folder '{pdf_stem}' not found")

        # 1. Metrics
        metrics: Optional[Dict[str, Any]] = None
        metrics_path = stem_dir / "run_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        # 2. Extracted questions enriched with Stage 1 Document-Aware Subject Routing
        questions: List[Dict[str, Any]] = []
        extracted_path = stem_dir / "extracted.jsonl"
        if extracted_path.exists():
            recs: List[QuestionRecord] = []
            for line in extracted_path.read_text(encoding="utf-8").splitlines():
                raw = line.strip()
                if not raw:
                    continue
                recs.append(QuestionRecord.model_validate_json(raw))
            routing_map = route_document_questions(recs)
            for idx, rec in enumerate(recs):
                q_dict = rec.model_dump()
                q_dict["routing"] = routing_map[idx].model_dump()
                questions.append(q_dict)

        # 3. Ranked flags from report.csv
        flags: List[Dict[str, Any]] = []
        csv_path = stem_dir / "report.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path).fillna("")
                flags = df.to_dict(orient="records")
            except Exception:  # noqa: BLE001
                flags = []

        # 4. Error log entries
        errors: List[Dict[str, Any]] = []
        err_path = stem_dir / "error_log.jsonl"
        if err_path.exists():
            for line in err_path.read_text(encoding="utf-8").splitlines():
                raw = line.strip()
                if raw:
                    try:
                        errors.append(ErrorRecord.model_validate_json(raw).model_dump())
                    except Exception:  # noqa: BLE001
                        errors.append({"reason": raw})

        return {
            "pdf_stem": pdf_stem,
            "metrics": metrics,
            "questions": questions,
            "flags": flags,
            "errors": errors,
        }

    @app.get("/api/outputs/{pdf_stem}/report.html")
    def view_report_html(pdf_stem: str) -> FileResponse:
        target = _safe_resolve_child(outputs_dir, _sanitize_filename(pdf_stem), "report.html")
        if not target.exists():
            raise HTTPException(status_code=404, detail="report.html not found")
        return FileResponse(target, media_type="text/html")

    @app.get("/api/outputs/{pdf_stem}/download/{filename}")
    def download_output_artifact(pdf_stem: str, filename: str) -> FileResponse:
        safe_file = _sanitize_filename(filename)
        if safe_file not in ALLOWED_DOWNLOAD_FILES:
            raise HTTPException(status_code=403, detail="Artifact download not permitted")
        stem_dir = _safe_resolve_child(outputs_dir, _sanitize_filename(pdf_stem))
        target = _safe_resolve_child(stem_dir, safe_file)
        # Backfill extracted.json automatically from extracted.jsonl if needed
        if safe_file == "extracted.json" and not target.exists():
            jsonl_src = stem_dir / "extracted.jsonl"
            if jsonl_src.exists():
                items = [
                    json.loads(line)
                    for line in jsonl_src.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                target.write_text(
                    json.dumps(items, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"{safe_file} not found")
        return FileResponse(target, filename=f"{pdf_stem}_{safe_file}")

    @app.get("/api/outputs/{pdf_stem}/crops/{crop_name}")
    def serve_crop_image(pdf_stem: str, crop_name: str) -> FileResponse:
        safe_crop = _sanitize_filename(crop_name)
        target = _safe_resolve_child(
            outputs_dir, _sanitize_filename(pdf_stem), "crops", safe_crop
        )
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Crop image not found")
        return FileResponse(target)

    # ------------------------------------------------------------------
    # Task C Evaluation Harness Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/evaluation/files")
    def list_eval_files() -> Dict[str, Any]:
        files = sorted(
            p.name
            for p in eval_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".json"
        )
        return {"files": files}

    @app.post("/api/evaluation/upload")
    async def upload_ground_truth(file: UploadFile = File(...)) -> Dict[str, Any]:
        safe_name = _sanitize_filename(file.filename or "eval_ground_truth.json")
        if not safe_name.lower().endswith(".json"):
            raise HTTPException(status_code=400, detail="Ground truth file must be .json")
        raw = await file.read()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict) or "pdfs" not in parsed:
            raise HTTPException(
                status_code=400,
                detail="Ground truth JSON must be an object containing a 'pdfs' array.",
            )
        dest = _safe_resolve_child(eval_dir, safe_name)
        dest.write_bytes(raw)
        return {"uploaded": safe_name, "files": list_eval_files()["files"]}

    @app.post("/api/evaluation/run")
    def run_evaluation_api(req: EvalRunRequest) -> JSONResponse:
        safe_file = _sanitize_filename(req.ground_truth_file)
        gt_path = _safe_resolve_child(eval_dir, safe_file)
        if not gt_path.exists():
            raise HTTPException(status_code=404, detail=f"Ground truth '{safe_file}' not found")
        summary = evaluate_pipeline(
            ground_truth_path=gt_path,
            outputs_dir=outputs_dir,
            text_threshold=req.text_threshold,
        )
        markdown = format_markdown_report(summary)
        return JSONResponse({"summary": summary, "markdown": markdown})

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Biology & STEM Pipeline Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the dashboard in your default web browser.",
    )
    args = parser.parse_args()

    configure_logging(logging.INFO)
    url = f"http://{args.host}:{args.port}"
    print(f"\n  Biology & STEM PDF Pipeline Studio running at: {url}\n")

    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
