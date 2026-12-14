"""OpenGOP Production FastAPI Backend (CPU ONNX INT8 + Static SPA + COOP/COEP for WASM).

Deployable at 0 cost on Hugging Face Spaces (Docker Space, port 7860) or locally on Mac/Linux.
Supports:
  - GET  /api/health                  -> model status, engine info, WASM bundle availability
  - GET  /api/drills                  -> curated original Vietnamese/L2/Minimal-Pair/IELTS drills with IPA
  - GET  /api/g2p                     -> real-time BSD CMUdict ARPAbet + IPA preview for custom text
  - POST /api/assess                  -> live ONNX INT8 pronunciation assessment (multipart WAV/FLAC + text)
  - GET  /models/distilhubert/{file}  -> Browser WASM DistilHuBERT ONNX bundle (local or OPENGOP_WASM_HF_REPO)
"""

from __future__ import annotations

import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from opengop.coach import PRACTICE_DRILLS
from opengop.g2p import EnglishG2P
from opengop.scorer import PronunciationAssessor

# Ensure minimal Linux containers (e.g. python:3.11-slim on HF Spaces) map ES module & WASM MIME types
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = REPO_ROOT / "demo" / "frontend" / "dist"
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "opengop-hubert-base-int8"
WASM_MODEL_DIR = REPO_ROOT / "models" / "opengop-distilhubert-int8"

# Browser WASM only needs these 3 files (skips the 44 MB Tier-1 JSON head on HF Spaces!)
ALLOWED_WASM_FILES: frozenset[str] = frozenset(
    {
        "encoder_ctc_superb_int8.onnx",
        "mini_gopt_scorer.onnx",
        "model_config.json",
    }
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _resolve_assessor()
    _resolve_wasm_dir()
    yield


app = FastAPI(
    title="OpenGOP — Open-Source Pronunciation Assessment API",
    version="0.1.0",
    description="Kaldi-free, GPL-free English Pronunciation Assessment in ONNX INT8.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_coop_coep_headers(request, call_next):
    """Enable SharedArrayBuffer so browser WASM mode can run multi-threaded SIMD."""
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


g2p = EnglishG2P()
assessor: PronunciationAssessor | None = None
load_error: str | None = None
wasm_model_dir: Path | None = None
wasm_load_error: str | None = None


def _resolve_assessor() -> PronunciationAssessor | None:
    global assessor, load_error
    if assessor is not None:
        return assessor

    env_dir = os.environ.get("OPENGOP_MODEL_DIR", "").strip()
    env_repo = os.environ.get("OPENGOP_HF_REPO", "").strip()
    threads = int(os.environ.get("OPENGOP_CPU_THREADS", "2"))

    candidates = [Path(env_dir)] if env_dir else [DEFAULT_MODEL_DIR]
    for cand in candidates:
        if cand.exists() and (cand / "model_config.json").exists():
            try:
                assessor = PronunciationAssessor.from_local(cand, num_threads=threads)
                load_error = None
                return assessor
            except Exception as e:
                load_error = f"Failed to load local model at {cand}: {e}"
                return None

    if env_repo:
        try:
            assessor = PronunciationAssessor.from_pretrained(env_repo, num_threads=threads)
            load_error = None
            return assessor
        except Exception as e:
            load_error = f"Failed to load Hugging Face model {env_repo}: {e}"
            return None

    load_error = (
        f"No local ONNX model found at {DEFAULT_MODEL_DIR}. "
        "Set OPENGOP_MODEL_DIR or OPENGOP_HF_REPO to enable live scoring."
    )
    return None


def _resolve_wasm_dir() -> Path | None:
    """Resolve Browser WASM DistilHuBERT directory from local disk or OPENGOP_WASM_HF_REPO."""
    global wasm_model_dir, wasm_load_error
    if wasm_model_dir is not None and (wasm_model_dir / "encoder_ctc_superb_int8.onnx").exists():
        return wasm_model_dir

    env_dir = os.environ.get("OPENGOP_WASM_MODEL_DIR", "").strip()
    env_repo = os.environ.get("OPENGOP_WASM_HF_REPO", "").strip()

    candidates = [Path(env_dir)] if env_dir else [WASM_MODEL_DIR]
    for cand in candidates:
        if cand.exists() and (cand / "encoder_ctc_superb_int8.onnx").exists():
            wasm_model_dir = cand
            wasm_load_error = None
            return wasm_model_dir

    if env_repo:
        try:
            from huggingface_hub import snapshot_download

            downloaded = Path(
                snapshot_download(
                    repo_id=env_repo,
                    allow_patterns=sorted(ALLOWED_WASM_FILES),
                )
            )
            if (downloaded / "encoder_ctc_superb_int8.onnx").exists():
                wasm_model_dir = downloaded
                wasm_load_error = None
                return wasm_model_dir
            wasm_load_error = f"Hugging Face repo {env_repo} is missing encoder_ctc_superb_int8.onnx"
            return None
        except Exception as e:
            wasm_load_error = f"Failed to download WASM bundle from {env_repo}: {e}"
            return None

    wasm_load_error = (
        f"No local WASM DistilHuBERT bundle found at {WASM_MODEL_DIR}. "
        "Set OPENGOP_WASM_MODEL_DIR or OPENGOP_WASM_HF_REPO to enable Browser WASM mode."
    )
    return None


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    a = _resolve_assessor()
    wdir = _resolve_wasm_dir()
    wasm_ready = wdir is not None and (wdir / "encoder_ctc_superb_int8.onnx").exists()
    return {
        "status": "ready" if a is not None else "no_model",
        "model_name": a.model_name if a is not None else None,
        "backbone": a.config.get("backbone") if a is not None else None,
        "license": a.config.get("license", "Apache-2.0") if a is not None else "Apache-2.0",
        "wasm_bundle_ready": wasm_ready,
        "wasm_model_base_url": "/models/distilhubert" if wasm_ready else None,
        "error": load_error,
        "wasm_error": None if wasm_ready else wasm_load_error,
    }


@app.get("/api/drills")
def api_drills() -> dict[str, Any]:
    enriched: dict[str, Any] = {}
    for cat, items in PRACTICE_DRILLS.items():
        cat_list = []
        for it in items:
            utt = g2p.phonemize(it["text"])
            cat_list.append(
                {
                    **it,
                    "words": [
                        {
                            "text": w.text,
                            "ipa": w.ipa,
                            "phones": list(w.phones),
                            "num_syllables": w.num_syllables,
                        }
                        for w in utt.words
                    ],
                }
            )
        enriched[cat] = cat_list
    return {"categories": enriched}


@app.get("/api/g2p")
def api_g2p(text: str = Query(..., min_length=1, max_length=500)) -> dict[str, Any]:
    utt = g2p.phonemize(text)
    return {
        "text": text,
        "words": [
            {
                "text": w.text,
                "ipa": w.ipa,
                "phones": list(w.phones),
                "phone_ids": w.phone_ids,
                "base_phones": w.base_phones,
                "stress_pattern": w.stress_pattern,
                "num_syllables": w.num_syllables,
                "source": w.source,
            }
            for w in utt.words
        ],
    }


@app.post("/api/assess")
async def api_assess(
    audio: UploadFile = File(...),
    text: str | None = Form(default=None),
) -> dict[str, Any]:
    a = _resolve_assessor()
    if a is None:
        raise HTTPException(status_code=503, detail=load_error or "ONNX model not loaded")

    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio exceeds 25 MB limit")

    try:
        res = a.assess(raw_bytes, text=(text.strip() if text and text.strip() else None))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not decode or assess audio: {e}") from e

    return res.to_dict()


@app.get("/models/distilhubert/{filename:path}")
def serve_wasm_model(filename: str):
    """Serve allowlisted Browser WASM DistilHuBERT files with CORP header & path safety."""
    wdir = _resolve_wasm_dir()
    if wdir is None:
        raise HTTPException(
            status_code=404,
            detail=wasm_load_error or "Browser WASM DistilHuBERT bundle not available",
        )

    # Strict allowlist blocks any path traversal (../, slashes, backslashes, unapproved files)
    # while remaining compatible with Hugging Face Hub snapshot symlinks into cache blobs/.
    if "/" in filename or "\\" in filename or filename not in ALLOWED_WASM_FILES:
        raise HTTPException(status_code=404, detail="WASM model artifact not found")

    target = wdir / filename
    if target.parent != wdir or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="WASM model artifact not found")

    media_type = "application/json" if filename.endswith(".json") else "application/octet-stream"
    return FileResponse(
        target,
        media_type=media_type,
        headers={
            "Cross-Origin-Resource-Policy": "same-origin",
            "Cache-Control": "public, max-age=86400",
        },
    )


# Serve built Vite React frontend in production / Hugging Face Spaces
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        dist_root = FRONTEND_DIST.resolve()
        candidate = (dist_root / full_path).resolve()
        if full_path and candidate.is_relative_to(dist_root) and candidate.is_file():
            headers = (
                {"Cross-Origin-Resource-Policy": "same-origin", "Cache-Control": "public, max-age=86400"}
                if full_path.startswith("ort/")
                else None
            )
            return FileResponse(candidate, headers=headers)
        return FileResponse(dist_root / "index.html")
