"""Serve the local StoryLab interface and generation API."""

from collections import deque
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from threading import Lock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from src.inference import InferenceBundle


STATIC = Path(__file__).with_name("static")
BUNDLED_MODEL = Path(__file__).resolve().parents[1] / "model_bundle"
logger = logging.getLogger(__name__)
HOSTED_REQUESTS_PER_MINUTE = 20
HOSTED_BODY_BYTES = 16_384


class GenerationRequest(BaseModel):
    prompt: str = Field(max_length=8192)
    max_new_tokens: int = Field(default=48, ge=1, le=64, strict=True)
    temperature: float = Field(default=0, ge=0, le=2, allow_inf_nan=False)
    top_p: float = Field(default=0.9, gt=0, le=1, allow_inf_nan=False)
    cache: bool = True


@asynccontextmanager
async def lifespan(app):
    requested = os.environ.get("STORYLAB_DEVICE", "auto")
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested not in ("mps", "cpu"):
        raise ValueError("STORYLAB_DEVICE must be auto, mps, or cpu.")
    device = torch.device(requested)
    if device.type == "cpu":
        threads = 1 if os.environ.get("VERCEL") else 4
        torch.set_num_threads(min(threads, torch.get_num_threads()))
    app.state.bundle = None
    app.state.device = device.type
    app.state.generate_lock = Lock()
    app.state.hosted = bool(os.environ.get("VERCEL"))
    app.state.requests = deque()
    try:
        default_bundle = BUNDLED_MODEL if app.state.hosted else Path("/model")
        app.state.bundle = InferenceBundle.load(
            Path(os.environ.get("STORYLAB_BUNDLE", default_bundle)), device
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        logger.warning("StoryLab bundle unavailable: %s", error)
    yield


app = FastAPI(title="StoryLab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def limit_hosted_generation(request, call_next):
    if request.app.state.hosted and request.method == "POST" and request.url.path == "/generate":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or len(length) > 5 or int(length) > HOSTED_BODY_BYTES:
            return JSONResponse({"detail": "Generation request is too large."}, status_code=413)
        now = monotonic()
        recent = request.app.state.requests
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= HOSTED_REQUESTS_PER_MINUTE:
            return JSONResponse(
                {"detail": "The demo is at its generation limit. Try again shortly."},
                status_code=429, headers={"Retry-After": str(max(1, 61 - int(now - recent[0])))},
            )
        recent.append(now)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(request: Request):
    bundle = request.app.state.bundle
    return JSONResponse(
        {
            "ready": bundle is not None,
            "device": request.app.state.device,
            "revision": bundle.revision if bundle else None,
        },
        status_code=200 if bundle else 503,
    )


@app.post("/generate")
def generate(body: GenerationRequest, request: Request):
    if not body.prompt.strip():
        raise HTTPException(status_code=422, detail="Enter a non-blank story opening.")
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="StoryLab model bundle is unavailable.")
    lock = request.app.state.generate_lock
    if not lock.acquire(blocking=not request.app.state.hosted):
        raise HTTPException(status_code=429, detail="A story is already generating. Try again shortly.")
    try:
        return bundle.generate(body.prompt, body.max_new_tokens, body.temperature, body.top_p, body.cache)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        lock.release()
