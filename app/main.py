"""Serve the local StoryLab interface and generation API."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from src.inference import InferenceBundle


STATIC = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)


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
        torch.set_num_threads(min(4, torch.get_num_threads()))
    app.state.bundle = None
    app.state.device = device.type
    app.state.generate_lock = Lock()
    try:
        app.state.bundle = InferenceBundle.load(Path(os.environ.get("STORYLAB_BUNDLE", "/model")), device)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        logger.warning("StoryLab bundle unavailable: %s", error)
    yield


app = FastAPI(title="StoryLab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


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
    try:
        with request.app.state.generate_lock:
            return bundle.generate(body.prompt, body.max_new_tokens, body.temperature, body.top_p, body.cache)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
