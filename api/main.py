"""REST API for the Sinhala AI-text detector.

Run:  uvicorn api.main:app --port 8000     (interactive docs at /docs)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import get_detector

@asynccontextmanager
async def lifespan(_: FastAPI):
    get_detector()          # load the model once, at start-up
    yield


app = FastAPI(lifespan=lifespan, title="Sinhala AI-Text Detector API", version="1.0",
              description="Returns a calibrated probability that a Sinhala text is AI-generated, a cautious verdict, "
                          "warnings and an exact word-level explanation. The result is evidence, never proof.")


class Request(BaseModel):
    text: str = Field(..., min_length=1, max_length=50_000, description="Sinhala text (at least 50 words for a verdict)")
    domain: Literal["news", "wikipedia", "social_media"] | None = Field(None, description="kind of text, if known")
    explain: bool = Field(True, description="include the word-level explanation")


class Word(BaseModel):
    word: str
    contribution: float


class Response(BaseModel):
    probability_ai: float
    verdict: str
    status: Literal["ok", "too_short", "not_sinhala"]
    n_words: int
    members: dict[str, float]
    warnings: list[str]
    words: list[Word] | None = None


@app.get("/health")
def health() -> dict:
    d = get_detector()
    return {"status": "ok", "model": d.meta["model"], "trained_at": d.meta["trained_at"], "git_commit": d.meta["git_commit"]}


@app.get("/model")
def model_card() -> dict:
    m = get_detector().meta
    return {k: m[k] for k in ("model", "members", "trained_at", "git_commit", "calibration", "policy", "test", "test_by_domain")}


@app.post("/predict", response_model=Response)
def predict(req: Request) -> Response:
    r = get_detector().analyse(req.text, domain=req.domain, explain=req.explain)
    words = [Word(word=w, contribution=v) for w, v in r["explanation"]["words"]] if req.explain else None
    return Response(probability_ai=r["probability_ai"], verdict=r["verdict"], status=r["status"], n_words=r["n_words"],
                    members=r["members"], warnings=r["warnings"], words=words)
