"""FastAPI app: the demo page and one endpoint that runs the live pipeline."""

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import Passage

ROOT = Path(__file__).resolve().parents[2]


class PassageIn(BaseModel):
    idx: int
    title: str = Field(max_length=300)
    text: str = Field(min_length=1, max_length=6000)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    passages: list[PassageIn] = Field(min_length=1, max_length=40)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "engine"):
        from .pipeline import PathWarrant

        app.state.engine = PathWarrant(ROOT)
    app.state.lock = Lock()
    yield


app = FastAPI(title="PathWarrant", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/ask")
def ask(body: Ask, request: Request) -> dict:
    passages = [Passage(p.idx, p.title, p.text) for p in body.passages]
    with request.app.state.lock:  # one CPU model, one request at a time
        return asdict(request.app.state.engine.ask(body.question, passages))


@app.get("/api/metrics")
def metrics() -> dict:
    return json.loads((ROOT / "results/metrics.json").read_text())


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
