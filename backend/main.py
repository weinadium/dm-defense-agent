"""FastAPI entrypoint (development_guide §5.5).

Endpoints:
- POST /process_message  → run LangGraph, return three-column payload
- GET  /strangers        → 30 虚拟陌生人 for left-column list
- GET  /persona          → current user persona archive
- GET  /healthz
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .agents.graph import empty_state, get_agent
from .config import get_settings
from .tools import read_persona

# ----- Optional Langfuse decorator (no-op if not installed/configured) -----
try:
    from langfuse.decorators import observe  # type: ignore
except Exception:  # pragma: no cover - langfuse optional
    def observe(*_args, **_kwargs):  # type: ignore[no-redef]
        def deco(fn):
            return fn
        return deco

logger = logging.getLogger(__name__)


# ----- request / response schemas -----
class HistoryMessage(BaseModel):
    from_: str = Field(alias="from")
    text: str

    model_config = {"populate_by_name": True}


class ProcessRequest(BaseModel):
    text: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    user_id: str = "default_user"
    stranger_id: str | None = None


class ProcessResponse(BaseModel):
    behavior_tags: list[str]
    intent_tags: list[str]
    intent_confidence: dict[str, float]
    route: str
    scenario_match: dict[str, Any] | None
    evidence_chain: list[dict[str, Any]]
    reply: str | None
    reply_template_id: str | None
    rag_recall: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    rationale: dict[str, str]


@asynccontextmanager
async def _lifespan(app: FastAPI):
    s = get_settings()
    logging.basicConfig(level=s.log_level)
    logger.info("DM Defense Agent backend up — chroma=%s", s.chroma_dir)
    yield


app = FastAPI(title="DM Defense Agent", version="0.1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process_message", response_model=ProcessResponse)
@observe()  # type: ignore[misc]
async def process_message(req: ProcessRequest) -> ProcessResponse:
    if not req.text:
        raise HTTPException(status_code=400, detail="empty text")

    state = empty_state()
    state["messages"] = req.history
    state["current_msg"] = req.text
    state["user_id"] = req.user_id

    agent = get_agent()
    final = await agent.ainvoke(state)

    return ProcessResponse(
        behavior_tags=final.get("behavior_tags", []),
        intent_tags=final.get("intent_tags", []),
        intent_confidence=final.get("intent_confidence", {}),
        route=final.get("route", "human"),
        scenario_match=final.get("scenario_match"),
        evidence_chain=final.get("evidence_chain", []),
        reply=final.get("reply"),
        reply_template_id=final.get("reply_template_id"),
        rag_recall=final.get("rag_recall", []),
        tool_calls=final.get("tool_calls", []),
        rationale=final.get("rationale", {}),
    )


@app.get("/strangers")
async def list_strangers() -> list[dict[str, Any]]:
    s = get_settings()
    p = Path(s.stranger_scripts_path)
    if not p.exists():
        raise HTTPException(status_code=500, detail=f"stranger scripts missing: {p}")
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


@app.get("/persona")
async def persona(user_id: str = "default_user") -> dict[str, Any]:
    try:
        return read_persona(user_id=user_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


def _run() -> None:  # pragma: no cover - manual entry only
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=s.backend_host,
        port=s.backend_port,
        reload=bool(int(os.getenv("RELOAD", "0"))),
    )


if __name__ == "__main__":
    _run()
