"""Match-scoped HTTP API mounted on the existing Gradio/FastAPI server."""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from webui import gemini, intelligence, pipeline


router = APIRouter(prefix="/api", tags=["match intelligence"])
_MATCH_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_SESSION_LIMIT = 256
_MAX_TURNS = 8
_sessions: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
_session_lock = threading.Lock()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1200)
    conversation_id: Optional[str] = Field(default=None, max_length=120)


class ExplanationRequest(BaseModel):
    focus: Optional[str] = Field(default=None, max_length=500)


def _load_match(match_id: str) -> tuple[dict, dict]:
    if not _MATCH_ID_RE.fullmatch(match_id):
        raise HTTPException(status_code=404, detail="Match not found.")
    cache_root = Path(pipeline.CACHE_DIR).resolve()
    cache_dir = (cache_root / match_id).resolve()
    if cache_dir.parent != cache_root:
        raise HTTPException(status_code=404, detail="Match not found.")
    result_path = cache_dir / "result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="Match analysis is unavailable.")
    try:
        import json
        result = json.loads(result_path.read_text(encoding="utf-8"))
        structured = intelligence.load_match_intelligence(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read match outputs: {exc}") from exc
    return result, structured


def _get_history(match_id: str, conversation_id: str) -> list[dict]:
    key = (match_id, conversation_id)
    with _session_lock:
        history = list(_sessions.get(key, []))
        if key in _sessions:
            _sessions.move_to_end(key)
        return history


def _save_history(match_id: str, conversation_id: str, history: list[dict]):
    key = (match_id, conversation_id)
    with _session_lock:
        _sessions[key] = history[-(_MAX_TURNS * 2):]
        _sessions.move_to_end(key)
        while len(_sessions) > _SESSION_LIMIT:
            _sessions.popitem(last=False)


@router.get("/matches/{match_id}/analysis")
def get_match_analysis(match_id: str):
    """Return structured match facts, provenance and uncertainty."""
    _result, structured = _load_match(match_id)
    return structured


@router.get("/matches/{match_id}/context")
def get_match_context(match_id: str, query: Optional[str] = Query(default=None, max_length=500)):
    """Retrieve only the match-specific context relevant to a query."""
    _result, structured = _load_match(match_id)
    return intelligence.retrieve_match_context(structured, query)


@router.post("/matches/{match_id}/analysis/explanation")
def generate_match_explanation(match_id: str, request: ExplanationRequest):
    """Generate a coach-facing summary using the structured saved analysis."""
    _result, structured = _load_match(match_id)
    prompt_context = structured
    if request.focus:
        prompt_context = intelligence.retrieve_match_context(structured, request.focus)
    try:
        model, explanation = gemini.generate_explanation(prompt_context)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"match_id": match_id, "model": model, "explanation": explanation}


@router.post("/matches/{match_id}/chat")
def ask_match_question(match_id: str, request: ChatRequest):
    """Ask a question with short-lived conversation context scoped to this match."""
    _result, structured = _load_match(match_id)
    conversation_id = request.conversation_id or uuid.uuid4().hex
    history = _get_history(match_id, conversation_id)
    retrieved = intelligence.retrieve_match_context(structured, request.question)
    try:
        answer = gemini.answer_match_question(
            retrieved,
            request.question,
            history=list(history),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    history.extend([
        {"role": "user", "content": request.question.strip()},
        {"role": "assistant", "content": answer},
    ])
    _save_history(match_id, conversation_id, history)
    return {
        "match_id": match_id,
        "conversation_id": conversation_id,
        "answer": answer,
        "context_sections": retrieved["retrieved_sections"],
    }


def attach_match_api(app: FastAPI):
    """Attach routes to Gradio's existing FastAPI app; safe to call once."""
    if getattr(app, "_badminton_match_api_attached", False):
        return app
    app.include_router(router)
    app._badminton_match_api_attached = True
    return app
