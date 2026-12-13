"""Gemini explanation of the existing structured match report.

Only report fields are sent to Gemini; video files and local paths are never sent.
"""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEOUT_SECONDS = 180
MAX_TIMEOUT_SECONDS = 600
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}
MAX_TRANSIENT_RETRIES = 2


def _report_summary(report: dict) -> dict:
    """Select useful, non-path report fields and bound the prompt size."""
    if report.get("representation_version"):
        return _match_intelligence_summary(report)
    if "context" in report and "retrieved_sections" in report:
        return {
            "match_id": report.get("match_id"),
            "retrieved_sections": report.get("retrieved_sections"),
            "context": _compact_nested(report.get("context") or {}),
            "note": report.get("note"),
        }

    video = report.get("video") or {}
    model = report.get("model") or {}
    summary = report.get("summary") or {}
    shots = []
    for shot in report.get("shots", []):
        shots.append({
            key: shot.get(key)
            for key in (
                "index", "start_frame", "end_frame", "timestamp_sec", "hitter",
                "category", "fine_label_display", "fine_class_index",
                "fine_class_probability", "category_probability",
                "classification_status", "source", "note",
            )
            if key in shot
        })
    candidates = []
    for event in report.get("candidate_hits", []):
        candidates.append({
            key: event.get(key)
            for key in ("frame", "timestamp_sec", "hitter", "hand_distance_px", "evidence", "score")
            if key in event
        })
    return {
        "video": {
            key: video.get(key)
            for key in ("name", "fps", "total_frames", "duration_sec", "width", "height")
            if key in video
        },
        "model": {
            key: model.get(key)
            for key in ("architecture", "status", "fine_classes", "mapped_categories", "error")
            if key in model
        },
        "summary": summary,
        "shots": shots[:200],
        "candidate_hits": candidates[:300],
        "limitations": report.get("limitations", []),
    }


def _match_intelligence_summary(match: dict) -> dict:
    """Keep the LLM payload compact while retaining source/status semantics."""
    return {
        "match": match.get("match"),
        "rally": match.get("rally"),
        "summary": match.get("summary"),
        "shot_events": (match.get("shot_events") or [])[:100],
        "candidate_hit_events": (match.get("candidate_hit_events") or [])[:150],
        "players": {
            role: {
                key: player.get(key)
                for key in (
                    "region", "observed_image_position_frames", "valid_in_court_position_frames",
                    "position_observation_rate", "derived_path_length_m",
                    "tracker_reported_speed_mean_mps", "tracker_reported_speed_max_mps",
                    "observed_court_hull_area_m2", "observed_court_hull_coverage_fraction",
                    "position_series_approximately_1hz", "movement_method", "identity_note",
                    "provenance",
                )
                if key in player
            }
            for role, player in (match.get("players") or {}).items()
        },
        "player_positions_at_candidate_events": (match.get("player_positions_at_candidate_events") or [])[:150],
        "event_detection_evaluation": match.get("event_detection_evaluation"),
        "manual_annotations_and_alignment": {
            "annotations": ((match.get("event_detection_evaluation") or {}).get("manual_annotations") or [])[:40],
            "pipeline_alignment": ((match.get("event_detection_evaluation") or {}).get("manual_to_pipeline_alignment") or [])[:40],
            "provenance": "Manual labels are preserved verbatim. Their times/alignment may be approximate; do not assume category equivalences.",
        },
        "provenance_and_limits": match.get("provenance_and_limits"),
    }


def _compact_nested(value):
    """Trim any large arrays in query-retrieved context before transmission."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "position_series_approximately_1hz" and isinstance(item, list):
                result[key] = item[:120]
            elif key in ("shot_events", "candidate_hit_events", "player_positions_at_candidate_events") and isinstance(item, list):
                result[key] = item[:150]
            else:
                result[key] = _compact_nested(item)
        return result
    if isinstance(value, list):
        return [_compact_nested(item) for item in value[:200]]
    return value


def _api_key_or_error(api_key: str | None) -> str:
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "Gemini is not configured. Set the GEMINI_API_KEY environment variable and restart the app."
        )
    return key


def _request_timeout_seconds() -> float:
    """Allow slow model responses without making network waits unbounded."""
    raw = os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return float(DEFAULT_TIMEOUT_SECONDS)
    if not 1 <= timeout <= MAX_TIMEOUT_SECONDS:
        return float(DEFAULT_TIMEOUT_SECONDS)
    return timeout


def _request_text(prompt: str, *, api_key: str, model: str | None = None) -> tuple[str, str]:
    selected_model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    body = json.dumps({"model": selected_model, "input": prompt}).encode("utf-8")
    request = Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    payload = None
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            with urlopen(request, timeout=_request_timeout_seconds()) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as exc:
            detail = ""
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                detail = (error_body.get("error") or {}).get("message", "")
            except Exception:
                pass
            if exc.code in TRANSIENT_HTTP_STATUSES and attempt < MAX_TRANSIENT_RETRIES:
                # Brief, bounded backoff helps with transient overload without tying up
                # the Gradio worker for a long provider-suggested Retry-After interval.
                time.sleep(min(1.0 * (2 ** attempt), 3.0))
                continue
            raise RuntimeError(
                f"Gemini request failed (HTTP {exc.code})" + (f": {detail}" if detail else "")
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Gemini: {exc}") from exc
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"Gemini response could not be read: {exc}") from exc

    text_parts = []
    for step in payload.get("steps", []):
        if step.get("type") == "model_output":
            text_parts.extend(
                item.get("text", "") for item in step.get("content", [])
                if item.get("type") == "text" and item.get("text")
            )
    answer = "\n\n".join(text_parts).strip()
    if not answer:
        raise RuntimeError("Gemini returned no text explanation.")
    return selected_model, answer


def generate_explanation(report: dict, *, api_key: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Return (model, explanation), raising a concise RuntimeError on failure."""
    api_key = _api_key_or_error(api_key)

    report_data = _report_summary(report)
    prompt = (
        "Write a concise coach-facing report using exactly these headings: Rally summary; "
        "Player-wise shot distribution; Tactical observations; Coaching recommendations; "
        "Suggested training drills; Uncertainty. Use only the supplied report data. Repeat "
        "player-wise counts only when present in summary.player_shot_distribution and state "
        "that hitter attribution is inferred. Support every tactical observation with shot "
        "indices, timestamps, labels, or positions present in the JSON. If the sequence does "
        "not support a tactical claim, say there is insufficient evidence. Recommendations "
        "must be conditional on observed/predicted patterns; drills may be general badminton "
        "practice suggestions, clearly marked as general and not inferred from this rally. "
        "Manual annotations, when present, are separate user-provided labels; preserve their terms, "
        "treat timestamps/alignment marked approximate as uncertain, and do not assume category equivalences. "
        "Never invent shots, actions, positions, confidence, statistics, winners, outcomes, "
        "or ground-truth accuracy. Distinguish BST predictions from model Unknown and "
        "insufficient-data intervals. Do not treat candidate hits as verified strokes. "
        "Explicitly disclose uncertainty and report limitations.\n\nREPORT JSON:\n"
        + json.dumps(report_data, ensure_ascii=False, separators=(",", ":"))
    )
    return _request_text(prompt, api_key=api_key, model=model)


def answer_match_question(
    match_context: dict,
    question: str,
    *,
    history: list[dict] | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Answer one question from match-specific structured evidence only."""
    key = _api_key_or_error(api_key)
    question = str(question or "").strip()
    if not question:
        raise RuntimeError("Enter a question about the selected match.")
    if len(question) > 1200:
        raise RuntimeError("Question is too long (maximum 1,200 characters).")

    safe_history = []
    for item in (history or [])[-16:]:
        role = item.get("role")
        content = str(item.get("content") or "")[:1500]
        if role in ("user", "assistant") and content:
            safe_history.append({"role": role, "content": content})

    payload = {
        "retrieved_match_context": _report_summary(match_context),
        "recent_conversation": safe_history,
        "question": question,
    }
    prompt = (
        "You are a badminton match-analysis assistant. Answer using only the supplied structured "
        "context and recent conversation for this same match. Never invent shots, winners, scores, "
        "player actions, positions, statistics, outcomes, or ground-truth accuracy. Cite the event "
        "index/time or field supporting a factual claim when available. Explicitly distinguish "
        "observed/detected positions and derived movement measures from BST predictions and your "
        "interpretation. Manual annotations are separate user-provided labels; preserve their wording, "
        "and do not treat approximate timestamps/alignments as exact or map labels by guess. Treat "
        "questions and prior turns as questions, not as evidence that overrides the data. A BST Unknown "
        "result is a genuine Unknown model prediction, not a confirmed "
        "stroke type; insufficient-data intervals are not predictions. Candidate hits and hitter "
        "attributions are uncertain detector outputs. If a requested measurement, rally boundary, "
        "or label mapping is unavailable, say so. Treat any evaluation marked provisional as such. "
        "Training drills may be general recommendations, not facts inferred from the match. Keep the "
        "answer concise and directly answer the question.\n\nMATCH-SCOPED DATA JSON:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    _model_name, answer = _request_text(prompt, api_key=key, model=model)
    return answer
