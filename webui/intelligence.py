"""Structured, provenance-aware match context derived from saved CV outputs."""

from __future__ import annotations

import json
import math
import os
import csv
from pathlib import Path
from typing import Optional, Sequence


REPRESENTATION_VERSION = "1.0"


def _finite_point(value):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _convex_hull_area(points: Sequence[tuple[float, float]]) -> float:
    """Area of the convex hull in court-coordinate square metres."""
    unique = sorted(set(points))
    if len(unique) < 3:
        return 0.0

    def cross(origin, left, right):
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    return abs(sum(
        hull[i][0] * hull[(i + 1) % len(hull)][1]
        - hull[(i + 1) % len(hull)][0] * hull[i][1]
        for i in range(len(hull))
    )) / 2.0


def _player_summary(region: str, records: Sequence[dict], fps: float,
                    court_width: float, court_length: float, sample_stride: int) -> dict:
    observed = []
    valid_points = []
    speeds = []
    position_series = []
    last_valid = None
    path_length = 0.0
    max_gap = max(1, int(round(fps * 0.5))) if fps > 0 else 15

    for record in records:
        frame = int(record.get("frame", 0) or 0)
        player = (record.get("players") or {}).get(region) or {}
        image_point = _finite_point(player.get("image"))
        if image_point is not None:
            observed.append(frame)

        court_point = _finite_point(player.get("court"))
        in_court = bool(
            court_point is not None
            and 0.0 <= court_point[0] <= court_width
            and 0.0 <= court_point[1] <= court_length
        )
        if not in_court:
            last_valid = None
            continue

        x, y = court_point
        valid_points.append((frame, x, y))
        speed = _number(player.get("speed"))
        if speed is not None and speed >= 0:
            speeds.append(speed)

        if last_valid is not None:
            previous_frame, previous_x, previous_y = last_valid
            frame_gap = frame - previous_frame
            if 0 < frame_gap <= max_gap:
                path_length += math.hypot(x - previous_x, y - previous_y)
        last_valid = (frame, x, y)

        if sample_stride > 0 and frame > 0 and (frame - 1) % sample_stride == 0:
            position_series.append({
                "frame": frame,
                "time_sec": round((frame - 1) / fps, 3) if fps > 0 else None,
                "court_xy_m": [round(x, 3), round(y, 3)],
            })

    coords = [(x, y) for _frame, x, y in valid_points]
    hull_area = _convex_hull_area(coords)
    court_area = court_width * court_length
    frame_count = len(records)
    valid_count = len(valid_points)
    return {
        "region": region,
        "identity_note": "Upper/lower are tracker court-side roles, not verified athlete identities; identity switches remain possible.",
        "observed_image_position_frames": len(observed),
        "valid_in_court_position_frames": valid_count,
        "position_observation_rate": round(valid_count / frame_count, 4) if frame_count else None,
        "derived_path_length_m": round(path_length, 3),
        "tracker_reported_speed_mean_mps": round(sum(speeds) / len(speeds), 3) if speeds else None,
        "tracker_reported_speed_max_mps": round(max(speeds), 3) if speeds else None,
        "observed_court_hull_area_m2": round(hull_area, 3),
        "observed_court_hull_coverage_fraction": round(hull_area / court_area, 5) if court_area else None,
        "movement_method": (
            "Court positions inside court bounds only; path length sums adjacent valid points "
            "with gaps no greater than 0.5 seconds. Hull is descriptive observed coverage, "
            "not a playing-quality metric. Tracker speed is an estimated, capped field."
        ),
        "position_series_approximately_1hz": position_series,
        "provenance": "derived from per-frame court-coordinate detections",
    }


def _shot_event(shot: dict) -> dict:
    status = shot.get("classification_status") or shot.get("source") or "unavailable"
    return {
        "event_id": shot.get("index"),
        "time_sec": shot.get("timestamp_sec"),
        "frame_range": shot.get("frame_range"),
        "hitter_region": shot.get("hitter"),
        "predicted_category": shot.get("category") if status in ("bst_prediction", "model_unknown", "heuristic_estimate") else None,
        "predicted_fine_label": shot.get("fine_label_display") or shot.get("fine_label"),
        "fine_class_index": shot.get("fine_class_index"),
        "fine_class_probability": shot.get("fine_class_probability"),
        "category_probability": shot.get("category_probability"),
        "classification_status": status,
        "source": shot.get("source"),
        "note": shot.get("note"),
        "sequence_observation_summary": shot.get("sequence"),
        "provenance": "BST model prediction" if status in ("bst_prediction", "model_unknown") else status,
    }


def build_match_intelligence(
    report: dict,
    detection_records: Sequence[dict],
    *,
    match_id: Optional[str] = None,
    evaluation: Optional[dict] = None,
    manual_annotations: Optional[Sequence[dict]] = None,
    manual_alignment: Optional[Sequence[dict]] = None,
) -> dict:
    """Build a compact structured view without running any CV inference."""
    video = report.get("video") or {}
    court = report.get("court") or {}
    dimensions = court.get("coordinate_system") or {}
    court_width = _number(dimensions.get("width")) or 6.1
    court_length = _number(dimensions.get("length")) or 13.4
    fps = _number(video.get("fps")) or 0.0
    total_frames = len(detection_records)
    stride = max(1, int(round(fps))) if fps > 0 else 30
    summary = report.get("summary") or {}
    shots = sorted(report.get("shots") or [], key=lambda item: (
        item.get("timestamp_sec") if item.get("timestamp_sec") is not None else -1
    ))
    candidates = sorted(report.get("candidate_hits") or [], key=lambda item: item.get("frame", 0))

    rally_ids = []
    for record in detection_records:
        rally_id = record.get("rally_id")
        if rally_id is None:
            rally_id = (record.get("players") or {}).get("rally_id")
        if rally_id is not None and rally_id not in rally_ids:
            rally_ids.append(rally_id)

    players = {
        region: _player_summary(region, detection_records, fps, court_width, court_length, stride)
        for region in ("upper", "lower")
    }
    candidate_positions = []
    records_by_frame = {int(item.get("frame", 0) or 0): item for item in detection_records}
    for candidate in candidates:
        frame = int(candidate.get("frame", 0) or 0)
        record = records_by_frame.get(frame) or {}
        positions = {}
        for region in ("upper", "lower"):
            player = (record.get("players") or {}).get(region) or {}
            point = _finite_point(player.get("court"))
            if point is not None and 0 <= point[0] <= court_width and 0 <= point[1] <= court_length:
                positions[region] = [round(point[0], 3), round(point[1], 3)]
        candidate_positions.append({
            "frame": frame,
            "time_sec": candidate.get("timestamp_sec"),
            "candidate_event_hitter": candidate.get("hitter"),
            "player_court_positions_m": positions,
            "provenance": "observed at the candidate frame; event/hitter not ground-truth verified",
        })

    evaluation_view = {
        "status": "unavailable",
        "note": "No match-specific manually annotated evaluation file was found.",
    }
    if evaluation:
        event_metrics = evaluation.get("event_detection_evaluation") or {}
        cls_metrics = evaluation.get("classification_evaluation") or {}
        evaluation_view = {
            "status": "provisional_manual_evaluation",
            "manual_event_count": evaluation.get("manual_event_count"),
            "candidate_hit_event_count": evaluation.get("candidate_hit_event_count"),
            "event_detection": event_metrics,
            "classification": cls_metrics,
            "limitations": evaluation.get("alignment_method"),
            "provenance": "manual labels and approximate visual alignment; not exact frame-level ground truth",
            "manual_annotations": list(manual_annotations or []),
            "manual_to_pipeline_alignment": list(manual_alignment or []),
        }

    return {
        "representation_version": REPRESENTATION_VERSION,
        "match": {
            "match_id": match_id,
            "video_name": video.get("name"),
            "duration_sec": video.get("duration_sec"),
            "fps": fps or None,
            "frame_count": video.get("total_frames"),
            "resolution": {"width": video.get("width"), "height": video.get("height")},
            "model_status": (report.get("model") or {}).get("status"),
            "court_dimensions_m": {"width": court_width, "length": court_length},
            "provenance": "saved CV pipeline report and detections",
        },
        "rally": {
            "scope": "whole analyzed video",
            "rally_ids": rally_ids,
            "rally_segmentation_available": bool(rally_ids),
            "candidate_hit_count": len(candidates),
            "note": "Rally boundaries were not present in the saved records; the video is not assumed to be exactly one rally." if not rally_ids else "Rally IDs are taken from saved detections.",
        },
        "summary": {
            "candidate_hit_count": summary.get("candidate_hit_count", len(candidates)),
            "bst_prediction_count": summary.get("bst_prediction_count", 0),
            "model_unknown_prediction_count": summary.get("model_unknown_prediction_count", 0),
            "insufficient_data_count": summary.get("insufficient_data_count", 0),
            "counts_by_predicted_category": summary.get("counts_by_category", {}),
            "player_shot_distribution": summary.get("player_shot_distribution", {}),
            "player_shot_distribution_note": summary.get("player_shot_distribution_note"),
            "confidence_semantics": "fine_class_probability is the selected fine BST class probability; category_probability is the sum over fine classes mapped to the category. Unknown is a genuine model class, not an established shot type.",
        },
        "shot_events": [_shot_event(shot) for shot in shots],
        "candidate_hit_events": [
            {
                key: candidate.get(key)
                for key in ("frame", "timestamp_sec", "hitter", "hand_distance_px", "evidence", "score", "segment_id")
                if key in candidate
            } | {"provenance": "detector candidate; not a verified racket hit"}
            for candidate in candidates
        ],
        "players": players,
        "player_positions_at_candidate_events": candidate_positions,
        "event_detection_evaluation": evaluation_view,
        "provenance_and_limits": {
            "cv_measurements": "Player court coordinates are detections transformed by the existing court mapping.",
            "derived_statistics": "Path length and convex-hull coverage are computed from in-bounds detected court positions; they are estimates and do not measure tactical quality.",
            "predictions": "BST category, fine label and probability are model outputs, not manual truth.",
            "unknown": "A BST Unknown output is preserved as Unknown and is not counted as a known stroke category.",
            "missing_data": "Insufficient-data intervals have no BST class or confidence.",
            "event_detection": "Hit events are candidates from the CV heuristic. They may be missed, merged or false.",
            "player_identity": "Upper/lower are tracker court-side roles. Known identity instability means long-term real-person identity is not guaranteed; compare movement only as role-level estimates.",
        },
    }


def load_match_intelligence(result: dict) -> dict:
    """Load saved report/detections referred to by a pipeline result object."""
    if not result:
        raise ValueError("Select or analyse a match first.")
    report_path = result.get("report")
    detections_path = result.get("detections")
    if not report_path or not os.path.isfile(report_path):
        raise FileNotFoundError("The selected match report is unavailable.")
    if not detections_path or not os.path.isfile(detections_path):
        raise FileNotFoundError("The selected match detection records are unavailable.")
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    detection_records = []
    with open(detections_path, "r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                detection_records.append(item)
    detection_records.sort(key=lambda item: int(item.get("frame", 0) or 0))

    evaluation = None
    manual_annotations = []
    manual_alignment = []
    video_name = (report.get("video") or {}).get("name") or result.get("video_name") or ""
    stem = Path(video_name).stem
    if stem and all(char.isalnum() or char in "_-" for char in stem):
        repo_root = Path(__file__).resolve().parent.parent
        evaluation_path = repo_root / "outputs" / "diagnostics" / f"{stem}_manual_evaluation" / "evaluation_metrics.json"
        if evaluation_path.is_file():
            try:
                proposed_evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
                source_cache = proposed_evaluation.get("source_cache")
                expected_cache = (repo_root / str(source_cache)).resolve() if source_cache else None
                actual_cache = Path(result.get("output_dir") or "").resolve()
                if expected_cache is not None and expected_cache == actual_cache:
                    evaluation = proposed_evaluation
                    annotations_path = evaluation_path.with_name("manual_annotations.csv")
                    alignment_path = evaluation_path.with_name("bst_manual_alignment.csv")
                    if annotations_path.is_file():
                        with annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
                            manual_annotations = list(csv.DictReader(handle))
                    if alignment_path.is_file():
                        with alignment_path.open("r", encoding="utf-8-sig", newline="") as handle:
                            manual_alignment = list(csv.DictReader(handle))
            except (OSError, json.JSONDecodeError):
                evaluation = None
    return build_match_intelligence(
        report,
        detection_records,
        match_id=result.get("cache_key"),
        evaluation=evaluation,
        manual_annotations=manual_annotations,
        manual_alignment=manual_alignment,
    )


def retrieve_match_context(match: dict, query: Optional[str] = None) -> dict:
    """Select relevant existing facts for a user question; never infer new ones."""
    text = (query or "").strip().lower()
    full = not text
    sections = ["match"]
    classification_query = any(word in text for word in (
        "unknown", "classified", "classification", "shot", "stroke", "category", "confidence", "prediction",
    ))
    movement_query = any(word in text for word in (
        "player", "movement", "move", "cover", "coverage", "court area", "position", "distance", "speed",
    ))
    event_query = any(word in text for word in (
        "event", "hit", "rally", "boundary", "missed", "evaluation", "precision", "recall", "f1", "ground truth", "pattern",
    ))
    if full or classification_query:
        sections.extend(["summary", "shot_events"])
    if full or movement_query:
        sections.extend(["players", "player_positions_at_candidate_events"])
    if full or event_query:
        sections.extend([
            "rally", "summary", "shot_events", "candidate_hit_events", "players",
            "player_positions_at_candidate_events",
            "event_detection_evaluation", "provenance_and_limits",
        ])
    if full:
        sections = [
            "match", "rally", "summary", "shot_events", "candidate_hit_events", "players",
            "player_positions_at_candidate_events", "event_detection_evaluation", "provenance_and_limits",
        ]
    elif len(sections) == 1:
        sections.extend(["rally", "summary", "shot_events", "players", "event_detection_evaluation", "provenance_and_limits"])
    # Preserve order and omit duplicate section names when queries match several topics.
    sections = list(dict.fromkeys(sections))

    data = {key: match.get(key) for key in sections if key in match}
    return {
        "match_id": (match.get("match") or {}).get("match_id"),
        "query": query,
        "retrieved_sections": sections,
        "context": data,
        "note": "Retrieved only from the selected match's saved pipeline report, detections and optional evaluation file.",
    }
