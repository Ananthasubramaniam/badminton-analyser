"""Candidate hit detection, BST classification and report generation."""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .classifier import StrokeClassifier, StrokePrediction
from .features import (
    FINE_CLASS_DISPLAY_NAMES,
    OTHER_CATEGORY,
    SHOT_CATEGORIES,
    UNKNOWN_CATEGORY,
    StrokeFeatureBuilder,
)


@dataclass
class HitEvent:
    frame: int
    time_sec: float
    hitter: Optional[str]
    hand_distance: Optional[float]
    evidence: str
    score: float
    segment_id: int = 0


@dataclass
class Shot:
    index: int
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    hitter: Optional[str]
    category: str
    fine_label: Optional[str]
    confidence: Optional[float]
    category_confidence: Optional[float]
    probabilities: Optional[Dict[str, float]]
    source: str
    note: Optional[str] = None
    meta: Optional[Dict[str, object]] = None
    fine_index: Optional[int] = None
    fine_label_display: Optional[str] = None
    fine_probabilities: Optional[Dict[str, float]] = None

    def as_dict(self) -> dict:
        if self.source == "bst":
            classification_status = (
                "model_unknown" if self.fine_index == 34 else "bst_prediction"
            )
        elif self.source == "insufficient_data":
            classification_status = "insufficient_data"
        elif self.source == "unavailable":
            classification_status = "classifier_unavailable"
        elif self.source == "experimental_heuristic":
            classification_status = "heuristic_estimate"
        else:
            classification_status = self.source
        return {
            "index": self.index,
            "timestamp_sec": round(float(self.start_time_sec), 3),
            "time_range_sec": [
                round(float(self.start_time_sec), 3),
                round(float(self.end_time_sec), 3),
            ],
            "frame_range": [self.start_frame, self.end_frame],
            "hitter": self.hitter,
            "category": self.category,
            "fine_label": self.fine_label,
            "fine_label_display": self.fine_label_display,
            "fine_class_index": self.fine_index,
            "classification_status": classification_status,
            "fine_class_probability": (
                round(float(self.confidence), 6) if self.confidence is not None else None
            ),
            "category_probability": (
                round(float(self.category_confidence), 6)
                if self.category_confidence is not None
                else None
            ),
            # Compatibility alias: this has always been the fine-class softmax
            # probability, not the aggregated category probability.
            "model_confidence": (
                round(float(self.confidence), 6) if self.confidence is not None else None
            ),
            "category_confidence": (
                round(float(self.category_confidence), 6)
                if self.category_confidence is not None
                else None
            ),
            "probabilities": self.probabilities,
            "fine_class_probabilities": self.fine_probabilities,
            "source": self.source,
            "note": self.note,
            "sequence": self.meta,
        }


def load_detections(path: str) -> List[dict]:
    records: List[dict] = []
    if not path or not os.path.isfile(path):
        return records
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    records.sort(key=lambda item: int(item.get("frame", 0)))
    return records


def _point(value) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    try:
        point = np.asarray(value, dtype=np.float32).reshape(2)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(point)):
        return None
    return float(point[0]), float(point[1])


def _hands_for_record(record: dict) -> Dict[str, Dict[str, Tuple[float, float]]]:
    hands: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for region in ("upper", "lower"):
        player = (record.get("players") or {}).get(region) or {}
        region_hands = {}
        pose = player.get("pose") or {}
        scores = pose.get("scores")
        for side in ("left", "right"):
            if scores is not None:
                try:
                    score_index = 9 if side == "left" else 10
                    if len(scores) > score_index and float(scores[score_index]) < 0.25:
                        continue
                except (TypeError, ValueError):
                    pass
            point = _point((player.get("hands") or {}).get(side))
            if point is not None and point[0] > 0 and point[1] > 0:
                region_hands[side] = point
        if region_hands:
            hands[region] = region_hands
    return hands


def _nearest_hand_distance(point: Tuple[float, float], hands: Dict) -> Tuple[float, Optional[str]]:
    best = float("inf")
    best_region = None
    for region, region_hands in hands.items():
        for hand_point in region_hands.values():
            distance = math.hypot(point[0] - hand_point[0], point[1] - hand_point[1])
            if distance < best:
                best = distance
                best_region = region
    return best, best_region


def _max_observation_gap(fps: float) -> int:
    """Largest shuttle gap allowed inside one continuous event/shot segment."""
    return max(2, int(round(fps * 0.08)))


def _frame_time_sec(frame: int, fps: float) -> float:
    """Convert the pipeline's one-based frame number to zero-based time."""
    return max(0.0, (int(frame) - 1) / float(fps))


def _median_vertical_velocity(samples: Sequence[Tuple[int, Tuple[float, float]]]) -> float:
    if len(samples) < 2:
        return 0.0
    velocities = []
    for (frame_a, point_a), (frame_b, point_b) in zip(samples, samples[1:]):
        delta = frame_b - frame_a
        if delta > 0:
            velocities.append((point_b[1] - point_a[1]) / delta)
    return float(np.median(velocities)) if velocities else 0.0


def detect_hit_events(
    records: Sequence[dict],
    fps: float,
    width: int,
    height: int,
) -> List[HitEvent]:
    """Detect candidate hits from shuttle direction reversals and hand proximity."""
    if fps <= 0 or not records:
        return []

    observed = {}
    for record in records:
        shuttle = record.get("shuttlecock") or {}
        point = _point(shuttle.get("image"))
        if point is not None and (shuttle.get("accepted", True)):
            observed[int(record.get("frame", 0))] = {
                "point": point,
                "hands": _hands_for_record(record),
            }
    if len(observed) < 5:
        return []

    frames = sorted(observed)
    diagonal = math.hypot(width, height)
    hand_threshold = 0.10 * diagonal
    min_velocity = max(1.2, diagonal * 0.0025)
    lookback = max(3, int(round(fps * 0.16)))
    lookahead = max(3, int(round(fps * 0.20)))
    max_gap = _max_observation_gap(fps)

    candidates: Dict[int, HitEvent] = {}
    segments: List[List[int]] = []
    for frame in frames:
        if not segments or frame - segments[-1][-1] > max_gap:
            segments.append([frame])
        else:
            segments[-1].append(frame)

    for segment_id, segment_frames in enumerate(segments):
        for position, frame in enumerate(segment_frames):
            before_frames = [f for f in segment_frames[:position] if frame - f <= lookback]
            after_frames = [f for f in segment_frames[position + 1:] if f - frame <= lookahead]
            if len(before_frames) < 2 or len(after_frames) < 2:
                continue
            before_mean = _median_vertical_velocity(
                [(f, observed[f]["point"]) for f in before_frames]
            )
            after_mean = _median_vertical_velocity(
                [(f, observed[f]["point"]) for f in after_frames]
            )
            if before_mean * after_mean >= 0:
                continue
            if min(abs(before_mean), abs(after_mean)) < min_velocity:
                continue

            point = observed[frame]["point"]
            hand_distance, nearest_region = _nearest_hand_distance(point, observed[frame]["hands"])
            hitter = nearest_region if hand_distance <= hand_threshold else None
            proximity = 1.0 if hand_distance <= hand_threshold else max(
                0.0, 1.0 - hand_distance / (2 * hand_threshold)
            )
            speed_score = min(abs(before_mean), abs(after_mean)) / max(min_velocity, 1.0)
            score = float(min(3.0, speed_score) * (0.55 + 0.45 * proximity))
            candidates[frame] = HitEvent(
                frame=frame,
                time_sec=_frame_time_sec(frame, fps),
                hitter=hitter,
                hand_distance=hand_distance if math.isfinite(hand_distance) else None,
                evidence="shuttle_direction_reversal",
                score=score,
                segment_id=segment_id,
            )

    # Hand-proximity minima are a secondary signal.  They are only promoted to
    # candidates when trajectory reversals did not find enough hit points.
    if len(candidates) < 2:
        hand_scores = []
        for segment_id, segment_frames in enumerate(segments):
            for position, frame in enumerate(segment_frames):
                point = observed[frame]["point"]
                distance, hitter = _nearest_hand_distance(point, observed[frame]["hands"])
                if not math.isfinite(distance) or distance > hand_threshold:
                    continue
                neighbors = segment_frames[max(0, position - 3):position] + segment_frames[position + 1:position + 4]
                if not neighbors:
                    continue
                if distance > min(
                    _nearest_hand_distance(observed[other]["point"], observed[other]["hands"])[0]
                    for other in neighbors
                ):
                    continue
                hand_scores.append((frame, distance, hitter, segment_id))

        for frame, distance, hitter, segment_id in hand_scores:
            if frame in candidates:
                continue
            candidates[frame] = HitEvent(
                frame=frame,
                time_sec=_frame_time_sec(frame, fps),
                hitter=hitter,
                hand_distance=distance,
                evidence="hand_proximity",
                score=float(max(0.1, 1.0 - distance / hand_threshold)),
                segment_id=segment_id,
            )

    # Cluster nearby detections; keep the strongest evidence in each cluster.
    min_gap = max(6, int(round(fps * 0.22)))
    events: List[HitEvent] = []
    for frame in sorted(candidates):
        event = candidates[frame]
        if (events and event.segment_id == events[-1].segment_id
                and frame - events[-1].frame < min_gap):
            if event.score > events[-1].score:
                events[-1] = event
            continue
        events.append(event)
    return events


def estimate_category_heuristic(
    records: Sequence[dict],
    start_frame: int,
    end_frame: int,
    fps: float,
    width: int,
    height: int,
) -> str:
    """Experimental trajectory-based estimator used only when BST is unavailable.

    This is not a trained classifier and its output must be labelled
    ``experimental_heuristic`` in every report.
    """
    window = [
        record for record in records
        if start_frame <= int(record.get("frame", -1)) < end_frame
    ]
    points = []
    for record in window:
        point = _point((record.get("shuttlecock") or {}).get("image"))
        if point is not None:
            points.append(point)
    if len(points) < 4:
        return "Unknown"

    dy_values = [points[i + 1][1] - points[i][1] for i in range(len(points) - 1)]
    dx_values = [points[i + 1][0] - points[i][0] for i in range(len(points) - 1)]
    dy = float(np.mean(dy_values[: max(3, len(dy_values) // 3)]))
    dx = float(np.mean(dx_values[: max(3, len(dx_values) // 3)]))
    speed = math.hypot(dx, dy)

    first_record = window[0]
    player = (first_record.get("players") or {}).get("upper") or {}
    court_point = _point(player.get("court"))
    court_y = court_point[1] if court_point else 6.7

    near_net = 4.6 <= court_y <= 8.8
    if near_net:
        if speed < max(2.0, height * 0.004):
            return "Net shot"
        if dy < -max(2.0, height * 0.006):
            return "Lift"
        if speed > max(8.0, height * 0.014):
            return "Smash"
        return "Drive"

    if dy < -max(1.0, height * 0.002):
        return "Clear" if speed > max(6.0, height * 0.010) else "Lift"
    if dy > max(1.0, height * 0.002):
        return "Smash" if speed > max(8.0, height * 0.014) else "Drop"
    return "Drive"


def classify_shots(
    records: Sequence[dict],
    events: Sequence[HitEvent],
    metadata: dict,
    classifier: Optional[StrokeClassifier] = None,
    allow_heuristic_fallback: bool = True,
) -> Tuple[List[Shot], str, Optional[str]]:
    """Build intervals between hits and classify them."""
    video = metadata.get("video") or {}
    fps = float(video.get("fps") or 0.0)
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    court = metadata.get("court") or {}
    coord = court.get("coordinate_system") or {}
    court_width = float(coord.get("width") or 6.1)
    court_length = float(coord.get("length") or 13.4)

    builder = StrokeFeatureBuilder(
        width=width, height=height,
        court_width=court_width, court_length=court_length,
        seq_len=100,
    )

    min_frames = max(6, int(round(fps * 0.20)))
    max_frames = max(30, int(round(fps * 8.0)))
    max_observation_gap = _max_observation_gap(fps)
    observed_shuttle_frames = sorted(
        int(record.get("frame", -1))
        for record in records
        if (record.get("shuttlecock") or {}).get("image") is not None
        and (record.get("shuttlecock") or {}).get("accepted", True)
    )

    intervals = []
    skipped: Dict[int, str] = {}
    for index in range(len(events) - 1):
        start, end = events[index], events[index + 1]
        frame_gap = end.frame - start.frame
        if frame_gap < min_frames or frame_gap > max_frames:
            continue
        intervals.append((index, start, end))
        interval_frames = [
            frame for frame in observed_shuttle_frames if start.frame <= frame <= end.frame
        ]
        large_gaps = [
            right - left for left, right in zip(interval_frames, interval_frames[1:])
            if right - left > max_observation_gap
        ]
        if large_gaps:
            skipped[index] = (
                f"Shuttle observation gap of {max(large_gaps)} frames; "
                "BST interval omitted because the trajectory is discontinuous."
            )

    prepared = []
    for interval_index, start, end in intervals:
        if interval_index in skipped:
            continue
        try:
            features = builder.build(records, start.frame, end.frame + 1)
            prepared.append((interval_index, start, end, features))
        except Exception as exc:  # insufficient or malformed detection data
            skipped[interval_index] = str(exc)

    predictions: List[Optional[StrokePrediction]] = [None] * len(prepared)
    classifier_error: Optional[str] = None
    status = "bst_model" if classifier is not None else "experimental_heuristic"

    if classifier is not None and prepared:
        try:
            jnb = np.stack([item[3][0][0] for item in prepared])
            shuttle = np.stack([item[3][1][0] for item in prepared])
            lengths = np.stack([item[3][2] for item in prepared])
            predictions = list(classifier.predict_batch(jnb, shuttle, lengths))
        except Exception as exc:
            classifier_error = f"{type(exc).__name__}: {exc}"
            status = "experimental_heuristic" if allow_heuristic_fallback else "failed"
            predictions = [None] * len(prepared)

    shots: List[Shot] = []
    for position, (interval_index, start, end, features) in enumerate(prepared):
        meta = features[4]
        prediction = predictions[position]
        if prediction is not None:
            shots.append(
                Shot(
                    index=len(shots) + 1,
                    start_frame=start.frame,
                    end_frame=end.frame,
                    start_time_sec=start.time_sec,
                    end_time_sec=end.time_sec,
                    hitter=start.hitter,
                    category=prediction.category,
                    fine_label=prediction.fine_label,
                    confidence=prediction.confidence,
                    category_confidence=prediction.category_confidence,
                    probabilities=prediction.probabilities,
                    source=prediction.source,
                    meta=meta,
                    fine_index=prediction.fine_index,
                    fine_label_display=FINE_CLASS_DISPLAY_NAMES[prediction.fine_index],
                    fine_probabilities=prediction.fine_probabilities,
                )
            )
            continue

        if status == "experimental_heuristic":
            category = estimate_category_heuristic(
                records, start.frame, end.frame + 1, fps, width, height
            )
            shots.append(
                Shot(
                    index=len(shots) + 1,
                    start_frame=start.frame,
                    end_frame=end.frame,
                    start_time_sec=start.time_sec,
                    end_time_sec=end.time_sec,
                    hitter=start.hitter,
                    category=category,
                    fine_label=None,
                    confidence=None,
                    category_confidence=None,
                    probabilities=None,
                    source="experimental_heuristic",
                    note="BST inference unavailable; trajectory-based estimate",
                    meta=meta,
                )
            )
        else:
            shots.append(
                Shot(
                    index=len(shots) + 1,
                    start_frame=start.frame,
                    end_frame=end.frame,
                    start_time_sec=start.time_sec,
                    end_time_sec=end.time_sec,
                    hitter=start.hitter,
                    category="Unavailable",
                    fine_label=None,
                    confidence=None,
                    category_confidence=None,
                    probabilities=None,
                    source="unavailable",
                    note=classifier_error or "BST classifier unavailable",
                    meta=meta,
                )
            )

    for interval_index, reason in skipped.items():
        start = intervals[interval_index][1]
        end = intervals[interval_index][2]
        shots.append(
            Shot(
                index=len(shots) + 1,
                start_frame=start.frame,
                end_frame=end.frame,
                start_time_sec=start.time_sec,
                end_time_sec=end.time_sec,
                hitter=start.hitter,
                category="Insufficient data",
                fine_label=None,
                confidence=None,
                category_confidence=None,
                probabilities=None,
                source="insufficient_data",
                note=reason,
            )
        )

    shots.sort(key=lambda shot: shot.start_frame)
    for index, shot in enumerate(shots, start=1):
        shot.index = index
    return shots, status, classifier_error


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, remaining = divmod(seconds, 60)
    return f"{minutes:02d}:{remaining:02d}"


def build_report(
    metadata: dict,
    detections_path: str,
    shots: Sequence[Shot],
    events: Sequence[HitEvent],
    status: str,
    classifier_error: Optional[str],
    classifier_checkpoint: str,
) -> dict:
    counts = {
        category: 0
        for category in (*SHOT_CATEGORIES, OTHER_CATEGORY, UNKNOWN_CATEGORY,
                         "Insufficient data", "Unavailable")
    }
    bst_predictions = 0
    model_unknown_predictions = 0
    insufficient_data_count = 0
    other_mapping_count = 0
    sources: Dict[str, int] = {}
    player_shot_distribution: Dict[str, Dict[str, int]] = {}
    for shot in shots:
        sources[shot.source] = sources.get(shot.source, 0) + 1
        if shot.source in ("bst", "experimental_heuristic") and shot.category in counts:
            counts[shot.category] += 1
            if shot.source == "bst":
                bst_predictions += 1
                if shot.fine_index == 34:
                    model_unknown_predictions += 1
                if shot.category == OTHER_CATEGORY:
                    other_mapping_count += 1
                if shot.hitter:
                    player_counts = player_shot_distribution.setdefault(
                        shot.hitter, {"total": 0, **{name: 0 for name in counts}}
                    )
                    player_counts["total"] += 1
                    player_counts[shot.category] = player_counts.get(shot.category, 0) + 1
        elif shot.source == "insufficient_data":
            counts["Insufficient data"] += 1
            insufficient_data_count += 1
        elif shot.source == "unavailable":
            counts["Unavailable"] += 1

    candidate_records = [
        {
            "frame": event.frame,
            "timestamp_sec": round(event.time_sec, 3),
            "hitter": event.hitter,
            "hand_distance_px": (
                round(float(event.hand_distance), 2)
                if event.hand_distance is not None
                else None
            ),
            "evidence": event.evidence,
            "score": round(float(event.score), 4),
            "segment_id": event.segment_id,
        }
        for event in events
    ]

    return {
        "schema_version": "2.0",
        "video": metadata.get("video", {}),
        "court": metadata.get("court", {}),
        "model": {
            "checkpoint": classifier_checkpoint,
            "architecture": "BST_0",
            "pose_style": "JnB_bone",
            "sequence_length": 100,
            "fine_classes": 35,
            "mapped_categories": [*SHOT_CATEGORIES, OTHER_CATEGORY, UNKNOWN_CATEGORY],
            "status": status,
            "error": classifier_error,
        },
        "candidate_hits": candidate_records,
        "shots": [shot.as_dict() for shot in shots],
        "summary": {
            "candidate_hit_count": len(events),
            "classified_shot_count": sum(
                1 for shot in shots if shot.source in ("bst", "experimental_heuristic")
            ),
            "bst_prediction_count": bst_predictions,
            "model_unknown_prediction_count": model_unknown_predictions,
            "other_fine_label_mapping_count": other_mapping_count,
            "insufficient_data_count": insufficient_data_count,
            "player_shot_distribution": player_shot_distribution,
            "player_shot_distribution_note": (
                "Counts only BST predictions with a candidate-event hitter attribution; "
                "hitter identity is inferred and not manually verified."
            ),
            "counts_by_category": counts,
            "sources": sources,
            "winner_prediction": None,
            "winner_prediction_note": (
                "Not reported: final score and point outcomes are not established "
                "by the detection pipeline."
            ),
        },
        "detections_path": detections_path,
        "limitations": [
            "Candidate hits are inferred from shuttle direction reversals and hand proximity; they are not manually verified.",
            "Player attribution is inferred from the candidate event's nearest pose hand and is not manually verified.",
            "BST categories are model predictions, not ground-truth labels.",
            "Fine-class probability is the softmax probability of the selected fine label; category probability sums all fine classes mapped to that category.",
            "Top/Bottom are ShuttleSet side prefixes. Service, push, and rush fine classes are reported as Other because they have no direct match in the six-category grouping.",
            "Insufficient-data intervals are not BST predictions and have no model confidence.",
            "No winner prediction is made because point outcomes and final scores are not derived.",
        ],
    }


def report_to_markdown(report: dict) -> str:
    video = report.get("video") or {}
    summary = report.get("summary") or {}
    model = report.get("model") or {}
    counts = summary.get("counts_by_category") or {}

    lines = [
        f"# Match Report — {video.get('name', 'unknown')}",
        "",
        f"- Duration: {float(video.get('duration_sec') or 0):.2f} s",
        f"- Resolution: {video.get('width', '?')} × {video.get('height', '?')}",
        f"- FPS: {video.get('fps', '?')}",
        f"- Candidate hit events: {summary.get('candidate_hit_count', 0)}",
        f"- BST model predictions: {summary.get('bst_prediction_count', 0)}",
        f"- Model Unknown predictions: {summary.get('model_unknown_prediction_count', 0)}",
        f"- Insufficient-data intervals: {summary.get('insufficient_data_count', 0)}",
        f"- Classification status: `{model.get('status', 'unknown')}`",
        "",
        "## Shot distribution",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for category, count in counts.items():
        lines.append(f"| {category} | {count} |")

    lines.extend(
        [
            "",
            "## Chronological shots",
            "",
            "| # | Time | Hitter | Category | Fine BST label (index) | Fine-class probability | Category probability | Status |",
            "| ---: | --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for shot in report.get("shots", []):
        fine_probability = shot.get("fine_class_probability")
        category_probability = shot.get("category_probability")
        fine_probability_text = (
            "—" if fine_probability is None else f"{float(fine_probability):.3f}"
        )
        category_probability_text = (
            "—" if category_probability is None else f"{float(category_probability):.3f}"
        )
        fine_label = shot.get("fine_label_display") or shot.get("fine_label") or "—"
        fine_index = shot.get("fine_class_index")
        fine_label_text = f"{fine_label} ({fine_index})" if fine_index is not None else fine_label
        lines.append(
            "| {index} | {time} | {hitter} | {category} | {fine} | {fine_probability} | {category_probability} | {status} |".format(
                index=shot.get("index", ""),
                time=f"{float(shot.get('timestamp_sec') or 0):.3f}s",
                hitter=shot.get("hitter") or "—",
                category=shot.get("category", "Unknown"),
                fine=fine_label_text,
                fine_probability=fine_probability_text,
                category_probability=category_probability_text,
                status=shot.get("classification_status", shot.get("source", "unknown")),
            )
        )

    lines.extend(
        [
            "",
            "## Candidate hit events",
            "",
            "| Frame | Time | Hitter | Evidence | Hand distance (px) | Score |",
            "| ---: | --- | --- | --- | ---: | ---: |",
        ]
    )
    for event in report.get("candidate_hits", []):
        distance = event.get("hand_distance_px")
        distance_text = "—" if distance is None else f"{float(distance):.1f}"
        lines.append(
            "| {frame} | {time} | {hitter} | {evidence} | {distance} | {score:.3f} |".format(
                frame=event.get("frame", ""),
                time=f"{float(event.get('timestamp_sec') or 0):.3f}s",
                hitter=event.get("hitter") or "—",
                evidence=event.get("evidence", "—"),
                distance=distance_text,
                score=float(event.get("score") or 0),
            )
        )

    lines.extend(["", "## Limitations", ""])
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def write_report_files(output_dir: str, report: dict, markdown: str) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "report.json")
    shots_path = os.path.join(output_dir, "shots.json")
    markdown_path = os.path.join(output_dir, "report.md")
    csv_path = os.path.join(output_dir, "shots.csv")

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(shots_path, "w", encoding="utf-8") as handle:
        json.dump(report.get("shots", []), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(markdown)

    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["index", "timestamp_sec", "hitter", "category", "fine_class_index",
             "fine_label_display", "fine_class_probability", "category_probability",
             "classification_status", "source", "note"]
        )
        for shot in report.get("shots", []):
            writer.writerow(
                [
                    shot.get("index"),
                    shot.get("timestamp_sec"),
                    shot.get("hitter"),
                    shot.get("category"),
                    shot.get("fine_class_index"),
                    shot.get("fine_label_display") or shot.get("fine_label"),
                    shot.get("fine_class_probability"),
                    shot.get("category_probability"),
                    shot.get("classification_status"),
                    shot.get("source"),
                    shot.get("note"),
                ]
            )

    return {
        "report": report_path,
        "shots": shots_path,
        "markdown": markdown_path,
        "csv": csv_path,
    }


def annotate_shots_on_video(
    input_video: str,
    shots: Sequence[dict],
    output_video: str,
    fps: float,
) -> Optional[str]:
    """Overlay shot labels on an annotated video.  Returns the new path."""
    if not input_video or not os.path.isfile(input_video):
        return None
    try:
        import cv2
    except ImportError:
        return None

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        return None

    source_fps = cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        output_video, cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        return None

    events = []
    for shot in shots:
        if shot.get("source") not in ("bst", "experimental_heuristic"):
            continue
        frame = int(round(float(shot.get("timestamp_sec") or 0) * source_fps))
        label = f"#{shot.get('index')} {shot.get('category')}"
        confidence = shot.get("model_confidence")
        if confidence is not None:
            label += f" fine p={float(confidence):.2f}"
        else:
            label += " est."
        events.append((frame, label, shot.get("category", "Unknown")))

    colors = {
        "Smash": (60, 80, 220),
        "Clear": (40, 150, 220),
        "Drop": (40, 190, 160),
        "Drive": (200, 160, 40),
        "Lift": (180, 110, 220),
        "Net shot": (90, 200, 90),
    }
    active_until = -1
    active_label = ""
    active_color = (60, 130, 220)
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for event_frame, label, category in events:
            if frame_index == event_frame:
                active_until = frame_index + max(1, int(round(source_fps * 1.4)))
                active_label = label
                active_color = colors.get(category, (60, 130, 220))
        if frame_index <= active_until and active_label:
            x, y = 18, 18
            size, baseline = cv2.getTextSize(
                active_label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
            )
            cv2.rectangle(
                frame,
                (x - 8, y - 6),
                (x + size[0] + 8, y + size[1] + 10),
                (12, 18, 28),
                -1,
            )
            cv2.putText(
                frame, active_label, (x, y + size[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, active_color, 2, cv2.LINE_AA,
            )
            cv2.line(
                frame,
                (0, height - 8),
                (int(width * min(1.0, frame_index / max(1, source_fps * 60))), height - 8),
                active_color,
                4,
                cv2.LINE_AA,
            )
        writer.write(frame)
        frame_index += 1

    writer.release()
    cap.release()
    return output_video if os.path.isfile(output_video) else None
