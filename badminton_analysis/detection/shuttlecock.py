from collections import deque
import time

import cv2
import numpy as np

try:
    import torch
except Exception:
    torch = None


class ShuttlecockTracker:
    """Detect, filter, track, and draw shuttlecock positions."""

    def __init__(
        self,
        yolo_ball_model,
        trajectory_length=30,
        show_trajectory=True,
        show_performance_stats=False,
        max_jump_pixels=220,
        prediction_gate_pixels=260,
        max_missing_frames=5,
        roi_padding_ratio=0.08,
        max_box_area_ratio=0.004,
        max_aspect_ratio=4.0,
        reference_fps=30.0,
        velocity_gate_scale=1.75,
        movement_slack_pixels=30.0,
        player_overlap_hand_radius=0.18,
    ):
        self.yolo_ball_model = yolo_ball_model
        self.trajectory_length = trajectory_length
        self.show_trajectory = show_trajectory
        self.show_performance_stats = show_performance_stats
        self.max_jump_pixels = max_jump_pixels
        self.prediction_gate_pixels = prediction_gate_pixels
        self.max_missing_frames = max_missing_frames
        self.roi_padding_ratio = roi_padding_ratio
        self.max_box_area_ratio = max_box_area_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.reference_fps = float(reference_fps)
        self.velocity_gate_scale = float(velocity_gate_scale)
        self.movement_slack_pixels = float(movement_slack_pixels)
        self.player_overlap_hand_radius = float(player_overlap_hand_radius)

        self.shuttlecock_trajectory = deque(maxlen=trajectory_length)
        self.trajectory_frames = deque(maxlen=trajectory_length)
        self.last_valid_position = None
        self.last_candidate = None
        self.last_detection = self._empty_detection_state()
        self.missing_frames = 0
        self.frame_counter = 0
        self.current_frame_index = 0
        self.current_fps = self.reference_fps

        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
            self.ultra_device = 0
        else:
            self.ultra_device = "cpu"

    def detect_ball(
        self, frame, conf=0.18, roi_corners=None, frame_index=None, fps=None,
        player_regions=None,
    ):
        self._set_frame_context(frame_index, fps)
        t0 = time.time()
        try:
            ball_results = self.yolo_ball_model(frame, conf=conf, device=self.ultra_device, verbose=False)[0]
        except TypeError:
            ball_results = self.yolo_ball_model(frame, conf=conf, verbose=False)[0]

        if self.show_performance_stats:
            print(f"YOLO shuttlecock inference took {time.time() - t0:.2f} sec")

        candidates, diagnostics = self._extract_candidates(
            ball_results, frame.shape, roi_corners, player_regions=player_regions
        )
        predicted = self._predict_next_position()
        selected = self._select_candidate(candidates, predicted)
        for item in diagnostics:
            if item["rejection_reason"] is None:
                if selected is not None and item["candidate_index"] == selected["candidate_index"]:
                    item["selected"] = True
                    item["selection_score"] = selected.get("selection_score")
                else:
                    item["rejection_reason"] = "not_selected"
        self.last_candidate = selected
        self.last_detection = {
            "visible": selected is not None,
            "accepted": False,
            "image": list(selected["point"]) if selected else None,
            "confidence": selected["confidence"] if selected else None,
            "candidate_count": len(candidates),
            "confidence_threshold": float(conf),
            "candidates": diagnostics,
            "predicted_position": list(predicted) if predicted is not None else None,
            "accepted_candidate": None,
            "rejection_reason": "no_valid_candidates" if not candidates else None,
        }
        return list(selected["point"]) if selected else [0, 0]

    def update_trajectory(self, ball_position, roi_corners=None, frame_index=None, fps=None):
        if frame_index is not None:
            self.current_frame_index = int(frame_index)
        if fps is not None and float(fps) > 0:
            self.current_fps = float(fps)
        if ball_position == [0, 0] or ball_position is None:
            self._record_missing_detection()
            self._mark_detection_rejected("no_detection")
            return [0, 0]

        point = tuple(ball_position)
        if not self._point_in_roi(point, roi_corners):
            self._record_missing_detection()
            self._mark_detection_rejected("outside_roi")
            return [0, 0]

        rejection_reason = self._rejection_reason(point)
        if rejection_reason:
            self._record_missing_detection()
            self._mark_detection_rejected(rejection_reason)
            return [0, 0]

        self._append_valid_point(point)
        self.last_detection["accepted"] = True
        self.last_detection["image"] = list(point)
        self.last_detection["rejection_reason"] = None
        self.last_detection["accepted_candidate"] = self.last_candidate
        if self.last_candidate is not None:
            for candidate in self.last_detection.get("candidates", []):
                if candidate["candidate_index"] == self.last_candidate["candidate_index"]:
                    candidate["accepted"] = True
        return list(point)

    def _extract_candidates(self, ball_results, frame_shape, roi_corners, player_regions=None):
        boxes = ball_results.boxes
        if boxes is None or boxes.xywh.shape[0] < 1:
            return [], []

        xywh = boxes.xywh.detach().cpu().numpy()
        xyxy = boxes.xyxy.detach().cpu().numpy() if boxes.xyxy is not None else None
        confidences = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones(len(xywh))
        frame_area = max(1, frame_shape[0] * frame_shape[1])

        candidates = []
        diagnostics = []
        for candidate_index, (box, confidence) in enumerate(zip(xywh, confidences)):
            center_x, center_y, width, height = [float(value) for value in box]
            if width <= 0 or height <= 0:
                continue

            point = (int(center_x), int(center_y))
            area_ratio = (width * height) / frame_area
            aspect_ratio = max(width / height, height / width)
            candidate = {
                "candidate_index": candidate_index,
                "point": point,
                "box_xywh": [center_x, center_y, width, height],
                "box_xyxy": [float(value) for value in xyxy[candidate_index]] if xyxy is not None else None,
                "confidence": float(confidence),
                "area_ratio": float(area_ratio),
                "aspect_ratio": float(aspect_ratio),
                "selected": False,
                "accepted": False,
                "rejection_reason": None,
            }
            if area_ratio > self.max_box_area_ratio:
                candidate["rejection_reason"] = "box_too_large"
            elif aspect_ratio > self.max_aspect_ratio:
                candidate["rejection_reason"] = "box_aspect_ratio"
            elif not self._point_in_roi(point, roi_corners):
                candidate["rejection_reason"] = "outside_roi"
            elif self._overlaps_player_away_from_hand(point, player_regions):
                candidate["rejection_reason"] = "player_body_away_from_hand"
            else:
                candidates.append(candidate)
            diagnostics.append(candidate)

        return candidates, diagnostics

    def _overlaps_player_away_from_hand(self, point, player_regions=None):
        """Reject body-overlap false positives while retaining near-hand boxes."""
        for region in player_regions or []:
            box = region.get("bbox")
            if box is None or len(box) < 4:
                continue
            x1, y1, x2, y2 = [float(value) for value in box[:4]]
            if not (x1 <= point[0] <= x2 and y1 <= point[1] <= y2):
                continue

            hands = [hand for hand in (region.get("hands") or []) if hand is not None]
            if hands:
                hand_distance = min(self._distance(point, hand) for hand in hands)
                hand_radius = max(
                    35.0,
                    self.player_overlap_hand_radius * float(np.hypot(x2 - x1, y2 - y1)),
                )
                if hand_distance <= hand_radius:
                    continue
            return True
        return False

    def _select_candidate(self, candidates, predicted=None):
        if not candidates:
            return None

        if predicted is None:
            return max(candidates, key=lambda item: item["confidence"])

        def score(candidate):
            distance = self._distance(candidate["point"], predicted)
            size_penalty = candidate["area_ratio"] * 4000
            value = candidate["confidence"] * 1000 - distance * 1.4 - size_penalty
            candidate["selection_score"] = float(value)
            return value

        return max(candidates, key=score)

    def _point_in_roi(self, point, roi_corners):
        if roi_corners is None:
            return True

        x1, y1 = roi_corners[0]
        x2, y2 = roi_corners[1]
        padding = int(max(x2 - x1, y2 - y1) * self.roi_padding_ratio)
        return (x1 - padding) <= point[0] <= (x2 + padding) and (y1 - padding) <= point[1] <= (y2 + padding)

    def _set_frame_context(self, frame_index=None, fps=None):
        self.frame_counter += 1
        self.current_frame_index = int(frame_index) if frame_index is not None else self.frame_counter
        self.current_fps = float(fps) if fps is not None and float(fps) > 0 else self.reference_fps

    def _elapsed_since_last_point(self):
        if not self.trajectory_frames:
            return 1.0 / max(self.current_fps, 1e-6), 1
        delta_frames = max(1, self.current_frame_index - self.trajectory_frames[-1])
        return delta_frames / max(self.current_fps, 1e-6), delta_frames

    def _movement_gates(self):
        elapsed, _delta_frames = self._elapsed_since_last_point()
        # Existing thresholds represent a one-frame allowance at the reference FPS.
        reference_frames = elapsed * self.reference_fps
        jump_gate = self.max_jump_pixels * reference_frames
        prediction_gate = self.prediction_gate_pixels * reference_frames
        if len(self.shuttlecock_trajectory) >= 2 and len(self.trajectory_frames) >= 2:
            segment_frames = max(1, self.trajectory_frames[-1] - self.trajectory_frames[-2])
            segment_seconds = segment_frames / max(self.current_fps, 1e-6)
            speed = self._distance(self.shuttlecock_trajectory[-2], self.shuttlecock_trajectory[-1]) / segment_seconds
            adaptive = speed * elapsed * self.velocity_gate_scale + self.movement_slack_pixels * reference_frames
            jump_gate = max(jump_gate, adaptive)
            prediction_gate = max(prediction_gate, adaptive)
        return jump_gate, prediction_gate

    def _rejection_reason(self, point):
        if not self.shuttlecock_trajectory or self.missing_frames > self.max_missing_frames:
            return None
        jump_gate, prediction_gate = self._movement_gates()
        if self._distance(point, self.shuttlecock_trajectory[-1]) > jump_gate:
            return "movement_gate"
        predicted = self._predict_next_position()
        if predicted is not None and self._distance(point, predicted) > prediction_gate:
            return "prediction_gate"
        return None

    def _predict_next_position(self):
        if not self.shuttlecock_trajectory or self.missing_frames > self.max_missing_frames:
            return None
        if len(self.shuttlecock_trajectory) < 2:
            return self.shuttlecock_trajectory[-1]

        prev_x, prev_y = self.shuttlecock_trajectory[-2]
        last_x, last_y = self.shuttlecock_trajectory[-1]
        previous_frame, last_frame = list(self.trajectory_frames)[-2:]
        frame_delta = max(1, last_frame - previous_frame)
        elapsed_frames = max(1, self.current_frame_index - last_frame)
        scale = elapsed_frames / frame_delta
        return (last_x + (last_x - prev_x) * scale, last_y + (last_y - prev_y) * scale)

    def _append_valid_point(self, point):
        if self.missing_frames > self.max_missing_frames:
            self.shuttlecock_trajectory.clear()
            self.trajectory_frames.clear()
        self.shuttlecock_trajectory.append(point)
        self.trajectory_frames.append(self.current_frame_index)
        self.last_valid_position = point
        self.missing_frames = 0

    def _record_missing_detection(self):
        self.missing_frames += 1
        if self.missing_frames > self.max_missing_frames:
            self.last_valid_position = None

    def _mark_detection_rejected(self, reason):
        self.last_detection["accepted"] = False
        self.last_detection["image"] = None
        self.last_detection["rejection_reason"] = reason
        if self.last_candidate is not None:
            for candidate in self.last_detection.get("candidates", []):
                if candidate["candidate_index"] == self.last_candidate["candidate_index"]:
                    candidate["rejection_reason"] = reason

    def _empty_detection_state(self):
        return {
            "visible": False,
            "accepted": False,
            "image": None,
            "confidence": None,
            "candidate_count": 0,
            "confidence_threshold": None,
            "candidates": [],
            "predicted_position": None,
            "accepted_candidate": None,
            "rejection_reason": None,
        }

    def _distance(self, point_a, point_b):
        return float(np.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1]))

    def draw_trajectory(self, frame):
        if not self.shuttlecock_trajectory:
            return

        t0 = time.time()
        color = (87, 108, 255)
        points = list(self.shuttlecock_trajectory)

        for i, point in enumerate(points):
            radius = int(3 + (i / len(points)) * 4)
            cv2.circle(frame, point, radius, color, thickness=-1, lineType=cv2.LINE_AA)

        latest_point = points[-1]
        cv2.circle(frame, latest_point, 6, (0, 165, 255), thickness=-1, lineType=cv2.LINE_AA)

        if self.show_performance_stats:
            print(f"Drawing shuttlecock trajectory took {time.time() - t0:.2f} sec")

    def handle_visualization(self, frame):
        if self.show_trajectory and self.shuttlecock_trajectory:
            self.draw_trajectory(frame)

    def clear_trajectory(self):
        self.shuttlecock_trajectory.clear()
        self.trajectory_frames.clear()
        self.last_valid_position = None
        self.last_candidate = None
        self.last_detection = self._empty_detection_state()
        self.missing_frames = 0

    def get_trajectory(self):
        return list(self.shuttlecock_trajectory)

    def get_last_detection(self):
        return dict(self.last_detection)
