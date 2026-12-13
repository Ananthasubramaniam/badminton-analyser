from collections import deque
from itertools import product

import numpy as np

from ..court.mapper import CourtMapper
from ..data.writer import SCHEMA_VERSION


class PlayerTracker:
    """
    Player tracking system.

    Tracks player positions, court coordinates, movement statistics, and writes
    one structured detection record per processed court frame.
    """

    def __init__(self, corners, threshold=680, history_size=50, detection_writer=None, fps=30,
                 max_player_missing_frames=5):
        self.threshold = threshold
        self.fps = fps
        self.max_player_missing_frames = int(max_player_missing_frames)
        self.last_seen_frame = {"upper": None, "lower": None}
        self.identity_memory_frames = max(15, int(round(float(fps) * 0.75)))
        self.detection_writer = detection_writer
        self.max_frame_distance = 8.0 / self.fps
        points = np.asarray(corners, dtype=np.float32)
        self.image_diagonal = float(np.linalg.norm(np.ptp(points, axis=0))) if points.size else 1000.0
        self.base_association_gate = max(55.0, 0.045 * self.image_diagonal)
        self.max_association_speed = max(30.0, 0.06 * self.image_diagonal)
        self.track_observations = {
            "upper": deque(maxlen=2),
            "lower": deque(maxlen=2),
        }

        self.players = {
            "upper": None,
            "lower": None,
        }
        self.history = {
            "upper": deque(maxlen=history_size),
            "lower": deque(maxlen=history_size),
        }
        self.court_history = {
            "upper": deque(maxlen=history_size),
            "lower": deque(maxlen=history_size),
        }

        self.match_stats = {
            "upper": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
            "lower": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
        }
        self.rally_stats = {
            "upper": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
            "lower": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
        }
        self.current_speed = {
            "upper": 0,
            "lower": 0,
        }

        self.court_mapper = CourtMapper(corners)

    def _empty_player_record(self):
        return {
            "image": None,
            "court": None,
            "speed": None,
            "hands": {
                "left": None,
                "right": None,
            },
            "pose": None,
        }

    def _initialize_player_record(self):
        records = {
            "upper": self._empty_player_record(),
            "lower": self._empty_player_record(),
        }
        records["upper"]["player_id"] = "player_1"
        records["lower"]["player_id"] = "player_2"
        return records

    def _point_or_none(self, point, zero_is_none=False):
        if point is None:
            return None
        try:
            x, y = point[0], point[1]
        except (TypeError, IndexError):
            return None
        if x is None or y is None:
            return None
        if zero_is_none and float(x) == 0.0 and float(y) == 0.0:
            return None
        return [float(x), float(y)]

    def write_detection_record(self, frame_index, players_record, ball_image_position, detect_frame_count, shuttle_state=None):
        if self.detection_writer is None:
            return

        shuttle = self._point_or_none(ball_image_position, zero_is_none=True)
        state = shuttle_state or {}
        record = {
            "schema_version": SCHEMA_VERSION,
            "frame": int(frame_index),
            "time_sec": round(frame_index / self.fps, 6) if self.fps else None,
            "detect_frame": int(detect_frame_count),
            "players": players_record,
            "shuttlecock": {
                "image": shuttle,
                "visible": bool(state.get("visible", False)),
                "accepted": bool(state.get("accepted", shuttle is not None)),
                "confidence": state.get("confidence"),
                "candidate_count": state.get("candidate_count", 0),
            },
        }
        self.detection_writer.write(record)

    def update(self, frame_index, centroids, ball_image_position, left_hand_positions, right_hand_positions, detect_frame_count, pose_records=None, shuttle_state=None):
        players_record = self._initialize_player_record()

        for region in ["upper", "lower"]:
            if self.players[region] is not None:
                self.match_stats[region]["total_frames"] += 1
                self.rally_stats[region]["total_frames"] += 1

        candidates = []
        for centroid in centroids:
            centroid = (float(centroid[0]), float(centroid[1]))
            candidates.append({
                "centroid": centroid,
                "left_hand": left_hand_positions.get(centroid[1]),
                "right_hand": right_hand_positions.get(centroid[1]),
                "pose": self._match_pose_record(centroid, pose_records),
            })

        assignments = self._assign_candidates(frame_index, candidates)
        observed_regions = set()

        for region, candidate_index in assignments.items():
            candidate = candidates[candidate_index]
            centroid = candidate["centroid"]
            try:
                self._update_player_position(
                    region,
                    centroid,
                    candidate["left_hand"],
                    candidate["right_hand"],
                    players_record,
                    candidate["pose"],
                )
                observed_regions.add(region)
                self.last_seen_frame[region] = int(frame_index)
                self.track_observations[region].append((int(frame_index), centroid))
            except Exception as exc:
                print(f"Error processing player position: {exc}")
                import traceback
                traceback.print_exc()

        for region in ("upper", "lower"):
            last_seen = self.last_seen_frame[region]
            if region not in observed_regions and last_seen is not None:
                if int(frame_index) - last_seen > self.max_player_missing_frames:
                    self.players[region] = None
                if int(frame_index) - last_seen > self.identity_memory_frames:
                    self.last_seen_frame[region] = None
                    self.track_observations[region].clear()

        self.write_detection_record(
            frame_index, players_record, ball_image_position, detect_frame_count,
            shuttle_state=shuttle_state,
        )
        return self.players

    def _track_prediction(self, region, frame_index):
        """Predict a player's image position from its last two observations."""
        observations = self.track_observations[region]
        last_frame, last_position = observations[-1]
        delta = max(1, int(frame_index) - int(last_frame))
        velocity = np.zeros(2, dtype=np.float32)
        if len(observations) >= 2:
            previous_frame, previous_position = observations[-2]
            elapsed = int(last_frame) - int(previous_frame)
            if elapsed > 0:
                velocity = (
                    np.asarray(last_position, dtype=np.float32)
                    - np.asarray(previous_position, dtype=np.float32)
                ) / float(elapsed)
        speed = float(np.linalg.norm(velocity))
        if speed > self.max_association_speed:
            velocity *= self.max_association_speed / speed
            speed = self.max_association_speed
        predicted = np.asarray(last_position, dtype=np.float32) + velocity * delta
        gate = min(
            0.35 * self.image_diagonal,
            self.base_association_gate
            + 1.25 * speed * delta
            + 0.02 * self.image_diagonal * np.sqrt(delta),
        )
        return predicted, max(self.base_association_gate, float(gate)), delta

    def _assignment_cost(self, region, candidate, frame_index):
        last_seen = self.last_seen_frame[region]
        if last_seen is not None:
            age = int(frame_index) - int(last_seen)
            if age <= self.identity_memory_frames and self.track_observations[region]:
                predicted, gate, _ = self._track_prediction(region, frame_index)
                distance = float(np.linalg.norm(predicted - np.asarray(candidate["centroid"])))
                if distance > gate:
                    return 5.0
                crossed_region = (candidate["centroid"][1] < self.threshold) != (region == "upper")
                return distance / gate + (0.08 if crossed_region else 0.0)

        side = "upper" if candidate["centroid"][1] < self.threshold else "lower"
        return 0.15 if side == region else 0.55

    def _assign_candidates(self, frame_index, candidates):
        """Assign detections to persistent identities, using court half only to seed/reseed.

        A two-player exhaustive assignment is small and avoids a SciPy dependency.
        """
        if not candidates:
            return {}

        options = [None, *range(len(candidates))]
        best_assignment = (None, None)
        best_cost = float("inf")
        for upper_index, lower_index in product(options, repeat=2):
            if upper_index is not None and upper_index == lower_index:
                continue
            assignment = {"upper": upper_index, "lower": lower_index}
            total = 0.0
            for region, index in assignment.items():
                active = (
                    self.last_seen_frame[region] is not None
                    and int(frame_index) - int(self.last_seen_frame[region]) <= self.identity_memory_frames
                    and bool(self.track_observations[region])
                )
                if index is None:
                    total += 1.05 if active else 0.90
                else:
                    cost = self._assignment_cost(region, candidates[index], frame_index)
                    total += cost
            if total < best_cost:
                best_cost = total
                best_assignment = (upper_index, lower_index)

        return {
            region: index
            for region, index in zip(("upper", "lower"), best_assignment)
            if index is not None and self._assignment_cost(region, candidates[index], frame_index) < 5.0
        }

    @staticmethod
    def _match_pose_record(centroid, pose_records):
        if not pose_records:
            return None
        best = None
        best_distance = float("inf")
        for record in pose_records:
            point = record.get("centroid") if isinstance(record, dict) else None
            if point is None:
                continue
            distance = float(np.hypot(point[0] - centroid[0], point[1] - centroid[1]))
            if distance < best_distance:
                best_distance = distance
                best = record
        return best if best_distance <= 80.0 else None

    def _update_player_position(self, region, centroid, left_hand_pos, right_hand_pos, players_record, pose_record=None):
        self.players[region] = centroid
        self.history[region].append(centroid)

        court_position = self.court_mapper.image_to_court(centroid)
        self.court_history[region].append(court_position)

        player_record = players_record[region]
        player_record["image"] = self._point_or_none(centroid)
        player_record["court"] = self._point_or_none(court_position)
        player_record["speed"] = float(self.current_speed[region])
        if left_hand_pos:
            player_record["hands"]["left"] = self._point_or_none(left_hand_pos)
        if right_hand_pos:
            player_record["hands"]["right"] = self._point_or_none(right_hand_pos)
        if pose_record:
            player_record["pose"] = {
                "keypoints": pose_record.get("keypoints"),
                "bbox": pose_record.get("bbox"),
                "scores": pose_record.get("scores"),
            }

    def _update_rally_and_match_stats(self, region, distance, speed):
        capped_speed = round(min(speed, 8.0), 2)

        self.rally_stats[region]["total_distance"] += distance
        self.rally_stats[region]["max_speed"] = max(self.rally_stats[region]["max_speed"], capped_speed)
        self.current_speed[region] = capped_speed

        self.match_stats[region]["total_distance"] += distance
        self.match_stats[region]["max_speed"] = max(self.match_stats[region]["max_speed"], capped_speed)
        self.current_speed[region] = capped_speed

    def start_new_rally(self):
        for region in ["upper", "lower"]:
            self.rally_stats[region]["total_distance"] = 0
            self.rally_stats[region]["max_speed"] = 0
            self.rally_stats[region]["total_frames"] = 0

    def get_player_movement_stats(self):
        stats = {}
        for region in ["upper", "lower"]:
            history = [pos for pos in list(self.court_history[region]) if pos is not None]
            region_stats = {
                "current_speed": 0,
                "rally_avg_speed": 0,
                "rally_max_speed": 0,
                "rally_distance": 0,
                "match_avg_speed": 0,
                "match_max_speed": 0,
                "match_distance": 0,
                "position_count": len(history),
            }

            if len(history) < 2:
                stats[region] = region_stats
                continue

            current_time = len(history) - 1
            window_start = max(0, current_time - int(self.fps / 2))
            half_second_total_distance = 0
            valid_frames = 0
            actual_time_span = 0
            sample_interval = 5

            if current_time - window_start < sample_interval:
                sample_points = [window_start, current_time]
            else:
                sample_points = list(range(window_start, current_time + 1, sample_interval))
                if current_time not in sample_points:
                    sample_points.append(current_time)

            for i in range(len(sample_points) - 1):
                idx1 = sample_points[i]
                idx2 = sample_points[i + 1]
                p1 = np.array(history[idx1])
                p2 = np.array(history[idx2])
                distance = np.linalg.norm(p2 - p1)
                time_span = (idx2 - idx1) / self.fps
                max_possible_distance = self.max_frame_distance * (idx2 - idx1)

                if distance > 0.05 and distance < max_possible_distance:
                    half_second_total_distance += distance
                    valid_frames += 1
                    actual_time_span += time_span

            current_speed = 0
            if valid_frames > 0 and actual_time_span > 0:
                current_speed = half_second_total_distance / actual_time_span
                self._update_rally_and_match_stats(region, half_second_total_distance, current_speed)

            current_speed = min(current_speed, 8.0)

            rally_distance = self.rally_stats[region]["total_distance"]
            rally_max_speed = self.rally_stats[region]["max_speed"]
            rally_frames = self.rally_stats[region]["total_frames"]
            if rally_frames > 1 and self.fps > 0:
                rally_time = rally_frames / self.fps
                rally_avg_speed = rally_distance / rally_time if rally_time > 0 else 0
            else:
                rally_avg_speed = 0

            match_distance = self.match_stats[region]["total_distance"]
            match_max_speed = self.match_stats[region]["max_speed"]
            match_frames = self.match_stats[region]["total_frames"]
            if match_frames > 1 and self.fps > 0:
                match_time = match_frames / self.fps
                match_avg_speed = match_distance / match_time if match_time > 0 else 0
            else:
                match_avg_speed = 0

            region_stats["current_speed"] = round(current_speed, 2)
            region_stats["rally_avg_speed"] = round(rally_avg_speed, 2)
            region_stats["rally_max_speed"] = round(rally_max_speed, 2)
            region_stats["rally_distance"] = round(rally_distance, 2)
            region_stats["match_avg_speed"] = round(match_avg_speed, 2)
            region_stats["match_max_speed"] = round(match_max_speed, 2)
            region_stats["match_distance"] = round(match_distance, 2)
            stats[region] = region_stats

        return stats

    def get_player_trajectories(self):
        return {region: list(history) for region, history in self.history.items()}

    def close(self):
        if self.detection_writer is not None:
            self.detection_writer.close()
