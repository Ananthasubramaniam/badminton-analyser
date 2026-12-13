import time

import cv2
import numpy as np

from ..detection.rtmpose import RTMPoseProcessor


class PlayerPoseVisualizer:
    """Detect, filter, and draw player pose keypoints."""

    def __init__(
        self,
        rtmpose_processor=None,
        show_skeletons=True,
        show_player_trajectories=True,
        show_performance_stats=False,
        court_filter_margin=0.75,
        keypoint_confidence_threshold=0.25,
    ):
        self.rtmpose_processor = rtmpose_processor or RTMPoseProcessor()
        self.show_skeletons = show_skeletons
        self.show_player_trajectories = show_player_trajectories
        self.show_performance_stats = show_performance_stats
        self.current_pose_data = None
        self.court_mapper = None
        self.court_filter_margin = court_filter_margin
        self.keypoint_confidence_threshold = float(keypoint_confidence_threshold)

        self.skeleton_connections = [
            (5, 6),
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (5, 11),
            (6, 12),
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        ]

    def detect_players(self, roi, x1, y1, court_mapper=None):
        """Detect players and return pose records for stroke classification.

        Returns:
            centroids, left hands, right hands, pose_records.  Pose records
            contain full-frame keypoints, scores and bounding boxes so the BST
            feature builder can reproduce ShuttleSet normalisation.
        """
        centroids = []
        point_left_hands = {}
        point_right_hands = {}
        pose_records = []

        t0 = time.time()
        pose_result = self.rtmpose_processor.process_frame(roi)
        if isinstance(pose_result, tuple) and len(pose_result) == 3:
            keypoints_all, confidence_scores, boxes = pose_result
        elif isinstance(pose_result, tuple) and len(pose_result) == 2:
            keypoints_all, confidence_scores = pose_result
            boxes = None
        else:
            keypoints_all, confidence_scores, boxes = pose_result, None, None

        if self.show_performance_stats:
            inference_name = getattr(self.rtmpose_processor, "inference_name", "Pose")
            print(f"{inference_name} inference took {time.time() - t0:.2f} sec")

        if keypoints_all is None:
            self.current_pose_data = None
            return centroids, point_left_hands, point_right_hands, pose_records

        persons = self._normalize_people(keypoints_all)
        filtered_people = []
        active_court_mapper = court_mapper or self.court_mapper

        for person_index, kp in enumerate(persons):
            kp_arr = np.asarray(kp)
            if kp_arr.ndim != 2 or kp_arr.shape[0] < 17 or kp_arr.shape[1] < 2:
                continue

            person_scores = self._person_scores(confidence_scores, person_index)

            def point_is_reliable(index):
                point = kp_arr[index]
                if not np.all(np.isfinite(point[:2])) or point[0] <= 1 or point[1] <= 1:
                    return False
                return person_scores is None or person_scores[index] >= self.keypoint_confidence_threshold

            bbox = self._bbox_from_person(kp_arr, boxes, person_index, x1, y1)
            bbox_valid = bbox[2] > bbox[0] and bbox[3] > bbox[1]
            valid_ankles = [i for i in (15, 16) if point_is_reliable(i)]
            if len(valid_ankles) == 2:
                anchor_x = float((kp_arr[15, 0] + kp_arr[16, 0]) / 2)
                anchor_y = float((kp_arr[15, 1] + kp_arr[16, 1]) / 2)
            elif valid_ankles:
                anchor_x = float((bbox[0] + bbox[2]) / 2 - x1) if bbox_valid else float(kp_arr[valid_ankles[0], 0])
                anchor_y = float(kp_arr[valid_ankles[0], 1])
            elif bbox_valid:
                anchor_x = float((bbox[0] + bbox[2]) / 2 - x1)
                anchor_y = float(bbox[3] - y1)
            else:
                lower_body = [i for i in range(11, 17) if point_is_reliable(i)]
                if not lower_body:
                    continue
                anchor_x = float(np.mean(kp_arr[lower_body, 0]))
                anchor_y = float(max(kp_arr[i, 1] for i in lower_body))
            mid_point = (anchor_x + x1, anchor_y + y1 + 10)
            if not self._is_on_court(mid_point, active_court_mapper):
                # Perspective/cropped broadcasts can put a player's feet beyond
                # an imperfectly detected court polygon (often at the near
                # baseline). Keep the foot anchor for tracking, but allow the
                # pose when the centre of its valid person box is still on court.
                bbox_center = (
                    float((bbox[0] + bbox[2]) / 2),
                    float((bbox[1] + bbox[3]) / 2),
                )
                if not bbox_valid or not self._is_on_court(bbox_center, active_court_mapper):
                    continue

            filtered_people.append(kp_arr)
            centroids.append(mid_point)

            lh = kp_arr[9]
            rh = kp_arr[10]
            if point_is_reliable(9):
                point_left_hands[mid_point[1]] = (int(lh[0] + x1), int(lh[1] + y1))
            if point_is_reliable(10):
                point_right_hands[mid_point[1]] = (int(rh[0] + x1), int(rh[1] + y1))
            keypoints_full = np.zeros((17, 2), dtype=np.float32)
            keypoints_full[:, 0] = np.asarray(kp_arr[:17, 0], dtype=np.float32) + x1
            keypoints_full[:, 1] = np.asarray(kp_arr[:17, 1], dtype=np.float32) + y1

            pose_records.append(
                {
                    "keypoints": keypoints_full.tolist(),
                    "bbox": [float(value) for value in bbox],
                    "scores": (
                        [float(value) for value in person_scores[:17]]
                        if person_scores is not None
                        else None
                    ),
                    "centroid": [float(mid_point[0]), float(mid_point[1])],
                }
            )

        if filtered_people:
            self.current_pose_data = {
                "keypoints": np.asarray(filtered_people),
                "offset_x": x1,
                "offset_y": y1,
            }
        else:
            self.current_pose_data = None

        return centroids, point_left_hands, point_right_hands, pose_records

    @staticmethod
    def _person_scores(scores, person_index):
        if scores is None:
            return None
        try:
            array = np.asarray(scores)
            if array.ndim == 2 and person_index < array.shape[0] and array.shape[1] >= 17:
                return array[person_index]
            if array.ndim == 1 and array.shape[0] >= 17:
                return array
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _bbox_from_person(keypoints, boxes, person_index, offset_x, offset_y):
        if boxes is not None:
            try:
                box_array = np.asarray(boxes)
                if box_array.ndim == 2 and person_index < box_array.shape[0]:
                    x_min, y_min, x_max, y_max = [
                        float(value) for value in box_array[person_index][:4]
                    ]
                    if x_max > x_min and y_max > y_min:
                        return np.array(
                            [x_min + offset_x, y_min + offset_y, x_max + offset_x, y_max + offset_y],
                            dtype=np.float32,
                        )
            except (TypeError, ValueError, IndexError):
                pass

        valid = (keypoints[:, 0] > 1) & (keypoints[:, 1] > 1)
        if not np.any(valid):
            return np.zeros(4, dtype=np.float32)

        xs = keypoints[valid, 0]
        ys = keypoints[valid, 1]
        pad = max(8.0, 0.08 * max(float(xs.max() - xs.min()), float(ys.max() - ys.min())))
        return np.array(
            [
                xs.min() - pad + offset_x,
                ys.min() - pad + offset_y,
                xs.max() + pad + offset_x,
                ys.max() + pad + offset_y,
            ],
            dtype=np.float32,
        )

    def _normalize_people(self, keypoints):
        if isinstance(keypoints, np.ndarray):
            if keypoints.ndim == 2:
                return [keypoints]
            if keypoints.ndim == 3:
                return [keypoints[i] for i in range(keypoints.shape[0])]
            return []
        if isinstance(keypoints, (list, tuple)):
            return list(keypoints)
        return []

    def _is_on_court(self, image_point, court_mapper):
        if court_mapper is None:
            return True
        court_position = court_mapper.image_to_court(image_point)
        if court_position is None or len(court_position) < 2:
            return False
        x, y = float(court_position[0]), float(court_position[1])
        margin = self.court_filter_margin
        return -margin <= x <= 6.1 + margin and -margin <= y <= 13.4 + margin

    def draw_players(self, frame, player_tracker, cached_movement_stats, stats_visualizer=None, rally_count=0):
        if self.show_skeletons and self.current_pose_data is not None:
            t0 = time.time()
            self._draw_skeleton_on_frame(
                frame,
                self.current_pose_data["keypoints"],
                self.current_pose_data["offset_x"],
                self.current_pose_data["offset_y"],
            )
            if self.show_performance_stats:
                print(f"Drawing skeleton took {time.time() - t0:.2f} sec")

        t0 = time.time()
        for position in ["upper", "lower"]:
            if player_tracker.players[position] is None:
                continue

            color = (0, 255, 255) if position == "upper" else (255, 0, 255)
            cv2.circle(frame, tuple(map(int, player_tracker.players[position])), 5, color, -1, cv2.LINE_AA)
            player_id = "P1" if position == "upper" else "P2"
            label_x, label_y = map(int, player_tracker.players[position])
            cv2.putText(
                frame,
                player_id,
                (label_x + 8, max(20, label_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

            if self.show_player_trajectories:
                history = list(player_tracker.history[position])
                for i, pos in enumerate(history):
                    if pos is None:
                        continue
                    radius = int(2 + (i / len(history)) * 3) if history else 2
                    cv2.circle(frame, tuple(map(int, pos)), radius, color, -1, cv2.LINE_AA)

        if self.show_performance_stats:
            print(f"Drawing players and trajectories took {time.time() - t0:.2f} sec")

        if stats_visualizer is not None:
            t0 = time.time()
            stats_visualizer.draw_player_stats(frame, cached_movement_stats, rally_count)
            if self.show_performance_stats:
                print(f"Drawing player stats took {time.time() - t0:.2f} sec")

    def _draw_skeleton_on_frame(self, frame, keypoints, offset_x, offset_y):
        for person in self._normalize_people(keypoints):
            person_arr = np.asarray(person)
            if person_arr.ndim != 2 or person_arr.shape[1] < 2:
                continue

            keypoint_count = person_arr.shape[0]
            for a, b in self.skeleton_connections:
                if a >= keypoint_count or b >= keypoint_count:
                    continue
                x1, y1 = float(person_arr[a, 0]), float(person_arr[a, 1])
                x2, y2 = float(person_arr[b, 0]), float(person_arr[b, 1])
                if x1 > 1 and y1 > 1 and x2 > 1 and y2 > 1:
                    pt1 = (int(x1 + offset_x), int(y1 + offset_y))
                    pt2 = (int(x2 + offset_x), int(y2 + offset_y))
                    cv2.line(frame, pt1, pt2, (255, 191, 0), 2, cv2.LINE_AA)

            for i in range(keypoint_count):
                x_raw, y_raw = float(person_arr[i, 0]), float(person_arr[i, 1])
                if x_raw > 1 and y_raw > 1:
                    cv2.circle(frame, (int(x_raw + offset_x), int(y_raw + offset_y)), 3, (255, 128, 0), -1, cv2.LINE_AA)

    def get_current_pose_data(self):
        return self.current_pose_data
