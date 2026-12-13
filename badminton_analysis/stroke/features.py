"""Feature construction for the official BST ShuttleSet checkpoint.

The preprocessing mirrors ``prepare_train_on_shuttleset.py`` and
``shuttleset_dataset.py`` from the BST repository:

* joints are normalised relative to the player bounding box, with the box
  top-left as origin, the box diagonal as scale and centre alignment enabled;
* 19 COCO bone vectors are appended to the 17 joints;
* player positions are normalised by the badminton court boundary;
* shuttle positions are normalised by the video resolution;
* sequences are padded/truncated to 100 frames.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SHOT_CATEGORIES: Tuple[str, ...] = (
    "Smash",
    "Clear",
    "Drop",
    "Drive",
    "Lift",
    "Net shot",
)
OTHER_CATEGORY = "Other"
UNKNOWN_CATEGORY = "Unknown"

# Official order from ``get_stroke_types(side='Both')``.  Index 34 is Unknown.
FINE_CLASS_NAMES: Tuple[str, ...] = tuple(
    [f"Top_{name}" for name in (
        "放小球", "擋小球", "殺球", "點扣", "挑球", "防守回挑",
        "長球", "平球", "後場抽平球", "切球", "過渡切球", "推球",
        "撲球", "防守回抽", "勾球", "發短球", "發長球",
    )]
    + [f"Bottom_{name}" for name in (
        "放小球", "擋小球", "殺球", "點扣", "挑球", "防守回挑",
        "長球", "平球", "後場抽平球", "切球", "過渡切球", "推球",
        "撲球", "防守回抽", "勾球", "發短球", "發長球",
    )]
    + ["未知球種"]
)

# English definitions from the ShuttleSet documentation. Top/Bottom are the
# dataset's court-side class prefixes, not stroke categories.
_STROKE_TYPE_NAMES_EN: Tuple[str, ...] = (
    "Net shot", "Return net", "Smash", "Wrist smash", "Lob",
    "Defensive return lob", "Clear", "Drive", "Back-court drive",
    "Drop", "Passive drop", "Push", "Rush", "Defensive return drive",
    "Cross-court net shot", "Short service", "Long service",
)
FINE_CLASS_DISPLAY_NAMES: Tuple[str, ...] = tuple(
    [f"Top - {name}" for name in _STROKE_TYPE_NAMES_EN]
    + [f"Bottom - {name}" for name in _STROKE_TYPE_NAMES_EN]
    + [UNKNOWN_CATEGORY]
)

# Only direct matches to the six dashboard stroke families are collapsed.
# Push, rush, and service labels have no exact category in that taxonomy, so
# they remain visible as Other instead of being guessed into a nearby class.
_STROKE_TO_CATEGORY = {
    "殺球": "Smash",
    "點扣": "Smash",
    "長球": "Clear",
    "切球": "Drop",
    "過渡切球": "Drop",
    "平球": "Drive",
    "後場抽平球": "Drive",
    "防守回抽": "Drive",
    "挑球": "Lift",
    "防守回挑": "Lift",
    "放小球": "Net shot",
    "擋小球": "Net shot",
    "勾球": "Net shot",
}


def fine_label_to_category(label: str) -> str:
    """Map a fine class to a direct category match or explicit Other."""
    if label == "未知球種" or label == "Unknown":
        return UNKNOWN_CATEGORY
    stroke = label.split("_", 1)[-1]
    return _STROKE_TO_CATEGORY.get(stroke, OTHER_CATEGORY)


def fine_index_to_category(index: int) -> str:
    if 0 <= index < len(FINE_CLASS_NAMES):
        return fine_label_to_category(FINE_CLASS_NAMES[index])
    return UNKNOWN_CATEGORY


BONE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 2), (1, 3), (2, 4),
    (3, 5), (4, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

REGIONS: Tuple[str, ...] = ("upper", "lower")


def normalize_joints(
    joints: np.ndarray,
    bbox: np.ndarray,
    center_align: bool = True,
) -> np.ndarray:
    """Normalise one person's 17 joints using the bounding-box diagonal."""
    joints = np.asarray(joints, dtype=np.float32).reshape(17, 2)
    bbox = np.asarray(bbox, dtype=np.float32).reshape(4)

    diagonal = float(np.linalg.norm(bbox[2:] - bbox[:2]))
    if not np.isfinite(diagonal) or diagonal < 1.0:
        return np.zeros((17, 2), dtype=np.float32)

    normalized = np.zeros((17, 2), dtype=np.float32)
    valid = (joints[:, 0] > 0) & (joints[:, 1] > 0)
    normalized[valid, 0] = (joints[valid, 0] - bbox[0]) / diagonal
    normalized[valid, 1] = (joints[valid, 1] - bbox[1]) / diagonal

    if center_align:
        center = (bbox[:2] + bbox[2:]) / 2.0
        center_normalized = (center - bbox[:2]) / diagonal
        normalized -= center_normalized

    return normalized


def create_bones(joints: np.ndarray) -> np.ndarray:
    """Create 19 COCO bone vectors.  ``joints``: (t, m, 17, 2)."""
    bones = []
    for start, end in BONE_PAIRS:
        start_j = joints[:, :, start, :]
        end_j = joints[:, :, end, :]
        bone = np.where(
            (start_j != 0.0) & (end_j != 0.0),
            end_j - start_j,
            0.0,
        )
        bones.append(bone)
    return np.stack(bones, axis=-2)


def make_seq_len_same(
    target_len: int,
    joints: np.ndarray,
    pos: np.ndarray,
    shuttle: np.ndarray,
):
    """Exact padding/downsampling behaviour from the BST dataset."""
    video_len = len(pos)

    if video_len > target_len:
        need_padding = (video_len % target_len) > (target_len // 2)
        stride = video_len // target_len + int(need_padding)

        joints = joints[::stride][:target_len]
        pos = pos[::stride][:target_len]
        shuttle = shuttle[::stride][:target_len]

        new_video_len = len(pos)
        if need_padding:
            pad_len = target_len - new_video_len
            joints = np.pad(joints, ((0, pad_len), *([(0, 0)] * 3)))
            pos = np.pad(pos, ((0, pad_len), *([(0, 0)] * 2)))
            shuttle = np.pad(shuttle, ((0, pad_len), (0, 0)))
    else:
        new_video_len = video_len
        pad_len = target_len - new_video_len
        joints = np.pad(joints, ((0, pad_len), *([(0, 0)] * 3)))
        pos = np.pad(pos, ((0, pad_len), *([(0, 0)] * 2)))
        shuttle = np.pad(shuttle, ((0, pad_len), (0, 0)))

    return joints, pos, shuttle, new_video_len


def _as_point(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        point = np.asarray(value, dtype=np.float32).reshape(2)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(point)):
        return None
    return point


def _pose_arrays(player_record: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose = player_record.get("pose") or {}
    keypoints = _as_point_array(pose.get("keypoints"), expected=17)
    bbox = pose.get("bbox")
    scores = _as_score_array(pose.get("scores"), expected=17)

    if keypoints is None:
        return np.zeros((17, 2), dtype=np.float32), np.zeros(4, dtype=np.float32), scores

    if scores is not None:
        keypoints = keypoints.copy()
        keypoints[scores < 0.25] = 0.0

    if bbox is None:
        valid = (keypoints[:, 0] > 0) & (keypoints[:, 1] > 0)
        if not np.any(valid):
            return keypoints, np.zeros(4, dtype=np.float32), scores
        xs, ys = keypoints[valid, 0], keypoints[valid, 1]
        pad = max(8.0, 0.08 * max(float(xs.max() - xs.min()), float(ys.max() - ys.min())))
        bbox = np.array(
            [xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad],
            dtype=np.float32,
        )
    else:
        try:
            bbox = np.asarray(bbox, dtype=np.float32).reshape(4)
        except (TypeError, ValueError):
            bbox = np.zeros(4, dtype=np.float32)

    return keypoints, bbox, scores


def _as_point_array(value, expected: int) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.shape[0] != expected or arr.size < expected * 2:
        return None
    return arr[:, :2].reshape(expected, 2)


def _as_score_array(value, expected: int) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size != expected:
        return None
    return arr


class StrokeFeatureBuilder:
    """Build BST tensors from persisted detection records."""

    def __init__(
        self,
        width: int,
        height: int,
        court_width: float = 6.1,
        court_length: float = 13.4,
        seq_len: int = 100,
    ):
        if width <= 0 or height <= 0:
            raise ValueError("Video dimensions must be positive")
        self.width = float(width)
        self.height = float(height)
        self.court_width = float(court_width)
        self.court_length = float(court_length)
        self.seq_len = int(seq_len)

    def build(
        self,
        records: Sequence[dict],
        start_frame: int,
        end_frame: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
        """Return ``(JnB, shuttle, video_len, frame_indices, meta)``.

        ``JnB`` has shape ``(1, 100, 2, 72)``; ``shuttle`` ``(1, 100, 2)``.
        """
        selected = [
            record for record in records
            if start_frame <= int(record.get("frame", -1)) < end_frame
        ]
        if len(selected) < 2:
            raise ValueError(
                f"Need at least 2 detection frames between hits, got {len(selected)}"
            )

        joints_frames = []
        pos_frames = []
        shuttle_frames = []
        frame_indices = []
        valid_joint_frames = 0
        valid_shuttle_frames = 0

        for record in selected:
            joints = np.zeros((2, 17, 2), dtype=np.float32)
            pos = np.zeros((2, 2), dtype=np.float32)
            players = record.get("players") or {}

            for person_index, region in enumerate(REGIONS):
                player_record = players.get(region) or {}
                kp, bbox, _scores = _pose_arrays(player_record)
                joints[person_index] = normalize_joints(kp, bbox, center_align=True)

                court_point = _as_point(player_record.get("court"))
                if court_point is not None:
                    pos[person_index, 0] = court_point[0] / self.court_width
                    pos[person_index, 1] = court_point[1] / self.court_length

            if np.any(joints != 0.0):
                valid_joint_frames += 1

            shuttle_point = _as_point((record.get("shuttlecock") or {}).get("image"))
            if shuttle_point is None:
                shuttle_xy = np.zeros(2, dtype=np.float32)
            else:
                shuttle_xy = np.array(
                    [shuttle_point[0] / self.width, shuttle_point[1] / self.height],
                    dtype=np.float32,
                )
                valid_shuttle_frames += 1

            joints_frames.append(joints)
            pos_frames.append(pos)
            shuttle_frames.append(shuttle_xy)
            frame_indices.append(int(record.get("frame", -1)))

        joints_arr = np.stack(joints_frames).astype(np.float32)
        pos_arr = np.stack(pos_frames).astype(np.float32)
        shuttle_arr = np.stack(shuttle_frames).astype(np.float32)

        joints_arr, pos_arr, shuttle_arr, video_len = make_seq_len_same(
            self.seq_len, joints_arr, pos_arr, shuttle_arr
        )

        bones = create_bones(joints_arr)
        human_pose = np.concatenate((joints_arr, bones), axis=-2)
        human_pose = human_pose.reshape(1, self.seq_len, 2, (17 + len(BONE_PAIRS)) * 2)
        human_pose = human_pose.astype(np.float32)

        shuttle_tensor = shuttle_arr.reshape(1, self.seq_len, 2).astype(np.float32)
        video_len_tensor = np.array([min(int(video_len), self.seq_len)], dtype=np.int64)

        meta = {
            "source_frames": len(selected),
            "modelled_frames": int(video_len),
            "valid_joint_frames": valid_joint_frames,
            "valid_shuttle_frames": valid_shuttle_frames,
            "first_frame": frame_indices[0],
            "last_frame": frame_indices[-1],
        }

        return human_pose, shuttle_tensor, video_len_tensor, np.asarray(frame_indices), meta
