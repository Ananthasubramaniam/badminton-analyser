"""Headless analysis pipeline, built-in match library and result cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from badminton_analysis.court.mapper import (
    CourtMapper,
    auto_detect_preview,
    compute_expanded_roi,
    resolve_court_corners,
)
from badminton_analysis.stroke.analysis import (
    annotate_shots_on_video,
    build_report,
    classify_shots,
    detect_hit_events,
    load_detections,
    report_to_markdown,
    write_report_files,
)
from badminton_analysis.stroke.classifier import (
    DEFAULT_CHECKPOINT,
    StrokeClassifier,
)
from badminton_analysis.system import BadmintonAnalysisSystem, load_runtime_dependencies

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT_DIR, "videos")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")
UPLOAD_DIR = os.path.join(OUTPUT_DIR, "uploads")
THUMB_DIR = os.path.join(OUTPUT_DIR, "library_thumbnails")

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi")
ANALYSIS_REVISION = "7"

DEFAULT_OPTIONS: Dict[str, object] = {
    "pose_family": "yolo-pose",
    "pose_mode": "balanced",
    "language": "en",
    "audio": True,
    "show_skeletons": True,
    "show_player_trajectories": True,
    "show_court_trajectory": True,
    "show_shuttlecock_trajectory": True,
    # Player speed/distance overlays are inherited prototype estimates and are
    # excluded from the presentation by default.
    "show_player_stats": False,
    "show_pose_roi": False,
    "visualize_positions": False,
    "yolo_pose_model": "weights/yolo11n-pose.pt",
    "ball_model": "weights/yolo11s-ball.pt",
    "stroke_checkpoint": DEFAULT_CHECKPOINT,
}

_dependencies_loaded = False
_stroke_classifier: Optional[StrokeClassifier] = None
_stroke_classifier_error: Optional[str] = None


def _ensure_dirs():
    for path in (OUTPUT_DIR, CACHE_DIR, UPLOAD_DIR, THUMB_DIR):
        os.makedirs(path, exist_ok=True)


def imread_safe(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread with a Unicode-path fallback for Windows."""
    img = cv2.imread(path, flags)
    if img is None and os.path.isfile(path):
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, flags)
        except Exception:
            pass
    return img


def _ensure_dependencies():
    global _dependencies_loaded
    if not _dependencies_loaded:
        load_runtime_dependencies()
        _dependencies_loaded = True


def _ffmpeg_binary():
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.isfile(path):
            return path
    except Exception:
        pass
    return shutil.which("ffmpeg")


def probe_video(path: str) -> dict:
    """Return file metadata without decoding the whole video."""
    info: Dict[str, object] = {
        "name": os.path.basename(path) if path else "",
        "path": os.path.abspath(path) if path else "",
        "bytes": os.path.getsize(path) if path and os.path.isfile(path) else 0,
        "format": os.path.splitext(path)[1].lower().lstrip(".") if path else "",
        "fps": 0.0,
        "frames": 0,
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
    }
    if not path or not os.path.isfile(path):
        return info

    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info["fps"] = round(fps, 4)
        info["frames"] = frames
        info["duration_sec"] = round(frames / fps, 3) if fps > 0 else 0.0
        info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return info


def format_duration(seconds: Optional[float]) -> str:
    seconds = max(0, int(float(seconds or 0)))
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes:02d}:{remainder:02d}"


def generate_thumbnail(video_path: str, output_path: str, frame_ratio: float = 0.1) -> Optional[str]:
    """Extract a representative thumbnail and save it as JPEG."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    index = min(max(1, int(frames * frame_ratio)), max(0, frames - 1)) if frames > 1 else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None

    height, width = frame.shape[:2]
    scale = min(1.0, 720 / max(width, height))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
    _ensure_dirs()
    cv2.imwrite(output_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    return output_path if os.path.isfile(output_path) else None


def discover_library(video_dir: str = VIDEO_DIR, thumb_dir: str = THUMB_DIR) -> List[dict]:
    """Auto-discover built-in videos and refresh thumbnails/metadata."""
    _ensure_dirs()
    if not os.path.isdir(video_dir):
        return []

    entries: List[dict] = []
    names = sorted(
        name for name in os.listdir(video_dir)
        if name.lower().endswith(VIDEO_EXTENSIONS)
    )
    for name in names:
        path = os.path.join(video_dir, name)
        info = probe_video(path)
        key = "library:" + name
        thumb_path = os.path.join(thumb_dir, os.path.splitext(name)[0] + ".jpg")
        thumbnail = generate_thumbnail(path, thumb_path)
        entries.append(
            {
                "key": key,
                "source": "library",
                "name": name,
                "path": os.path.abspath(path),
                "thumbnail": thumbnail,
                **{k: v for k, v in info.items() if k != "path"},
            }
        )
    return entries


def library_label(entry: dict, include_cached: bool = False) -> str:
    label = (
        f"{entry['name']}  •  {format_duration(entry.get('duration_sec'))}  •  "
        f"{entry.get('width', '?')}×{entry.get('height', '?')}  •  "
        f"{float(entry.get('fps') or 0):.2f} fps"
    )
    if include_cached:
        label += "  •  cached" if cache_exists(entry["path"], DEFAULT_OPTIONS) else "  •  new"
    return label


def _file_signature(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_options(options: Optional[dict] = None) -> Dict[str, object]:
    merged = dict(DEFAULT_OPTIONS)
    if options:
        merged.update({k: v for k, v in options.items() if v is not None})
    return merged


def analysis_cache_key(video_path: str, options: Optional[dict] = None) -> str:
    options = merge_options(options)
    relevant = {
        "pose_family": options.get("pose_family"),
        "pose_mode": options.get("pose_mode"),
        "audio": options.get("audio"),
        "yolo_pose_model": options.get("yolo_pose_model"),
        "ball_model": options.get("ball_model"),
        "stroke_checkpoint": options.get("stroke_checkpoint"),
        "manual_corners": options.get("manual_corners"),
        "visualize_positions": options.get("visualize_positions"),
        "show_player_stats": options.get("show_player_stats"),
    }
    payload = json.dumps(
        {
            "signature": _file_signature(video_path),
            "analysis_revision": ANALYSIS_REVISION,
            "options": relevant,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def cache_dir_for(video_path: str, options: Optional[dict] = None) -> str:
    _ensure_dirs()
    return os.path.join(CACHE_DIR, analysis_cache_key(video_path, options))


def cache_exists(video_path: str, options: Optional[dict] = None) -> bool:
    if not video_path or not os.path.isfile(video_path):
        return False
    directory = cache_dir_for(video_path, options)
    return (
        os.path.isfile(os.path.join(directory, "report.json"))
        and os.path.isfile(os.path.join(directory, "result.json"))
    )


def load_cached_result(video_path: str, options: Optional[dict] = None) -> Optional[dict]:
    if not cache_exists(video_path, options):
        return None
    directory = cache_dir_for(video_path, options)
    try:
        with open(os.path.join(directory, "result.json"), "r", encoding="utf-8") as handle:
            result = json.load(handle)
        if result.get("analysis_revision") != ANALYSIS_REVISION:
            return None
        result["from_cache"] = True
        return result
    except Exception:
        return None


def save_upload(upload_path: str) -> str:
    """Copy an uploaded video into a stable uploads directory."""
    if not upload_path or not os.path.isfile(upload_path):
        raise RuntimeError("Please upload a video file first.")
    extension = os.path.splitext(upload_path)[1].lower()
    if extension not in VIDEO_EXTENSIONS:
        raise RuntimeError(
            "Unsupported video format. Please upload an MP4, MOV or AVI file."
        )
    _ensure_dirs()
    name = os.path.basename(upload_path)
    stem, suffix = os.path.splitext(name)
    digest = _file_signature(upload_path)[:10]
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "upload"
    target = os.path.join(UPLOAD_DIR, f"{safe_stem}_{digest}{suffix}")
    if not os.path.isfile(target):
        shutil.copyfile(upload_path, target)
    return target


def prepare_court(template_path, manual_corners=None):
    """Detect (or apply) court corners on a still image."""
    _ensure_dependencies()
    template_color = imread_safe(template_path)
    if template_color is None:
        raise FileNotFoundError(f"Cannot read template image: {template_path}")

    if manual_corners and len(manual_corners) == 4:
        corners, roi_corners, mid_height = resolve_court_corners(
            template_color, manual_corners=manual_corners
        )
        preview = template_color.copy()
        if corners:
            pts = [list(c) for c in corners]
            cv2.polylines(preview, [np.array(pts, dtype=np.int32)], True, (0, 255, 0), 3)
    else:
        corners_auto, preview = auto_detect_preview(template_color)
        if preview is not None:
            h, w = template_color.shape[:2]
            preview = cv2.resize(preview, (w, h))
        if corners_auto:
            corners, roi_corners, mid_height = resolve_court_corners(
                template_color, manual_corners=corners_auto
            )
        else:
            corners, roi_corners, mid_height = None, None, None

    return {
        "corners": corners,
        "roi_corners": roi_corners,
        "mid_height": mid_height,
        "preview_bgr": preview,
    }


def parse_manual_corners(text: Optional[str]) -> Optional[List[Tuple[int, int]]]:
    """Parse ``x,y; x,y; x,y; x,y`` into four corner tuples."""
    if not text or not str(text).strip():
        return None
    tokens = [part.strip() for part in re.split(r"[;\n|]", str(text)) if part.strip()]
    if len(tokens) != 4:
        raise ValueError("Enter exactly four corners as x,y; x,y; x,y; x,y")
    corners = []
    for token in tokens:
        parts = re.split(r"[,\s]+", token)
        if len(parts) != 2:
            raise ValueError(f"Invalid corner: {token}")
        corners.append((int(float(parts[0])), int(float(parts[1]))))
    return corners


def prepare_court_from_video(
    video_path: str,
    manual_corners=None,
    output_dir: Optional[str] = None,
) -> dict:
    """Auto-detect court corners from a representative video frame."""
    _ensure_dependencies()
    _ensure_dirs()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    index = min(max(1, int(frames * 0.05)), max(0, frames - 1)) if frames > 1 else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Cannot read a court frame from: {video_path}")

    result = prepare_court_from_frame(frame, manual_corners)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        frame_path = os.path.join(output_dir, "court_source.jpg")
        preview_path = os.path.join(output_dir, "court_preview.jpg")
        cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if result["preview_bgr"] is not None:
            cv2.imwrite(preview_path, result["preview_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        result["frame_path"] = frame_path
        result["preview_path"] = preview_path if os.path.isfile(preview_path) else None
    return result


def prepare_court_from_frame(frame, manual_corners=None) -> dict:
    if manual_corners:
        corners, roi_corners, mid_height = resolve_court_corners(
            frame, manual_corners=manual_corners
        )
        preview = frame.copy()
        if corners:
            pts = [list(c) for c in corners]
            cv2.polylines(preview, [np.array(pts, dtype=np.int32)], True, (0, 255, 0), 3)
            for idx, pt in enumerate(corners, 1):
                cv2.circle(preview, pt, 5, (0, 0, 255), -1)
                cv2.putText(
                    preview, str(idx), (pt[0] + 6, pt[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA,
                )
    else:
        auto_corners, preview = auto_detect_preview(frame)
        if preview is not None:
            h, w = frame.shape[:2]
            preview = cv2.resize(preview, (w, h))
        if auto_corners:
            corners, roi_corners, mid_height = resolve_court_corners(
                frame, manual_corners=auto_corners
            )
        else:
            corners, roi_corners, mid_height = None, None, None

    return {
        "corners": corners,
        "roi_corners": roi_corners,
        "mid_height": mid_height,
        "preview_bgr": preview,
    }


def _reencode_for_browser(video_path: str, output_dir: str, prefix: str = "web_") -> str:
    """Re-encode an OpenCV MP4 as browser-compatible H.264."""
    if not video_path or not os.path.isfile(video_path):
        return video_path
    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        return video_path

    os.makedirs(output_dir, exist_ok=True)
    web_path = os.path.join(output_dir, prefix + os.path.basename(video_path))
    try:
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", video_path,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-movflags", "+faststart",
                web_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,
            check=True,
        )
        if os.path.isfile(web_path) and os.path.getsize(web_path) > 0:
            return web_path
    except (OSError, subprocess.SubprocessError):
        pass
    return video_path


def _scale_corners_to_video(corners, template_path, video_path):
    template_img = imread_safe(template_path)
    if template_img is None:
        return corners
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return corners
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    tmpl_h, tmpl_w = template_img.shape[:2]
    if tmpl_w == frame_w and tmpl_h == frame_h:
        return corners
    sx = frame_w / tmpl_w
    sy = frame_h / tmpl_h
    return [(int(x * sx), int(y * sy)) for x, y in corners]


def run_analysis(
    video_path,
    template_path,
    corners,
    options,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    output_dir: Optional[str] = None,
):
    """Run player/shuttle detection and tracking headlessly."""
    _ensure_dependencies()
    _ensure_dirs()

    corners = _scale_corners_to_video(corners, template_path, video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    roi_corners = compute_expanded_roi(corners, (frame_h, frame_w, 3))
    mapper = CourtMapper(corners)
    mid_height = mapper.mid_height

    if not output_dir:
        _ensure_dirs()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(OUTPUT_DIR, f"run_{video_name}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "court_annotations.txt"), "w", encoding="utf-8") as handle:
        handle.write(f"corners={corners}\n")
        handle.write(f"roi_corners={roi_corners}\n")
        handle.write(f"mid_height={mid_height}\n")

    options = merge_options(options)
    language = str(options.get("language", "en"))
    system = BadmintonAnalysisSystem(
        video_path,
        show_display=False,
        show_skeletons=bool(options.get("show_skeletons", True)),
        show_player_trajectories=bool(options.get("show_player_trajectories", True)),
        show_court_trajectory=bool(options.get("show_court_trajectory", True)),
        show_shuttlecock_trajectory=bool(options.get("show_shuttlecock_trajectory", True)),
        show_player_stats=bool(options.get("show_player_stats", True)),
        show_performance_stats=False,
        save_images=False,
        language=language,
        output_dir=output_dir,
        ball_model_path=str(options.get("ball_model")),
        template_path=template_path,
        pose_mode=str(options.get("pose_mode", "balanced")),
        pose_family=str(options.get("pose_family", "yolo-pose")),
        yolo_pose_model=str(options.get("yolo_pose_model")),
        show_pose_roi=bool(options.get("show_pose_roi", False)),
    )
    system.keep_audio = bool(options.get("audio", True))
    system.process_video(progress_callback=progress_cb)

    if options.get("visualize_positions"):
        if language == "en":
            from badminton_analysis.visualization.player_positions_en import analyze_player_positions
        else:
            from badminton_analysis.visualization.player_positions_zh import analyze_player_positions
        vis_dir = os.path.join(output_dir, "position_visualizations")
        analyze_player_positions(system.detections_path, vis_dir, fps=system.fps)

    web_video = _reencode_for_browser(system.output_video_path, output_dir)

    result = {
        "output_dir": output_dir,
        "video": web_video,
        "metadata": system.metadata_path,
        "detections": system.detections_path,
        "visualizations": [],
    }
    vis_dir = os.path.join(output_dir, "position_visualizations")
    if os.path.isdir(vis_dir):
        for root, _dirs, files in os.walk(vis_dir):
            for name in sorted(files):
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    result["visualizations"].append(os.path.join(root, name))
    return result


def _get_stroke_classifier(checkpoint_path: str) -> Tuple[Optional[StrokeClassifier], Optional[str]]:
    global _stroke_classifier, _stroke_classifier_error
    if _stroke_classifier is not None:
        return _stroke_classifier, None
    if _stroke_classifier_error is not None:
        return None, _stroke_classifier_error
    try:
        _stroke_classifier = StrokeClassifier(checkpoint_path)
        return _stroke_classifier, None
    except Exception as exc:
        _stroke_classifier_error = f"{type(exc).__name__}: {exc}"
        return None, _stroke_classifier_error


def analyse_video(
    video_path: str,
    options: Optional[dict] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    force: bool = False,
) -> dict:
    """Detect, track, classify and cache one video."""
    _ensure_dirs()
    if not video_path or not os.path.isfile(video_path):
        raise RuntimeError("Video file not found.")

    options = merge_options(options)
    directory = cache_dir_for(video_path, options)
    result_path = os.path.join(directory, "result.json")

    def report_progress(value: float, message: str):
        if progress_cb:
            progress_cb(max(0.0, min(1.0, value)), message)

    if not force:
        cached = load_cached_result(video_path, options)
        if cached:
            report_progress(1.0, "Loaded cached analysis")
            return cached

    os.makedirs(directory, exist_ok=True)
    started = time.time()

    files = os.listdir(directory)
    existing_detections = os.path.join(directory, "detections.jsonl")
    existing_metadata = os.path.join(directory, "metadata.json")
    existing_video = next(
        (
            os.path.join(directory, name)
            for name in sorted(files)
            if name.startswith("web_detect_") and name.lower().endswith(".mp4")
        ),
        None,
    )
    can_reuse = (
        not force
        and os.path.isfile(existing_detections)
        and os.path.isfile(existing_metadata)
        and bool(existing_video)
    )

    if can_reuse:
        report_progress(0.05, "Reusing completed detection outputs")
        vis_dir = os.path.join(directory, "position_visualizations")
        visualizations = []
        if os.path.isdir(vis_dir):
            for root, _dirs, names in os.walk(vis_dir):
                for name in sorted(names):
                    if name.lower().endswith((".png", ".jpg", ".jpeg")):
                        visualizations.append(os.path.join(root, name))
        tracking = {
            "video": existing_video,
            "metadata": existing_metadata,
            "detections": existing_detections,
            "visualizations": visualizations,
        }
        court = {
            "preview_path": os.path.join(directory, "court_preview.jpg")
            if os.path.isfile(os.path.join(directory, "court_preview.jpg"))
            else None
        }
    else:
        report_progress(0.02, "Detecting court boundaries")
        manual_corners = parse_manual_corners(options.get("manual_corners"))
        court = prepare_court_from_video(video_path, manual_corners, output_dir=directory)
        if not court["corners"]:
            raise RuntimeError(
                "Automatic court detection failed. Enter four court corners as "
                "'x,y; x,y; x,y; x,y' in Processing options."
            )

        last_ratio = [-1.0]

        def frame_progress(done: int, total: int):
            ratio = done / max(1, total)
            if ratio - last_ratio[0] >= 0.05 or done >= total:
                last_ratio[0] = ratio
                report_progress(
                    0.05 + 0.72 * ratio,
                    f"Detecting and tracking frame {done}/{total}",
                )

        report_progress(0.05, "Running player, pose and shuttle detection")
        tracking = run_analysis(
            video_path=video_path,
            template_path=court["frame_path"],
            corners=court["corners"],
            options=options,
            progress_cb=frame_progress,
            output_dir=directory,
        )

    report_progress(0.80, "Loading detections")
    with open(tracking["metadata"], "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    records = load_detections(tracking["detections"])
    video_meta = metadata.get("video") or {}
    fps = float(video_meta.get("fps") or 0.0)
    width = int(video_meta.get("width") or 0)
    height = int(video_meta.get("height") or 0)
    events = detect_hit_events(records, fps, width, height)

    report_progress(0.86, "Running BST stroke classifier")
    checkpoint = str(options.get("stroke_checkpoint") or DEFAULT_CHECKPOINT)
    classifier, classifier_error = _get_stroke_classifier(checkpoint)
    shots, status, inference_error = classify_shots(
        records, events, metadata, classifier=classifier, allow_heuristic_fallback=True
    )
    error = classifier_error or inference_error

    report = build_report(
        metadata,
        tracking["detections"],
        shots,
        events,
        status,
        error,
        checkpoint,
    )
    report_paths = write_report_files(directory, report, report_to_markdown(report))

    report_progress(0.94, "Overlaying shot labels")
    source_video = tracking["video"]
    labelled_mp4v = os.path.join(directory, "labelled_shots.mp4")
    labelled = annotate_shots_on_video(
        source_video, [shot.as_dict() for shot in shots], labelled_mp4v, fps
    )
    labelled_browser = _reencode_for_browser(
        labelled or source_video, directory, prefix="web_labelled_"
    )

    result = {
        "analysis_revision": ANALYSIS_REVISION,
        "cache_key": os.path.basename(directory),
        "video_path": os.path.abspath(video_path),
        "video_name": os.path.basename(video_path),
        "output_dir": directory,
        "video": labelled_browser,
        "detection_video": source_video,
        "metadata": tracking["metadata"],
        "detections": tracking["detections"],
        "visualizations": tracking["visualizations"],
        "court_preview": court.get("preview_path"),
        "report": report_paths["report"],
        "shots_json": report_paths["shots"],
        "markdown": report_paths["markdown"],
        "csv": report_paths["csv"],
        "status": status,
        "classifier_error": error,
        "processing_seconds": round(time.time() - started, 2),
        "from_cache": False,
    }
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    report_progress(1.0, "Analysis complete")
    return result
