"""Clean, minimal Gradio UI for local badminton analytics."""

from __future__ import annotations

import html
import inspect
import json
import os
import re
from typing import Optional

import gradio as gr
import pandas as pd

from webui import api, gemini, intelligence, pipeline

# Clean, flat, minimal styling. No gradients, no glass, no emoji, one accent.
_CSS = """
:root {
  --app-bg: #f6f7f9;
  --app-surface: #ffffff;
  --app-border: #e5e7eb;
  --app-border-strong: #d1d5db;
  --app-text: #111418;
  --app-muted: #5b6470;
  --app-accent: #2563eb;
  --app-accent-weak: #eef2ff;
  --app-radius: 10px;
}

.gradio-container {
  background: var(--app-bg) !important;
  color: var(--app-text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
  max-width: 1200px !important;
  margin: 0 auto !important;
  padding: 24px !important;
}

.app-shell { max-width: 1200px; margin: 0 auto; padding: 0; }

.app-header {
  background: var(--app-surface);
  border: 1px solid var(--app-border);
  border-radius: var(--app-radius);
  padding: 22px 24px;
  margin-bottom: 20px;
}
.app-header h1 {
  margin: 0; font-size: 22px; font-weight: 600;
  letter-spacing: -0.02em; color: var(--app-text);
}
.app-header p {
  margin: 6px 0 0; color: var(--app-muted);
  font-size: 14px; line-height: 1.5; max-width: 60ch;
}

.card {
  background: var(--app-surface);
  border: 1px solid var(--app-border);
  border-radius: var(--app-radius);
  padding: 18px;
  box-shadow: none;
}
.section-title { font-size: 15px; font-weight: 600; margin: 0 0 6px; color: var(--app-text); }
.section-copy { color: var(--app-muted); font-size: 13px; line-height: 1.5; margin: 0 0 14px; }

.metric-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px; margin: 0 0 16px;
}
.metric {
  background: var(--app-surface); border: 1px solid var(--app-border);
  border-radius: var(--app-radius); padding: 12px 14px;
}
.metric-label { color: var(--app-muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
.metric-value { color: var(--app-text); font-size: 18px; font-weight: 600; margin-top: 4px; }
.metric-value small { color: var(--app-muted); font-size: 12px; font-weight: 400; }

.category-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px;
}
.category-card {
  background: var(--app-surface); border: 1px solid var(--app-border);
  border-radius: var(--app-radius); padding: 12px;
}
.category-name { color: var(--app-muted); font-size: 12px; }
.category-count { font-size: 20px; font-weight: 600; margin-top: 3px; color: var(--app-text); }
.category-bar { height: 4px; margin-top: 9px; border-radius: 4px; background: var(--app-border); }
.category-bar > span { display: block; height: 100%; background: var(--app-accent); border-radius: 4px; }

.status-line { color: var(--app-muted); font-size: 13px; }
.status-line strong { color: var(--app-text); }

.gr-group, .gr-panel { border-color: var(--app-border) !important; }
.gr-gallery .thumbnail-item { border-radius: var(--app-radius) !important; border: 1px solid var(--app-border) !important; }
.gr-tab-item { border-radius: var(--app-radius) !important; }
footer { display: none !important; }
"""

_THEME = gr.themes.Default(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill="#f6f7f9",
    body_text_color="#111418",
    body_text_color_subdued="#5b6470",
    block_background_fill="#ffffff",
    block_border_color="#e5e7eb",
    block_title_text_color="#111418",
    input_background_fill="#ffffff",
    input_border_color="#d1d5db",
    button_primary_background_fill="#2563eb",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_text_color="#111418",
    button_secondary_border_color="#d1d5db",
)

_SHOT_COLUMNS = [
    "#", "Time", "Hitter", "Category", "Fine BST label",
    "Fine probability", "Category probability", "Status",
]
_CANDIDATE_COLUMNS = ["Frame", "Time", "Hitter", "Evidence", "Hand px", "Score"]
_COUNT_COLUMNS = ["Category", "Count"]

# Order of the result components returned by display_result() / _empty_display().
# Kept at module scope so the UI wiring can assert its length before launch.
DISPLAY_OUTPUT_FIELDS = (
    "result_state",
    "status_md",
    "stat_cards",
    "court_preview",
    "annotated_video",
    "detection_video",
    "tracking_note",
    "shot_timeline",
    "shot_table",
    "distribution_chart",
    "counts_table",
    "category_cards",
    "analytics_table",
    "report_md",
    "candidate_table",
    "report_file",
    "csv_file",
    "shots_file",
    "json_file",
    "labelled_file",
    "analysis_categories",
)


def _df(columns, rows=None):
    return pd.DataFrame(rows or [], columns=columns)


# CJK ranges (Chinese ideographs + CJK punctuation + fullwidth forms).
_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _strip_cjk(value) -> str:
    """Remove Chinese characters so no Chinese text is shown in the UI."""
    if value is None:
        return ""
    text = _CJK_RE.sub("", str(value)).strip()
    # Drop separators left dangling once a Chinese label is removed (e.g. Top_X -> Top_).
    text = text.rstrip("_-").strip()
    return text


def _escape(value) -> str:
    return html.escape(_strip_cjk(value))


def _hitter_label(value) -> str:
    if value == "upper":
        return "Player 1 (starts upper court)"
    if value == "lower":
        return "Player 2 (starts lower court)"
    return "—"


def _entry_from_key(key):
    """Resolve a dropdown key to a video entry without relying on UI state."""
    if not key or not isinstance(key, str):
        return None
    prefix, separator, value = key.partition(":")
    if not separator or not value:
        return None
    if prefix == "library":
        path = os.path.join(pipeline.VIDEO_DIR, value)
        source = "library"
    elif prefix == "upload":
        path = value
        source = "upload"
    else:
        return None
    if not os.path.isfile(path):
        return None
    info = pipeline.probe_video(path)
    return {
        "key": key,
        "source": source,
        "name": os.path.basename(path),
        "path": os.path.abspath(path),
        **{k: v for k, v in info.items() if k != "path"},
    }


def _gallery_value(entries):
    gallery = []
    for entry in entries or []:
        thumb = entry.get("thumbnail")
        if not thumb or not os.path.isfile(thumb):
            continue
        caption = _strip_cjk(pipeline.library_label(entry))
        gallery.append((thumb, caption))
    return gallery or None


def _choices(entries):
    return [(_strip_cjk(pipeline.library_label(entry)), entry["key"]) for entry in (entries or [])]


def _read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def explain_current_match(result):
    """Generate a coach-facing explanation from the current structured report."""
    if not result:
        raise gr.Error("Analyse or select a match before generating an explanation.")
    try:
        match = intelligence.load_match_intelligence(result)
        model, explanation = gemini.generate_explanation(match)
    except Exception as exc:
        raise gr.Error(str(exc))
    return f"Generated with `{model}` from saved match data. Predictions and uncertainty are preserved.", explanation


def ask_current_match(result, question, history, active_match_id):
    """Answer a question against the selected match and its recent chat history."""
    if not result:
        raise gr.Error("Analyse or select a match before asking a question.")
    if not str(question or "").strip():
        raise gr.Error("Enter a question about the selected match.")
    try:
        match = intelligence.load_match_intelligence(result)
        match_id = (match.get("match") or {}).get("match_id") or result.get("cache_key")
        prior = list(history or []) if active_match_id == match_id else []
        context = intelligence.retrieve_match_context(match, question)
        answer = gemini.answer_match_question(context, question, history=prior)
    except Exception as exc:
        raise gr.Error(str(exc))
    messages = prior + [
        {"role": "user", "content": str(question).strip()},
        {"role": "assistant", "content": answer},
    ]
    return messages, match_id, ""


def reset_match_chat(_match_key=None):
    """Clear chat turns when the user selects a different library item."""
    return [], None


def clear_match_chat():
    return [], None, ""


def _metric(label, value, suffix=""):
    suffix_html = f" <small>{_escape(suffix)}</small>" if suffix else ""
    return (
        f"<div class='metric'><div class='metric-label'>{_escape(label)}</div>"
        f"<div class='metric-value'>{_escape(value)}{suffix_html}</div></div>"
    )


def _stat_cards(report, result):
    video = report.get("video") or {}
    summary = report.get("summary") or {}
    model = report.get("model") or {}
    counts = summary.get("counts_by_category") or {}
    bst_counts = sum(1 for shot in report.get("shots", []) if shot.get("source") == "bst")
    heuristic_counts = sum(
        1 for shot in report.get("shots", []) if shot.get("source") == "experimental_heuristic"
    )
    cards = [
        _metric("Duration", f"{float(video.get('duration_sec') or 0):.2f}", "s"),
        _metric("Resolution", f"{video.get('width', '?')}×{video.get('height', '?')}"),
        _metric("Frame rate", f"{float(video.get('fps') or 0):.2f}", "fps"),
        _metric("Candidates", summary.get("candidate_hit_count", 0)),
        _metric("BST predictions", bst_counts),
        _metric("Estimates", heuristic_counts),
        _metric("Status", str(model.get("status", "unknown")).replace("_", " ")),
    ]
    return "<div class='metric-grid'>" + "".join(cards) + "</div>"


def _category_cards(report):
    counts = dict(((report.get("summary") or {}).get("counts_by_category") or {}))
    unknown = sum(1 for shot in report.get("shots", []) if shot.get("category") == "Unknown")
    counts["Unknown"] = unknown
    maximum = max(1, max(counts.values()))
    cards = []
    for name, count in counts.items():
        width = int(round(100 * float(count) / maximum))
        cards.append(
            "<div class='category-card'>"
            f"<div class='category-name'>{_escape(name)}</div>"
            f"<div class='category-count'>{int(count)}</div>"
            f"<div class='category-bar'><span style='width:{width}%'></span></div>"
            "</div>"
        )
    return "<div class='category-grid'>" + "".join(cards) + "</div>"


def _shot_rows(report):
    rows = []
    for shot in report.get("shots", []):
        timestamp = float(shot.get("timestamp_sec") or 0)
        fine_probability = shot.get("fine_class_probability", shot.get("model_confidence"))
        category_probability = shot.get("category_probability", shot.get("category_confidence"))
        fine_label = shot.get("fine_label_display") or _strip_cjk(shot.get("fine_label")) or "—"
        rows.append(
            [
                shot.get("index", ""),
                f"{pipeline.format_duration(timestamp)}  ({timestamp:.2f}s)",
                _hitter_label(shot.get("hitter")),
                _strip_cjk(shot.get("category", "Unknown")) or "Unknown",
                fine_label,
                "—" if fine_probability is None else f"{float(fine_probability):.3f}",
                "—" if category_probability is None else f"{float(category_probability):.3f}",
                shot.get("classification_status", shot.get("source", "unknown")),
            ]
        )
    return rows


def _candidate_rows(report):
    rows = []
    for event in report.get("candidate_hits", []):
        distance = event.get("hand_distance_px")
        rows.append(
            [
                event.get("frame", ""),
                f"{pipeline.format_duration(event.get('timestamp_sec'))}  ({float(event.get('timestamp_sec') or 0):.2f}s)",
                _hitter_label(event.get("hitter")),
                _strip_cjk(event.get("evidence")) or "—",
                "—" if distance is None else f"{float(distance):.1f}",
                f"{float(event.get('score') or 0):.3f}",
            ]
        )
    return rows


def _timeline(report):
    shots = report.get("shots", [])
    lines = [
        "### Shot timeline",
        "",
        "Timestamps are derived from the source video frame rate.",
        "",
    ]
    if not shots:
        lines.append("_No candidate shot intervals were produced for this video._")
        return "\n".join(lines)
    for shot in shots:
        timestamp = float(shot.get("timestamp_sec") or 0)
        fine_probability = shot.get("fine_class_probability", shot.get("model_confidence"))
        category_probability = shot.get("category_probability", shot.get("category_confidence"))
        status = shot.get("classification_status", shot.get("source"))
        if status == "insufficient_data":
            conf = "not classified (insufficient shuttle data)"
        elif status == "model_unknown":
            conf = (
                "BST Unknown"
                if fine_probability is None
                else f"BST Unknown (fine-class probability {float(fine_probability):.2f})"
            )
        elif status == "classifier_unavailable":
            conf = "BST unavailable"
        elif category_probability is not None:
            conf = (
                f"category probability {float(category_probability):.2f}; "
                f"fine-class probability {float(fine_probability):.2f}"
                if fine_probability is not None
                else f"category probability {float(category_probability):.2f}"
            )
        else:
            conf = "estimate"
        note = ""
        if shot.get("source") == "experimental_heuristic":
            note = " · experimental"
        elif status == "model_unknown":
            note = " · model selected its Unknown class"
        lines.append(
            f"- **{pipeline.format_duration(timestamp)}** · #{shot.get('index')} "
            f"**{_strip_cjk(shot.get('category'))}** · {_hitter_label(shot.get('hitter'))} · "
            f"{conf}{note}"
        )
    return "\n".join(lines)


def _tracking_note(report, result):
    video = report.get("video") or {}
    total = int(video.get("total_frames") or 0)
    valid_shuttle = []
    for shot in report.get("shots", []):
        seq = shot.get("sequence") or {}
        if seq:
            valid_shuttle.append(int(seq.get("valid_shuttle_frames") or 0))
    best = max(valid_shuttle) if valid_shuttle else 0
    lines = [
        "### Tracking overlays",
        "",
        f"- Processed frames: **{total}**",
        "- Annotated video includes player positions, pose skeletons and court mapping.",
    ]
    if best > 0:
        lines.append(f"- Shuttle trajectory data available in up to **{best}** frames per interval.")
    else:
        lines.append("- Shuttle trajectory confidence was low for this clip; the path may be sparse.")
    if result.get("court_preview"):
        lines.append("- Court boundary detection preview is shown below.")
    lines.append("")
    lines.append(
        "Candidate hits are inferred from shuttle direction reversals plus hand proximity; "
        "they are not manually verified."
    )
    return "\n".join(lines)


def _status_markdown(result, report):
    # Keep the status line minimal: just the match name, no verbose detail.
    name = _strip_cjk(result.get("video_name") or "")
    return f"**{name}**" if name else ""


def _empty_display(message="Select a match and click **Analyse Match** to run analysis."):
    return [
        None,
        f"### Ready\n\n{message}",
        "<div class='metric-grid'><div class='metric'><div class='metric-label'>State</div><div class='metric-value'>No result</div></div></div>",
        None,
        None,
        None,
        "### Tracking overlays\n\nRun an analysis to generate the annotated video.",
        "### Shot timeline\n\nNo shots loaded.",
        _df(_SHOT_COLUMNS),
        None,
        _df(_COUNT_COLUMNS),
        "<div class='category-grid'></div>",
        _df(_SHOT_COLUMNS),
        "No report loaded.",
        _df(_CANDIDATE_COLUMNS),
        None,
        None,
        None,
        None,
        None,
        "<div class='category-grid'></div>",
    ]


def display_result(result):
    """Return updates for every result component, in DISPLAY_OUTPUTS order."""
    if not result:
        return _empty_display()

    try:
        report = _read_json(result["report"])
        markdown = ""
        if result.get("markdown") and os.path.isfile(result["markdown"]):
            with open(result["markdown"], "r", encoding="utf-8") as handle:
                markdown = handle.read()
    except Exception as exc:
        return _empty_display(f"Result files could not be read: {exc}")

    summary = report.get("summary") or {}
    counts = summary.get("counts_by_category") or {}
    chart_df = pd.DataFrame(
        {"Category": [_strip_cjk(k) for k in counts.keys()], "Count": [int(v) for v in counts.values()]}
    )
    counts_df = _df(_COUNT_COLUMNS, [[_strip_cjk(k), int(v)] for k, v in counts.items()])
    shots_df = _df(_SHOT_COLUMNS, _shot_rows(report))
    candidates_df = _df(_CANDIDATE_COLUMNS, _candidate_rows(report))
    cards = _category_cards(report)

    return [
        result,
        _status_markdown(result, report),
        _stat_cards(report, result),
        result.get("court_preview"),
        result.get("video"),
        result.get("detection_video"),
        _tracking_note(report, result),
        _timeline(report),
        shots_df,
        chart_df,
        counts_df,
        cards,
        shots_df,
        _strip_cjk(markdown),
        candidates_df,
        result.get("markdown"),
        result.get("csv"),
        result.get("shots_json"),
        result.get("report"),
        result.get("video"),
        cards,
    ]


def refresh_library():
    entries = pipeline.discover_library()
    key = entries[0]["key"] if entries else None
    gallery = _gallery_value(entries)
    return gallery, gr.update(choices=_choices(entries), value=key), entries, "### Ready"


def select_match(key, pose_family, pose_mode, audio, manual_corners, visualize_positions):
    entry = _entry_from_key(key)
    if not entry:
        return _empty_display("Select a match from the library.")
    options = {
        "pose_family": pose_family,
        "pose_mode": pose_mode,
        "audio": audio,
        "manual_corners": manual_corners,
        "visualize_positions": visualize_positions,
    }
    cached = pipeline.load_cached_result(entry["path"], options)
    if cached:
        return display_result(cached)
    values = _empty_display(
        f"No cached analysis for **{entry['name']}** with these options. "
        "Click **Analyse Match** to run the CPU pipeline."
    )
    values[1] = f"### {entry['name']}\n\n" + values[1].split("\n\n", 1)[-1]
    return values


def register_upload(upload_file, entries):
    if not upload_file:
        raise gr.Error("Choose an MP4, MOV or AVI file to upload.")
    try:
        path = pipeline.save_upload(upload_file)
    except Exception as exc:
        raise gr.Error(str(exc))
    info = pipeline.probe_video(path)
    thumb = pipeline.generate_thumbnail(
        path, os.path.join(pipeline.THUMB_DIR, info["name"].rsplit(".", 1)[0] + ".jpg")
    )
    entry = {
        "key": "upload:" + path,
        "source": "upload",
        "path": path,
        "thumbnail": thumb,
        **{k: v for k, v in info.items() if k != "path"},
    }
    updated = [item for item in (entries or []) if item.get("path") != path]
    updated.append(entry)
    return (
        gr.update(choices=_choices(updated), value=entry["key"]),
        _gallery_value(updated),
        updated,
        "### Ready",
    )


def analyse_selected(
    key, pose_family, pose_mode, audio, manual_corners,
    visualize_positions, progress=gr.Progress(track_tqdm=False),
):
    entry = _entry_from_key(key)
    if not entry:
        raise gr.Error("Select a match before analysing.")
    options = {
        "pose_family": pose_family,
        "pose_mode": pose_mode,
        "audio": audio,
        "manual_corners": manual_corners,
        "visualize_positions": visualize_positions,
        "stroke_checkpoint": pipeline.DEFAULT_CHECKPOINT,
    }

    def callback(value, message):
        progress(value, desc=message)

    try:
        # Reuse a current result or existing detections before running CV again.
        result = pipeline.analyse_video(
            entry["path"], options=options, progress_cb=callback, force=False
        )
    except Exception as exc:
        raise gr.Error(f"Analysis failed: {exc}")
    return display_result(result)


def build_ui():
    with gr.Blocks(title="Badminton Analytics — Match Intelligence") as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <div class="app-header">
                  <h1>Badminton Analytics</h1>
                  <p>Player and shuttle tracking, stroke classification, and match
                     reports for local badminton footage.</p>
                </div>
                """
            )

            library_state = gr.State(value=[])
            result_state = gr.State(value=None)

            with gr.Tabs():
                with gr.Tab("Match Library"):
                    with gr.Row():
                        with gr.Column(scale=3):
                            gr.HTML(
                                "<div class='card'>"
                                "<div class='section-title'>Choose a match</div>"
                                "<p class='section-copy'>Bundled clips are discovered from "
                                "<code>videos/</code>. Uploaded MP4, MOV and AVI files use the same "
                                "detection and classification path.</p></div>"
                            )
                            library_gallery = gr.Gallery(
                                label="Matches",
                                columns=3,
                                height=460,
                                object_fit="cover",
                                interactive=False,
                            )
                        with gr.Column(scale=2):
                            with gr.Group(elem_classes=["card"]):
                                match_dropdown = gr.Dropdown(
                                    label="Match",
                                    choices=[],
                                    value=None,
                                    interactive=True,
                                )
                                analyse_btn = gr.Button("Analyse Match", variant="primary")
                                status_md = gr.Markdown("### Ready")

                            with gr.Group(elem_classes=["card"]):
                                gr.Markdown("#### Add your own video")
                                upload_file = gr.File(
                                    label="Upload video (MP4 / MOV / AVI)",
                                    file_types=["video"],
                                    file_count="single",
                                )
                                upload_btn = gr.Button("Add to Library", variant="secondary")

                            with gr.Accordion("Processing options", open=False):
                                pose_family = gr.Dropdown(
                                    choices=["yolo-pose", "rtmpose", "rtmo"],
                                    value="yolo-pose",
                                    label="Pose model family",
                                )
                                pose_mode = gr.Dropdown(
                                    choices=["lightweight", "balanced", "performance"],
                                    value="balanced",
                                    label="RTMPose mode",
                                )
                                audio = gr.Checkbox(value=True, label="Keep audio in exported video")
                                visualize_positions = gr.Checkbox(
                                    value=False, label="Generate extra position plots"
                                )
                                manual_corners = gr.Textbox(
                                    value="",
                                    label="Manual court corners (optional)",
                                    placeholder="x,y; x,y; x,y; x,y",
                                )

                with gr.Tab("Match Analysis"):
                    with gr.Row():
                        with gr.Column(scale=3):
                            stat_cards = gr.HTML()
                        with gr.Column(scale=1):
                            court_preview = gr.Image(label="Detected court", interactive=False)
                    annotated_video = gr.Video(label="Annotated video — player, shuttle and shot labels")
                    with gr.Row():
                        with gr.Column(scale=1):
                            detection_video = gr.Video(label="Tracking-only video")
                        with gr.Column(scale=1):
                            tracking_note = gr.Markdown("### Tracking overlays")
                    shot_timeline = gr.Markdown("### Shot timeline")
                    shot_table = gr.Dataframe(
                        value=_df(_SHOT_COLUMNS),
                        label="Chronological shots",
                        interactive=False,
                        wrap=True,
                    )
                    analysis_categories = gr.HTML(
                        "<div class='category-grid'></div>",
                        label="Distribution summary",
                    )

                with gr.Tab("Shot Analytics"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            distribution_chart = gr.BarPlot(
                                value=pd.DataFrame({"Category": [], "Count": []}),
                                x="Category",
                                y="Count",
                                title="Shots by category",
                                x_title="Category",
                                y_title="Shots",
                                height=330,
                                label="Distribution",
                            )
                        with gr.Column(scale=1):
                            counts_table = gr.Dataframe(
                                value=_df(_COUNT_COLUMNS),
                                label="Category totals",
                                interactive=False,
                            )
                    category_cards = gr.HTML("<div class='category-grid'></div>")
                    analytics_table = gr.Dataframe(
                        value=_df(_SHOT_COLUMNS),
                        label="Shot-by-shot detail",
                        interactive=False,
                        wrap=True,
                    )

                with gr.Tab("Match Reports"):
                    report_md = gr.Markdown("No report loaded.")
                    with gr.Row():
                        report_file = gr.File(label="Report (Markdown)", interactive=False)
                        csv_file = gr.File(label="Shots (CSV)", interactive=False)
                        shots_file = gr.File(label="Shots (JSON)", interactive=False)
                        json_file = gr.File(label="Full report (JSON)", interactive=False)
                        labelled_file = gr.File(label="Annotated video", interactive=False)
                    candidate_table = gr.Dataframe(
                        value=_df(_CANDIDATE_COLUMNS),
                        label="Candidate hit events",
                        interactive=False,
                        wrap=True,
                    )
                    gr.Markdown(
                        "### Match assistant\n\n"
                        "The assistant uses saved report, shot and player-position data. It does not receive the video. "
                        "Measured/detected values, derived movement summaries, BST predictions and uncertain candidate "
                        "events are kept distinct. Set `GEMINI_API_KEY` before use."
                    )
                    gemini_btn = gr.Button("Generate Gemini explanation", variant="secondary")
                    gemini_status = gr.Markdown()
                    gemini_md = gr.Markdown("No explanation generated.")
                    gr.Markdown("#### Ask about this match")
                    chatbot_options = {
                        "value": [],
                        "label": "Match-specific chat",
                        "height": 340,
                    }
                    if "type" in inspect.signature(gr.Chatbot).parameters:
                        chatbot_options["type"] = "messages"
                    assistant_chat = gr.Chatbot(**chatbot_options)
                    assistant_match_id = gr.State(value=None)
                    with gr.Row():
                        assistant_question = gr.Textbox(
                            label="Question",
                            placeholder="Which player covered more court area? How many shots were Unknown?",
                            lines=2,
                            scale=5,
                        )
                        assistant_send = gr.Button("Ask", variant="primary", scale=1)
                        assistant_clear = gr.Button("Clear chat", scale=1)

            DISPLAY_OUTPUTS = [
                result_state,
                status_md,
                stat_cards,
                court_preview,
                annotated_video,
                detection_video,
                tracking_note,
                shot_timeline,
                shot_table,
                distribution_chart,
                counts_table,
                category_cards,
                analytics_table,
                report_md,
                candidate_table,
                report_file,
                csv_file,
                shots_file,
                json_file,
                labelled_file,
                analysis_categories,
            ]
            assert len(DISPLAY_OUTPUTS) == len(DISPLAY_OUTPUT_FIELDS)

            demo.load(
                fn=refresh_library,
                outputs=[
                    library_gallery, match_dropdown, library_state, status_md,
                ],
            )

            select_inputs = [
                match_dropdown, pose_family, pose_mode, audio,
                manual_corners, visualize_positions,
            ]

            upload_btn.click(
                fn=register_upload,
                inputs=[upload_file, library_state],
                outputs=[
                    match_dropdown, library_gallery, library_state, status_md,
                ],
            )

            analyse_btn.click(
                fn=analyse_selected,
                inputs=select_inputs,
                outputs=DISPLAY_OUTPUTS,
            )

            match_dropdown.change(
                fn=select_match,
                inputs=select_inputs,
                outputs=DISPLAY_OUTPUTS,
            )

            match_dropdown.change(
                fn=reset_match_chat,
                inputs=[match_dropdown],
                outputs=[assistant_chat, assistant_match_id],
                queue=False,
            )

            gemini_btn.click(
                fn=explain_current_match,
                inputs=[result_state],
                outputs=[gemini_status, gemini_md],
            )

            assistant_inputs = [
                result_state, assistant_question, assistant_chat, assistant_match_id,
            ]
            assistant_outputs = [assistant_chat, assistant_match_id, assistant_question]
            assistant_send.click(
                fn=ask_current_match,
                inputs=assistant_inputs,
                outputs=assistant_outputs,
            )
            assistant_question.submit(
                fn=ask_current_match,
                inputs=assistant_inputs,
                outputs=assistant_outputs,
            )
            assistant_clear.click(
                fn=clear_match_chat,
                outputs=[assistant_chat, assistant_match_id, assistant_question],
                queue=False,
            )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    api.attach_match_api(demo.app)
    demo.launch(
        _app=demo.app,
        server_name="127.0.0.1",
        server_port=int(os.environ["GRADIO_SERVER_PORT"]) if os.getenv("GRADIO_SERVER_PORT") else None,
        theme=_THEME,
        css=_CSS,
    )
