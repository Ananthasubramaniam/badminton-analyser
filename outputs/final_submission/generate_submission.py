"""Rebuild the final evaluation documents and figures from saved project outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "outputs" / "final_demo1_analysis"
DIAG = ROOT / "outputs" / "diagnostics" / "demo1_manual_evaluation"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig, name: str):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(metrics, predictions, lcw2):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 14, "figure.dpi": 120})
    # Manual events and event intervals; labels explicitly retain provisional status.
    fig, ax = plt.subplots(figsize=(9, 3.5))
    labels = ["Manual annotations", "Candidate hit boundaries", "BST intervals"]
    values = [27, 23, 22]
    colors = ["#355C7D", "#4C956C", "#C08457"]
    bars = ax.barh(labels, values, color=colors, height=.58)
    for bar, value in zip(bars, values):
        ax.text(value + .35, bar.get_y() + bar.get_height()/2, str(value), va="center", fontweight="bold")
    ax.set_xlim(0, 32); ax.set_xlabel("Count"); ax.set_title("demo1 event segmentation — provisional visual alignment")
    ax.invert_yaxis(); ax.spines[["top", "right", "left"]].set_visible(False); ax.grid(axis="x", alpha=.2)
    fig.text(.12, .035, "23/27 plausible correspondences (85.2%, provisional); 4 manual events lack distinct boundaries.\n"
             "3 intervals are suspected merges; two candidate contacts require review; no false candidates are confirmed.",
             fontsize=8.5, va="bottom")
    fig.subplots_adjust(bottom=.26, top=.82)
    save_fig(fig, "event_boundaries.png")

    # The four compatible, confidently aligned category-level comparisons.
    align = list(csv.DictReader((DIAG / "bst_manual_alignment.csv").open(encoding="utf-8-sig", newline="")))
    selected = {10, 12, 14, 18}
    rows = [r for r in align if int(r["manual_event_id"]) in selected]
    rows.sort(key=lambda r: int(r["manual_event_id"]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = list(range(len(rows)))
    for i, row in enumerate(rows):
        manual = row["manual_shot_label"]
        manual_cat = "Drop" if "drop" in manual.lower() else "Lift"
        pred = row["bst_prediction"].split(" / ")[0]
        ax.scatter(0, i, s=100, marker="o", color="#355C7D", zorder=3)
        ax.scatter(1, i, s=100, marker="X", color="#B84A4A" if pred != manual_cat else "#4C956C", zorder=3)
        ax.plot([0, 1], [i, i], color="#c7c7c7", linewidth=1, zorder=1)
        ax.text(-.08, i, f"M{int(row['manual_event_id']):02d}: {manual_cat}", ha="right", va="center")
        ax.text(1.08, i, pred, ha="left", va="center")
    ax.set_xlim(-1.25, 1.8); ax.set_ylim(-.7, len(rows)-.3); ax.invert_yaxis()
    ax.set_xticks([0, 1], ["Manual compatible category", "BST prediction"])
    ax.set_title("Category comparison on 4 provisionally matched events: 0/4 correct")
    ax.tick_params(axis="y", left=False, labelleft=False); ax.spines[:].set_visible(False); ax.grid(axis="x", alpha=.15)
    fig.text(.5, .025, "Provisional subset only; not an overall accuracy estimate", ha="center", fontsize=9)
    fig.subplots_adjust(bottom=.20, top=.86)
    save_fig(fig, "classification_comparison.png")

    # Counts taken from the final predictions CSV; Unknown and insufficient data remain separate.
    counts = {"Smash": 0, "Clear": 0, "Net shot": 0, "Unknown": 0, "Insufficient data": 0}
    for row in predictions:
        c = row["category"]
        if c in counts:
            counts[c] += 1
    order = list(counts)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(order, [counts[k] for k in order], color=["#4C956C", "#4C956C", "#4C956C", "#B84A4A", "#8A8A8A"])
    for bar, key in zip(bars, order):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.18, str(counts[key]), ha="center", fontweight="bold")
    ax.set_ylabel("Shot intervals"); ax.set_title("demo1 output distribution (22 intervals; 19 BST predictions)")
    ax.text(.01, .97, "Unknown = trained BST class 34 (n=9)\nInsufficient data = classifier not run (n=3)",
            transform=ax.transAxes, va="top", fontsize=9, bbox={"facecolor":"white", "edgecolor":"#dddddd", "alpha":.9})
    ax.set_ylim(0, max(counts.values()) + 2); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.2)
    save_fig(fig, "bst_output_distribution.png")

    # Static system architecture, describing implemented project components.
    fig, ax = plt.subplots(figsize=(11, 4.8)); ax.set_xlim(0, 11); ax.set_ylim(-.5, 4.4); ax.axis("off")
    boxes = [
        (0.3, 2.1, 2.0, 1.45, "Video input\nOne rally clip"),
        (2.8, 2.1, 2.5, 1.45, "CV pipeline\nPlayers + pose\nShuttle + court"),
        (5.8, 2.1, 2.25, 1.45, "Event + BST\nCandidate hits\nShot classes / Unknown"),
        (8.55, 2.1, 2.15, 1.45, "Structured match\nreport + provenance\nuncertainty retained"),
        (6.25, .15, 2.65, 1.25, "Gradio / FastAPI\nMatch reports + chat\nmatch-scoped context"),
        (9.3, .15, 1.6, 1.25, "Gemini API\nExplanations"),
    ]
    for x,y,w,h,label in boxes:
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08,rounding_size=0.08",fc="#f4f7fa",ec="#42647f",lw=1.5)
        ax.add_patch(patch); ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=10)
    def arrow(x1,y1,x2,y2):
        ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops={"arrowstyle":"->","lw":1.7,"color":"#526b7a"})
    arrow(2.3,2.83,2.8,2.83); arrow(5.3,2.83,5.8,2.83); arrow(8.05,2.83,8.55,2.83)
    arrow(9.6,2.1,8.4,1.4); arrow(8.9,.77,9.3,.77)
    ax.text(7.45, -.30, "Structured fields only; video and local paths are not sent to Gemini", ha="center", fontsize=8.5, color="#555")
    ax.set_title("Implemented analysis and LLM integration", pad=10)
    save_fig(fig, "system_architecture.png")

    # Validation statuses: software checks vs live external service evaluation.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    checks = ["Focused unit tests", "Python compilation", "Cached match API", "Gemini request mock", "Missing-key handling", "Live Gemini request"]
    vals = [17, 1, 1, 1, 1, 0]
    labels = ["17 passed", "passed", "HTTP 200", "mock passed", "handled", "not run"]
    colors = ["#4C956C"]*5 + ["#8A8A8A"]
    y = list(range(len(checks)))
    ax.barh(y, [1]*6, color=colors, height=.62)
    for i, txt in enumerate(labels): ax.text(.04, i, txt, color="white", va="center", fontweight="bold")
    ax.set_yticks(y, checks); ax.invert_yaxis(); ax.set_xlim(0,1.35); ax.set_xticks([])
    ax.set_title("Software validation (not model-accuracy evaluation)")
    ax.spines[:].set_visible(False); ax.tick_params(axis="y", length=0); ax.grid(False)
    save_fig(fig, "software_validation.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = read_json(BASE / "evaluation_metrics.json")
    predictions = list(csv.DictReader((BASE / "final_shot_predictions.csv").open(encoding="utf-8-sig", newline="")))
    lcw2 = read_json(ROOT / "outputs" / "diagnostics" / "lcw2_final_validation.json")
    figures(metrics, predictions, lcw2)

    # Preserve the source report JSON while adding traceable source paths and supporting tracking facts.
    updated = dict(metrics)
    updated["source_artifacts"] = {
        "evaluation_metrics": "outputs/final_demo1_analysis/evaluation_metrics.json",
        "final_predictions_csv": "outputs/final_demo1_analysis/final_shot_predictions.csv",
        "manual_alignment_csv": "outputs/diagnostics/demo1_manual_evaluation/bst_manual_alignment.csv",
        "classification_metrics": "outputs/diagnostics/demo1_manual_evaluation/classification_metrics.json",
        "tracking_validation": "outputs/diagnostics/lcw2_final_validation.json",
    }
    updated["tracking_validation_lcw2"] = {
        "source_frames": lcw2["source_frames"],
        "processed_court_frames": lcw2["processed_court_frames"],
        "upper_pose_observations": lcw2["player_pose_observations"]["player_1_upper_start"],
        "lower_pose_observations": lcw2["player_pose_observations"]["player_2_lower_start"],
        "pose_observations_per_player_denominator": lcw2["player_pose_observations"]["each_of"],
        "accepted_shuttle_positions": lcw2["accepted_shuttle_positions"],
        "candidate_hit_count": len(lcw2["candidate_hits"]),
        "scope_note": "Separate lcw2.mp4 short clip validation; accepted shuttle positions are coverage counts, not accuracy. Not pooled with demo1 metrics.",
    }
    (OUT / "updated_metrics.json").write_text(json.dumps(updated, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

    evaluation_rows = [
        ["A. Player and shuttlecock detection", "YOLO person/pose and shuttle detectors integrated; player pose outputs and shuttle candidates saved in cached detections.", "Cached lcw2.mp4 validation; no detector inference rerun for this report.", "lcw2: upper pose 203/208 processed court frames; lower pose 203/208. Shuttle accepted positions 111 (coverage count only).", "No ground-truth boxes/keypoints or shuttle labels; mAP, pose accuracy, identity-switch rate and shuttle precision/recall not measured."],
        ["B. Court mapping and tracking", "Court-coordinate mapping and upper/lower player tracks; derived movement summaries are available to match context.", "Cached pipeline outputs inspected; only in-bounds points used in derived coverage summaries.", "No validated court-coordinate or tracking accuracy result available.", "Camera calibration error, player identity stability and position error lack ground truth; lcw2 observations are not demo1 measurements."],
        ["C. Hit-event detection", "Heuristic candidate-hit detection and adjacent-boundary interval construction.", "Cached demo1 outputs and visual contact-sheet alignment; no YOLO rerun.", "27 manual labels; 23 candidate frames; 22 intervals; 23/27 (85.2%) provisional boundary correspondences; 4 no distinct boundary; 3 suspected merged intervals; 3 intervals withheld for shuttle gaps.", "85.2% is exploratory boundary recall only. Strict precision/recall/F1 unavailable because exact contact frames and complete false-positive adjudication are absent."],
        ["D. Shot classification", "Pretrained BST 35-class head integrated; mapping and Unknown/insufficient-data states preserved.", "CPU checkpoint and cached sequences revalidated; original cached outputs reused.", "19 predictions: 9 trained Unknown (index 34); 3 insufficient-data intervals. Four directly compatible provisional matches: 0/4 correct; Drop/Lift macro F1 0.0.", "Subset is tiny and provisional, not overall accuracy. Event boundaries, pose preprocessing compatibility and shuttle gaps limit interpretation; keep/toss/high lift not mapped."],
        ["E. LLM match intelligence", "Structured match representation, Gemini explanations, match-scoped chat and context retrieval; measured, predicted and uncertain fields separated.", "16 focused software tests; Gemini call mocked; missing-key path tested.", "No live Gemini result or tactical-quality metric. Gemini API key was not configured at validation time.", "LLM text is an evidence-grounded interpretation, not independent event detection. Live API, factuality and coaching usefulness remain unevaluated."],
        ["F. Overall system integration", "Gradio upload/report UI; saved CV/BST outputs; FastAPI analysis/context/chat endpoints attached to app.", "Cached match endpoint returned HTTP 200; Python compilation passed; cached output load checked.", "End-to-end cached demo1 report loaded; 16 focused tests passed. No live Gemini request.", "A fresh full-video local run and live cloud call were not performed in this documentation evaluation; external credentials/network availability remain dependencies for Gemini."],
    ]
    with (OUT / "evaluation_tables.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.writer(f); w.writerow(["component", "implemented", "tested", "quantitative_results", "limitations"]); w.writerows(evaluation_rows)

    (OUT / "updated_evaluation.md").write_text(EVALUATION_MD, encoding="utf-8")
    (OUT / "implementation_and_limitations.md").write_text(IMPLEMENTATION_MD, encoding="utf-8")


EVALUATION_MD = r'''# Final evaluation — Badminton Performance Analysis System

## Scope and provenance

This evaluation combines the saved `demo1.mp4` analysis bundle, the manual event alignment and classification metrics, the separate cached `lcw2.mp4` player/shuttle validation, and software tests for the LLM layer. The demo1 video is 1280 × 720 at 30 FPS with 1,039 frames. No detection model was rerun for this update. Numerical values below are copied or derived directly from the source JSON/CSV artifacts listed in `updated_metrics.json`.

The CV system integrates existing detection/pose components and a pretrained BST classifier. The project contribution evaluated here is the integration, adaptations, event/sequence processing, reporting, and LLM match-intelligence layer. The available repository metadata does not establish that the team independently trained the YOLO, pose or BST model weights; this report makes no such claim. The project’s CV foundation is related to the upstream [Good-Badminton repository](https://github.com/yo-WASSUP/Good-Badminton); the README also credits [Ultralytics](https://github.com/ultralytics/ultralytics) and the [RTMLib ecosystem](https://github.com/Tau-J/rtmlib). The Gemini service is an external API, not a locally trained model.

## Evaluation summary

| Component | Implemented and tested | Quantitative evidence | Current limitation |
|---|---|---|---|
| Player and shuttlecock detection | YOLO-based person/pose and shuttle detection; saved observations are consumed by tracking and reporting. Cached `lcw2.mp4` validation was inspected. | On the separate 208 processed-court-frame `lcw2` clip, each upper/lower player had pose observations in 203 frames (97.6%). There were 111 accepted shuttle positions. | These are observation/coverage counts, not accuracy. No labeled boxes, keypoints or shuttle points are available to calculate mAP or detection precision/recall. Do not conflate lcw2 with demo1. |
| Court mapping and tracking | Court-coordinate mapping and upper/lower role tracks feed movement summaries. | No independently validated court-coordinate error or identity-switch metric is present in the saved evaluation. | Ground-truth court points and athlete identities are not available; accuracy and identity stability remain unmeasured. |
| Hit-event detection | Candidate hits and adjacent hit-to-hit intervals are generated; the demo1 result was reproduced from cache. | 27 manual events, 23 candidate event frames and 22 BST intervals. There are 23/27 = 85.2% plausible boundary correspondences (provisional), four events without distinct boundaries, three suspected merged intervals, and three intervals withheld because of shuttle gaps. | Exact contact frames and complete false-positive adjudication are missing. Strict event precision, recall and F1 have not been established. The 85.2% is not a fully validated event-detection metric. |
| Shot classification | A pretrained BST 35-class head is integrated with fine-label and category outputs. | The 19 classified intervals include nine predictions of the trained Unknown class (index 34); three of 22 intervals are insufficient-data cases, with no BST prediction. Four provisional matches with compatible manual categories yielded 0/4 correct and macro F1 0.0 on Drop and Lift. | Four samples are too few for an overall accuracy claim. Event segmentation and pose-preprocessing compatibility are concerns; missing shuttle observations withhold three intervals. Manual keep/toss/high-lift labels remain unmapped. |
| LLM match intelligence | Structured context, summaries/explanations, match-specific chat and context retrieval APIs are implemented. Unknown, insufficient-data, measured and uncertain information are distinguished. | 17 focused tests passed; compilation passed; cached match API returned HTTP 200; mocked Gemini request, retry behavior and missing-key handling passed. | No live Gemini request was validated in the test environment. Factuality and coaching usefulness have no human evaluation metric. |
| Overall integration | Local Gradio UI, cached outputs, report generation, and FastAPI routes coexist; Gemini calls are separate from CV inference. | Cached demo1 report/classifier reproduction succeeded on CPU; focused software tests and compilation passed. | No fresh full-video run was performed as part of this documentation task. Live Gemini requires configured credentials and network access. |

## Computer-vision event results

The manually supplied annotation list contains 27 shots. Visual matching of cached candidate frames provisionally associated 23 candidates with manual actions (23 ÷ 27 = 85.2%). Four manual events (M09, M17, M25 and M26) have no distinct candidate boundary. Three BST intervals are suspected to span multiple manual strokes: I08 (M08–M09), I15 (M16–M17), and I22 (M24–M26). These merged sequences cannot support one prediction per constituent manual event. Three other intervals were excluded from BST because the shuttle track contained gaps of 4, 3 and 12 frames. The report marks 0 false candidates as *confirmed*, but two candidates require review; zero confirmed is not proof that there are no false positives.

Because the manual annotations lack exact contact frames and false candidates have not all been adjudicated, event-detection precision, recall and F1 are left unreported. Figure `event_boundaries.png` labels the boundary correspondence rate as provisional.

## Shot classification results

The BST head contains 35 fine classes. Nine of the 19 model predictions are the trained Unknown class at index 34; these are not threshold fallbacks. Three additional intervals are `Insufficient data` and were not classified because of shuttle observation gaps. Unknown and insufficient-data counts are therefore reported separately.

Only four provisional event matches have a directly compatible manual category without inventing taxonomy equivalences: three Drops and one Lift. The results are 0/4 correct and macro F1 = 0.0 for these two categories. One of the four is an explicit Unknown prediction against a known manual Drop; the other three are Net shot predictions against Drop/Lift labels. The remaining Unknown predictions are not all counted as errors because their manual label compatibility or event alignment is unresolved. This four-event subset is small and provisional; it is not an estimate of overall BST accuracy. `keep`, `toss`, `serve` and `high lift` are not automatically mapped to BST categories, and BST `Top`/`Bottom` prefixes are court-side labels rather than the manual `Cross`/`Straight` directions.

The saved diagnostic analysis identifies event segmentation as a leading concern. It also notes a possible mismatch between the pose inputs available at inference and the BST training preprocessing. The four directly compared sequence inputs had pose and shuttle records for every frame, which rules out missing observations for those four inputs only; it does not verify coordinate quality or preprocessing equivalence.

## LLM software validation

The LLM layer consumes a structured representation assembled from saved reports and detections. It supports generated match explanations, match-specific natural-language questions, selective context retrieval, and bounded short conversation history scoped to `(match_id, conversation_id)`. The structured fields preserve provenance for measured values, model predictions, and uncertain observations. Unknown is not treated as a known stroke type, and insufficient-data intervals carry no BST prediction or confidence. Local video and filesystem paths are not included in Gemini prompts.

The software checks comprised 17 passing focused unit tests and Python compilation, a cached match API response with HTTP 200, mocked Gemini request/retry paths, and missing-key error handling. These are software integration checks, not live LLM evaluation. A real Gemini API call was not tested during this evaluation because its test process did not have `GEMINI_API_KEY`. After a user-reported timeout, the HTTP client wait was raised from 60 to 180 seconds by default and made configurable via `GEMINI_TIMEOUT_SECONDS` (1–600 seconds); HTTP 429/500/502/503/504 responses are retried up to twice with short backoff. This mitigates client-side timeout and transient overload cases but does not establish live service availability or prevent a provider-side timeout/overload. No claim is made about answer factuality, coaching effectiveness, or recommendation accuracy.

## Figures

1. `event_boundaries.png` — manual shot count, candidate boundary count, interval count, and provisional alignment notes.
2. `classification_comparison.png` — the four compatible manual/BST category comparisons.
3. `bst_output_distribution.png` — BST categories with Unknown and insufficient-data kept separate.
4. `system_architecture.png` — CV/BST outputs flow through structured context to the local UI/API and external Gemini service.
5. `software_validation.png` — software checks and the unvalidated live Gemini request.

## Reproducibility

The main source files are `outputs/final_demo1_analysis/evaluation_metrics.json`, `final_shot_predictions.csv`, and `outputs/diagnostics/demo1_manual_evaluation/{evaluation_metrics.json,bst_manual_alignment.csv,classification_metrics.json}`. The separate player/shuttle observations come from `outputs/diagnostics/lcw2_final_validation.json`. `generate_submission.py` recreates the figures, CSV table, and JSON summary from these saved artifacts. No pipeline inference is triggered by that script.
'''


IMPLEMENTATION_MD = r'''# Implementation, contributions, and limitations

## System implementation

The application accepts a single video through its Gradio interface and runs the existing local computer-vision pipeline. The pipeline integrates player detection and pose estimation, shuttlecock detection/tracking, court-coordinate mapping, candidate-hit extraction, sequence construction, and a pretrained BST stroke classifier. Saved report and detection records are then consumed by a separate match-intelligence layer. The LLM does not run CV inference and does not independently detect strokes.

The match-intelligence implementation is in `webui/intelligence.py`, `webui/api.py`, `webui/gemini.py`, and the Match Reports/chat integration in `webui/app.py`. It exposes structured analysis, query-specific context retrieval, explanation generation, and match-specific chat. Chat history is bounded to eight turns and keyed by match and conversation. Credentials are read from `GEMINI_API_KEY`; local paths and video are excluded from Gemini prompts. Missing credentials and service errors are surfaced to the user. The HTTP client allows 180 seconds per request by default; `GEMINI_TIMEOUT_SECONDS` can override it from 1 to 600 seconds, and transient 429/5xx server responses receive up to two retries. These client-side measures do not prevent provider-side timeouts or temporary overload.

## Attribution and project contribution

This project adapts and integrates an existing Badminton CV codebase and external pretrained model/tooling. The upstream project README credits Ultralytics for YOLO tooling and RTMLib/OpenMMLab pose-estimation foundations. The BST checkpoint is used as a pretrained 35-class model; the available artifacts establish its class behavior but do not establish that the project team trained its weights. The team’s work should be described as local integration, data adaptation, event/report processing, evaluation, and the structured LLM assistant. Do not claim authorship of external architectures, model weights, or training data without separate provenance evidence.

## Limitations and evaluation gaps

### Player and shuttle observations

Saved pose/shuttle outputs are detections, not ground truth. The lcw2 clip records upper and lower pose observations in 203 of 208 processed court frames per player and 111 accepted shuttle positions; no annotated ground truth supports detection accuracy claims. Identity switches and court-coordinate errors do not have a validated metric in the current evaluation bundle.

### Event segmentation

The 27 manual event labels do not include exact contact frames. The 23 candidate event frames were associated visually and provisionally; four manual events have no distinct candidate boundaries, and three constructed intervals appear to combine multiple strokes. This affects which frames and player poses enter BST sequences. Exact boundary-level precision, recall and F1 remain unavailable.

### Stroke taxonomy and classifier inputs

Only four events are both provisionally aligned and category-compatible without guessing, and all four disagree with BST (0/4; macro F1 0.0 on Drop/Lift). This subset is not representative. The trained Unknown output is a legitimate model class; the three insufficient-data intervals were not classified and are not Unknown predictions. Several manual terms have no established mapping to BST categories. The saved diagnostics also raise a pose-preprocessing domain-compatibility question that requires a controlled boundary-annotated experiment.

### LLM output

The LLM summarizes the report and answers match-scoped questions using retrieved structured data. It can still produce interpretation errors; software tests only verify prompt construction, response plumbing, session scoping and failure handling. No live Gemini request or human assessment of factuality and coaching value has been completed. Recommendations must be presented as model-generated interpretations and limited to evidence in the analysis.

## Recommended next evaluation

Annotate exact contact frame, hitter, and compatible stroke category for a larger set of independent rallies. Rebuild shot sequences from cached detections using verified boundaries, then evaluate BST with a predeclared label mapping and report per-class support and uncertainty. Separately annotate player boxes/identities, pose joints, shuttle locations and court landmarks to measure CV precision/recall, keypoint error, identity stability, shuttle localization and court mapping error. Test Gemini live with a configured key and evaluate answer support against the structured report before making claims about coaching effectiveness.
'''


if __name__ == "__main__":
    main()
