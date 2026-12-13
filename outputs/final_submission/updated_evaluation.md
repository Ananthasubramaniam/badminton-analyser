# Final evaluation — Badminton Performance Analysis System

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
