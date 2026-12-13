# Implementation, contributions, and limitations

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
