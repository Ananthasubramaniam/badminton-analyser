import unittest
import uuid
import io
import json
from urllib.error import HTTPError
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from webui import api, gemini, intelligence


def _sample_report():
    return {
        "video": {"name": "demo.mp4", "duration_sec": 2.0, "fps": 2, "total_frames": 4, "width": 640, "height": 360},
        "court": {"coordinate_system": {"width": 6.1, "length": 13.4}},
        "model": {"status": "bst_model"},
        "candidate_hits": [{"frame": 2, "timestamp_sec": 0.5, "hitter": "upper", "evidence": "heuristic", "score": 0.8}],
        "shots": [
            {"index": 1, "timestamp_sec": 0.5, "frame_range": [2, 3], "hitter": "upper", "category": "Unknown", "fine_label_display": "Unknown", "fine_class_index": 34, "fine_class_probability": 0.8, "category_probability": 0.8, "classification_status": "model_unknown", "source": "bst"},
            {"index": 2, "timestamp_sec": 1.5, "frame_range": [3, 4], "category": "Insufficient data", "classification_status": "insufficient_data", "source": "insufficient_data", "note": "shuttle gap"},
        ],
        "summary": {"candidate_hit_count": 1, "bst_prediction_count": 1, "model_unknown_prediction_count": 1, "insufficient_data_count": 1, "counts_by_category": {"Unknown": 1, "Insufficient data": 1}, "player_shot_distribution": {}},
    }


def _sample_records():
    def player(image, court, speed):
        return {"image": image, "court": court, "speed": speed}
    return [
        {"frame": 1, "players": {"upper": player([100, 100], [1.0, 1.0], 1.0), "lower": player([200, 200], [2.0, 10.0], 0.5)}},
        {"frame": 2, "players": {"upper": player([110, 100], [2.0, 1.0], 2.0), "lower": player([210, 200], [2.5, 10.0], 0.5)}},
        {"frame": 3, "players": {"upper": player([120, 100], [3.0, 1.0], 1.0), "lower": player([220, 200], [3.0, 10.0], 0.5)}},
        {"frame": 4, "players": {"upper": player([130, 100], [8.0, 20.0], 9.0), "lower": player([230, 200], [3.5, 10.0], 0.5)}},
    ]


class MatchIntelligenceTests(unittest.TestCase):
    def test_structured_view_keeps_unknown_and_insufficient_distinct(self):
        match = intelligence.build_match_intelligence(
            _sample_report(), _sample_records(), match_id="0123456789abcdef"
        )
        self.assertEqual(match["summary"]["model_unknown_prediction_count"], 1)
        self.assertEqual(match["shot_events"][0]["classification_status"], "model_unknown")
        self.assertEqual(match["shot_events"][0]["predicted_category"], "Unknown")
        self.assertIsNone(match["shot_events"][1]["predicted_category"])
        self.assertFalse(match["rally"]["rally_segmentation_available"])

    def test_player_movement_uses_only_in_bounds_court_positions(self):
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records())
        upper = match["players"]["upper"]
        self.assertEqual(upper["valid_in_court_position_frames"], 3)
        self.assertAlmostEqual(upper["derived_path_length_m"], 2.0)
        self.assertLessEqual(upper["tracker_reported_speed_max_mps"], 2.0)
        self.assertLessEqual(upper["observed_court_hull_area_m2"], 0.001)

    def test_retrieval_selects_match_scoped_sections(self):
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records(), match_id="0123456789abcdef")
        result = intelligence.retrieve_match_context(match, "How many shots were Unknown?")
        self.assertIn("shot_events", result["retrieved_sections"])
        self.assertEqual(result["match_id"], "0123456789abcdef")
        movement = intelligence.retrieve_match_context(match, "Which player covered more court area?")
        self.assertIn("players", movement["retrieved_sections"])

    def test_api_chat_is_scoped_to_match_and_preserves_short_history(self):
        app = FastAPI()
        app.include_router(api.router)
        client = TestClient(app)
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records(), match_id="0123456789abcdef")
        conversation_id = "session-" + uuid.uuid4().hex
        with patch.object(api, "_load_match", return_value=({}, match)), patch.object(
            api.gemini, "answer_match_question", return_value="One Unknown output is present."
        ) as answer:
            response = client.post(
                "/api/matches/0123456789abcdef/chat",
                json={"question": "How many Unknown predictions?", "conversation_id": conversation_id},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["answer"], "One Unknown output is present.")
            self.assertEqual(answer.call_args_list[0].kwargs["history"], [])
            response = client.post(
                "/api/matches/0123456789abcdef/chat",
                json={"question": "And are they actual classes?", "conversation_id": conversation_id},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(answer.call_args.kwargs["history"]), 2)
            response = client.post(
                "/api/matches/fedcba9876543210/chat",
                json={"question": "New match context?", "conversation_id": conversation_id},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(answer.call_args.kwargs["history"], [])

    def test_chat_api_reports_missing_gemini_key_as_service_unavailable(self):
        app = FastAPI()
        app.include_router(api.router)
        client = TestClient(app)
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records(), match_id="0123456789abcdef")
        with patch.object(api, "_load_match", return_value=({}, match)), patch.object(
            api.gemini, "answer_match_question",
            side_effect=RuntimeError("Gemini is not configured. Set the GEMINI_API_KEY environment variable and restart the app."),
        ):
            response = client.post(
                "/api/matches/0123456789abcdef/chat",
                json={"question": "Summarize this match."},
            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])

    def test_analysis_explanation_endpoint_uses_structured_match_data(self):
        app = FastAPI()
        app.include_router(api.router)
        client = TestClient(app)
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records(), match_id="0123456789abcdef")
        with patch.object(api, "_load_match", return_value=({}, match)), patch.object(
            api.gemini, "generate_explanation", return_value=("test-model", "Grounded summary.")
        ) as generate:
            response = client.post(
                "/api/matches/0123456789abcdef/analysis/explanation", json={}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["explanation"], "Grounded summary.")
        self.assertEqual(generate.call_args.args[0]["representation_version"], "1.0")

    def test_gemini_chat_sends_grounded_context_without_local_paths(self):
        match = intelligence.build_match_intelligence(_sample_report(), _sample_records(), match_id="0123456789abcdef")
        context = intelligence.retrieve_match_context(match, "How many shots were Unknown?")
        response_body = json.dumps({"steps": [{"type": "model_output", "content": [{"type": "text", "text": "One BST interval is Unknown."}]}]}).encode()
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-secret", "GEMINI_TIMEOUT_SECONDS": "123"}), patch.object(
            gemini, "urlopen", return_value=io.BytesIO(response_body)
        ) as urlopen:
            answer = gemini.answer_match_question(context, "How many shots were Unknown?")
        self.assertEqual(answer, "One BST interval is Unknown.")
        request = urlopen.call_args.args[0]
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 123.0)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-secret")
        prompt_data = json.loads(request.data)
        self.assertIn("BST Unknown result is a genuine Unknown model prediction", prompt_data["input"])
        self.assertIn("model_unknown", prompt_data["input"])
        self.assertNotIn("C:\\Documents", prompt_data["input"])

    def test_gemini_retries_temporary_overload(self):
        response_body = json.dumps({"steps": [{"type": "model_output", "content": [{"type": "text", "text": "Retry succeeded."}]}]}).encode()
        overloaded = HTTPError(
            gemini.API_URL,
            503,
            "Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b'{"error":{"message":"temporarily overloaded"}}'),
        )
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-secret"}), patch.object(
            gemini, "urlopen", side_effect=[overloaded, io.BytesIO(response_body)]
        ) as urlopen, patch.object(gemini.time, "sleep") as sleep:
            model, answer = gemini._request_text("short prompt", api_key="test-secret")
        self.assertEqual(model, gemini.DEFAULT_MODEL)
        self.assertEqual(answer, "Retry succeeded.")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
