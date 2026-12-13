import unittest
from unittest.mock import patch

import numpy as np

from badminton_analysis.stroke.analysis import (
    HitEvent, Shot, _frame_time_sec, build_report,
)
from badminton_analysis.stroke.classifier import StrokeClassifier
from badminton_analysis.stroke.features import (
    FINE_CLASS_DISPLAY_NAMES,
    FINE_CLASS_NAMES,
    OTHER_CATEGORY,
    UNKNOWN_CATEGORY,
    fine_index_to_category,
)
from webui.gemini import generate_explanation


class StrokeReportSemanticsTests(unittest.TestCase):
    def test_official_fine_order_and_unknown_index(self):
        self.assertEqual(len(FINE_CLASS_NAMES), 35)
        self.assertEqual(FINE_CLASS_NAMES[0], "Top_放小球")
        self.assertEqual(FINE_CLASS_NAMES[16], "Top_發長球")
        self.assertEqual(FINE_CLASS_NAMES[17], "Bottom_放小球")
        self.assertEqual(FINE_CLASS_NAMES[33], "Bottom_發長球")
        self.assertEqual(FINE_CLASS_NAMES[34], "未知球種")
        self.assertEqual(fine_index_to_category(34), UNKNOWN_CATEGORY)

    def test_same_side_prefix_does_not_determine_stroke_category(self):
        self.assertEqual(fine_index_to_category(0), "Net shot")
        self.assertEqual(fine_index_to_category(6), "Clear")
        self.assertEqual(FINE_CLASS_DISPLAY_NAMES[0], "Top - Net shot")
        self.assertEqual(FINE_CLASS_DISPLAY_NAMES[6], "Top - Clear")

    def test_ambiguous_fine_classes_are_explicit_other(self):
        self.assertEqual(fine_index_to_category(11), OTHER_CATEGORY)  # Push
        self.assertEqual(fine_index_to_category(12), OTHER_CATEGORY)  # Rush
        self.assertEqual(fine_index_to_category(15), OTHER_CATEGORY)  # Short service
        self.assertEqual(fine_index_to_category(16), OTHER_CATEGORY)  # Long service

    def test_classifier_confidence_is_fine_probability(self):
        row = np.zeros(35, dtype=np.float32)
        row[6] = 0.30  # Top clear
        row[23] = 0.40  # Bottom clear
        row[0] = 0.20  # Top net shot
        row[34] = 0.10
        classifier = StrokeClassifier.__new__(StrokeClassifier)
        classifier.class_names = FINE_CLASS_NAMES
        classifier.class_display_names = FINE_CLASS_DISPLAY_NAMES
        classifier.categories = (
            "Smash", "Clear", "Drop", "Drive", "Lift", "Net shot",
            OTHER_CATEGORY, UNKNOWN_CATEGORY,
        )
        prediction = classifier._prediction_from_probabilities(row)
        self.assertEqual(prediction.fine_index, 23)
        self.assertEqual(prediction.fine_label, FINE_CLASS_NAMES[23])
        self.assertAlmostEqual(prediction.confidence, 0.40)
        self.assertAlmostEqual(prediction.category_confidence, 0.70)

    def test_insufficient_data_is_not_model_unknown(self):
        shot = Shot(
            index=1,
            start_frame=42,
            end_frame=137,
            start_time_sec=1.395,
            end_time_sec=4.552,
            hitter="lower",
            category="Insufficient data",
            fine_label=None,
            confidence=None,
            category_confidence=None,
            probabilities=None,
            source="insufficient_data",
            note="trajectory gap",
        ).as_dict()
        self.assertEqual(shot["classification_status"], "insufficient_data")
        self.assertIsNone(shot["fine_class_probability"])
        self.assertIsNone(shot["category_probability"])

    def test_high_confidence_unknown_is_a_model_unknown_prediction(self):
        shot = Shot(
            index=4,
            start_frame=89,
            end_frame=96,
            start_time_sec=2.957,
            end_time_sec=3.190,
            hitter="upper",
            category=UNKNOWN_CATEGORY,
            fine_label=FINE_CLASS_NAMES[34],
            confidence=0.962725,
            category_confidence=0.962725,
            probabilities={UNKNOWN_CATEGORY: 0.962725},
            source="bst",
            fine_index=34,
            fine_label_display=FINE_CLASS_DISPLAY_NAMES[34],
        ).as_dict()
        self.assertEqual(shot["classification_status"], "model_unknown")
        self.assertEqual(shot["fine_class_index"], 34)
        self.assertAlmostEqual(shot["fine_class_probability"], 0.962725)
        self.assertAlmostEqual(shot["category_probability"], 0.962725)

    def test_hit_event_time_uses_one_based_frame_index(self):
        time_sec = _frame_time_sec(40, 30.0)
        event = HitEvent(
            frame=40,
            time_sec=time_sec,
            hitter="upper",
            hand_distance=20.0,
            evidence="test",
            score=1.0,
        )
        self.assertAlmostEqual(event.time_sec, 1.3)

    def test_player_distribution_counts_only_attributed_bst_predictions(self):
        shots = [
            Shot(1, 1, 10, 0.0, 0.3, "upper", "Clear", "Top_長球", 0.5,
                 0.6, {"Clear": 0.6}, "bst", fine_index=6),
            Shot(2, 11, 20, 0.3, 0.6, None, "Unknown", "未知球種", 0.7,
                 0.7, {"Unknown": 0.7}, "bst", fine_index=34),
            Shot(3, 21, 30, 0.6, 0.9, "lower", "Insufficient data", None,
                 None, None, None, "insufficient_data"),
        ]
        report = build_report({}, "detections.jsonl", shots, [], "bst_model", None, "model.pt")
        self.assertEqual(report["summary"]["player_shot_distribution"]["upper"]["Clear"], 1)
        self.assertNotIn("lower", report["summary"]["player_shot_distribution"])
        self.assertEqual(report["summary"]["player_shot_distribution_note"].split(";")[0],
                         "Counts only BST predictions with a candidate-event hitter attribution")

    def test_gemini_missing_key_fails_gracefully(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "Gemini is not configured"):
                generate_explanation({})


if __name__ == "__main__":
    unittest.main()
