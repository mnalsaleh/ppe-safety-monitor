"""The live pilot must count abstentions and false decisions separately."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kamera_eldiven_nokta import GloveState, HandDecision, frame_outcome


class LiveGloveScoreTests(unittest.TestCase):
    def decision(self, state):
        return HandDecision((20., 30., 90., 110.), 1., state, "_test")

    def test_visible_hand_with_no_detection_is_uncertain(self):
        self.assertEqual(frame_outcome([], GloveState.GLOVED), "uncertain")

    def test_falsely_gloved_bare_hand_is_wrong(self):
        self.assertEqual(frame_outcome([self.decision(GloveState.GLOVED)], GloveState.BARE), "wrong_class")

    def test_extra_hand_during_single_hand_stage_is_uncertain(self):
        hands = [self.decision(GloveState.GLOVED), self.decision(GloveState.UNCERTAIN)]
        self.assertEqual(frame_outcome(hands, GloveState.GLOVED), "uncertain")

    def test_empty_frame_wrong_decision_is_not_counted_as_clear(self):
        for state in (GloveState.GLOVED, GloveState.BARE):
            with self.subTest(state=state):
                self.assertEqual(frame_outcome([self.decision(state)], None), "unexpected_decision")
        self.assertEqual(frame_outcome([], None), "clear")
        self.assertEqual(frame_outcome([self.decision(GloveState.UNCERTAIN)], None), "uncertain")



class LiveCropInferenceTests(unittest.TestCase):
    def test_no_hand_skips_classifier_for_table_scene(self):
        from unittest.mock import Mock
        from kamera_eldiven_nokta import infer_classified_hands

        hand_model = Mock()
        hand_model.predict.return_value = []
        crop_model = Mock()
        self.assertEqual(infer_classified_hands(object(), hand_model, crop_model, "cpu"), ([], [], []))
        crop_model.predict.assert_not_called()

    def test_hand_uses_expanded_crop_and_keeps_tied_scores_uncertain(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np
        from kamera_eldiven_nokta import infer_classified_hands

        hand = {"xyxy": [10., 5., 50., 45.]}
        worker = Mock()
        worker.predict.return_value = [hand]
        classifier = Mock()
        classifier.predict.return_value = [SimpleNamespace(probs=SimpleNamespace(data=np.array([.5, .5])))]
        image = np.zeros((50, 60, 3), dtype=np.uint8)
        with patch("kamera_eldiven_nokta.classifier_crop") as crop_factory:
            _, logs, (decision,) = infer_classified_hands(image, worker, classifier, "cpu")
        crop_factory.return_value.assert_called_once()
        self.assertEqual(crop_factory.return_value.call_args.args[1:], (hand["xyxy"], .12))
        self.assertEqual(classifier.predict.call_args.kwargs["imgsz"], 160)
        self.assertIs(decision.state, GloveState.UNCERTAIN)
        self.assertEqual(logs[0]["gloves"], .5)



class PairedLiveInferenceTests(unittest.TestCase):
    def test_both_pilots_receive_the_same_frame_and_single_hand_result(self):
        from unittest.mock import Mock, patch
        from kamera_eldiven_nokta import measure_frame

        frame, v4, crop = object(), object(), object()
        worker = Mock()
        hands = [{"xyxy": [10., 5., 50., 45.]}]
        worker.predict.return_value = hands
        roi = tuple(hands[0]["xyxy"])
        v4_decision = HandDecision(roi, 1., GloveState.GLOVED, "single_class")
        crop_decision = HandDecision(roi, .9, GloveState.BARE, "crop_classifier")
        with patch("kamera_eldiven_nokta.v4_in_regions", return_value=([], [v4_decision])) as full, \
                patch("kamera_eldiven_nokta.classify_regions", return_value=([], [crop_decision])) as cropped:
            _, _, _, result = measure_frame(frame, worker, v4, "cpu", GloveState.BARE, comparison_model=crop)
        worker.predict.assert_called_once_with(frame)
        full.assert_called_once_with(frame, hands, v4, "cpu")
        cropped.assert_called_once_with(frame, hands, crop, "cpu")
        self.assertEqual(result["outcome"], "wrong_class")
        self.assertEqual(result["crop_outcome"], "matched")
        self.assertIs(result["decisions"][0]["state"], GloveState.GLOVED)
        self.assertIs(result["crop_decisions"][0]["state"], GloveState.BARE)

    def test_no_hand_does_not_skip_v4_or_invoke_crop_model(self):
        from unittest.mock import Mock, patch
        from kamera_eldiven_nokta import measure_frame

        worker = Mock()
        worker.predict.return_value = []
        crop_model = Mock()
        with patch("kamera_eldiven_nokta.v4_in_regions", return_value=([{"class_name": "gloves"}], [])) as full:
            _, _, _, result = measure_frame(object(), worker, object(), "cpu", None, comparison_model=crop_model)
        full.assert_called_once()
        crop_model.predict.assert_not_called()
        self.assertEqual(result["outcome"], "clear")
        self.assertEqual(result["crop_outcome"], "clear")
        self.assertEqual(result["raw_v4"], [{"class_name": "gloves"}])

