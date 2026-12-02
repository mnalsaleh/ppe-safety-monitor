"""The glove panel only uses hands supported by the current frame and ROI."""

import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_decision import GEAR, GOGGLES, Box, Detection, evaluate_frame
from stage4_glove_gate import GloveState, HandDecision
from stage4_webcam_wear_status import draw, glove_text, preview_gloves


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FULL = Box(0, 0, 640, 480)
ROI = Box(70, 80, 450, 410)
PERSON = Detection("Person", Box(110, 40, 340, 460), .9)
HAND = {"xyxy": (140., 120., 200., 180.)}
SECOND_HAND = {"xyxy": (360., 120., 420., 180.)}
OUTSIDE_ROI = {"xyxy": (140., 40., 200., 70.)}


def test_glove_preview_classifies_only_hands_inside_roi():
    worker = Mock()
    worker.predict.return_value = [OUTSIDE_ROI, HAND, SECOND_HAND]
    model = Mock()
    decision = HandDecision(HAND["xyxy"], .9, GloveState.GLOVED, "crop_classifier")
    with patch("kamera_eldiven_nokta.classify_regions", return_value=([], [decision])) as classify:
        result = preview_gloves(FRAME, ROI, "cpu", worker=worker, classifier=model)
    assert result == [decision]
    classify.assert_called_once_with(FRAME, [HAND, SECOND_HAND], model, "cpu")


def test_glove_preview_does_not_reuse_a_previous_hand():
    worker = Mock()
    worker.predict.side_effect = [[HAND], []]
    model = Mock()
    decision = HandDecision(HAND["xyxy"], .9, GloveState.GLOVED, "crop_classifier")
    with patch("kamera_eldiven_nokta.classify_regions", side_effect=[([], [decision]), ([], [])]):
        first = preview_gloves(FRAME, ROI, "cpu", worker=worker, classifier=model)
        next_frame = preview_gloves(FRAME, ROI, "cpu", worker=worker, classifier=model)
    assert glove_text(first) == "Eldivenli"
    assert glove_text(next_frame) == "Belirsiz"


def test_glove_preview_abstains_when_all_hands_are_outside_roi():
    worker = Mock()
    worker.predict.return_value = [OUTSIDE_ROI]
    model = Mock()
    assert preview_gloves(FRAME, ROI, "cpu", worker=worker, classifier=model) == []
    model.predict.assert_not_called()


def test_glove_panel_preserves_existing_equipment_states():
    enabled = (*GEAR, GOGGLES)
    goggles = Detection(GOGGLES, Box(170, 105, 240, 147), .93)
    detections = [PERSON, goggles]
    rows = evaluate_frame(640, 480, FULL, detections, enabled=enabled)
    glove = HandDecision(HAND["xyxy"], .9, GloveState.GLOVED, "crop_classifier")
    bare = HandDecision((230., 180., 270., 250.), .9, GloveState.BARE, "crop_classifier")
    legacy = draw(FRAME, FULL, detections, enabled=enabled, decisions=rows)
    pilot = draw(FRAME, FULL, detections, enabled=enabled, decisions=rows, glove_hands=[glove, bare])
    assert legacy.shape[1] == 740
    assert pilot.shape[1] == legacy.shape[1]
    assert pilot.shape[0] > legacy.shape[0]
    np.testing.assert_array_equal(legacy[480:], pilot[480:legacy.shape[0]])
    assert set(rows[0].state) == set(enabled)
    assert glove_text([bare]) == "Çıplak el"
    assert glove_text([glove, bare]) == "1 eldivenli · 1 çıplak"
