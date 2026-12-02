"""Regression checks for the optional goggles column and association."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_decision import GEAR, GOGGLES, Box, Detection, State, evaluate_frame
from stage4_webcam_wear_status import draw


FULL_FRAME = Box(0, 0, 640, 480)
PERSON = Detection("Person", Box(100, 80, 290, 440), .93)
GOGGLES_BOX = Detection(GOGGLES, Box(165, 129, 232, 157), .82)
ENABLED = (*GEAR, GOGGLES)


def test_goggles_assigned_only_to_nearby_person():
    other = Detection("Person", Box(340, 80, 560, 450), .94)
    decisions = evaluate_frame(640, 480, FULL_FRAME, [PERSON, other, GOGGLES_BOX],
                               enabled=ENABLED)
    assert decisions[0].state[GOGGLES] == State.SEEN
    assert decisions[0].matched_gear_detection_index[GOGGLES] == 2
    assert decisions[1].state[GOGGLES] == State.UNKNOWN


def test_goggles_box_at_chest_not_claimed():
    chest = Detection(GOGGLES, Box(165, 300, 232, 338), .95)
    outcome, = evaluate_frame(640, 480, FULL_FRAME, [PERSON, chest], enabled=ENABLED)
    assert outcome.state[GOGGLES] == State.UNKNOWN
    assert outcome.matched_gear_detection_index[GOGGLES] is None


def test_goggles_match_close_crop_with_larger_relative_height():
    # Close-frame torso crop reconstructed from the development replay.
    person = Detection("Person", Box(190, 19, 1265, 720), .73)
    goggles = Detection(GOGGLES, Box(539, 166, 932, 345), .85)
    outcome, = evaluate_frame(1280, 720, Box(0, 0, 1280, 720), [person, goggles],
                              enabled=ENABLED)
    assert outcome.state[GOGGLES] == State.SEEN


def test_close_crop_relaxes_vertical_limit_only_at_frame_bottom():
    person = Detection("Person", Box(28, 3, 635, 480), .75)
    goggles = Detection(GOGGLES, Box(277, 145, 558, 255), .87)
    for height, expected in [(480, State.SEEN), (520, State.UNKNOWN)]:
        outcome, = evaluate_frame(640, height, Box(0, 0, 640, height), [person, goggles],
                                  enabled=ENABLED)
        assert outcome.state[GOGGLES] == expected


def test_outside_roi_has_no_goggles_match():
    outside_roi = Box(340, 0, 640, 480)
    outcome, = evaluate_frame(640, 480, outside_roi, [PERSON, GOGGLES_BOX], enabled=ENABLED)
    assert outcome.state[GOGGLES] == State.OUTSIDE
    assert outcome.matched_gear_detection_index[GOGGLES] is None


def test_goggles_assignment_remains_unknown_when_two_people_tie():
    one = Detection("Person", Box(110, 80, 270, 440), .92)
    two = Detection("Person", Box(130, 80, 290, 440), .92)
    middle = Detection(GOGGLES, Box(170, 129, 230, 157), .82)
    rows = evaluate_frame(640, 480, FULL_FRAME, [one, two, middle], enabled=ENABLED)
    assert [r.state[GOGGLES] for r in rows] == [State.UNKNOWN, State.UNKNOWN]


def test_legacy_mode_keeps_existing_decisions_and_panel_width():
    default, = evaluate_frame(640, 480, FULL_FRAME, [PERSON, GOGGLES_BOX])
    assert set(default.state) == set(GEAR)
    picture = np.zeros((480, 640, 3), dtype=np.uint8)
    old_panel = draw(picture, FULL_FRAME, [PERSON])
    new_panel = draw(picture, FULL_FRAME, [PERSON, GOGGLES_BOX], enabled=ENABLED)
    assert old_panel.shape[1] == 640
    assert new_panel.shape[1] >= 740
