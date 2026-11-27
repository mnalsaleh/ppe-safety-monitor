"""Acceptance checks for the first Stage 4 decision module."""

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_decision import Box, Detection, State, evaluate_frame  # noqa: E402


ROI = Box(0, 0, 640, 480)


class DecisionTests(unittest.TestCase):
    def test_one_vest_is_not_assigned_to_two_people(self):
        detections = [
            Detection("Person", Box(100, 50, 300, 450), .9),
            Detection("Person", Box(350, 50, 550, 450), .9),
            Detection("vest", Box(130, 190, 280, 360), .8),
        ]
        result = evaluate_frame(640, 480, ROI, detections,
                                visible_regions={0: {"vest": True}, 1: {"vest": True}})
        self.assertEqual(result[0].state["vest"], State.SEEN)
        self.assertEqual(result[0].matched_gear_detection_index["vest"], 2)
        self.assertEqual(result[1].state["vest"], State.POSSIBLE_MISSING)
        self.assertIsNone(result[1].matched_gear_detection_index["vest"])

    def test_outside_area_does_not_trigger_missing(self):
        area = Box(0, 0, 250, 480)
        detections = [Detection("Person", Box(320, 40, 510, 450), .8)]
        result = evaluate_frame(640, 480, area, detections,
                                visible_regions={0: {"helmet": True, "vest": True}})
        self.assertFalse(result[0].in_roi)
        self.assertEqual(result[0].state["helmet"], State.OUTSIDE)
        self.assertEqual(result[0].state["vest"], State.OUTSIDE)

    def test_no_detection_is_unknown_without_visibility_evidence(self):
        person = [Detection("Person", Box(100, 50, 300, 450), .8)]
        result = evaluate_frame(640, 480, ROI, person)
        self.assertEqual(result[0].state["helmet"], State.UNKNOWN)
        self.assertEqual(result[0].state["vest"], State.UNKNOWN)

    def test_clipped_head_stays_unknown_even_with_visibility_flag(self):
        person = [Detection("Person", Box(100, 0, 300, 450), .8)]
        result = evaluate_frame(640, 480, ROI, person,
                                visible_regions={0: {"helmet": True, "vest": True}})
        self.assertEqual(result[0].state["helmet"], State.UNKNOWN)
        self.assertEqual(result[0].state["vest"], State.POSSIBLE_MISSING)

    def test_hanging_vest_outside_person_is_not_associated(self):
        detections = [Detection("Person", Box(100, 40, 300, 450), .8),
                      Detection("vest", Box(5, 180, 75, 420), .7)]
        result = evaluate_frame(640, 480, ROI, detections)
        self.assertEqual(result[0].state["vest"], State.UNKNOWN)
        self.assertIsNone(result[0].matched_gear_detection_index["vest"])

    def test_overlapping_people_and_equally_close_gear_are_ambiguous(self):
        detections = [Detection("Person", Box(100, 100, 300, 450), .8),
                      Detection("Person", Box(190, 100, 390, 450), .8),
                      Detection("vest", Box(215, 230, 275, 350), .8)]
        result = evaluate_frame(640, 480, ROI, detections,
                                visible_regions={0: {"vest": True}, 1: {"vest": True}})
        self.assertEqual([row.state["vest"] for row in result], [State.UNKNOWN, State.UNKNOWN])

    def test_disabled_control_has_no_equipment_state(self):
        detections = [Detection("Person", Box(100, 50, 300, 450), .8),
                      Detection("vest", Box(130, 190, 280, 360), .8)]
        result = evaluate_frame(640, 480, ROI, detections, enabled=("helmet",))
        self.assertEqual(result[0].state["vest"], State.DISABLED)
        self.assertIsNone(result[0].matched_gear_detection_index["vest"])


if __name__ == "__main__":
    unittest.main()
