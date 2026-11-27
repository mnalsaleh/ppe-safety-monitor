"""Conservative geometry regression checks; no camera/model accuracy claims.

Observed-case coordinates below are approximate reconstructions from annotated
screenshots, NOT raw YOLO predictions. They are development fixtures only.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_decision import Box, Detection, State, evaluate_frame


ROI = Box(0, 0, 640, 480)
PERSON = Box(170, 1, 579, 479)
HELD = Box(353, 298, 549, 479)


class VestRegionTests(unittest.TestCase):
    def test_observed_lower_held_vest_is_unknown_even_at_high_confidence(self):
        for confidence in (.46, .99):
            with self.subTest(confidence=confidence):
                detections = [Detection("Person", PERSON, .74),
                              Detection("vest", HELD, confidence)]
                result = evaluate_frame(640, 480, ROI, detections)[0]
                self.assertEqual(result.state["vest"], State.UNKNOWN)
                self.assertIsNone(result.matched_gear_detection_index["vest"])

    def test_uncertain_vest_is_not_converted_to_missing_by_visibility_flag(self):
        result = evaluate_frame(640, 480, ROI,
                                [Detection("Person", PERSON, .74),
                                 Detection("vest", HELD, .46)],
                                visible_regions={0: {"vest": True}})[0]
        self.assertEqual(result.state["vest"], State.UNKNOWN)
        self.assertIsNone(result.matched_gear_detection_index["vest"])

    def test_two_observed_worn_examples_retain_candidate_association(self):
        cases = [(Box(177, 99, 513, 480), Box(257, 246, 471, 480)),
                 (Box(207, 97, 513, 480), Box(270, 258, 463, 480))]
        for person, vest in cases:
            with self.subTest(person=person):
                # The same .46 confidence still passes when geometry supports
                # a candidate: the update is not a raised confidence cutoff.
                row = evaluate_frame(640, 480, ROI,
                                     [Detection("Person", person, .75),
                                      Detection("vest", vest, .46)])[0]
                self.assertEqual(row.state["vest"], State.SEEN)
                self.assertEqual(row.matched_gear_detection_index["vest"], 1)

    def test_uncertain_extra_vest_does_not_replace_clear_candidate(self):
        worn = Detection("vest", Box(210, 150, 450, 360), .60)
        held = Detection("vest", HELD, .99)
        for gear in ([worn, held], [held, worn]):
            with self.subTest(order=gear):
                ds = [Detection("Person", PERSON, .74), *gear]
                row = evaluate_frame(640, 480, ROI, ds)[0]
                self.assertEqual(row.state["vest"], State.SEEN)
                self.assertIs(ds[row.matched_gear_detection_index["vest"]], worn)

    def test_lower_held_case_is_invariant_to_scale_and_translation(self):
        def transform(b):
            return Box(b.x1 * 2 + 30, b.y1 * 2 + 20,
                       b.x2 * 2 + 30, b.y2 * 2 + 20)
        row = evaluate_frame(1400, 1000, Box(0, 0, 1400, 1000),
                             [Detection("Person", transform(PERSON), .74),
                              Detection("vest", transform(HELD), .46)])[0]
        self.assertEqual(row.state["vest"], State.UNKNOWN)
        self.assertIsNone(row.matched_gear_detection_index["vest"])


if __name__ == "__main__":
    unittest.main()
