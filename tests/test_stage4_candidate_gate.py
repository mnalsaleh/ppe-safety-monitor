"""Focused regression for the observed low-confidence background candidate."""

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_candidate_gate import preview_candidates  # noqa: E402
from stage4_decision import Box, Detection, State, evaluate_frame  # noqa: E402


class CandidateGateTests(unittest.TestCase):
    def test_observed_036_background_person_cannot_make_person_decision(self):
        raw = [Detection("Person", Box(160, 40, 600, 480), .36),
               Detection("helmet", Box(420, 190, 590, 320), .78)]
        gated = preview_candidates(raw)
        self.assertEqual([d.kind for d in gated], ["helmet"])
        self.assertEqual(evaluate_frame(640, 480, Box(0, 0, 640, 480), gated), [])

    def test_visible_person_and_helmet_keep_existing_candidate_association(self):
        raw = [Detection("Person", Box(150, 50, 550, 470), .63),
               Detection("helmet", Box(275, 65, 445, 180), .77)]
        gated = preview_candidates(raw)
        result = evaluate_frame(640, 480, Box(0, 0, 640, 480), gated)
        self.assertEqual(result[0].state["helmet"], State.SEEN)
        self.assertEqual(result[0].state["vest"], State.UNKNOWN)

    def test_threshold_is_validated(self):
        for value in (0, 1, -0.2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                preview_candidates([], person_confidence=value)


if __name__ == "__main__":
    unittest.main()
