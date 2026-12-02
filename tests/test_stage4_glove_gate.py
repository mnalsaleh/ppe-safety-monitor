"""Regressions for the false observations in the glove pilot."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_glove_gate import GloveState, evaluate_hands


def box(name, coordinates, confidence=.75):
    return {"xyxy": coordinates, "confidence": confidence, "class_name": name}


class GloveGateTests(unittest.TestCase):
    def test_table_glove_requires_a_hand_in_the_same_region(self):
        hand = box("hand", (100, 100, 180, 180))
        distant_glove = box("gloves", (390, 300, 480, 380))
        self.assertEqual(evaluate_hands([], [distant_glove]), [])
        decision, = evaluate_hands([hand], [distant_glove])
        self.assertIs(decision.state, GloveState.UNCERTAIN)

    def test_same_hand_class_conflict_remains_uncertain(self):
        roi = (100, 100, 180, 180)
        hand = box("hand", roi)
        decision, = evaluate_hands([hand], [box("gloves", roi, .91), box("no_gloves", roi, .29)])
        self.assertIs(decision.state, GloveState.UNCERTAIN)
        self.assertEqual(decision.reason, "class_conflict")

    def test_two_disjoint_hands_can_have_distinct_states(self):
        left, right = (100, 100, 180, 180), (220, 100, 300, 180)
        choices = evaluate_hands([box("hand", left), box("hand", right)],
                                 [box("gloves", left), box("no_gloves", right)])
        self.assertEqual([d.state for d in choices], [GloveState.GLOVED, GloveState.BARE])

    def test_shared_detection_does_not_supply_a_definite_class(self):
        hands = [box("hand", (100, 100, 180, 180)), box("hand", (140, 100, 220, 180))]
        choices = evaluate_hands(hands, [box("gloves", (120, 100, 200, 180))])
        self.assertEqual([d.reason for d in choices], ["shared_box", "shared_box"])

    def test_duplicate_hand_boxes_are_suppressed(self):
        hands = [box("hand", (100, 100, 180, 180), .4), box("hand", (105, 105, 180, 180), .8)]
        choice, = evaluate_hands(hands, [])
        self.assertEqual(choice.confidence, .8)


    def test_shifted_hand_box_does_not_hide_an_overlapping_class_conflict(self):
        hand = box("hand", (100, 100, 180, 180))
        glove = box("gloves", (120, 100, 200, 180), .91)
        bare = box("no_gloves", (130, 100, 210, 180), .29)
        decision, = evaluate_hands([hand], [glove, bare])
        self.assertIs(decision.state, GloveState.UNCERTAIN)
        self.assertEqual(decision.reason, "class_conflict")

    def test_overlapping_hand_candidates_do_not_turn_one_glove_into_shared_evidence(self):
        first = box("hand", (100, 100, 180, 180), .8)
        second = box("hand", (120, 100, 200, 180), .7)
        glove = box("gloves", (105, 100, 185, 180))
        decision, = evaluate_hands([first, second], [glove])
        self.assertIs(decision.state, GloveState.GLOVED)


    def test_camera_hand_coverage_recovers_a_centered_glove_box(self):
        hand = box("hand", (100, 100, 180, 180))
        glove = box("gloves", (65, 65, 215, 215))
        original, = evaluate_hands([hand], [glove])
        recovered, = evaluate_hands([hand], [glove], allow_hand_coverage=True)
        self.assertIs(original.state, GloveState.UNCERTAIN)
        self.assertIs(recovered.state, GloveState.GLOVED)

    def test_camera_hand_coverage_rejects_oversized_or_offcenter_predictions(self):
        hand = box("hand", (100, 100, 180, 180))
        for coordinates in (
            (40, 40, 240, 240),  # Larger than four times the hand area.
            (-60, 100, 178, 180),  # Covers the hand, but the center is elsewhere.
            (150, 150, 210, 210),  # Partial overlap inside the same region.
        ):
            with self.subTest(coordinates=coordinates):
                glove = box("gloves", coordinates)
                decision, = evaluate_hands([hand], [glove], allow_hand_coverage=True)
                self.assertIs(decision.state, GloveState.UNCERTAIN)

    def test_camera_hand_coverage_keeps_conflicting_classes_uncertain(self):
        hand = box("hand", (100, 100, 180, 180))
        glove = box("gloves", (65, 65, 215, 215), .9)
        bare = box("no_gloves", (105, 105, 175, 175), .3)
        decision, = evaluate_hands([hand], [glove, bare], allow_hand_coverage=True)
        self.assertIs(decision.state, GloveState.UNCERTAIN)
        self.assertEqual(decision.reason, "class_conflict")

