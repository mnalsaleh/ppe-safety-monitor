"""Associate V4 glove detections with separately detected hands."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypedDict

from kamera_eldiven_v2 import iou

Rect = tuple[float, float, float, float]
HAND_MATCH_IOU = .50
DUPLICATE_HAND_IOU = .50
MIN_HAND_COVERAGE = .75
MAX_GEAR_TO_HAND_AREA = 4.0


class Candidate(TypedDict):
    xyxy: Rect
    confidence: float
    class_name: str


class GloveState(str, Enum):
    GLOVED = "gloved"
    BARE = "bare"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class HandDecision:
    xyxy: Rect
    confidence: float
    state: GloveState
    reason: str


def _supports_hand(hand: Rect, gear: Rect, allow_hand_coverage: bool) -> bool:
    if iou(gear, hand) >= HAND_MATCH_IOU:
        return True
    if not allow_hand_coverage:
        return False

    x1, y1, x2, y2 = hand
    gx1, gy1, gx2, gy2 = gear
    hand_area = (x2 - x1) * (y2 - y1)
    gear_area = (gx2 - gx1) * (gy2 - gy1)
    center_x, center_y = (gx1 + gx2) / 2, (gy1 + gy2) / 2
    overlap_width = max(0, min(x2, gx2) - max(x1, gx1))
    overlap_height = max(0, min(y2, gy2) - max(y1, gy1))
    return (
        0 < gear_area <= MAX_GEAR_TO_HAND_AREA * hand_area
        and x1 <= center_x <= x2 and y1 <= center_y <= y2
        and overlap_width * overlap_height >= MIN_HAND_COVERAGE * hand_area
    )


def evaluate_hands(
    hand_boxes: Sequence[Candidate],
    glove_boxes: Sequence[Candidate],
    *,
    allow_hand_coverage: bool = False,
) -> list[HandDecision]:
    """A glove class needs geometric support from one visible hand."""
    hands: list[Candidate] = []
    for hand in sorted(hand_boxes, key=lambda item: item["confidence"], reverse=True):
        if all(iou(hand["xyxy"], prior["xyxy"]) < DUPLICATE_HAND_IOU for prior in hands):
            hands.append(hand)

    classes: list[set[str]] = [set() for _ in hands]
    shared: set[int] = set()
    for glove in glove_boxes:
        supported = [
            index for index, hand in enumerate(hands)
            if _supports_hand(hand["xyxy"], glove["xyxy"], allow_hand_coverage)
        ]
        if len(supported) == 1:
            evidence = classes[supported[0]]
            evidence.add(glove["class_name"])
            evidence.update(
                opposing["class_name"] for opposing in glove_boxes
                if opposing["class_name"] != glove["class_name"]
                and iou(glove["xyxy"], opposing["xyxy"]) >= HAND_MATCH_IOU
            )
        elif len(supported) > 1:
            shared.update(supported)

    decisions = []
    for index, (hand, evidence) in enumerate(zip(hands, classes, strict=True)):
        if index in shared:
            state, reason = GloveState.UNCERTAIN, "shared_box"
        elif evidence == {"gloves"}:
            state, reason = GloveState.GLOVED, "single_class"
        elif evidence == {"no_gloves"}:
            state, reason = GloveState.BARE, "single_class"
        elif evidence:
            state, reason = GloveState.UNCERTAIN, "class_conflict"
        else:
            state, reason = GloveState.UNCERTAIN, "no_glove_box"
        decisions.append(HandDecision(hand["xyxy"], hand["confidence"], state, reason))
    return decisions

