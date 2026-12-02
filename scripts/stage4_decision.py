"""Stage 4 frame decisions from detections; no camera, model, timer or recording.

Coordinates are image pixels. A matched equipment box is a detection candidate,
not proof of certified or correctly worn PPE. Missing equipment is only a
*possible* absence when visibility is explicitly confirmed by a later stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Mapping, Sequence


GEAR = ("helmet", "vest")
GOGGLES = "goggles"
# Provisional geometry guard, not a detector confidence threshold. A vest whose
# top starts in the lower half of the Person box lacks upper-body support.
# This does NOT distinguish a worn vest from a held vest in front of the chest.
VEST_MAX_TOP_FRACTION = .50


class State(str, Enum):
    SEEN = "görüldü"
    POSSIBLE_MISSING = "olası eksiklik"
    UNKNOWN = "değerlendirilemiyor"
    OUTSIDE = "alan dışında"
    DISABLED = "kontrol kapalı"


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Box coordinates must be finite")
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Box must have positive width and height")

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class Detection:
    kind: str
    box: Box
    confidence: float

    def __post_init__(self) -> None:
        if self.kind not in ("Person", *GEAR, GOGGLES):
            raise ValueError(f"Unsupported class: {self.kind}")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")


@dataclass(frozen=True)
class PersonDecision:
    person_detection_index: int
    in_roi: bool
    state: dict[str, State]
    matched_gear_detection_index: dict[str, int | None]


def _gear_score(person: Box, gear: Box, kind: str, frame_height: int) -> float | None:
    """Smaller proximity score for a plausible body-region association."""
    width, height = person.x2 - person.x1, person.y2 - person.y1
    cx, cy = gear.center
    if kind == GOGGLES:
        relative_y = (cy - person.y1) / height
        # In close views the lower body may extend past the frame, placing the
        # same eye position proportionally lower inside the visible person box.
        eye_center_limit = 0.44 if person.y2 >= frame_height - 1 else 0.39
        if not (person.x1 <= cx <= person.x2 and
                0.02 <= relative_y <= eye_center_limit and
                gear.x2 - gear.x1 <= 0.80 * width and
                gear.y2 - gear.y1 <= 0.28 * height):
            return None
        relative_x = (cx - person.center[0]) / width
        return abs(relative_x) + abs(relative_y - 0.20)
    if not person.x1 - .08 * width <= cx <= person.x2 + .08 * width:
        return None
    relative_y = (cy - person.y1) / height
    max_width = .92 if kind == "helmet" else 1.05
    if gear.x2 - gear.x1 > max_width * width:
        return None
    if kind == "helmet":
        if not -.12 <= relative_y <= .42:
            return None
        target_y = .13
    else:
        if not .16 <= relative_y <= .82:
            return None
        target_y = .48
    relative_x = (cx - person.center[0]) / width
    return abs(relative_x) + abs(relative_y - target_y)


def evaluate_frame(
    frame_width: int,
    frame_height: int,
    roi: Box,
    detections: Sequence[Detection],
    *,
    enabled: Sequence[str] = GEAR,
    visible_regions: Mapping[int, Mapping[str, bool | None]] | None = None,
) -> list[PersonDecision]:
    """Evaluate all detected people; visibility keys use detection indices.

    ``visible_regions[index][kind]`` is True only when a separate observer or
    verified visibility method can see the relevant body region. False/None
    means unassessable. Omitted values default to None. This function does not
    infer occlusion from a Person box.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    if not (0 <= roi.x1 < roi.x2 <= frame_width and
            0 <= roi.y1 < roi.y2 <= frame_height):
        raise ValueError("ROI must be inside the image")
    if any(kind not in (*GEAR, GOGGLES) for kind in enabled):
        raise ValueError("Unsupported equipment control")
    equipment = (*GEAR, GOGGLES) if GOGGLES in enabled else GEAR
    people = [(i, det) for i, det in enumerate(detections) if det.kind == "Person"]
    matched: dict[tuple[int, str], int] = {}
    ambiguous: set[tuple[int, str]] = set()
    uncertain_vest_region: set[tuple[int, str]] = set()

    for gear_index, gear in enumerate(detections):
        if gear.kind not in equipment:
            continue
        candidates = sorted(
            (score, person_index)
            for person_index, person in people
            if (score := _gear_score(person.box, gear.box, gear.kind, frame_height)) is not None
        )
        if not candidates:
            continue
        # A close tie cannot be assigned to a person with confidence.
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] <= .02:
            for _, person_index in candidates[:2]:
                ambiguous.add((person_index, gear.kind))
            continue
        person_index = candidates[0][1]
        key = (person_index, gear.kind)
        person_box = detections[person_index].box
        if (gear.kind == "vest" and
                gear.box.y1 >= person_box.y1 + VEST_MAX_TOP_FRACTION *
                (person_box.y2 - person_box.y1)):
            # Keep the detection for the preview (unmatched, grey), but do not
            # turn this uncertain association into either SEEN or an absence.
            # Do not reassign it to a less plausible person after rejection.
            uncertain_vest_region.add(key)
            continue
        previous = matched.get(key)
        if previous is None or gear.confidence > detections[previous].confidence:
            matched[key] = gear_index

    decisions: list[PersonDecision] = []
    visibility = visible_regions or {}
    for person_index, person in people:
        in_roi = roi.contains(person.box.center)
        states: dict[str, State] = {}
        gear_indices: dict[str, int | None] = {}
        for kind in equipment:
            key = (person_index, kind)
            gear_indices[kind] = matched.get(key) if in_roi and kind in enabled else None
            if not in_roi:
                states[kind] = State.OUTSIDE
            elif kind not in enabled:
                states[kind] = State.DISABLED
            elif key in ambiguous:
                states[kind] = State.UNKNOWN
                gear_indices[kind] = None
            elif gear_indices[kind] is not None:
                states[kind] = State.SEEN
            elif key in uncertain_vest_region:
                states[kind] = State.UNKNOWN
            else:
                explicitly_visible = visibility.get(person_index, {}).get(kind) is True
                # A head cut by the image top cannot support an absence claim.
                top_clipped = kind in ("helmet", GOGGLES) and person.box.y1 <= 0
                states[kind] = (State.POSSIBLE_MISSING if explicitly_visible and
                                not top_clipped else State.UNKNOWN)
        decisions.append(PersonDecision(person_index, in_roi, states, gear_indices))
    return decisions
