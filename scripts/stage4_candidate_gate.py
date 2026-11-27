"""Conservative, preview-only Person candidate filter.

This gate does not validate a person, calibrate a confidence score, or make a
safety decision. It only removes low-confidence Person detections before the
existing per-frame association logic sees them. Equipment boxes are retained
so unmatched candidates can still be displayed in gray.
"""

from __future__ import annotations

from collections.abc import Sequence

from stage4_decision import Detection


def preview_candidates(
    detections: Sequence[Detection], *, person_confidence: float = 0.50
) -> list[Detection]:
    if not 0 < person_confidence < 1:
        raise ValueError("person_confidence must be between 0 and 1")
    return [d for d in detections
            if d.kind != "Person" or d.confidence >= person_confidence]
