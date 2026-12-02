"""Time-based advisories and local history for one anonymous ROI."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from math import isfinite
from pathlib import Path
import sqlite3

from stage4_decision import Box, State


MAX_FRAME_GAP = 0.75
EQUIPMENT_LABELS = {"helmet": "Baret", "vest": "Yelek", "goggles": "Koruyucu gözlük"}


class TimedAlerts:
    def __init__(self, delay: float) -> None:
        if not isfinite(delay) or delay <= 0:
            raise ValueError("Delay must be positive and finite")
        self.delay = delay
        self.last_time: float | None = None
        self.started: dict[str, float] = {}
        self.active: set[str] = set()

    def update(self, timestamp: float, states: dict[str, State]) -> dict[str, float]:
        """Return one new event per uninterrupted run of possible absence."""
        if not isfinite(timestamp) or (self.last_time is not None and timestamp < self.last_time):
            raise ValueError("Source timestamps must be finite and nondecreasing")
        if self.last_time is not None and timestamp - self.last_time > MAX_FRAME_GAP:
            self.started.clear()
            self.active.clear()
        self.last_time = timestamp

        missing = [kind for kind, state in states.items() if state == State.POSSIBLE_MISSING]
        self.started = {kind: self.started.get(kind, timestamp) for kind in missing}
        self.active.intersection_update(missing)
        elapsed = {kind: round(timestamp - since, 9) for kind, since in self.started.items()}
        events = {kind: duration for kind, duration in elapsed.items()
                  if kind not in self.active and duration >= self.delay}
        self.active.update(events)
        return events


def store_events(path: Path, source: str, roi: Box, events: dict[str, float]) -> None:
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    recorded_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    roi_text = ", ".join(f"{value:.4f}" for value in (roi.x1, roi.y1, roi.x2, roi.y2))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS ppe_events (
                id INTEGER PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                source TEXT NOT NULL,
                roi TEXT NOT NULL,
                equipment TEXT NOT NULL,
                elapsed_seconds REAL NOT NULL
            )
        """)
        db.executemany("""
            INSERT INTO ppe_events (recorded_at, source, roi, equipment, elapsed_seconds)
            VALUES (?, ?, ?, ?, ?)
        """, [(recorded_at, source, roi_text, kind, duration) for kind, duration in events.items()])


def event_history(path: Path, *, limit: int = 20) -> list[tuple[str, str, str, str, float]]:
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("""
            SELECT recorded_at, source, roi, equipment, elapsed_seconds
            FROM ppe_events
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()
