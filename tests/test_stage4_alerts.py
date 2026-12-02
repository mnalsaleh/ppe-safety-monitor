"""Timer, suppression and persistence checks for the controlled demo."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage4_alerts import TimedAlerts, event_history, store_events
from stage4_decision import Box, State


MISSING = {"helmet": State.POSSIBLE_MISSING}


def test_events_fire_once_and_reset_after_seen():
    alerts = TimedAlerts(1.5)
    for stamp in (0, .5, 1):
        assert alerts.update(stamp, MISSING) == {}
    assert alerts.update(1.5, MISSING) == {"helmet": 1.5}
    assert alerts.update(2, MISSING) == {}
    assert alerts.active == {"helmet"}

    alerts.update(2.5, {"helmet": State.SEEN})
    for stamp in (3, 3.5, 4):
        assert alerts.update(stamp, MISSING) == {}
    assert alerts.update(4.5, MISSING) == {"helmet": 1.5}


@pytest.mark.parametrize("interruption", [
    {}, {"helmet": State.UNKNOWN}, {"helmet": State.OUTSIDE}, {"helmet": State.DISABLED}
])
def test_unconfirmed_or_excluded_state_breaks_continuity(interruption):
    alerts = TimedAlerts(1)
    alerts.update(0, MISSING)
    alerts.update(.5, MISSING)
    assert alerts.update(.75, interruption) == {}
    assert alerts.update(1, MISSING) == {}
    assert alerts.update(1.5, MISSING) == {}
    assert alerts.update(2, MISSING) == {"helmet": 1}


def test_frame_gap_does_not_count_as_continuous_observation():
    alerts = TimedAlerts(1)
    alerts.update(0, MISSING)
    alerts.update(.5, MISSING)
    assert alerts.update(2, MISSING) == {}
    assert alerts.update(2.5, MISSING) == {}
    assert alerts.update(3, MISSING) == {"helmet": 1}


def test_timers_run_per_equipment():
    alerts = TimedAlerts(1)
    alerts.update(0, MISSING)
    both = {**MISSING, "vest": State.POSSIBLE_MISSING}
    alerts.update(.5, both)
    assert alerts.update(1, both) == {"helmet": 1}
    assert alerts.update(1.5, both) == {"vest": 1}


def test_alert_does_not_wait_an_extra_video_frame_at_the_exact_boundary():
    alerts = TimedAlerts(2)
    for frame in range(36, 46):
        assert alerts.update(frame / 5, MISSING) == {}
    assert alerts.update(46 / 5, MISSING) == {"helmet": 2}


def test_history_uses_local_database_and_does_not_create_empty_db(tmp_path):
    target = tmp_path / "nested" / "events.sqlite3"
    area = Box(.10, .15, .9, .95)
    store_events(target, "video", area, {})
    assert event_history(target) == []
    assert not target.exists()

    store_events(target, "video", area, {"helmet": 2.05})
    store_events(target, "kamera", area, {"goggles": 2.20})
    rows = event_history(target)
    assert [r[1:] for r in rows] == [
        ("kamera", "0.1000, 0.1500, 0.9000, 0.9500", "goggles", 2.20),
        ("video", "0.1000, 0.1500, 0.9000, 0.9500", "helmet", 2.05),
    ]
    assert event_history(target, limit=1) == rows[:1]
