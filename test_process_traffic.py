"""Tests for process_traffic.py. Expected numbers were calculated by hand."""

import json
from pathlib import Path

import pytest

import process_traffic as pt

DATA_FILE = Path(__file__).parent / "traffic_events.json"


def make_event(**changes) -> dict:
    """Goal: build a valid event, so each test changes only what it checks.

    INPUT: changes - fields to override.
    OUTPUT: event dict.
    Edge cases: a value of None behaves like a missing field.
    Example: make_event(speed_kmh=-1)
    """
    event = {
        "event_id": "E1",
        "intersection_id": "TLV-01",
        "vehicle_type": "car",
        "speed_kmh": 50,
    }
    event.update(changes)
    return event


def test_real_data_intersections() -> None:
    """Goal: check the summary of every intersection in the real data file.

    INPUT: traffic_events.json.
    OUTPUT: None (asserts).
    Edge cases: lowercase/spaced ids, "BUS", "CAR ", speed 0, duplicate E104.
    Example: TLV-01 average = (54 + 38 + 87 + 0) / 4 = 44.75
    """
    report = pt.build_report(pt.load_events(DATA_FILE))

    assert report["intersections"] == {
        "TLV-01": {
            "valid_count": 4,
            "average_speed_kmh": 44.75,
            "vehicle_types": {"car": 2, "bus": 1, "truck": 1},
            "speeding_event_ids": ["E104"],
        },
        "TLV-02": {
            "valid_count": 2,
            "average_speed_kmh": 78.5,
            "vehicle_types": {"car": 2},
            "speeding_event_ids": ["E108"],
        },
        "TLV-03": {
            "valid_count": 4,
            "average_speed_kmh": 64.0,
            "vehicle_types": {"car": 2, "truck": 1, "bus": 1},
            "speeding_event_ids": ["E112"],
        },
        "TLV-04": {
            "valid_count": 3,
            "average_speed_kmh": 46.33,
            "vehicle_types": {"car": 2, "bike": 1},
            "speeding_event_ids": ["E117"],
        },
        "TLV-05": {
            "valid_count": 4,
            "average_speed_kmh": 16.5,
            "vehicle_types": {"bike": 1, "car": 2, "bus": 1},
            "speeding_event_ids": [],
        },
    }


def test_real_data_rejected() -> None:
    """Goal: check which real records are rejected and why.

    INPUT: traffic_events.json.
    OUTPUT: None (asserts).
    Edge cases: negative speed, duplicate, missing speed, empty id.
    Example: E103 has speed -12 -> "negative_speed"
    """
    report = pt.build_report(pt.load_events(DATA_FILE))

    assert report["rejected"] == {
        "count": 5,
        "records": [
            {"event_id": "E103", "reason": "negative_speed"},
            {"event_id": "E104", "reason": "duplicate_event_id"},
            {"event_id": "E105", "reason": "missing_speed"},
            {"event_id": "E109", "reason": "empty_intersection_id"},
            {"event_id": "E110", "reason": "sensor_fault"},
        ],
    }


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, None),
        ({"speed_kmh": 0}, None),
        ({"speed_kmh": None}, "missing_speed"),
        ({"speed_kmh": -0.1}, "negative_speed"),
        ({"speed_kmh": 999}, "sensor_fault"),
        ({"speed_kmh": "54"}, "invalid_speed"),
        ({"speed_kmh": True}, "invalid_speed"),
        ({"speed_kmh": float("nan")}, "invalid_speed"),
        ({"intersection_id": "   "}, "empty_intersection_id"),
        ({"intersection_id": None}, "empty_intersection_id"),
    ],
)
def test_rejection_reason(changes: dict, expected: str | None) -> None:
    """Goal: check every validation rule on a single event.

    INPUT: changes - fields to override; expected - reason or None.
    OUTPUT: None (asserts).
    Edge cases: spaces-only id, text speed, boolean speed, NaN,
        a speed far above the sensor limit.
    Example: {"speed_kmh": "54"} -> "invalid_speed"
    """
    event = pt.normalize_event(make_event(**changes))

    assert pt.get_rejection_reason(event) == expected


@pytest.mark.parametrize("speed, is_speeding", [(69.9, False), (70, False), (70.1, True)])
def test_speed_limit_boundary(speed: float, is_speeding: bool) -> None:
    """Goal: check that only speeds strictly above 70 are violations.

    INPUT: speed; is_speeding - expected result.
    OUTPUT: None (asserts).
    Edge cases: exactly 70 (does not appear in the real data).
    Example: 70 -> no violation
    """
    summary = pt.summarize_intersection([make_event(speed_kmh=speed)])

    assert summary["speeding_event_ids"] == (["E1"] if is_speeding else [])


@pytest.mark.parametrize("speed, expected", [(250, None), (250.1, "sensor_fault")])
def test_sensor_fault_boundary(speed: float, expected: str | None) -> None:
    """Goal: check that only speeds strictly above 250 are sensor faults.

    INPUT: speed; expected - reason or None.
    OUTPUT: None (asserts).
    Edge cases: exactly 250 is still a valid (speeding) event.
    Example: 250.1 -> "sensor_fault"
    """
    event = pt.normalize_event(make_event(speed_kmh=speed))

    assert pt.get_rejection_reason(event) == expected


def test_first_valid_occurrence_wins() -> None:
    """Goal: check that later copies of an event_id are dropped.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: copies with different content; invalid first copy.
    Example: [speed -1, speed 50] with the same id -> the 50 event is valid
    """
    valid, _ = pt.clean_events([make_event(speed_kmh=10), make_event(speed_kmh=90)])
    assert [event["speed_kmh"] for event in valid] == [10]

    valid, rejected = pt.clean_events([make_event(speed_kmh=-1), make_event()])
    assert [event["speed_kmh"] for event in valid] == [50]
    assert [r["reason"] for r in rejected] == ["negative_speed"]
    valid, rejected = pt.clean_events([make_event(speed_kmh=-1), make_event(speed_kmh=100), make_event()])
    assert [event["speed_kmh"] for event in valid] == [100]
    assert [r["reason"] for r in rejected] == ["negative_speed", "duplicate_event_id"]


@pytest.mark.parametrize(
    "record, reason",
    [
        ("not a dict", "not_an_object"),
        (make_event(event_id=None), "missing_event_id"),
        (make_event(event_id="  "), "missing_event_id"),
    ],
)
def test_malformed_records(record: object, reason: str) -> None:
    """Goal: check that broken records are rejected instead of crashing.

    INPUT: record - a broken record; reason - expected reason.
    OUTPUT: None (asserts).
    Edge cases: not an object, no id, blank id.
    Example: "not a dict" -> "not_an_object"
    """
    valid, rejected = pt.clean_events([record])

    assert valid == []
    assert rejected == [{"event_id": None, "reason": reason}]


def test_missing_vehicle_type_is_unknown() -> None:
    """Goal: check that a missing vehicle type does not reject the event.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: the rules do not list vehicle_type as a reason to reject.
    Example: vehicle_type None -> "unknown"
    """
    assert pt.normalize_event(make_event(vehicle_type=None))["vehicle_type"] == "unknown"


@pytest.mark.parametrize("content", ["", "  \n", "[]"])
def test_empty_input_file(tmp_path: Path, content: str) -> None:
    """Goal: check the full workflow on an empty input file.

    INPUT: tmp_path - temporary folder; content - file text.
    OUTPUT: None (asserts).
    Edge cases: zero bytes, only whitespace, empty list.
    Example: "" -> empty report, no crash
    """
    input_path = tmp_path / "events.json"
    output_path = tmp_path / "report.json"
    input_path.write_text(content, encoding="utf-8")

    pt.main(input_path, output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "intersections": {},
        "rejected": {"count": 0, "records": []},
    }


@pytest.mark.parametrize("content", ["{broken", '{"event_id": "E1"}'])
def test_bad_input_file_raises(tmp_path: Path, content: str) -> None:
    """Goal: check that a corrupt file fails loudly, not as an empty report.

    INPUT: tmp_path - temporary folder; content - file text.
    OUTPUT: None (asserts).
    Edge cases: broken JSON, JSON that is not a list.
    Example: "{broken" -> ValueError
    """
    input_path = tmp_path / "events.json"
    input_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        pt.load_events(input_path)

def test_filter_by_min_speed() -> None:
    """Goal: check filtering by min_speed only, per vehicle type.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: a speed exactly on the bound (50) is included.
    Example: buses at 80 and 50 -> average 65
    """
    events = [make_event(speed_kmh=60), make_event(speed_kmh=80, vehicle_type="bus"),
              make_event(vehicle_type="bus")]

    results = pt.filter_vehicle_stats(events=events, min_speed=50)

    assert results["bus"]["amount"] == 2
    assert results["bus"]["speeding_events"] == 1
    assert results["bus"]["average_speed_kmh"] == 65
    assert results["car"]["amount"] == 1
    assert results["car"]["speeding_events"] == 0
    assert results["car"]["average_speed_kmh"] == 60

def test_filter_by_negative_speed() -> None:
    events = [make_event()]
    with pytest.raises(ValueError):
        pt.filter_vehicle_stats(events= events, min_speed=-0.1)

def test_filter_out_of_range_empty() -> None:
    events = [make_event()]

    results = pt.filter_vehicle_stats(events=events, min_speed=0, max_speed=10)
    assert results["car"]["amount"] == 0
    assert results["car"]["speeding_events"] == 0
    assert results["car"]["average_speed_kmh"] == None