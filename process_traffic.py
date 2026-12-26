"""Process raw intersection traffic events into a summary report."""

import json
import math
from pathlib import Path

SPEED_LIMIT_KMH = 70
MAX_SPEED_KMH = 250
BASE_DIR = Path(__file__).parent


def load_events(path: Path) -> list:
    """Goal: read the raw events from a JSON file.

    INPUT: path - location of the JSON file.
    OUTPUT: list of raw event records.
    Edge cases: empty file -> []. Broken JSON or a non-list raises ValueError;
        a missing file raises FileNotFoundError.
    Example: load_events(Path("traffic_events.json")) -> [{"event_id": "E101", ...}, ...]
    """
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        return []
    events = json.loads(text)
    if not isinstance(events, list):
        raise ValueError("Input JSON must be a list of events")
    return events


def normalize_event(event: dict) -> dict:
    """Goal: clean the text fields of one event.

    INPUT: event - one raw event.
    OUTPUT: a new dict; the original is not changed.
    Edge cases: missing or non-text intersection_id -> "",
        missing, blank or non-text vehicle_type -> "unknown".
    Example: {"intersection_id": " tlv-01 ", "vehicle_type": "BUS"}
        -> {"intersection_id": "TLV-01", "vehicle_type": "bus"}
    """
    intersection_id = event.get("intersection_id")
    vehicle_type = event.get("vehicle_type")

    clean = dict(event)
    clean["intersection_id"] = ""
    clean["vehicle_type"] = "unknown"
    if isinstance(intersection_id, str):
        clean["intersection_id"] = intersection_id.strip().upper()
    if isinstance(vehicle_type, str) and vehicle_type.strip():
        clean["vehicle_type"] = vehicle_type.strip().lower()
    return clean


def get_rejection_reason(event: dict) -> str | None:
    """Goal: decide whether a normalized event is invalid, and why.

    INPUT: event - one event after normalize_event.
    OUTPUT: reason string, or None if the event is valid.
    Edge cases: speed 0 is valid (stopped vehicle); text, true/false,
        NaN and infinity are not speeds. Exactly MAX_SPEED_KMH is valid,
        anything above it is rejected. Only the first problem is reported.
    Example: {"intersection_id": "TLV-01", "speed_kmh": -5} -> "negative_speed"
    """
    if not event["intersection_id"]:
        return "empty_intersection_id"

    speed = event.get("speed_kmh")
    if speed is None:
        return "missing_speed"
    # bool is checked first because Python treats True/False as numbers.
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        return "invalid_speed"
    if not math.isfinite(speed):
        return "invalid_speed"
    if speed > MAX_SPEED_KMH:
        return "sensor_fault"
    if speed < 0:
        return "negative_speed"
    return None


def clean_events(events: list) -> tuple[list, list]:
    """Goal: split raw events into valid ones and rejected ones.

    INPUT: events - list of raw event records.
    OUTPUT: (valid, rejected). valid holds normalized events; rejected holds
        {"event_id": ..., "reason": ...}.
    Edge cases: the first VALID occurrence of an event_id wins; an invalid
        copy does not block a later valid one.
        A record that is not a dict, or has no text event_id, is rejected.
    Example: two copies of E104 -> one in valid, one "duplicate_event_id".
    """
    valid = []
    rejected = []
    seen_ids = set()

    for event in events:
        if not isinstance(event, dict):
            rejected.append({"event_id": None, "reason": "not_an_object"})
            continue

        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            rejected.append({"event_id": None, "reason": "missing_event_id"})
            continue

        if event_id in seen_ids:
            rejected.append({"event_id": event_id, "reason": "duplicate_event_id"})
            continue

        clean = normalize_event(event)
        reason = get_rejection_reason(clean)
        if reason:
            rejected.append({"event_id": event_id, "reason": reason})
        else:
            valid.append(clean)
            seen_ids.add(event_id)

    return valid, rejected


def summarize_intersection(events: list) -> dict:
    """Goal: calculate the statistics of one intersection.

    INPUT: events - non-empty list of valid events from the same intersection.
    OUTPUT: valid_count, average_speed_kmh (2 decimals), vehicle_types,
        speeding_event_ids.
    Edge cases: speed exactly 70 is not a violation. An empty list is not
        allowed (build_report never passes one).
    Example: speeds 60 and 80 -> average 70.0, only the 80 event is speeding.
    """
    vehicle_types = {}
    speeding_ids = []
    total_speed = 0

    for event in events:
        vehicle = event["vehicle_type"]
        vehicle_types[vehicle] = vehicle_types.get(vehicle, 0) + 1
        total_speed += event["speed_kmh"]
        if event["speed_kmh"] > SPEED_LIMIT_KMH:
            speeding_ids.append(event["event_id"])

    return {
        "valid_count": len(events),
        "average_speed_kmh": round(total_speed / len(events), 2),
        "vehicle_types": vehicle_types,
        "speeding_event_ids": speeding_ids,
    }


def build_report(events: list) -> dict:
    """Goal: turn raw events into the full report.

    INPUT: events - list of raw event records.
    OUTPUT: {"intersections": {id: summary}, "rejected": {"count", "records"}}.
    Edge cases: no events -> no intersections and zero rejected. An
        intersection with only invalid records does not appear.
    Example: build_report([]) ->
        {"intersections": {}, "rejected": {"count": 0, "records": []}}
    """
    valid, rejected = clean_events(events)

    by_intersection = {}
    for event in valid:
        by_intersection.setdefault(event["intersection_id"], []).append(event)

    intersections = {}
    for intersection_id in sorted(by_intersection):
        intersections[intersection_id] = summarize_intersection(
            by_intersection[intersection_id]
        )

    return {
        "intersections": intersections,
        "rejected": {"count": len(rejected), "records": rejected},
    }

def filter_vehicle_stats(
    events: list,
    min_speed: float | None = None,
    max_speed: float | None = None,
    vehicle_types: list[str] | None = None,
) -> dict:
    """Goal: count the vehicles of each type inside a speed range.

    INPUT: events - valid events, the first list returned by clean_events;
        min_speed, max_speed - optional bounds, both inclusive;
        vehicle_types - optional list of types, None means all types.
    OUTPUT: {vehicle_type: {"amount", "speeding_events", "average_speed_kmh"}}.
    Edge cases: empty events, an empty or unknown vehicle type, and a negative
        or non-numeric bound raise ValueError. min_speed > max_speed are
        swapped. A type with no matches has 0 counts and average None.
    Example: speeds 60 and 80 of type "car", min_speed=75 ->
        {"car": {"amount": 1, "speeding_events": 1, "average_speed_kmh": 80.0}}
    """
    if not events:
        raise ValueError("empty data, no valid events to filter")

    for name, value in (("min_speed", min_speed), ("max_speed", max_speed)):
        if value is None:
            continue
        # bool is checked first because Python treats True/False as numbers.
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a number")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")

    # Swap only two given bounds, so a default bound is never swapped.
    if min_speed is not None and max_speed is not None and min_speed > max_speed:
        min_speed, max_speed = max_speed, min_speed
    if min_speed is None:
        min_speed = 0
    if max_speed is None:
        max_speed = MAX_SPEED_KMH

    existing_types = {event["vehicle_type"] for event in events}
    if vehicle_types is None:
        vehicle_types = existing_types
    else:
        if not vehicle_types:
            raise ValueError("vehicle_types is empty")
        if not all(isinstance(v_type, str) for v_type in vehicle_types):
            raise ValueError("vehicle types must be text")
        # A set counts "car" and "CAR " only once.
        vehicle_types = {v_type.strip().lower() for v_type in vehicle_types}
        unknown = vehicle_types - existing_types
        if unknown:
            raise ValueError(
                f"unknown vehicle types: {sorted(unknown)}. "
                f"Valid types: {sorted(existing_types)}"
            )

    filtered = {
        v_type: {"amount": 0, "speeding_events": 0, "average_speed_kmh": 0}
        for v_type in sorted(vehicle_types)
    }

    for event in events:
        speed = event["speed_kmh"]
        if event["vehicle_type"] in filtered and min_speed <= speed <= max_speed:
            stats = filtered[event["vehicle_type"]]
            stats["amount"] += 1
            # Holds the sum until the loop below turns it into the average.
            stats["average_speed_kmh"] += speed
            if speed > SPEED_LIMIT_KMH:
                stats["speeding_events"] += 1

    for stats in filtered.values():
        if stats["amount"] == 0:
            stats["average_speed_kmh"] = None
        else:
            stats["average_speed_kmh"] = round(
                stats["average_speed_kmh"] / stats["amount"], 2
            )

    return filtered


def save_report(report: dict, path: Path) -> None:
    """Goal: write the report to a JSON file.

    INPUT: report - the report dict; path - output file location.
    OUTPUT: None (creates or overwrites the file).
    Edge cases: the folder must already exist.
    Example: save_report(build_report([]), Path("report.json"))
    """
    text = json.dumps(report, indent=2, ensure_ascii=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def main(
    input_path: Path = BASE_DIR / "traffic_events.json",
    output_path: Path = BASE_DIR / "report.json",
) -> None:
    """Goal: run the whole workflow: load, process, save, print a summary.

    INPUT: input_path, output_path - default to files next to this script.
    OUTPUT: None (writes the report and prints one line).
    Edge cases: an empty input file still produces a report.
    Example: main() -> "Valid: 6, rejected: 4. Report saved to .../report.json"
    """
    report = build_report(load_events(input_path))
    save_report(report, output_path)

    valid_count = sum(s["valid_count"] for s in report["intersections"].values())
    print(
        f"Valid: {valid_count}, rejected: {report['rejected']['count']}. "
        f"Report saved to {output_path}"
    )


if __name__ == "__main__":
    main()
