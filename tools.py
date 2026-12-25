"""Tools that an LLM agent can call to query the traffic data."""

import re

import process_traffic as pt


def get_intersection_report(intersection_id: str) -> dict:
    """Goal: return the traffic summary of one intersection.

    INPUT: intersection_id - e.g. "TLV-01"; spaces and lowercase are allowed.
    OUTPUT: intersection_id plus its summary, or {"error": message}.
    Edge cases: a bad format or an intersection with no valid events
        returns an error instead of raising.
    Example: get_intersection_report(" tlv-05 ")["valid_count"] -> 4
    """
    clean_id = intersection_id.strip().upper()
    if not re.fullmatch(r"[A-Z]{3}-\d{2}", clean_id):
        return {"error": "invalid intersection_id format"}

    report = pt.build_report(pt.load_events(pt.BASE_DIR / "traffic_events.json"))
    summary = report["intersections"].get(clean_id)
    if summary is None:
        return {"error": f"no valid events for {clean_id}"}
    return {"intersection_id": clean_id, **summary}
