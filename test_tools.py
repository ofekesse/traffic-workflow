import pytest

import tools


@pytest.mark.parametrize("intersection_id", ["TLV-05", " tlv-05 "])
def test_report_for_known_intersection(intersection_id: str) -> None:
    """Goal: check the report of an existing intersection.

    INPUT: intersection_id - clean or messy ID.
    OUTPUT: None (asserts).
    Edge cases: spaces and lowercase are normalized.
    Example: " tlv-05 " -> report of TLV-05
    """
    result = tools.get_intersection_report(intersection_id)

    assert result["intersection_id"] == "TLV-05"
    assert result["valid_count"] == 4
    assert result["average_speed_kmh"] == 16.5


@pytest.mark.parametrize("intersection_id", ["TLV-99", "../../etc"])
def test_report_returns_error(intersection_id: str) -> None:
    """Goal: check that unknown or malicious IDs return an error.

    INPUT: intersection_id - ID that must not produce a report.
    OUTPUT: None (asserts).
    Edge cases: valid format but no data; path traversal text.
    Example: "TLV-99" -> {"error": ...}
    """
    result = tools.get_intersection_report(intersection_id)

    assert "error" in result