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

@pytest.mark.parametrize("lat1, lon1, lat2, lon2", [(32.0780, 34.7742, 32.0780, 34.7742)])
def test_distance_calculation_returns_0(lat1: float, lon1: float, lat2: float, lon2: float) -> None:
    """Goal: check that the distance calculation returns 0 for identical points.

    INPUT: lat1, lon1, lat2, lon2 - coordinates of two identical points.
    OUTPUT: None (asserts).
    Edge cases: identical points should yield a distance of 0.
    Example: (0, 0, 0, 0) -> 0
    """
    result = tools.distance_m(lat1, lon1, lat2, lon2)

    assert result == 0

@pytest.mark.parametrize("lat1, lon1, lat2, lon2", [(32.0, 34.8, 33.0, 34.8)])
def test_distance_calculation_between_only_one_width_degree_change(lat1: float, lon1: float, lat2: float, lon2: float) -> None:
    """Goal: check the distance of exactly one degree of latitude.

    INPUT: lat1, lon1, lat2, lon2 - same longitude, latitude differs by 1.
    OUTPUT: None (asserts).
    Edge cases: catches a missing degrees-to-radians conversion.
    Example: (32.0, 34.8, 33.0, 34.8) -> about 111195 m
    """
    result = tools.distance_m(lat1, lon1, lat2, lon2)

    assert result == pytest.approx(111195, abs=1)


@pytest.mark.parametrize("lat1, lon1, lat2, lon2", [(32.0912, 34.7953, 32.0998, 34.7934)])
def test_distance_between_real_world_points(lat1: float, lon1: float, lat2: float, lon2: float) -> None:
    """Goal: check that the distance calculation returns a reasonable value for real-world points.

    INPUT: lat1, lon1, lat2, lon2 - coordinates of two real-world points.
    OUTPUT: None (asserts).
    Edge cases: none.
    Example: (32.0912, 34.7953, 32.0998, 34.7934) -> ~0.96 km
    """
    result = tools.distance_m(lat1, lon1, lat2, lon2)

    assert result == pytest.approx(973, abs=1)


@pytest.mark.parametrize(
    "lat, lon, expected",
    [
        (32.0780, 34.7742, [("TLV-05", 0), ("TLV-02", 1610), ("TLV-04", 1712)]),
        (32.0745, 34.7920, [("TLV-02", 194), ("TLV-05", 1722), ("TLV-04", 1742)]),
    ],
)
def test_nearest_intersections_are_sorted(lat: float, lon: float, expected: list) -> None:
    """Goal: check which intersections are returned, their order and distance.

    INPUT: lat, lon - search point; expected - (id, meters) pairs.
    OUTPUT: None (asserts).
    Edge cases: a point exactly on an intersection -> distance 0.
    Example: near Azrieli -> TLV-02 first
    """
    result = tools.nearest_intersections(lat, lon)

    assert [(r["intersection_id"], r["distance_m"]) for r in result] == expected


@pytest.mark.parametrize("limit, count", [(1, 1), (10, 5), (0, 0), (-1, 0)])
def test_nearest_intersections_limit(limit: int, count: int) -> None:
    """Goal: check the limit parameter.

    INPUT: limit; count - expected number of results.
    OUTPUT: None (asserts).
    Edge cases: more than exist, zero, negative.
    Example: limit=10 -> all 5 intersections
    """
    assert len(tools.nearest_intersections(32.0780, 34.7742, limit)) == count


def test_find_intersections_near_place() -> None:
    """Goal: check that a found place returns the nearest intersections.

    INPUT: none (a fake geocoder replaces the network).
    OUTPUT: None (asserts).
    Edge cases: the limit is passed on.
    Example: a point near Azrieli -> TLV-02 first
    """
    def fake_geocoder(place_name: str) -> tuple[float, float]:
        return (32.0745, 34.7920)

    result = tools.find_intersections("Azrieli", geocoder=fake_geocoder, limit=2)

    ids = [item["intersection_id"] for item in result["intersections"]]
    assert ids == ["TLV-02", "TLV-05"]


def test_find_intersections_unknown_place() -> None:
    """Goal: check that an unknown place returns an error.

    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: the geocoder finds nothing and returns None.
    Example: "nowhere" -> {"error": ...}
    """
    def fake_geocoder(place_name: str) -> None:
        return None

    result = tools.find_intersections("nowhere", geocoder=fake_geocoder)

    assert "error" in result


def test_find_intersections_network_failure() -> None:
    """Goal: check that a network failure does not crash the agent.
    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: timeouts and connection errors are subclasses of OSError.
    Example: geocoder raises OSError -> {"error": ...}
    """
    def fake_geocoder(place_name: str) -> None:
        raise OSError("network is down")

    result = tools.find_intersections("Azrieli", geocoder=fake_geocoder)

    assert "error" in result


def test_find_intersections_blank_name() -> None:
    """Goal: check that a blank name is rejected before any network call.
    INPUT: none.
    OUTPUT: None (asserts).
    Edge cases: only spaces.
    Example: "   " -> {"error": ...}, geocoder not called
    """
    calls = []

    def fake_geocoder(place_name: str) -> None:
        calls.append(place_name)
        return None

    result = tools.find_intersections("   ", geocoder=fake_geocoder)

    assert "error" in result
    assert calls == []
