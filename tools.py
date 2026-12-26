"""Tools that an LLM agent can call to query the traffic data."""

import json
import math
import re
import urllib.parse
import urllib.request

import process_traffic as pt

BASE_DIR = pt.BASE_DIR
EARTH_RADIUS_M = 6_371_000
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
TEL_AVIV_VIEWBOX = "34.74,32.15,34.85,32.02"


def load_intersections() -> list[dict]:
    """Goal: load intersection metadata from the local JSON file.

    INPUT: none.
    OUTPUT: list of {"intersection_id", "name", "lat", "lon"}.
    Edge cases: the file is part of the project, so a missing or broken
        file raises an error instead of being skipped.
    Example: load_intersections()[0]["intersection_id"] -> "TLV-01"
    """
    path = BASE_DIR / "intersections.json"
    return json.loads(path.read_text(encoding="utf-8"))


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

    report = pt.build_report(pt.load_events(BASE_DIR / "traffic_events.json"))
    summary = report["intersections"].get(clean_id)
    if summary is None:
        return {"error": f"no valid events for {clean_id}"}
    return {"intersection_id": clean_id, **summary}


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Goal: calculate the straight-line distance between two points (haversine).

    INPUT: lat1, lon1, lat2, lon2 - coordinates in degrees.
    OUTPUT: distance in meters.
    Edge cases: identical points -> 0. The Earth is treated as a sphere.
    Example: distance_m(32.0, 34.8, 33.0, 34.8) -> about 111195
    """
    # The math functions expect radians, not degrees.
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    half_dlat = (phi2 - phi1) / 2
    half_dlon = math.radians(lon2 - lon1) / 2

    a = (
        math.sin(half_dlat) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(half_dlon) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def nearest_intersections(lat: float, lon: float, limit: int = 3) -> list[dict]:
    """Goal: return the intersections closest to a point.

    INPUT: lat, lon - coordinates in degrees; limit - maximum number of results.
    OUTPUT: list of {"intersection_id", "name", "distance_m"}, nearest first.
    Edge cases: limit <= 0 -> []; a limit above the total returns all.
    Example: nearest_intersections(32.0745, 34.7920, 1)[0]["distance_m"] -> 194
    """
    if limit <= 0:
        return []

    results = [
        {
            "intersection_id": item["intersection_id"],
            "name": item["name"],
            "distance_m": round(distance_m(lat, lon, item["lat"], item["lon"])),
        }
        for item in load_intersections()
    ]
    results.sort(key=lambda result: result["distance_m"])
    return results[:limit]


def geocode(place_name: str) -> tuple[float, float] | None:
    """Goal: turn a place name into coordinates using Nominatim (OSM).

    INPUT: place_name - free text, e.g. "עזריאלי".
    OUTPUT: (lat, lon), or None if nothing was found in Tel Aviv.
    Edge cases: network problems raise OSError and a broken response raises
        ValueError. The text is sent to an external service.
    Example: geocode("עזריאלי") -> (32.071988, 34.7888851)
    """
    params = urllib.parse.urlencode({
        "q": place_name,
        "format": "jsonv2",
        "limit": 1,
        "countrycodes": "il",
        "viewbox": TEL_AVIV_VIEWBOX,
        "bounded": 1,
    })
    request = urllib.request.Request(
        f"{NOMINATIM_URL}?{params}",
        headers={"User-Agent": "traffic-workflow-exercise/1.0"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        results = json.load(response)

    if not results:
        return None
    return (float(results[0]["lat"]), float(results[0]["lon"]))


def find_intersections(place_name: str, geocoder=geocode, limit: int = 3) -> dict:
    """Goal: find the intersections closest to a named place.

    INPUT: place_name - free text; geocoder - function from name to
        coordinates (tests pass a fake one); limit - maximum results.
    OUTPUT: {"intersections": [...]} nearest first, or {"error": message}.
    Edge cases: a blank name, an unknown place or a failed lookup return
        an error instead of raising.
    Example: find_intersections("עזריאלי")["intersections"][0]
        -> {"intersection_id": "TLV-02", ...}
    """
    name = place_name.strip()
    if not name:
        return {"error": "place_name is empty"}

    try:
        coordinates = geocoder(name)
    except (OSError, ValueError):
        return {"error": "location lookup failed, try again later"}

    if coordinates is None:
        return {"error": f"place not found: {name}"}

    lat, lon = coordinates
    return {"intersections": nearest_intersections(lat, lon, limit)}
