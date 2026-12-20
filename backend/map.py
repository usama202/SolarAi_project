"""
Map and roof-capacity backend (Task 2).

* geocode_address()         address text -> latitude/longitude (OpenStreetMap Nominatim)
* build_roof_map()          folium satellite map with polygon / rectangle drawing tools
* drawings_to_polygon()     converts what streamlit-folium returns into (lat, lon) points
* calculate_roof_capacity() roof polygon + panel spec -> usable area, panel count, kW

No Streamlit imports here, so everything can be unit-tested in isolation.

Notes
-----
* Satellite imagery is Esri World Imagery, which needs no API key. Google's raw
  tile URLs are not licensed for use outside the Google Maps JavaScript API, so
  they are deliberately not used.
* Polygon coordinates in this module are always (latitude, longitude) pairs.
  GeoJSON uses (longitude, latitude); drawings_to_polygon() does the swap.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence

EARTH_RADIUS_M = 6_371_008.8

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "SolarAI-Hackathon/1.0 (solar planning demo)"

ESRI_IMAGERY_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ESRI_ATTRIBUTION = "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics"

# Typical modern module specs, used for roof sizing only. Final equipment and
# prices come from the quotation catalogue.
PANEL_SPECS: dict[str, dict[str, float]] = {
    "Monocrystalline": {"wattage": 550.0, "area_sqm": 2.58},
    "Polycrystalline": {"wattage": 380.0, "area_sqm": 1.98},
    "TOPCon": {"wattage": 580.0, "area_sqm": 2.58},
}

DEFAULT_USABLE_FACTOR = 0.80


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------

def _nominatim(query: str, country_codes: Optional[str]) -> Optional[dict[str, Any]]:
    import requests

    params = {"q": query, "format": "jsonv2", "limit": 1}
    if country_codes:
        params["countrycodes"] = country_codes
    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=10,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    top = results[0]
    return {
        "latitude": float(top["lat"]),
        "longitude": float(top["lon"]),
        "display_name": top.get("display_name", query),
    }


def geocode_address(
    address: str,
    city: str = "",
    country_codes: Optional[str] = "pk",
) -> Optional[dict[str, Any]]:
    """
    Find coordinates for a (possibly messy) address.

    Tries the full address, then progressively drops the most specific parts
    (house number, street) and finally falls back to the city alone. Result:

        {"latitude", "longitude", "display_name", "query", "approximate"}

    "approximate" is True when only the city/area could be matched, so the UI
    can tell the user to pan the map to the exact roof. Returns None when
    nothing matches or the service cannot be reached.
    """
    address = (address or "").strip()
    city = (city or "").strip()
    if not address and not city:
        return None

    parts = [p.strip() for p in address.replace("\n", ",").split(",") if p.strip()]
    attempts: list[tuple[str, bool]] = []

    def add(query: str, approximate: bool) -> None:
        query = query.strip(" ,")
        if query and all(query != q for q, _ in attempts):
            attempts.append((query, approximate))

    add(", ".join(parts + ([city] if city and city.lower() not in address.lower() else [])), False)
    for drop in range(1, min(len(parts), 4)):
        remaining = parts[drop:]
        add(", ".join(remaining + ([city] if city else [])), drop >= 2)
    add(city, True)

    last_error: Optional[Exception] = None
    for query, approximate in attempts:
        try:
            found = _nominatim(query, country_codes)
        except Exception as exc:  # network error, rate limit, bad JSON
            last_error = exc
            continue
        if found:
            found.update({"query": query, "approximate": approximate})
            return found
    if last_error:
        raise ConnectionError(f"Geocoding service unavailable: {last_error}") from last_error
    return None


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _clean_polygon(polygon_coordinates: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
    points = [(float(p[0]), float(p[1])) for p in polygon_coordinates]
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("A roof boundary needs at least three points.")
    for lat, lon in points:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid coordinate: ({lat}, {lon}). Expected (latitude, longitude).")
    return points


def polygon_centroid(polygon_coordinates: Iterable[Sequence[float]]) -> tuple[float, float]:
    """Simple vertex average; adequate for building-sized polygons."""
    points = _clean_polygon(polygon_coordinates)
    return (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
    )


def polygon_area_sqm(polygon_coordinates: Iterable[Sequence[float]]) -> float:
    """
    Area in square metres of a (lat, lon) polygon.

    Points are projected onto a local plane around the centroid (equirectangular),
    then the shoelace formula is applied. Error is negligible at roof scale.
    """
    points = _clean_polygon(polygon_coordinates)
    lat0, lon0 = polygon_centroid(points)
    cos_lat0 = math.cos(math.radians(lat0))

    xy = [
        (
            EARTH_RADIUS_M * math.radians(lon - lon0) * cos_lat0,
            EARTH_RADIUS_M * math.radians(lat - lat0),
        )
        for lat, lon in points
    ]
    twice_area = sum(
        xy[i][0] * xy[(i + 1) % len(xy)][1] - xy[(i + 1) % len(xy)][0] * xy[i][1]
        for i in range(len(xy))
    )
    return abs(twice_area) / 2.0


def calculate_capacity_from_area(
    roof_area_sqm: float,
    panel_wattage: float,
    panel_area: float,
    usable_area_factor: float = DEFAULT_USABLE_FACTOR,
) -> dict[str, float]:
    """Same maths as calculate_roof_capacity(), starting from a known area."""
    if roof_area_sqm < 0:
        raise ValueError("Roof area cannot be negative.")
    if panel_wattage <= 0 or panel_area <= 0:
        raise ValueError("Panel wattage and area must be greater than zero.")
    if not 0 < usable_area_factor <= 1:
        raise ValueError("usable_area_factor must be between 0 and 1.")

    usable = roof_area_sqm * usable_area_factor
    max_panels = int(usable // panel_area)
    return {
        "roof_area_sqm": round(roof_area_sqm, 2),
        "usable_area_sqm": round(usable, 2),
        "maximum_panels": max_panels,
        "maximum_capacity_kw": round(max_panels * panel_wattage / 1000.0, 3),
    }


def calculate_roof_capacity(
    polygon_coordinates: Iterable[Sequence[float]],
    panel_wattage: float,
    panel_area: float,
    usable_area_factor: float = DEFAULT_USABLE_FACTOR,
) -> dict[str, Any]:
    """
    Input:
        polygon_coordinates  roof boundary as (latitude, longitude) pairs
        panel_wattage        panel rating in watts
        panel_area           area of one panel in square metres
        usable_area_factor   share of the roof that can hold panels (setbacks,
                             tanks, stairs, shading)

    Output:
        {
            "roof_area_sqm", "usable_area_sqm",
            "maximum_panels", "maximum_capacity_kw",
            "centroid_latitude", "centroid_longitude"
        }
    """
    area = polygon_area_sqm(polygon_coordinates)
    result: dict[str, Any] = calculate_capacity_from_area(
        area, panel_wattage, panel_area, usable_area_factor
    )
    lat, lon = polygon_centroid(polygon_coordinates)
    result["centroid_latitude"] = round(lat, 6)
    result["centroid_longitude"] = round(lon, 6)
    return result


# ---------------------------------------------------------------------------
# Map for drawing the roof
# ---------------------------------------------------------------------------

def build_roof_map(
    center_lat: float,
    center_lon: float,
    zoom: int = 19,
    polygon: Optional[Sequence[Sequence[float]]] = None,
):
    """
    Satellite map with polygon and rectangle drawing tools.

    `polygon` (lat, lon points), if given, is shown as a dashed amber outline
    so a saved roof survives page changes.
    """
    import folium
    from folium.plugins import Draw

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        max_zoom=21,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles=ESRI_IMAGERY_URL,
        attr=ESRI_ATTRIBUTION,
        name="Satellite",
        max_native_zoom=19,
        max_zoom=21,
    ).add_to(fmap)
    folium.TileLayer(
        "OpenStreetMap", name="Street map", max_zoom=21, max_native_zoom=19
    ).add_to(fmap)

    folium.Marker(
        [center_lat, center_lon],
        tooltip="Property location",
        icon=folium.Icon(color="green", icon="home"),
    ).add_to(fmap)

    if polygon:
        folium.Polygon(
            locations=[(p[0], p[1]) for p in polygon],
            color="#F2B544",
            weight=3,
            dash_array="6",
            fill=True,
            fill_color="#F2B544",
            fill_opacity=0.25,
            tooltip="Saved roof boundary",
        ).add_to(fmap)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polygon": {
                "allowIntersection": False,
                "shapeOptions": {"color": "#15966A", "weight": 3, "fillOpacity": 0.3},
            },
            "rectangle": {"shapeOptions": {"color": "#15966A", "weight": 3, "fillOpacity": 0.3}},
            "polyline": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def drawings_to_polygon(drawings: Optional[Sequence[dict]]) -> Optional[list[tuple[float, float]]]:
    """
    Convert streamlit-folium's `all_drawings` (GeoJSON features) into
    (latitude, longitude) points of the most recently drawn polygon/rectangle.
    Returns None when nothing usable has been drawn.
    """
    if not drawings:
        return None
    for feature in reversed(list(drawings)):
        geometry = (feature or {}).get("geometry") or {}
        if geometry.get("type") != "Polygon":
            continue
        rings = geometry.get("coordinates") or []
        if not rings or len(rings[0]) < 4:
            continue
        points = [(float(lat), float(lon)) for lon, lat, *_ in rings[0]]
        if points[0] == points[-1]:
            points = points[:-1]
        if len(points) >= 3:
            return points
    return None
