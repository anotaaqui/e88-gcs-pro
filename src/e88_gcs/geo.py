from __future__ import annotations

import math

EARTH_RADIUS_M = 6_378_137.0


def latlon_to_enu(
    lat: float,
    lon: float,
    alt: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt: float = 0.0,
) -> tuple[float, float, float]:
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    ref_lat_r = math.radians(ref_lat)
    ref_lon_r = math.radians(ref_lon)
    cos_ref = math.cos(ref_lat_r)
    east = (lon_r - ref_lon_r) * cos_ref * EARTH_RADIUS_M
    north = (lat_r - ref_lat_r) * EARTH_RADIUS_M
    up = alt - ref_alt
    return east, north, up


def enu_to_latlon(
    east: float,
    north: float,
    up: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt: float = 0.0,
) -> tuple[float, float, float]:
    ref_lat_r = math.radians(ref_lat)
    lat = math.degrees(ref_lat_r + (north / EARTH_RADIUS_M))
    lon = math.degrees(
        math.radians(ref_lon) + (east / (EARTH_RADIUS_M * max(math.cos(ref_lat_r), 1e-6)))
    )
    return lat, lon, ref_alt + up


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
