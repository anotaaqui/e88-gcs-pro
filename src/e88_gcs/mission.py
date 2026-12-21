from __future__ import annotations

from .geo import haversine_m
from .models import Waypoint


class MissionPlanner:
    def __init__(self, max_leg_m: float = 500.0) -> None:
        self.max_leg_m = max_leg_m
        self.waypoints: list[Waypoint] = []
        self.active_index: int = 0
        self.running: bool = False

    def set_waypoints(self, waypoints: list[Waypoint]) -> dict[str, float | int]:
        self.waypoints = list(waypoints)
        self.active_index = 0
        self.running = False
        return self.summary()

    def start(self) -> bool:
        if not self.waypoints:
            return False
        self.running = True
        return True

    def stop(self) -> None:
        self.running = False

    def advance_if_reached(self, lat: float, lon: float, radius_m: float = 3.0) -> int:
        if not self.running or self.active_index >= len(self.waypoints):
            return self.active_index
        wp = self.waypoints[self.active_index]
        if haversine_m(lat, lon, wp.lat, wp.lon) <= radius_m:
            self.active_index += 1
            if self.active_index >= len(self.waypoints):
                self.running = False
        return self.active_index

    def summary(self) -> dict[str, float | int]:
        total_m = 0.0
        warnings = 0
        for i in range(1, len(self.waypoints)):
            prev, curr = self.waypoints[i - 1], self.waypoints[i]
            leg = haversine_m(prev.lat, prev.lon, curr.lat, curr.lon)
            total_m += leg
            if leg > self.max_leg_m:
                warnings += 1
        return {
            "count": len(self.waypoints),
            "total_distance_m": round(total_m, 1),
            "long_leg_warnings": warnings,
            "active_index": self.active_index,
            "running": int(self.running),
        }
