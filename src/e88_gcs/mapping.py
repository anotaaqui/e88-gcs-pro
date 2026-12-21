from __future__ import annotations

import math
from dataclasses import dataclass
from .models import LidarPoint2D


@dataclass
class OccupancyCell:
    hits: int = 0
    misses: int = 0
    max_z: float = 0.0

    @property
    def occupancy(self) -> float:
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total


class IncrementalMapper25D:
    def __init__(self, resolution_m: float = 0.5) -> None:
        self.resolution_m = max(0.1, resolution_m)
        self.grid: dict[tuple[int, int], OccupancyCell] = {}

    def ingest_points(
        self,
        points: list[LidarPoint2D],
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> int:
        yaw_rad = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        updated = 0
        for pt in points:
            wx = origin_x + pt.x * cos_y - pt.y * sin_y
            wy = origin_y + pt.x * sin_y + pt.y * cos_y
            gx = int(round(wx / self.resolution_m))
            gy = int(round(wy / self.resolution_m))
            cell = self.grid.setdefault((gx, gy), OccupancyCell())
            cell.hits += 1
            if pt.z > cell.max_z:
                cell.max_z = pt.z
            updated += 1
        return updated

    def clear(self) -> None:
        self.grid.clear()

    def export_cells(self, min_hits: int = 1) -> list[dict[str, float | int]]:
        out: list[dict[str, float | int]] = []
        for (gx, gy), cell in self.grid.items():
            if cell.hits < min_hits:
                continue
            out.append(
                {
                    "gx": gx,
                    "gy": gy,
                    "x_m": round(gx * self.resolution_m, 2),
                    "y_m": round(gy * self.resolution_m, 2),
                    "hits": cell.hits,
                    "max_z": round(cell.max_z, 2),
                    "occupancy": round(cell.occupancy, 3),
                }
            )
        return out

    def import_cells(self, cells: list[dict]) -> int:
        self.grid.clear()
        for c in cells:
            gx = int(c["gx"])
            gy = int(c["gy"])
            self.grid[(gx, gy)] = OccupancyCell(
                hits=int(c.get("hits", 1)),
                misses=int(c.get("misses", 0)),
                max_z=float(c.get("max_z", 0.0)),
            )
        return len(self.grid)
