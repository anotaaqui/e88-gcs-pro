from __future__ import annotations

import json
import math
from pathlib import Path
from .geo import latlon_to_enu
from .models import Anchor, RangeMeasurement


def _solve_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    m = [a[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-9:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for k in range(col, 4):
            m[col][k] /= div
        for r in range(3):
            if r == col:
                continue
            factor = m[r][col]
            for k in range(col, 4):
                m[r][k] -= factor * m[col][k]
    return [m[0][3], m[1][3], m[2][3]]


class AnchorManager:
    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path
        self.anchors: dict[str, Anchor] = {}
        if storage_path and storage_path.exists():
            self.load()

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.anchors = {item["id"]: Anchor(**item) for item in raw}

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [a.model_dump(mode="json") for a in self.anchors.values()]
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_many(self, anchors: list[Anchor]) -> int:
        for anchor in anchors:
            self.anchors[anchor.id] = anchor
        self.save()
        return len(self.anchors)

    def remove(self, anchor_id: str) -> bool:
        existed = self.anchors.pop(anchor_id, None) is not None
        if existed:
            self.save()
        return existed

    def trilaterate_enu(
        self,
        ranges: list[RangeMeasurement],
        ref_lat: float,
        ref_lon: float,
        ref_alt: float,
        initial_enu: tuple[float, float, float] = (0.0, 0.0, 0.0),
        iterations: int = 15,
    ) -> tuple[float, float, float] | None:
        obs: list[tuple[float, float, float, float, float]] = []
        for r in ranges:
            anc = self.anchors.get(r.anchor_id)
            if anc is None:
                continue
            ax, ay, az = latlon_to_enu(anc.lat, anc.lon, anc.z, ref_lat, ref_lon, ref_alt)
            weight = 1.0 / max(anc.sigma, 0.05)
            obs.append((ax, ay, az, r.distance_m, weight))

        if len(obs) < 3:
            return None

        x, y, z = initial_enu
        for _ in range(iterations):
            ata = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]]
            atb = [0.0, 0.0, 0.0]
            for ax, ay, az, dist, w in obs:
                dx, dy, dz = x - ax, y - ay, z - az
                pred = math.sqrt(dx * dx + dy * dy + dz * dz)
                if pred < 1e-4:
                    continue
                j = [dx / pred, dy / pred, dz / pred]
                res = dist - pred
                w2 = w * w
                for r_i in range(3):
                    atb[r_i] += w2 * j[r_i] * res
                    for c_i in range(3):
                        ata[r_i][c_i] += w2 * j[r_i] * j[c_i]
            delta = _solve_3x3(ata, atb)
            if delta is None:
                break
            x += delta[0]
            y += delta[1]
            z += delta[2]
            if math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2) < 1e-3:
                break
        return x, y, z
