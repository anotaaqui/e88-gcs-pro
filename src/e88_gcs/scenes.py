from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from .geo import enu_to_latlon, latlon_to_enu
from .models import Anchor, RangeMeasurement, Waypoint


_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_-]+")


class SceneManager:
    """Gerencia cenas mapeadas (âncoras, grade 3D/2.5D, rota e relocalização por âncora)."""

    def __init__(self, scenes_dir: Path) -> None:
        self.scenes_dir = scenes_dir
        self.scenes_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        slug = _SAFE_NAME.sub("_", name.strip()).strip("_") or "scene"
        return self.scenes_dir / f"{slug}.json"

    def list_scenes(self) -> list[dict]:
        items: list[dict] = []
        for p in sorted(self.scenes_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "name": data.get("name", p.stem),
                    "file": p.name,
                    "saved_at": data.get("saved_at", ""),
                    "anchors_count": len(data.get("anchors", [])),
                    "cells_count": len(data.get("cells", [])),
                    "fingerprints_count": len(data.get("fingerprints") or []),
                    "ref": data.get("ref"),
                }
            )
        return items

    def save_scene(
        self,
        name: str,
        ref: dict[str, float] | None,
        anchors: list[Anchor],
        cells: list[dict],
        waypoints: list[Waypoint],
        fingerprints: list[dict] | None = None,
    ) -> dict:
        payload = {
            "name": name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "ref": ref,
            "anchors": [a.model_dump(mode="json") for a in anchors],
            "cells": cells,
            "waypoints": [w.model_dump(mode="json") for w in waypoints],
            # Fingerprints Wi-Fi da cena: usados no Reconhecimento (mapear/reconhecer por passos em graus).
            "fingerprints": list(fingerprints or []),
        }
        path = self._path(name)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"name": name, "file": path.name, "anchors_count": len(anchors), "cells_count": len(cells),
                "fingerprints_count": len(fingerprints or [])}

    def recognize(self, rssi_vector: dict[str, float]) -> dict | None:
        """Reconhece a cena conhecida mais provável pela assinatura RSSI (fingerprint Wi-Fi)."""
        if not rssi_vector:
            return None
        cur = {str(k).upper(): float(v) for k, v in rssi_vector.items()}
        best: dict | None = None
        for p in sorted(self.scenes_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fp in data.get("fingerprints") or []:
                vec = {str(k).upper(): float(v) for k, v in (fp.get("rssi_vector") or {}).items()}
                common = set(vec) & set(cur)
                if not common:
                    continue
                rmse = math.sqrt(sum((vec[k] - cur[k]) ** 2 for k in common) / len(common))
                overlap = len(common) / max(1, len(cur))
                score = rmse - 3.0 * overlap
                if best is None or score < best["score"]:
                    best = {
                        "scene": data.get("name") or p.stem,
                        "fp_id": fp.get("fp_id"),
                        "pose_enu": fp.get("pose_enu"),
                        "lat": fp.get("lat"),
                        "lon": fp.get("lon"),
                        "score": round(score, 3),
                        "rssi_rmse_db": round(rmse, 2),
                        "common_aps": len(common),
                        "fingerprints_in_scene": len(data.get("fingerprints") or []),
                    }
        return best

    def load_scene(self, name: str) -> dict | None:
        path = self._path(name)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def localize_from_anchors(
        scene: dict,
        ranges: list[RangeMeasurement],
        alt_m: float = 0.0,
    ) -> dict | None:
        """Relocaliza o drone na cena salva usando âncoras conhecidas e distâncias reais."""
        ref = scene.get("ref")
        if not ref:
            return None
        ref_lat = float(ref["lat"])
        ref_lon = float(ref["lon"])
        ref_alt = float(ref.get("alt", 0.0))

        anchor_map = {a["id"]: Anchor(**a) for a in scene.get("anchors", [])}
        obs: list[tuple[float, float, float, float, float]] = []
        matched_ids: list[str] = []

        for r in ranges:
            anc = anchor_map.get(r.anchor_id)
            if anc is None:
                continue
            ax, ay, az = latlon_to_enu(anc.lat, anc.lon, anc.z, ref_lat, ref_lon, ref_alt)
            obs.append((ax, ay, az, r.distance_m, 1.0 / max(anc.sigma, 0.05)))
            matched_ids.append(anc.id)

        if len(obs) < 3:
            return None

        # Gauss-Newton 2D/3D ponderado
        x, y, z = 0.0, 0.0, alt_m - ref_alt
        for _ in range(15):
            ata = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]]
            atb = [0.0, 0.0, 0.0]
            for ax, ay, az, dist, w in obs:
                dx, dy, dz = x - ax, y - ay, z - az
                pred = (dx * dx + dy * dy + dz * dz) ** 0.5
                if pred < 1e-4:
                    continue
                j = [dx / pred, dy / pred, dz / pred]
                res = dist - pred
                w2 = w * w
                for r_i in range(3):
                    atb[r_i] += w2 * j[r_i] * res
                    for c_i in range(3):
                        ata[r_i][c_i] += w2 * j[r_i] * j[c_i]
            # Resolução simples 3x3
            m = [ata[i][:] + [atb[i]] for i in range(3)]
            for col in range(3):
                piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
                if abs(m[piv][col]) < 1e-9:
                    break
                m[col], m[piv] = m[piv], m[col]
                div = m[col][col]
                for k in range(col, 4):
                    m[col][k] /= div
                for r in range(3):
                    if r != col:
                        f = m[r][col]
                        for k in range(col, 4):
                            m[r][k] -= f * m[col][k]
            dx_s, dy_s, dz_s = m[0][3], m[1][3], m[2][3]
            x += dx_s
            y += dy_s
            z += dz_s
            if (dx_s * dx_s + dy_s * dy_s + dz_s * dz_s) ** 0.5 < 1e-3:
                break

        lat, lon, alt = enu_to_latlon(x, y, z, ref_lat, ref_lon, ref_alt)
        return {
            "scene": scene.get("name"),
            "matched_anchors": matched_ids,
            "enu": {"east_m": round(x, 3), "north_m": round(y, 3), "up_m": round(z, 3)},
            "gps": {"lat": lat, "lon": lon, "alt_m": round(alt, 2)},
        }
