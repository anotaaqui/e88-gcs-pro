from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from .geo import enu_to_latlon, latlon_to_enu
from .models import Anchor, AnchorType, RangeMeasurement

SoopFlightMode = Literal["BASE_FUSION", "ESP32_SOOP_IMU", "SOOP_ONLY"]


class WifiBeacon(BaseModel):
    bssid: str = Field(..., min_length=6, max_length=32)
    ssid: str = Field("", max_length=64)
    rssi_dbm: float = Field(..., ge=-120.0, le=0.0)
    channel: int = Field(1, ge=1, le=196)
    freq_mhz: int = Field(2412, ge=2400, le=7125)
    tx_power_1m: float = Field(-40.0, ge=-100.0, le=0.0)
    path_loss_exp: float = Field(2.7, ge=1.5, le=5.0)
    sigma_m: float = Field(2.5, gt=0.1, le=50.0)
    bearing_deg: float | None = Field(None, ge=-180.0, le=360.0)


class WifiAnchor(BaseModel):
    bssid: str = Field(..., min_length=6, max_length=32)
    ssid: str = ""
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    z: float = 0.0
    tx_power_1m: float = Field(-40.0, ge=-100.0, le=0.0)
    path_loss_exp: float = Field(2.7, ge=1.5, le=5.0)
    sigma_m: float = Field(2.5, gt=0.1, le=50.0)
    channel: int = 1
    enabled: bool = True
    source: str = "manual"
    samples: int = 0
    confidence: float = 0.5


class MappingObservation(BaseModel):
    bssid: str
    ssid: str = ""
    rssi_dbm: float
    channel: int = 1
    pose_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    bearing_deg: float | None = None
    visual_anchor_ids: list[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


class FingerprintEntry(BaseModel):
    fp_id: str
    pose_enu: tuple[float, float, float]
    lat: float | None = None
    lon: float | None = None
    rssi_vector: dict[str, float]
    visual_anchors: list[str]
    created_at: float


def rssi_to_distance_m(rssi_dbm: float, tx_power_1m: float = -40.0, path_loss_exp: float = 2.7) -> float:
    """Log-distance path-loss model: d = 10 ^ ((Tx1m - RSSI) / (10 * n))."""
    n = max(1.5, min(5.0, path_loss_exp))
    d = 10.0 ** ((tx_power_1m - rssi_dbm) / (10.0 * n))
    return round(max(0.2, min(500.0, d)), 3)


def _solve_2x2(a: list[list[float]], b: list[float]) -> tuple[float, float] | None:
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if abs(det) < 1e-9:
        return None
    dx = (b[0] * a[1][1] - b[1] * a[0][1]) / det
    dy = (a[0][0] * b[1] - a[1][0] * b[0]) / det
    return dx, dy


class WifiSoopManager:
    """Wi-Fi SoOP mapping, BSSID estimation, visual-RF fingerprinting, embedded ESP32-S3 export & flight modes."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path
        self.anchors: dict[str, WifiAnchor] = {}
        self.observations_by_bssid: dict[str, list[MappingObservation]] = {}
        self.fingerprints: list[FingerprintEntry] = []
        self.last_scan: list[dict] = []
        self.last_solution_enu: dict | None = None
        self.flight_mode: SoopFlightMode = "BASE_FUSION"
        self.mapping_active: bool = False
        if storage_path and storage_path.exists():
            self.load()

    @staticmethod
    def _norm_bssid(bssid: str) -> str:
        return bssid.strip().upper().replace("-", ":")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = raw
                fps = []
            else:
                items = raw.get("anchors", [])
                fps = raw.get("fingerprints", [])
                self.flight_mode = raw.get("flight_mode", "BASE_FUSION")
            self.anchors = {
                self._norm_bssid(item["bssid"]): WifiAnchor(**{**item, "bssid": self._norm_bssid(item["bssid"])})
                for item in items
            }
            self.fingerprints = [FingerprintEntry(**f) for f in fps]
            # Histórico de observações por BSSID (base da re-estimativa) também
            # persiste; sem isto o mapeamento recomeçava do zero a cada restart.
            if isinstance(raw, dict):
                obs_raw = raw.get("observations", {}) or {}
                restored: dict[str, list[MappingObservation]] = {}
                for bssid, seq in obs_raw.items():
                    try:
                        restored[self._norm_bssid(str(bssid))] = [MappingObservation(**o) for o in seq]
                    except Exception:
                        continue
                if restored:
                    self.observations_by_bssid = restored
        except Exception:
            self.anchors = {}

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "flight_mode": self.flight_mode,
            "anchors": [a.model_dump(mode="json") for a in self.anchors.values()],
            "fingerprints": [f.model_dump(mode="json") for f in self.fingerprints[-250:]],
            "observations": {
                bssid: [o.model_dump(mode="json") for o in seq[-120:]]
                for bssid, seq in self.observations_by_bssid.items()
            },
        }
        self.storage_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def set_flight_mode(self, mode: SoopFlightMode) -> SoopFlightMode:
        self.flight_mode = mode
        self.save()
        return self.flight_mode

    def upsert(self, anchor: WifiAnchor) -> WifiAnchor:
        key = self._norm_bssid(anchor.bssid)
        anchor = anchor.model_copy(update={"bssid": key})
        self.anchors[key] = anchor
        self.save()
        return anchor

    def remove(self, bssid: str) -> bool:
        key = self._norm_bssid(bssid)
        existed = self.anchors.pop(key, None) is not None
        self.observations_by_bssid.pop(key, None)
        if existed:
            self.save()
        return existed

    def to_generic_anchors(self) -> list[Anchor]:
        return [
            Anchor(
                id=f"WIFI-{a.bssid.replace(':', '')[-6:]}",
                anchor_type=AnchorType.WIFI,
                lat=a.lat,
                lon=a.lon,
                z=a.z,
                sigma=a.sigma_m,
            )
            for a in self.anchors.values()
            if a.enabled
        ]

    def record_mapping_observations(
        self,
        beacons: list[WifiBeacon],
        pose_enu: tuple[float, float, float],
        yaw_deg: float,
        visual_anchor_ids: list[str],
        ref_lat: float,
        ref_lon: float,
        ref_alt: float = 0.0,
        georef_enabled: bool = True,
    ) -> dict:
        """Record RSSI history + optional bearing/visual anchors, estimate BSSID positions, and append fingerprint."""
        rssi_vec: dict[str, float] = {}
        estimated: list[dict] = []

        for b in beacons:
            key = self._norm_bssid(b.bssid)
            rssi_vec[key] = float(b.rssi_dbm)
            obs = MappingObservation(
                bssid=key,
                ssid=b.ssid,
                rssi_dbm=float(b.rssi_dbm),
                channel=b.channel,
                pose_enu=pose_enu,
                yaw_deg=yaw_deg,
                bearing_deg=b.bearing_deg,
                visual_anchor_ids=list(visual_anchor_ids),
            )
            hist = self.observations_by_bssid.setdefault(key, [])
            hist.append(obs)
            if len(hist) > 120:
                del hist[:-120]

            est = self.estimate_bssid_position(key, ref_lat, ref_lon, ref_alt, georef_enabled=georef_enabled)
            if est:
                estimated.append(est)

        fp_sig = hashlib.sha1(
            json.dumps({"pose": [round(v, 1) for v in pose_enu], "vis": sorted(visual_anchor_ids), "ap": sorted(rssi_vec.keys())}).encode()
        ).hexdigest()[:10]
        lat, lon = (None, None)
        if georef_enabled:
            lat, lon, _ = enu_to_latlon(pose_enu[0], pose_enu[1], pose_enu[2], ref_lat, ref_lon, ref_alt)
        fp = FingerprintEntry(
            fp_id=f"FP-{fp_sig}",
            pose_enu=(round(pose_enu[0], 2), round(pose_enu[1], 2), round(pose_enu[2], 2)),
            lat=round(lat, 7) if lat is not None else None,
            lon=round(lon, 7) if lon is not None else None,
            rssi_vector=rssi_vec,
            visual_anchors=list(visual_anchor_ids),
            created_at=time.time(),
        )
        self.fingerprints.append(fp)
        if len(self.fingerprints) > 250:
            self.fingerprints = self.fingerprints[-250:]
        self.save()
        return {
            "recorded_beacons": len(beacons),
            "estimated_bssids": estimated,
            "fingerprint": fp.model_dump(mode="json"),
            "total_fingerprints": len(self.fingerprints),
        }

    def estimate_bssid_position(
        self,
        bssid: str,
        ref_lat: float,
        ref_lon: float,
        ref_alt: float = 0.0,
        georef_enabled: bool = True,
        commit_anchor: bool = True,
    ) -> dict | None:
        """Estimate BSSID ENU/LatLon from RSSI history (and optional bearing rays)."""
        key = self._norm_bssid(bssid)
        hist = self.observations_by_bssid.get(key, [])
        if not hist:
            return None

        existing = self.anchors.get(key)
        tx = existing.tx_power_1m if existing else -40.0
        n_exp = existing.path_loss_exp if existing else 2.7

        obs_pts: list[tuple[float, float, float, float]] = []
        ray_pts: list[tuple[float, float, float, float]] = []
        for o in hist:
            d = rssi_to_distance_m(o.rssi_dbm, tx, n_exp)
            w = max(0.05, (120.0 + o.rssi_dbm) / 60.0)
            obs_pts.append((o.pose_enu[0], o.pose_enu[1], d, w))
            if o.bearing_deg is not None:
                rad = math.radians(o.yaw_deg + o.bearing_deg)
                ray_pts.append((o.pose_enu[0] + math.sin(rad) * d, o.pose_enu[1] + math.cos(rad) * d, w, d))

        # Initial guess: ray average if bearings exist, else strongest-RSSI pose
        if ray_pts:
            w_tot = sum(r[2] for r in ray_pts)
            x = sum(r[0] * r[2] for r in ray_pts) / max(1e-9, w_tot)
            y = sum(r[1] * r[2] for r in ray_pts) / max(1e-9, w_tot)
            method = "rssi_bearing_ray"
        else:
            best = max(hist, key=lambda o: o.rssi_dbm)
            x, y = best.pose_enu[0], best.pose_enu[1]
            method = "rssi_history_wls"

        if len(obs_pts) >= 3:
            for _ in range(12):
                ata = [[0.0, 0.0], [0.0, 0.0]]
                atb = [0.0, 0.0]
                for px, py, dist, w in obs_pts:
                    dx, dy = x - px, y - py
                    cur_d = math.hypot(dx, dy)
                    if cur_d < 1e-4:
                        continue
                    err = dist - cur_d
                    jx, jy = dx / cur_d, dy / cur_d
                    ata[0][0] += w * jx * jx
                    ata[0][1] += w * jx * jy
                    ata[1][0] += w * jy * jx
                    ata[1][1] += w * jy * jy
                    atb[0] += w * jx * err
                    atb[1] += w * jy * err
                step = _solve_2x2(ata, atb)
                if step is None:
                    break
                x += max(-15.0, min(15.0, step[0]))
                y += max(-15.0, min(15.0, step[1]))

        z = existing.z if existing else hist[-1].pose_enu[2]
        lat, lon, _ = enu_to_latlon(x, y, z, ref_lat, ref_lon, ref_alt) if georef_enabled else (ref_lat, ref_lon, z)
        conf = min(0.99, round(0.25 + 0.12 * len(hist) + (0.15 if ray_pts else 0.0), 2))
        sigma = max(1.0, round(12.0 / math.sqrt(len(hist) + 1), 2))

        if commit_anchor:
            anc = WifiAnchor(
                bssid=key,
                ssid=hist[-1].ssid or (existing.ssid if existing else ""),
                lat=lat,
                lon=lon,
                z=z,
                tx_power_1m=tx,
                path_loss_exp=n_exp,
                sigma_m=sigma,
                channel=hist[-1].channel,
                enabled=True,
                source=f"auto_{method}",
                samples=len(hist),
                confidence=conf,
            )
            self.anchors[key] = anc
            self.save()

        return {
            "bssid": key,
            "ssid": hist[-1].ssid or (existing.ssid if existing else ""),
            "east_m": round(x, 2),
            "north_m": round(y, 2),
            "lat": round(lat, 7),
            "lon": round(lon, 7),
            "samples": len(hist),
            "confidence": conf,
            "method": method,
        }

    def match_fingerprint(self, rssi_vector: dict[str, float], visual_anchors: list[str] | None = None) -> dict | None:
        if not self.fingerprints or not rssi_vector:
            return None
        vis_set = set(visual_anchors or [])
        best_fp: FingerprintEntry | None = None
        best_score = float("inf")
        for fp in self.fingerprints:
            common = set(fp.rssi_vector.keys()) & set(rssi_vector.keys())
            if not common:
                continue
            rmse = math.sqrt(sum((fp.rssi_vector[k] - rssi_vector[k]) ** 2 for k in common) / len(common))
            vis_bonus = -4.0 * len(vis_set & set(fp.visual_anchors))
            score = rmse + vis_bonus
            if score < best_score:
                best_score = score
                best_fp = fp
        if not best_fp:
            return None
        return {
            "fp_id": best_fp.fp_id,
            "pose_enu": best_fp.pose_enu,
            "lat": best_fp.lat,
            "lon": best_fp.lon,
            "visual_anchors": best_fp.visual_anchors,
            "score": round(best_score, 3),
        }

    def export_esp32_s3_map(self, max_anchors: int = 64, max_fingerprints: int = 64) -> dict:
        """Compact embedded reference map for ESP32-S3 onboard flash/NVS/PSRAM navigation."""
        aps = [
            {
                "b": a.bssid,
                "s": a.ssid[:24],
                "lat": round(a.lat, 6),
                "lon": round(a.lon, 6),
                "z": round(a.z, 2),
                "tx": a.tx_power_1m,
                "n": a.path_loss_exp,
                "sig": a.sigma_m,
            }
            for a in list(self.anchors.values())[:max_anchors]
            if a.enabled
        ]
        fps = [
            {
                "id": f.fp_id,
                "enu": list(f.pose_enu),
                "vis": f.visual_anchors[:8],
                "rssi": f.rssi_vector,
            }
            for f in self.fingerprints[-max_fingerprints:]
        ]
        compact_json = json.dumps({"mode": self.flight_mode, "aps": aps, "fps": fps}, separators=(",", ":"))
        c_header = (
            "// Auto-generated ESP32-S3 embedded Wi-Fi SoOP reference map\n"
            "#pragma once\n"
            f'static const char* E88_SOOP_MAP_JSON = R"SOOP({compact_json})SOOP";\n'
        )
        return {
            "target": "ESP32-S3",
            "flight_mode": self.flight_mode,
            "anchors_count": len(aps),
            "fingerprints_count": len(fps),
            "bytes_json": len(compact_json.encode("utf-8")),
            "map_json": json.loads(compact_json),
            "c_header": c_header,
        }

    def process_scan(
        self,
        beacons: list[WifiBeacon],
        ref_lat: float,
        ref_lon: float,
        ref_alt: float = 0.0,
        initial_enu: tuple[float, float] = (0.0, 0.0),
        mode: SoopFlightMode | None = None,
        visual_anchor_ids: list[str] | None = None,
        yaw_deg: float = 0.0,
        georef_enabled: bool = True,
    ) -> dict:
        active_mode = mode or self.flight_mode
        matched: list[dict] = []
        ranges: list[RangeMeasurement] = []
        scan_summary: list[dict] = []
        rssi_vec: dict[str, float] = {}

        for b in beacons:
            key = self._norm_bssid(b.bssid)
            rssi_vec[key] = float(b.rssi_dbm)
            anc = self.anchors.get(key)
            tx = anc.tx_power_1m if anc else b.tx_power_1m
            n_exp = anc.path_loss_exp if anc else b.path_loss_exp
            dist_m = rssi_to_distance_m(b.rssi_dbm, tx, n_exp)
            entry = {
                "bssid": key,
                "ssid": b.ssid or (anc.ssid if anc else ""),
                "rssi_dbm": b.rssi_dbm,
                "channel": b.channel,
                "distance_m": dist_m,
                "is_anchor": bool(anc and anc.enabled),
            }
            scan_summary.append(entry)
            if anc and anc.enabled:
                ax, ay, az = latlon_to_enu(anc.lat, anc.lon, anc.z, ref_lat, ref_lon, ref_alt) if georef_enabled else (0.0, 0.0, anc.z)
                matched.append({
                    "bssid": key,
                    "ssid": anc.ssid or b.ssid,
                    "rssi_dbm": b.rssi_dbm,
                    "dist_m": dist_m,
                    "ax": ax,
                    "ay": ay,
                    "az": az,
                    "weight": 1.0 / max(0.25, anc.sigma_m ** 2),
                })
                ranges.append(RangeMeasurement(
                    anchor_id=f"WIFI-{key.replace(':', '')[-6:]}",
                    distance_m=dist_m,
                ))

        mapping_out = None
        if self.mapping_active:
            mapping_out = self.record_mapping_observations(
                beacons=beacons,
                pose_enu=(initial_enu[0], initial_enu[1], ref_alt),
                yaw_deg=yaw_deg,
                visual_anchor_ids=visual_anchor_ids or [],
                ref_lat=ref_lat,
                ref_lon=ref_lon,
                ref_alt=ref_alt,
                georef_enabled=georef_enabled,
            )

        self.last_scan = scan_summary
        solution = self._trilaterate_2d_weighted(matched, initial_enu) if len(matched) >= 3 else None
        if solution is None and len(matched) == 1:
            solution = {
                "east_m": round(matched[0]["ax"], 3),
                "north_m": round(matched[0]["ay"], 3),
                "residual_m": round(matched[0]["dist_m"], 3),
                "mode": "proximity_1ap",
                "anchors_used": 1,
            }
        elif solution is None and len(matched) == 2:
            wsum = sum(m["weight"] / max(0.5, m["dist_m"]) for m in matched)
            ex = sum(m["ax"] * (m["weight"] / max(0.5, m["dist_m"])) for m in matched) / max(1e-9, wsum)
            ny = sum(m["ay"] * (m["weight"] / max(0.5, m["dist_m"])) for m in matched) / max(1e-9, wsum)
            solution = {
                "east_m": round(ex, 3),
                "north_m": round(ny, 3),
                "residual_m": round(sum(m["dist_m"] for m in matched) / 2.0, 3),
                "mode": "centroid_2ap",
                "anchors_used": 2,
            }

        fp_match = self.match_fingerprint(rssi_vec, visual_anchor_ids)
        if active_mode == "SOOP_ONLY" and solution is None and fp_match:
            solution = {
                "east_m": fp_match["pose_enu"][0],
                "north_m": fp_match["pose_enu"][1],
                "residual_m": fp_match["score"],
                "mode": "soop_fingerprint_match",
                "anchors_used": len(matched),
            }

        if solution:
            solution["flight_mode"] = active_mode
        self.last_solution_enu = solution
        return {
            "flight_mode": active_mode,
            "scan": scan_summary,
            "matched_count": len(matched),
            "solution_enu": solution,
            "fingerprint_match": fp_match,
            "fingerprints_count": len(self.fingerprints),
            "mapping": mapping_out,
            "ranges": [r.model_dump(mode="json") for r in ranges],
        }

    def _trilaterate_2d_weighted(self, obs: list[dict], initial_enu: tuple[float, float]) -> dict | None:
        if len(obs) < 3:
            return None
        x, y = float(initial_enu[0]), float(initial_enu[1])
        for _ in range(15):
            ata = [[0.0, 0.0], [0.0, 0.0]]
            atb = [0.0, 0.0]
            for m in obs:
                dx = x - m["ax"]
                dy = y - m["ay"]
                d = math.hypot(dx, dy)
                if d < 1e-4:
                    continue
                err = m["dist_m"] - d
                w = m["weight"]
                jx, jy = dx / d, dy / d
                ata[0][0] += w * jx * jx
                ata[0][1] += w * jx * jy
                ata[1][0] += w * jy * jx
                ata[1][1] += w * jy * jy
                atb[0] += w * jx * err
                atb[1] += w * jy * err
            step = _solve_2x2(ata, atb)
            if step is None:
                return None
            x += step[0]
            y += step[1]
            if math.hypot(step[0], step[1]) < 1e-3:
                break
        res = math.sqrt(sum((math.hypot(x - m["ax"], y - m["ay"]) - m["dist_m"]) ** 2 for m in obs) / len(obs))
        return {
            "east_m": round(x, 3),
            "north_m": round(y, 3),
            "residual_m": round(res, 3),
            "mode": "wls_trilateration",
            "anchors_used": len(obs),
        }
