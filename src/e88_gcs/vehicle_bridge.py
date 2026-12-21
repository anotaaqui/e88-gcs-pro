from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from .anchors import AnchorManager
from .ekf import SensorFusionEKF
from .geo import latlon_to_enu
from .mapping import IncrementalMapper25D
from .mission import MissionPlanner
from .models import (
    Anchor,
    EkfConfigRequest,
    FlightMode,
    MotorTestRequest,
    Ps2MappingConfig,
    RangeMeasurement,
    RcSetpoint,
    StepScanConfig,
    TelemetryFrame,
    Waypoint,
)
from .scenes import SceneManager
from .slam import CloudPoint, PoseGraphSLAM


@dataclass
class VehicleState:
    connected: bool = False
    last_rx_monotonic: float = 0.0
    armed: bool = False
    mode: FlightMode = FlightMode.IDLE
    fw_version: str = "unknown"
    chip: str = "ESP32"
    ref_lat: float | None = None
    ref_lon: float | None = None
    ref_alt: float = 0.0
    active_scene: str | None = None
    last_gps: tuple[float, float, float] | None = None
    # Origem real da última posição publicada em "gps": gps|manual|scene_reloc|none.
    # Posição derivada do EKF (sem fix real) vai APENAS para estimated_gps — nunca
    # apresentada como GPS real.
    gps_source: str = "none"
    estimated_gps: tuple[float, float] | None = None
    last_rc: RcSetpoint = field(default_factory=RcSetpoint)
    last_step_scan: dict | None = None
    last_motor_test: dict | None = None
    diagnostics: dict[str, str] = field(default_factory=dict)


class VehicleController:
    def __init__(self, data_dir: Path = Path("data")) -> None:
        self.data_dir = data_dir
        self.state = VehicleState()
        self.ekf = SensorFusionEKF()
        self.anchors = AnchorManager(data_dir / "anchors.json")
        self.mapper = IncrementalMapper25D(resolution_m=0.5)
        self.mission = MissionPlanner()
        self.slam = PoseGraphSLAM()
        self.scenes = SceneManager(data_dir / "scenes")
        self.ps2_mapping = Ps2MappingConfig()
        # True quando EKF/SLAM/mapper mudaram desde a última persistência.
        self.dynamic_dirty = False


    def set_manual_origin(self, lat: float, lon: float, alt_m: float = 0.0, lock_gps: bool = True) -> dict:
        self.state.ref_lat = float(lat)
        self.state.ref_lon = float(lon)
        self.state.ref_alt = float(alt_m)
        if lock_gps:
            # Ponto fixado pelo operador: posição conhecida, HDOP não se aplica (0.0).
            self.state.last_gps = (float(lat), float(lon), 0.0)
            self.state.gps_source = "manual"
        self.state.estimated_gps = None
        self.ekf.set_position_enu(0.0, 0.0, float(alt_m), cov=0.5)
        self.dynamic_dirty = True
        return {
            "ref": {"lat": self.state.ref_lat, "lon": self.state.ref_lon, "alt": self.state.ref_alt},
            "gps_locked": lock_gps,
            "status": self.status_payload(),
        }


    def clear_manual_origin(self) -> dict:
        self.state.ref_lat = None
        self.state.ref_lon = None
        self.state.ref_alt = 0.0
        self.state.last_gps = None
        self.state.gps_source = "none"
        self.state.estimated_gps = None
        self.ekf.set_position_enu(0.0, 0.0, 0.0, cov=10.0)
        self.dynamic_dirty = True
        return {"cleared": True, "status": self.status_payload()}

    def is_link_stale(self, timeout_s: float = 1.5) -> bool:
        if not self.state.connected or self.state.last_rx_monotonic <= 0.0:
            return True
        return (time.monotonic() - self.state.last_rx_monotonic) > timeout_s

    def ingest_telemetry(self, frame: TelemetryFrame) -> dict:
        self.state.connected = True
        self.state.last_rx_monotonic = time.monotonic()
        self.state.armed = frame.armed
        self.state.mode = frame.mode
        self.state.fw_version = frame.fw_version
        self.state.chip = frame.chip

        imu = frame.imu
        self.ekf.predict_imu(
            imu.roll_deg, imu.pitch_deg, imu.yaw_deg,
            imu.gx_rad_s, imu.gy_rad_s, imu.gz_rad_s,
            imu.alt_m, frame.dt_s,
        )

        if frame.gps is not None:
            if self.state.ref_lat is None or self.state.ref_lon is None:
                self.state.ref_lat = frame.gps.lat
                self.state.ref_lon = frame.gps.lon
                self.state.ref_alt = imu.alt_m
            east, north, _ = latlon_to_enu(
                frame.gps.lat, frame.gps.lon, imu.alt_m,
                self.state.ref_lat, self.state.ref_lon, self.state.ref_alt,
            )
            self.ekf.update_gps_enu(east, north, frame.gps.hdop)
            self.state.last_gps = (frame.gps.lat, frame.gps.lon, frame.gps.hdop)
            self.state.gps_source = "gps"
            self.state.estimated_gps = None
            self.mission.advance_if_reached(frame.gps.lat, frame.gps.lon)

        if frame.flow.quality > 0.0:
            self.ekf.update_flow(frame.flow.vx_m_s, frame.flow.vy_m_s, frame.flow.quality)

        if frame.ranges and self.state.ref_lat is not None and self.state.ref_lon is not None:
            for r in frame.ranges:
                anc = self.anchors.anchors.get(r.anchor_id)
                if anc is None:
                    continue
                anc_enu = latlon_to_enu(
                    anc.lat, anc.lon, anc.z,
                    self.state.ref_lat, self.state.ref_lon, self.state.ref_alt,
                )
                self.ekf.update_anchor_range(r.distance_m, anc_enu, anc.sigma)

        snap = self.ekf.snapshot()
        ox, oy, oz = float(snap["east_m"]), float(snap["north_m"]), float(snap["alt_m"])
        yaw = float(snap["yaw_deg"])
        anc_ids = [r.anchor_id for r in frame.ranges]
        n_kf_before = len(self.slam.keyframes)
        kf, _ = self.slam.add_keyframe(ox, oy, oz, yaw, anchor_ids=anc_ids)
        if len(self.slam.keyframes) != n_kf_before:
            self.dynamic_dirty = True
        if frame.lidar2d:
            self.mapper.ingest_points(frame.lidar2d, origin_x=ox, origin_y=oy, yaw_deg=yaw)
            # Mesma rotação por yaw aplicada ao mapper (mapping.py): ponto do sensor
            # (x=frente, y=esquerda) -> ENU. Sem isso a nuvem girava errada com yaw != 0.
            import math as _math
            _cy, _sy = _math.cos(_math.radians(yaw)), _math.sin(_math.radians(yaw))
            pts = [
                CloudPoint(
                    x=ox + pt.x * _cy - pt.y * _sy,
                    y=oy + pt.x * _sy + pt.y * _cy,
                    z=oz + pt.z,
                    conf=max(0.2, frame.flow.quality or 1.0),
                    kf_id=kf.kf_id,
                )
                for pt in frame.lidar2d
            ]
            self.slam.ingest_cloud_points(pts)
            self.dynamic_dirty = True

        if frame.gps is None and self.state.ref_lat is not None and self.state.ref_lon is not None:
            from .geo import enu_to_latlon
            snap = self.ekf.snapshot()
            lat, lon, _ = enu_to_latlon(
                float(snap["east_m"]),
                float(snap["north_m"]),
                float(snap["alt_m"]),
                self.state.ref_lat,
                self.state.ref_lon,
                self.state.ref_alt,
            )
            # Sem GPS real: posição derivada do EKF vai para estimated_gps e é
            # publicada como estimativa — JAMAIS como fix de GPS (antes virava
            # last_gps com hdop inventado de 0.5).
            self.state.estimated_gps = (lat, lon)
        return self.status_payload()

    def trigger_step_scan(self, cfg: StepScanConfig) -> dict:
        steps = max(1, round(360.0 / cfg.step_deg))
        record = {
            "step_deg": cfg.step_deg,
            "steps": steps,
            "dwell_ms": cfg.dwell_ms,
            "capture_scan": cfg.capture_scan,
            "ts": time.time(),
        }
        self.state.last_step_scan = record
        return {"accepted": True, **record}

    def save_current_scene(self, name: str) -> dict:
        ref = (
            {"lat": self.state.ref_lat, "lon": self.state.ref_lon, "alt": self.state.ref_alt}
            if self.state.ref_lat is not None and self.state.ref_lon is not None
            else None
        )
        res = self.scenes.save_scene(
            name=name,
            ref=ref,
            anchors=list(self.anchors.anchors.values()),
            cells=self.mapper.export_cells(min_hits=1),
            waypoints=self.mission.waypoints,
        )
        self.state.active_scene = name
        return res

    def load_and_localize_scene(self, name: str, ranges: list[RangeMeasurement] | None = None) -> dict | None:
        scene = self.scenes.load_scene(name)
        if scene is None:
            return None
        self.state.active_scene = name
        loaded_anchors = [Anchor(**a) for a in scene.get("anchors", [])]
        self.anchors.upsert_many(loaded_anchors)
        self.mapper.import_cells(scene.get("cells", []))
        self.mission.set_waypoints([Waypoint(**w) for w in scene.get("waypoints", [])])

        ref = scene.get("ref")
        if ref:
            self.state.ref_lat = float(ref["lat"])
            self.state.ref_lon = float(ref["lon"])
            self.state.ref_alt = float(ref.get("alt", 0.0))

        reloc = None
        if ranges:
            reloc = self.scenes.localize_from_anchors(scene, ranges, alt_m=float(self.ekf.snapshot()["alt_m"]))
            if reloc:
                enu = reloc["enu"]
                self.ekf.set_position_enu(enu["east_m"], enu["north_m"], enu["up_m"], cov=1.0)
                gps = reloc["gps"]
                self.state.last_gps = (float(gps["lat"]), float(gps["lon"]), 0.8)
                self.state.gps_source = "scene_reloc"
                self.state.estimated_gps = None
                self.dynamic_dirty = True

        return {"scene": name, "relocalization": reloc, "status": self.status_payload()}

    def set_arm(self, armed: bool) -> dict:
        if not armed:
            self.state.last_rc = RcSetpoint()
            self.state.last_motor_test = None
        self.state.armed = armed
        return {"armed": self.state.armed}

    def set_mode(self, mode: FlightMode) -> dict:
        if mode != FlightMode.FREE:
            self.state.last_rc = RcSetpoint()
        if mode != FlightMode.ROUTE:
            self.mission.stop()
        self.state.mode = mode
        return {"mode": self.state.mode.value}

    def set_rc(self, rc: RcSetpoint) -> dict:
        if not self.state.armed or self.state.mode != FlightMode.FREE:
            self.state.last_rc = RcSetpoint()
            return {"accepted": False, "reason": "requires_armed_free_mode"}
        self.state.last_rc = rc
        return {"accepted": True, "rc": rc.model_dump()}

    def test_motor(self, req: MotorTestRequest) -> dict:
        if self.state.armed:
            return {"accepted": False, "reason": "disarm_before_bench_motor_test"}
        record = {"channel": req.channel, "duty": req.duty, "duration_s": req.duration_s, "ts": time.time()}
        self.state.last_motor_test = record
        return {"accepted": True, **record}

    def stop_all_motors(self) -> dict:
        self.state.last_rc = RcSetpoint()
        self.state.last_motor_test = None
        return {"motors": "stopped"}

    def run_diagnostic(self, name: str) -> dict:
        self.state.diagnostics[name] = f"queued:{name}"
        return {"diagnostic": name, "status": self.state.diagnostics[name]}

    def configure_ekf(self, cfg: EkfConfigRequest) -> dict:
        self.ekf.configure(cfg.r_flow, cfg.r_anc, cfg.r_gps)
        return {"r_flow": self.ekf.r_flow, "r_anc": self.ekf.r_anc, "r_gps": self.ekf.r_gps}

    def status_payload(self) -> dict:
        return {
            "connected": self.state.connected,
            "stale": self.is_link_stale(),
            "armed": self.state.armed,
            "mode": self.state.mode.value,
            "active_scene": self.state.active_scene,
            "fw_version": self.state.fw_version,
            "chip": self.state.chip,
            "ekf": self.ekf.snapshot(),
            "gps": (
                {"lat": self.state.last_gps[0], "lon": self.state.last_gps[1], "hdop": self.state.last_gps[2]}
                if self.state.last_gps else None
            ),
            "gps_source": self.state.gps_source,
            "estimated_latlon": (
                {"lat": self.state.estimated_gps[0], "lon": self.state.estimated_gps[1]}
                if self.state.estimated_gps else None
            ),
            "ref": (
                {"lat": self.state.ref_lat, "lon": self.state.ref_lon, "alt_m": self.state.ref_alt}
                if self.state.ref_lat is not None and self.state.ref_lon is not None else None
            ),
            "mission": self.mission.summary(),
            "anchors_count": len(self.anchors.anchors),
            "map_cells": len(self.mapper.grid),
            "slam": self.slam.summary(),
            "ps2_mapping": self.ps2_mapping.model_dump(),
            "last_step_scan": self.state.last_step_scan,
            "diagnostics": dict(self.state.diagnostics),
        }

    # -- Persistência do estado dinâmico (EKF + grafo SLAM + mapper) -----------
    # A gravação em si é do servidor (SQLite); aqui só serializa/restaura em memória.
    def dynamic_state_dict(self) -> dict:
        return {
            "ekf": self.ekf.state_dict(),
            "slam": self.slam.serialize(),
            "mapper_cells": self.mapper.export_cells(min_hits=1),
        }

    def restore_dynamic_state(self, data: dict) -> bool:
        ok = False
        try:
            if isinstance(data.get("ekf"), dict):
                ok = self.ekf.restore_state(data["ekf"]) or ok
            if isinstance(data.get("slam"), dict):
                ok = self.slam.restore(data["slam"]) or ok
            cells = data.get("mapper_cells")
            if isinstance(cells, list) and cells:
                self.mapper.import_cells(cells)
                ok = True
        except Exception:
            return ok
        self.dynamic_dirty = False
        return ok
