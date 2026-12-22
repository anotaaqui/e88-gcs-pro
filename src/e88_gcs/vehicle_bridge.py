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
    recognition: dict | None = None
    last_recognition: dict | None = None
    hold: dict | None = None
    last_hold: dict | None = None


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
        # Kalman de sensores sempre ativo; RSSI Wi-Fi (âncoras/fingerprint) é opcional na navegação.
        self.nav_wifi_enabled = True
        # Reconhecimento visual de localidade (CNN, cosseno de embeddings) como fonte opcional no Kalman.
        self.nav_visual_enabled = True
        # Sessão de mapeamento/referência/geolocalização: só nela fluxo óptico e SLAM visual alimentam mapa.
        self.mapping_active = False
        # Escala da entrada do fluxo óptico (reduz o frame p/ performance do processador).
        self.flow_input_scale = 1.0
        # Fluxo óptico opcional: desligado, mapeamento roda só com SLAM de sensores (acc, giroscópio, bússola...).
        self.optical_flow_enabled = True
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

        # Fluxo óptico opcional: só no mapeamento e apenas se habilitado.
        # Desligado, o mapeamento roda só com SLAM de sensores do ESP32-S3 (acc, giroscópio, bússola, barômetro).
        # Não há lidar no ESP32-S3: os pontos 2D de obstáculo vêm dos recursos dele (campo legado lidar2d).
        if frame.flow.quality > 0.0 and self.mapping_active and self.optical_flow_enabled:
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

        # SLAM visual / nuvem 3D: construído apenas na sessão de mapeamento (cenário/referência/geolocalização).
        if self.mapping_active:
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
                        conf=max(0.2, (frame.flow.quality if self.optical_flow_enabled else 1.0) or 1.0),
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

    def set_nav_wifi(self, enabled: bool) -> dict:
        """Liga/desliga o Kalman de RSSI/âncoras Wi-Fi na navegação (sensores ficam sempre ativos)."""
        self.nav_wifi_enabled = bool(enabled)
        return {"wifi_reference": self.nav_wifi_enabled, "sensor_kalman": True}

    def set_nav_visual(self, enabled: bool) -> dict:
        """Liga/desliga o reconhecimento visual de localidade (CNN/cosseno) como fonte do Kalman."""
        self.nav_visual_enabled = bool(enabled)
        return {"visual_reference": self.nav_visual_enabled, "sensor_kalman": True}

    def set_mapping_active(self, active: bool) -> dict:
        """Sessão de mapeAMENTO: fluxo óptico + SLAM visual (nuvem/faces) + georreferência.
        Fora dela (navegação), só Kalman de sensores + Wi-Fi opcional."""
        self.mapping_active = bool(active)
        return {"mapping_active": self.mapping_active}

    def set_flow_config(self, input_scale: float | None = None, optical_flow_enabled: bool | None = None) -> dict:
        """Escala da entrada do fluxo óptico (0.1..1.0) e fluxo óptico opcional no mapeamento."""
        if input_scale is not None:
            self.flow_input_scale = round(max(0.1, min(1.0, float(input_scale))), 3)
        if optical_flow_enabled is not None:
            self.optical_flow_enabled = bool(optical_flow_enabled)
        return {
            "flow_input_scale": self.flow_input_scale,
            "flow_input_percent": int(round(self.flow_input_scale * 100)),
            "optical_flow_enabled": self.optical_flow_enabled,
            "mapping_slam_mode": "sensores+fluxo_optico" if self.optical_flow_enabled else "somente_sensores",
        }

    def start_recognition(self, cfg: StepScanConfig) -> dict:
        """Reconhecimento: varredura em graus + sensores + fingerprint Wi-Fi para localizar em cena conhecida."""
        steps = max(1, round(360.0 / cfg.step_deg))
        rec = {
            "active": True,
            "step_deg": cfg.step_deg,
            "steps_total": steps,
            "steps_done": 0,
            "dwell_ms": cfg.dwell_ms,
            "started_at": time.time(),
            "scene": None,
            "best": None,
            "last_match": None,
            "sensor_pose": None,
            "fused_pose": None,
            "candidates": [],
        }
        self.state.recognition = rec
        return rec

    def stop_recognition(self) -> dict:
        rec = self.state.recognition
        if rec is not None:
            rec["active"] = False
            rec["finished_at"] = time.time()
            self.state.last_recognition = dict(rec)
            self.state.recognition = dict(rec)
        return self.state.last_recognition or {}

    def start_hold_map(self, cfg: StepScanConfig) -> dict:
        """Hold para mapear e encontrar âncoras: paira, gira em graus, grava fingerprint Wi-Fi e estima APs."""
        snap = self.ekf.snapshot()
        steps = max(1, round(360.0 / cfg.step_deg))
        hold = {
            "active": True,
            "step_deg": cfg.step_deg,
            "steps_total": steps,
            "steps_done": 0,
            "dwell_ms": cfg.dwell_ms,
            "started_at": time.time(),
            "pose": {"east_m": snap["east_m"], "north_m": snap["north_m"], "alt_m": snap["alt_m"]},
            "anchors_found": [],
            "fingerprints_recorded": 0,
        }
        self.state.hold = hold
        return hold

    def stop_hold_map(self) -> dict:
        hold = self.state.hold
        if hold is not None:
            hold["active"] = False
            hold["finished_at"] = time.time()
            self.state.last_hold = dict(hold)
            self.state.hold = dict(hold)
        return self.state.last_hold or {}

    def note_recognition_scan(self, rssi_vector: dict[str, float], match: dict | None,
                              visual_match: dict | None = None) -> dict | None:
        """Avança o reconhecimento a cada varredura: sensores (EKF) + fingerprint Wi-Fi + CNN visual."""
        rec = self.state.recognition
        if not rec or not rec.get("active"):
            return None
        snap = self.ekf.snapshot()
        rec["steps_done"] = min(int(rec.get("steps_total", 1)), int(rec.get("steps_done", 0)) + 1)
        rec["sensor_pose"] = {"east_m": snap["east_m"], "north_m": snap["north_m"],
                              "alt_m": snap["alt_m"], "yaw_deg": snap["yaw_deg"]}
        fused_now = None
        if match:
            rec["last_match"] = match
            cands = rec.setdefault("candidates", [])
            cands.append({"scene": match.get("scene"), "score": match.get("score"),
                          "rssi_rmse_db": match.get("rssi_rmse_db"), "common_aps": match.get("common_aps")})
            if len(cands) > 40:
                del cands[:-40]
            best = rec.get("best")
            if best is None or float(match.get("score", 0)) < float(best.get("score", 0)):
                rec["best"] = match
                rec["scene"] = match.get("scene")
            # Kalman de RSSI Wi-Fi opcional: só funde posição quando o operador habilitou.
            pe = match.get("pose_enu")
            if self.nav_wifi_enabled and pe and len(pe) >= 2:
                w = 0.6
                fe = w * float(pe[0]) + (1.0 - w) * float(snap["east_m"])
                fn = w * float(pe[1]) + (1.0 - w) * float(snap["north_m"])
                fu = float(pe[2]) if len(pe) > 2 else float(snap["alt_m"])
                cov = max(1.0, abs(float(match.get("score", 2.0))))
                self.ekf.set_position_enu(fe, fn, fu, cov=cov)
                fused_now = {"east_m": round(fe, 3), "north_m": round(fn, 3), "up_m": round(fu, 3), "cov": round(cov, 2), "source": "wifi_fingerprint"}
                rec["fused_pose"] = fused_now
            self.dynamic_dirty = True
        if visual_match:
            rec["visual_match"] = {
                "matched": visual_match.get("matched"), "scene": visual_match.get("scene"),
                "similarity": visual_match.get("similarity"), "pose_enu": visual_match.get("pose_enu"),
                "embedder": visual_match.get("embedder"),
            }
            # Reconhecimento visual (CNN, cosseno de embeddings) opcional no Kalman.
            vp = visual_match.get("pose_enu")
            if self.nav_visual_enabled and visual_match.get("matched") and vp and len(vp) >= 2:
                snap2 = self.ekf.snapshot()
                sim = max(0.05, min(1.0, float(visual_match.get("similarity", 0.5))))
                wv = 0.55 * sim + 0.2  # similaridade alta pesa mais
                wv = max(0.2, min(0.75, wv))
                fe = wv * float(vp[0]) + (1.0 - wv) * float(snap2["east_m"])
                fn = wv * float(vp[1]) + (1.0 - wv) * float(snap2["north_m"])
                fu = float(vp[2]) if len(vp) > 2 else float(snap2["alt_m"])
                cov = max(0.8, (1.0 - sim) * 6.0 + 1.0)
                self.ekf.set_position_enu(fe, fn, fu, cov=cov)
                fused_now = {"east_m": round(fe, 3), "north_m": round(fn, 3), "up_m": round(fu, 3),
                             "cov": round(cov, 2), "source": "visual_place_cnn"}
                rec["fused_pose"] = fused_now
                if not rec.get("scene") and visual_match.get("scene"):
                    rec["scene"] = visual_match.get("scene")
                self.dynamic_dirty = True
        if rec["steps_done"] >= rec.get("steps_total", 1):
            rec["active"] = False
            rec["finished_at"] = time.time()
            self.state.last_recognition = dict(rec)
        return {"steps_done": rec["steps_done"], "steps_total": rec.get("steps_total"),
                "scene": rec.get("scene"), "match": match, "visual_match": rec.get("visual_match"),
                "fused_pose": rec.get("fused_pose") or fused_now,
                "sensor_pose": rec.get("sensor_pose"), "active": rec.get("active")}

    def note_hold_scan(self, mapping: dict | None) -> dict | None:
        """Avança o hold: cada varredura grava fingerprint Wi-Fi e tenta achar/estimar âncoras (APs)."""
        hold = self.state.hold
        if not hold or not hold.get("active"):
            return None
        snap = self.ekf.snapshot()
        hold["steps_done"] = min(int(hold.get("steps_total", 1)), int(hold.get("steps_done", 0)) + 1)
        hold["pose"] = {"east_m": snap["east_m"], "north_m": snap["north_m"], "alt_m": snap["alt_m"]}
        if mapping:
            hold["fingerprints_recorded"] = int(hold.get("fingerprints_recorded", 0)) + 1
            found = hold.setdefault("anchors_found", [])
            by_bssid = {str(a.get("bssid")): a for a in found}
            for est in mapping.get("estimated_bssids", []) or []:
                bssid = str(est.get("bssid"))
                prev = by_bssid.get(bssid)
                if prev is None:
                    look = dict(est)
                    look["first_step"] = hold["steps_done"]
                    found.append(look)
                    by_bssid[bssid] = look
                else:
                    prev.update({k: v for k, v in est.items() if k != "samples"})
                    prev["samples"] = est.get("samples", prev.get("samples"))
        if hold["steps_done"] >= hold.get("steps_total", 1):
            hold["active"] = False
            hold["finished_at"] = time.time()
            self.state.last_hold = dict(hold)
        return {"steps_done": hold["steps_done"], "steps_total": hold.get("steps_total"),
                "fingerprints_recorded": hold.get("fingerprints_recorded"),
                "anchors_found": hold.get("anchors_found", []), "active": hold.get("active")}

    def save_current_scene(self, name: str, fingerprints: list[dict] | None = None) -> dict:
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
            fingerprints=fingerprints,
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
        if mode not in (FlightMode.FREE, FlightMode.IDLE, FlightMode.HOVER):
            self.state.last_rc = RcSetpoint()
        if mode != FlightMode.ROUTE:
            self.mission.stop()
        self.state.mode = mode
        return {"mode": self.state.mode.value}

    def set_rc(self, rc: RcSetpoint) -> dict:
        # Manual aceito armado em IDLE/FREE/HOVER (o painel manda IDLE em "Livre" e o
        # default do estado e IDLE; exigir FREE rejeitava o RC antes de decolar).
        # RC aceito em IDLE/FREE/HOVER mesmo desarmado: igual ao controle fisico, os
        # sticks sao sempre enviados; quem trava/libera motor e o unlock no drone.
        if self.state.mode not in (FlightMode.FREE, FlightMode.IDLE, FlightMode.HOVER):
            self.state.last_rc = RcSetpoint()
            return {"accepted": False, "reason": "rc_only_in_manual_modes"}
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
            # Navegação: Kalman de sensores sempre; RSSI/âncoras Wi-Fi é opcional. SLAM = só mapeamento 3D.
            "nav": {
                "sensor_kalman": True,
                "wifi_reference": bool(self.nav_wifi_enabled),
                "visual_reference": bool(self.nav_visual_enabled),
                "sources": (["sensores"]
                            + (["wifi_ancoras_rssi"] if self.nav_wifi_enabled else [])
                            + (["visual_cnn_localidade"] if self.nav_visual_enabled else [])),
                "visual_slam_navigation": False,
                "optical_flow_navigation": False,
                "mapping_session": bool(self.mapping_active),
                "slam_usage": "mapeamento_referencia_geolocalizacao",
                "flow_usage": "mapeamento_referencia_geolocalizacao",
            },
            "recognition": self.state.recognition,
            "last_recognition": self.state.last_recognition,
            "hold": self.state.hold,
            "last_hold": self.state.last_hold,
            "vision": {
                "flow_input_scale": self.flow_input_scale,
                "flow_input_percent": int(round(self.flow_input_scale * 100)),
                "optical_flow_enabled": bool(self.optical_flow_enabled),
                "mapping_slam_mode": ("sensores+fluxo_optico" if self.optical_flow_enabled else "somente_sensores"),
            },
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
        # Cada secao isolada: a falha de uma (ex.: EKF) nao pode impedir o restore da nuvem/SLAM.
        try:
            if isinstance(data.get("ekf"), dict):
                ok = self.ekf.restore_state(data["ekf"]) or ok
        except Exception:
            pass
        try:
            if isinstance(data.get("slam"), dict):
                ok = self.slam.restore(data["slam"]) or ok
        except Exception:
            pass
        try:
            cells = data.get("mapper_cells")
            if isinstance(cells, list) and cells:
                self.mapper.import_cells(cells)
                ok = True
        except Exception:
            pass
        self.dynamic_dirty = False
        return ok
