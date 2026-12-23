from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Any
from .models import (
    Anchor,
    EkfConfigRequest,
    FlightMode,
    FlowConfigRequest,
    MotorTestRequest,
    Ps2MappingConfig,
    RangeMeasurement,
    RcSetpoint,
    StepScanConfig,
    TelemetryFrame,
    Waypoint,
)
from .udp_bridge import DroneUdpReceiver
from .topology import TopologyBridgeManager
from .c3_serial import Esp32C3SerialBridge
from .vehicle_bridge import VehicleController
from .db import GcsDatabase
from .video_source import VideoSourceManager
from .wifi_soop import FingerprintEntry, WifiAnchor, WifiBeacon, WifiSoopManager
from .place_recognition import PlaceGallery
from .depth_sources import DenseSurfaceBuilder, DepthPipeline, prune_interior_points
from .yoloe_anchors import YoloeAnchorFinder
from .follow_tracker import FollowTracker
from .e88_native import E88NativeLink, PROFILE_SPECS as E88_NATIVE_PROFILES
from .pair_depth import (
    PairStereoMatcher,
    calibrate_mono_scale,
    disparity_to_points,
    estimate_baseline,
    image_motion_check,
    warp_second_to_first,
)
from .capture_model import CaptureModelPipeline

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_HTML = BASE_DIR / "web" / "e88_gcs_pro.html"
# E88_GCS_DATA_DIR permite rodar com dados isolados (testes/outra instalação).
DATA_DIR = Path(os.environ.get("E88_GCS_DATA_DIR", str(BASE_DIR / "data")))
OTA_DIR = DATA_DIR / "ota"

app = FastAPI(title="E88 GCS Pro Backend", version="0.9.28")

# Token opcional de LAN: se E88_GCS_TOKEN estiver definido, mutações exigem
# header X-GCS-Token. Sem a variável, comportamento atual (LAN confiável).
_GCS_TOKEN = os.environ.get("E88_GCS_TOKEN", "").strip()

@app.middleware("http")
async def _gcs_token_guard(request: Request, call_next):
    if _GCS_TOKEN and request.method in ("POST", "PUT", "DELETE", "PATCH"):
        if request.headers.get("x-gcs-token", "") != _GCS_TOKEN:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Token GCS inválido/ausente (header X-GCS-Token)"}, status_code=401)
    return await call_next(request)
controller = VehicleController(data_dir=DATA_DIR)
db = GcsDatabase(DATA_DIR / "e88_gcs.db")
wifi_soop = WifiSoopManager(storage_path=DATA_DIR / "wifi_anchors.json")
# Reconhecimento de localidade por CNN leve: galeria persistida de embeddings (cosseno, nunca imagem raw).
place_gallery = PlaceGallery(DATA_DIR / "place_gallery")
# Profundidade da câmera (ORB / binocular / image-to-depth ONNX) -> nuvem/faces do mapa 3D.
depth_pipeline = DepthPipeline()
# Malha densa triangulada da grade de profundidade (faces texturizadas) acumulada no mapeamento.
dense_surface = DenseSurfaceBuilder(voxel_m=0.01)
# Captura em par (pseudo-estéreo): disparidade nrs-edge ONNX (compacto, Apache-2.0) com fallback SGBM.
pair_matcher = PairStereoMatcher()
# Sessão de mapeamento por passo em par: captura1 -> move direita -> captura2 -> gira.
pair_session: dict[str, Any] = {
    "active": False, "step_deg": 45.0, "steps_total": 8, "steps_done": 0,
    "move_right_m": 0.12, "settle_ms": 350, "dwell_ms": 350,
    "last_step": None, "last_error": None, "started_at": None, "finished_at": None,
}
_pair_task: asyncio.Task | None = None
# Captura -> processa -> modela MONOCULAR ancorado (voo livre, 1 botao): coleta
# frames+pose EKF, seleciona nitidos/sem duplicar, profundidade monocular por
# keyframe e correcao da nuvem/pose ancorando pela similaridade ORB com os
# vizinhos (triangulacao multi-vista). Sem par pseudo-estereo.
capture_model = CaptureModelPipeline(
    mono_points=lambda img, pose: _mono_points_for_capture(img, pose),
    ingest_points=lambda img, pose, pts, meta: _capture_ingest(img, pose, pts, meta),
    fov_deg=70.0,
)
_capture_task: asyncio.Task | None = None


def _current_mesh_rev() -> int:
    return dense_surface.rev if dense_surface.has_faces() else controller.slam._mesh_rev


def _dense_mesh_path() -> Path:
    return Path(DATA_DIR) / "dense_mesh.json.gz"


_last_dense_persist = 0.0


def _persist_dense_mesh(force: bool = False) -> None:
    """Salva a malha densa (gz) p/ sobreviver ao restart; throttle de 5 s salvo force."""
    global _last_dense_persist
    import gzip as _gzip
    import time as _time
    now = _time.monotonic()
    if not force and now - _last_dense_persist < 5.0:
        return
    try:
        data = dense_surface.serialize_state()
        path = _dense_mesh_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with _gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        tmp.replace(path)
        _last_dense_persist = now
    except Exception:
        pass


def _restore_dense_mesh() -> bool:
    """Restaura a malha densa salva (faces voltam apos restart, sem remapear)."""
    import gzip as _gzip
    path = _dense_mesh_path()
    if not path.is_file():
        return False
    try:
        with _gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        return bool(dense_surface.restore_state(data))
    except Exception:
        return False
# YOLOE-26n-seg na imagem -> âncoras visuais com volumetria (bbox 2D <-> caixa 3D).
yoloe_finder = YoloeAnchorFinder()


def _sync_yoloe_camera_cfg() -> None:
    """Mantem no YOLOE o FOV e o angulo da camera configurados no depth_pipeline."""
    try:
        c = depth_pipeline.config
        yoloe_finder.configure({
            "fov_deg": c.get("fov_deg", 70.0),
            "camera_pitch_deg": c.get("camera_pitch_deg", 0.0),
            "camera_roll_deg": c.get("camera_roll_deg", 0.0),
            "camera_yaw_deg": c.get("camera_yaw_deg", 0.0),
        })
    except Exception:
        pass
# Follow: clique na câmera trava o objeto; LK+Kalman na base segue; pacote ENU/template vai p/ o ESP32-S3 seguir autônomo.
follow_tracker = FollowTracker()
_follow_control_enabled: bool = False
_follow_last_frame_ts: float = 0.0
_follow_frame_idx: int = 0
_follow_last_yolo_s: float = 0.0
_follow_last_cmd: dict = {}
_follow_last_cmd_s: float = 0.0
# Snap YOLOE assíncrono do lock: o clique trava na hora (caixa por ponto); o modelo refina depois.
_follow_snap_req: dict | None = None
_follow_snap_busy: bool = False
_follow_snap_state: str = "off"
# YOLOE sempre ativo: ultima deteccao ao vivo (caixas clicaveis no frontend) + pacing adaptativo.
_yolo_live_dets: list[dict] = []
_yolo_live_ts: float = 0.0
_yolo_live_frame_ts: float = 0.0
_yolo_live_ms: float = 0.0
_yolo_live_size: list[int] | None = None
_yolo_live_next_ts: float = 0.0
_last_depth_frame_ts: float = 0.0
topology = TopologyBridgeManager()

_c3_bridge_status: dict[str, Any] = {}
_c3_bridge_wifi: list[dict[str, Any]] = []
_c3_manual_disconnect: bool = False
_c3_probe: dict[str, Any] = {"active": False, "done": False, "started_ts": 0.0, "host": None,
                            "results": {}, "error": None, "total_ms": None}


def _on_c3_serial_packet(pkt: dict[str, Any]) -> None:
    global _c3_bridge_status, _c3_bridge_wifi
    norm = topology.ingest_c3_uplink(pkt)
    typ = norm.get("type")
    payload = norm.get("payload") or {}
    topology.mark_link("base_to_c3", True, f"serial_rx:{typ}")
    if typ == "net_probe" and isinstance(payload, dict):
        ev = str(payload.get("event") or "")
        if ev == "start":
            _c3_probe.update({"active": True, "done": False, "started_ts": time.time(),
                              "host": payload.get("host"), "results": {}, "error": None, "total_ms": None})
        elif ev == "port":
            try:
                _c3_probe["results"][str(payload.get("port"))] = {
                    "port": payload.get("port"), "open": bool(payload.get("open")),
                    "ms": payload.get("ms"), "detail": str(payload.get("detail") or "")[:400],
                    "ts": time.time(),
                }
            except Exception:
                pass
        elif ev == "done":
            _c3_probe.update({"active": False, "done": True, "error": payload.get("error"),
                              "total_ms": payload.get("ms")})
    elif typ == "bridge_wifi_list" and isinstance(payload, dict):
        _c3_bridge_wifi = list(payload.get("networks") or [])
    elif typ == "bridge_status" and isinstance(payload, dict):
        _c3_bridge_status = dict(payload)
        topology.mark_link("base_to_c3", True, f"bridge:{payload.get('mode','?')}:{payload.get('state','?')}")
    elif typ == "udp_rx" and isinstance(payload, dict):
        # Resposta/telemetria do drone vinda pelo bridge C3 (transporte opcional "c3").
        try:
            raw = bytes.fromhex(str(payload.get("hex") or ""))
            if raw:
                e88_native.feed_udp_rx(raw, str(payload.get("from") or "c3_bridge"))
        except Exception:
            pass
    elif typ == "video_rx" and isinstance(payload, dict):
        # Video/fluxo do drone pelo bridge C3: reaproveita o parser da base (JPEG cru,
        # E88F fragmentado ou telemetria JSON) exatamente como se tivesse chegado por UDP.
        try:
            raw = bytes.fromhex(str(payload.get("hex") or ""))
            if raw:
                fr = str(payload.get("from") or "192.168.4.1:0")
                host, _, port_s = fr.partition(":")
                addr2 = (host or "192.168.4.1", int(port_s) if port_s.isdigit() else 0)
                udp_receiver.handle_datagram(raw, addr2)
                topology.mark_link("e88_to_base_video", True, f"c3_bridge bytes={len(raw)}")
        except Exception:
            pass
    elif typ == "telemetry" and isinstance(payload, dict):
        # Telemetria vinda do S3 (ou sintetica de bancada do C3) via USB/NDJSON:
        # alimenta o mesmo controller/EKF que a telemetria UDP.
        try:
            frame = TelemetryFrame(**payload)
            controller.ingest_telemetry(frame)
            topology.mark_link("c3_to_s3", True, f"telemetry_usb {frame.chip} {frame.fw_version}")
            controller.dynamic_dirty = True
            if _main_loop is not None and not _main_loop.is_closed():
                asyncio.run_coroutine_threadsafe(
                    _broadcast_json({"type": "status", "source": "c3_serial",
                                     "status": controller.status_payload()}),
                    _main_loop,
                )
        except Exception:
            pass
    elif typ == "wifi_scan":
        beacons = (payload.get("beacons") or [])
        pos = (payload.get("pos") or {})
        if beacons:
            wifi_soop.ingest_scan(
                beacons,
                pos_xyz=(
                    float(pos.get("x", 0.0)),
                    float(pos.get("y", 0.0)),
                    float(pos.get("z", 0.0)),
                ),
                source="esp32_s3_drone",
            )

c3_serial = Esp32C3SerialBridge(on_packet=_on_c3_serial_packet)
# Link UDP nativo E88 (frames binarios legacy9/gl21/wifi8): desligado ate o operador
# selecionar o perfil confirmado e habilitar (allow_flight_commands explicito).
e88_native = E88NativeLink()
# Transporte opcional "c3": frames nativos saem pelo USB do ESP32-C3 bridge (udp_tx).
e88_native.set_tx_callback(lambda payload, _port: c3_serial.send_packet({"type": "udp_tx", "hex": payload.hex()}))

# Hydrate state from SQLite on startup
for _w in db.list_wifi_anchors():
    wifi_soop.anchors[_w["bssid"]] = WifiAnchor(**_w)
_saved_ps2 = db.get_kv("ps2_mapping")
if isinstance(_saved_ps2, dict):
    try:
        controller.ps2_mapping = Ps2MappingConfig(**_saved_ps2)
    except Exception:
        pass
_saved_trim = db.get_kv("trim")
if isinstance(_saved_trim, dict):
    controller.trim = _saved_trim
    e88_native.set_trim(_saved_trim)
_saved_mode = db.get_kv("soop_flight_mode")
if _saved_mode in ("BASE_FUSION", "ESP32_SOOP_IMU", "SOOP_ONLY"):
    wifi_soop.flight_mode = _saved_mode  # type: ignore[assignment]
_saved_nav = db.get_kv("nav_config")
if isinstance(_saved_nav, dict):
    controller.nav_wifi_enabled = bool(_saved_nav.get("wifi_reference", True))
    controller.nav_visual_enabled = bool(_saved_nav.get("visual_reference", True))
_saved_vision = db.get_kv("vision_config")
if isinstance(_saved_vision, dict):
    try:
        controller.set_flow_config(
            _saved_vision.get("flow_input_scale"),
            _saved_vision.get("optical_flow_enabled"),
        )
    except Exception:
        pass
try:
    _saved_depth = db.get_kv("depth_config")
    if isinstance(_saved_depth, dict) and _saved_depth:
        depth_pipeline.configure(_saved_depth)
    _saved_yoloe = db.get_kv("yoloe_config")
    if isinstance(_saved_yoloe, dict) and _saved_yoloe:
        yoloe_finder.configure(_saved_yoloe)
    _sync_yoloe_camera_cfg()
except Exception:
    pass
_saved_fps = db.get_kv("soop_fingerprints")
if isinstance(_saved_fps, list) and _saved_fps and not wifi_soop.fingerprints:
    try:
        wifi_soop.fingerprints = [FingerprintEntry(**f) for f in _saved_fps]
    except Exception:
        pass
_saved_dyn = db.get_kv("dynamic_state")
if isinstance(_saved_dyn, dict):
    try:
        controller.restore_dynamic_state(_saved_dyn)
    except Exception:
        pass
try:
    _restore_dense_mesh()
except Exception:
    pass
_saved_loc = db.get_kv("manual_location")
if isinstance(_saved_loc, dict) and "lat" in _saved_loc and "lon" in _saved_loc:
    # Hidrata no MESMO lugar que o fix manual usa (controller.state.ref_*).
    controller.set_manual_origin(
        float(_saved_loc["lat"]),
        float(_saved_loc["lon"]),
        float(_saved_loc.get("alt_m", 0.0)),
        bool(_saved_loc.get("lock_gps", True)),
    )
    controller.dynamic_dirty = False
try:
    _saved_native = db.get_kv("e88_native_config")
    if isinstance(_saved_native, dict) and _saved_native:
        e88_native.configure(**dict(_saved_native))
        if _saved_native.get("enabled"):
            # Controle pronto ao subir (como ligar o controle fisico): armado em FREE,
            # sticks/gamepad aceitos sem precisar reclicar apos restart.
            controller.set_arm(True)
            controller.set_mode(FlightMode.FREE)
except Exception:
    pass
# Auto-conecta a serial do C3 no boot detectando a porta pelo VID/descricao (nao fixa COM6).
try:
    _pref_c3 = db.get_kv("c3_serial_port") or "COM6"
    _auto_c3 = Esp32C3SerialBridge.auto_detect_port(preferred=str(_pref_c3))
    if _auto_c3:
        c3_serial.connect(_auto_c3, 115200)
        db.set_kv("c3_serial_port", _auto_c3)
except Exception:
    pass

ws_clients: set[WebSocket] = set()


class ArmRequest(BaseModel):
    arm: bool


class ModeRequest(BaseModel):
    mode: FlightMode


class RouteUploadRequest(BaseModel):
    waypoints: list[Waypoint]


class AnchorsUploadRequest(BaseModel):
    anchors: list[Anchor]


class SceneSaveRequest(BaseModel):
    name: str


class SceneLoadRequest(BaseModel):
    name: str
    ranges: list[RangeMeasurement] = []



class ManualLocationRequest(BaseModel):
    lat: float
    lon: float
    alt_m: float = 0.0
    lock_gps: bool = True

class UdpConfigRequest(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8888


async def _broadcast_json(payload: dict) -> None:
    if not ws_clients:
        return
    dead: list[WebSocket] = []
    for client in list(ws_clients):
        try:
            await client.send_json(payload)
        except Exception:
            dead.append(client)
    for client in dead:
        ws_clients.discard(client)


# ===== Barramento de eventos (SSE) + push de status/modelo: processamento no backend, sem polling =====
_sse_clients: set[asyncio.Queue] = set()
_main_loop: asyncio.AbstractEventLoop | None = None
_event_seq: int = 0


def _sse_format(event: str, data: dict) -> str:
    return f"id: {_event_seq}\nevent: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _sse_publish(event: str, data: dict) -> None:
    """Envia evento para todos os clientes SSE (thread-safe: chamado de endpoints sync)."""
    global _event_seq
    _event_seq += 1
    loop = _main_loop
    if loop is None:
        return
    item = (event, data, _event_seq)
    for q in list(_sse_clients):
        try:
            loop.call_soon_threadsafe(_sse_put_nowait, q, item)
        except Exception:
            pass


def _sse_put_nowait(q: asyncio.Queue, item: tuple) -> None:
    try:
        if q.full():
            try:
                q.get_nowait()
            except Exception:
                pass
        q.put_nowait(item)
    except Exception:
        pass


def _ws_publish_threadsafe(payload: dict) -> None:
    loop = _main_loop
    if loop is None or not ws_clients:
        return
    try:
        asyncio.run_coroutine_threadsafe(_broadcast_json(payload), loop)
    except Exception:
        pass


def _snapshot_status() -> dict:
    payload = controller.status_payload()
    payload["udp"] = udp_receiver.status()
    payload["video_source"] = video_source.status()
    payload["wifi_soop"] = {
        "mapping_active": bool(wifi_soop.mapping_active),
        "fingerprints": len(wifi_soop.fingerprints),
        "anchors": len(wifi_soop.anchors),
        "last_solution_enu": wifi_soop.last_solution_enu,
    }
    payload["place"] = place_gallery.summary()
    payload["depth"] = {**depth_pipeline.status(), "last_result": depth_pipeline.last_result}
    payload["yoloe"] = yoloe_finder.status()
    payload["pair_matcher"] = pair_matcher.status()
    payload["pair_mapping"] = dict(pair_session)
    return payload


def _add_anchor_bearings(entry: dict, ekf_snap: dict) -> dict:
    """Posição (ENU) + direção/rumo (azimute da origem fixa e do drone) + distância da âncora."""
    e, n = float(entry["enu"][0]), float(entry["enu"][1])
    entry["bearing_from_origin_deg"] = round((math.degrees(math.atan2(e, n)) + 360.0) % 360.0, 1)
    entry["distance_from_origin_m"] = round(math.hypot(e, n), 2)
    de = e - float(ekf_snap.get("east_m", 0.0))
    dn = n - float(ekf_snap.get("north_m", 0.0))
    entry["bearing_from_drone_deg"] = round((math.degrees(math.atan2(de, dn)) + 360.0) % 360.0, 1)
    entry["distance_m"] = round(math.hypot(de, dn), 2)
    return entry


def _model3d_payload() -> dict:
    """Modelo 3D/2D pronto p/ sobreposição: âncoras (Wi-Fi estimadas + visuais/gerais) em ENU,
    com posição, precisão (sigma) e direção/rumo — somente quando georreferenciadas pela origem fixa."""
    from .geo import latlon_to_enu
    ref_lat, ref_lon, ref_alt = controller.state.ref_lat, controller.state.ref_lon, controller.state.ref_alt or 0.0
    ekf_snap = controller.ekf.snapshot()
    ref_ok = ref_lat is not None and ref_lon is not None
    anchors_enu: list[dict] = []
    if ref_ok:
        wifi_by_gid = {f"WIFI-{w.bssid.replace(':', '')[-6:]}": w for w in wifi_soop.anchors.values()}
        seen: set[str] = set()
        for a in controller.anchors.anchors.values():
            gid = str(a.id)
            atype = str(getattr(a.anchor_type, "value", a.anchor_type)).upper()
            is_wifi = atype == "WIFI"
            w = wifi_by_gid.get(gid) if is_wifi else None
            e, n, u = latlon_to_enu(a.lat, a.lon, a.z, ref_lat, ref_lon, ref_alt)
            entry = {
                "id": gid, "type": atype, "wifi": is_wifi,
                "visual": atype in ("OPTICAL", "VISUAL", "APRILTAG", "BEACON"),
                "lat": a.lat, "lon": a.lon, "z": a.z,
                "enu": [round(e, 3), round(n, 3), round(u, 3)],
                "sigma_m": (w.sigma_m if w is not None else a.sigma),
                "source": (w.source if w is not None else "manual"),
                "samples": (w.samples if w is not None else 0),
                "confidence": (w.confidence if w is not None else 1.0),
                "estimated": bool(w is not None and (str(w.source).startswith("auto") or (w.samples or 0) > 0)),
            }
            if w is not None:
                entry.update({"bssid": w.bssid, "ssid": w.ssid})
            # Correlação 2D<->volumetria (YOLOE na imagem + profundidade): classe, bbox 2D e caixa 3D em ENU.
            entry["class_name"] = getattr(a, "class_name", None)
            entry["bbox_2d"] = getattr(a, "bbox_2d", None)
            entry["size_m"] = getattr(a, "size_m", None)
            if a.size_m and len(a.size_m) == 3:
                sx, sy, sz = [float(v) for v in a.size_m]
                entry["volumetry"] = {"size": [round(sx, 3), round(sy, 3), round(sz, 3)],
                                      "min": [round(e - sx / 2, 3), round(n - sy / 2, 3), round(u - sz / 2, 3)],
                                      "max": [round(e + sx / 2, 3), round(n + sy / 2, 3), round(u + sz / 2, 3)]}
            anchors_enu.append(_add_anchor_bearings(entry, ekf_snap))
            seen.add(gid)
        for w in wifi_soop.anchors.values():
            gid = f"WIFI-{w.bssid.replace(':', '')[-6:]}"
            if gid in seen:
                continue
            e, n, u = latlon_to_enu(w.lat, w.lon, w.z, ref_lat, ref_lon, ref_alt)
            entry = {
                "id": gid, "bssid": w.bssid, "ssid": w.ssid, "type": "WIFI", "wifi": True, "visual": False,
                "lat": w.lat, "lon": w.lon, "z": w.z,
                "enu": [round(e, 3), round(n, 3), round(u, 3)],
                "sigma_m": w.sigma_m, "source": w.source, "samples": w.samples,
                "confidence": w.confidence,
                "estimated": bool(str(w.source).startswith("auto") or (w.samples or 0) > 0),
            }
            anchors_enu.append(_add_anchor_bearings(entry, ekf_snap))
            seen.add(gid)
    anchors_waiting = 0
    if not ref_ok:
        anchors_waiting = len(controller.anchors.anchors) + len(wifi_soop.anchors)
    return {
        "ref": ({"lat": ref_lat, "lon": ref_lon, "alt_m": ref_alt} if ref_ok else None),
        "georef_ready": bool(ref_ok),
        "anchors_waiting_georef": anchors_waiting,
        "pose_enu": {"east_m": ekf_snap["east_m"], "north_m": ekf_snap["north_m"], "alt_m": ekf_snap["alt_m"],
                     "yaw_deg": ekf_snap["yaw_deg"], "roll_deg": ekf_snap["roll_deg"], "pitch_deg": ekf_snap["pitch_deg"]},
        "anchors_enu": anchors_enu,
        "anchors_total": len(anchors_enu),
        "visual_anchors": sum(1 for a in anchors_enu if a.get("visual")),
        "wifi_anchors": sum(1 for a in anchors_enu if a.get("wifi")),
        "cloud_seq": controller.slam._cloud_seq,
        "cloud_total": len(controller.slam.cloud),
        "mesh_rev": _current_mesh_rev(),
        "dense_mesh": dense_surface.counts(),
        "cells": len(controller.mapper.grid),
        "active_scene": controller.state.active_scene,
        "nav": controller.status_payload().get("nav"),
    }


def _emit_event(kind: str, data: dict, ws_payload: dict | None = None) -> None:
    """Publica evento no SSE e (opcional) no WebSocket."""
    _sse_publish(kind, data)
    if ws_payload is not None:
        _ws_publish_threadsafe(ws_payload)


def _status_signature(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, default=str)


async def _status_ticker() -> None:
    """Push periódico via SSE/WS só quando algo muda (substitui o polling de 2s do frontend)."""
    last_status_sig = ""
    last_model_sig = ""
    while True:
        await asyncio.sleep(0.6)
        try:
            status = _snapshot_status()
            sig = _status_signature(status)
            if sig != last_status_sig:
                last_status_sig = sig
                _sse_publish("status", status)
                if ws_clients:
                    await _broadcast_json({"type": "status", "status": status})
            model = _model3d_payload()
            msig = _status_signature(model)
            if msig != last_model_sig:
                last_model_sig = msig
                _sse_publish("model", model)
            _maybe_persist_dynamic()
            _maybe_autoconfig_c3_bridge()
            _apply_auto_transport()
        except Exception:
            pass


async def _on_udp_telemetry(frame: TelemetryFrame, addr: tuple[str, int]) -> None:
    status = controller.ingest_telemetry(frame)
    _maybe_persist_dynamic()
    _sse_publish("status", _snapshot_status())
    await _broadcast_json({"type": "status", "source": f"udp://{addr[0]}:{addr[1]}", "status": status})


async def _on_udp_video(payload: bytes, mime: str, seq: int) -> None:
    topology.mark_link("e88_to_base_video", True, f"seq={seq} bytes={len(payload)}")
    if not ws_clients:
        return
    encoded = base64.b64encode(payload).decode("ascii")
    await _broadcast_json(
        {
            "type": "drone_frame",
            "mime": mime,
            "seq": seq,
            "data_b64": encoded,
        }
    )


udp_receiver = DroneUdpReceiver(
    on_telemetry=_on_udp_telemetry,
    on_video_frame=_on_udp_video,
)
video_source = VideoSourceManager(udp_receiver)
_saved_video = db.get_kv("video_source")
try:
    _video_boot_url = str((_saved_video or {}).get("url") or "") if isinstance(_saved_video, dict) else ""
    if not _video_boot_url:
        _native_boot = db.get_kv("e88_native_config")
        _prof_boot = (_native_boot or {}).get("profile") if isinstance(_native_boot, dict) else "e88pro_7099_legacy9"
        _video_boot_url = str((E88_NATIVE_PROFILES.get(str(_prof_boot)) or {}).get("video_url") or "")
    if _video_boot_url:
        # Sempre sobe a captura no boot (RTSP do drone); o VideoSourceManager reconecta sozinho.
        video_source.configure(_video_boot_url)
        video_source.start(_video_boot_url)
        db.set_kv("video_source", {"url": _video_boot_url, "running": True})
except Exception:
    pass


def _persist_manual_location(lat: float, lon: float, alt_m: float, lock_gps: bool, source: str = "manual") -> dict:
    data = {"lat": float(lat), "lon": float(lon), "alt_m": float(alt_m), "lock_gps": bool(lock_gps)}
    db.set_kv("manual_location", data)
    db.add_location_history(data["lat"], data["lon"], data["alt_m"], data["lock_gps"], source=source)
    return data


def _link(sent: bool) -> dict:
    """Transparência do uplink: sem drone falando em UDP 8888, o comando é
    registrado no servidor mas NÃO entregue a ninguém — o painel precisa mostrar isso."""
    return {
        "sent_to_drone": bool(sent),
        "drone_addr": udp_receiver.status().get("drone_addr"),
        "drone_packets_rx": udp_receiver.status().get("packets_rx"),
    }


def _fix_origin_everywhere(lat: float, lon: float, alt_m: float, lock_gps: bool, source: str = "manual") -> dict:
    """Único caminho de fixar origem: RAM (controller.state) + SQLite + drone."""
    res = controller.set_manual_origin(lat, lon, alt_m, lock_gps)
    _persist_manual_location(lat, lon, alt_m, lock_gps, source=source)
    sent = udp_receiver.send_to_drone({"cmd": "origin_set", "lat": float(lat), "lon": float(lon), "alt_m": float(alt_m)})
    return {**res, "ok": True, "persisted": True, **_link(sent)}


_last_dynamic_persist = 0.0


def _maybe_persist_dynamic(force: bool = False) -> None:
    global _last_dynamic_persist
    import time as _time

    now = _time.monotonic()
    if not force:
        if not getattr(controller, "dynamic_dirty", False):
            return
        if now - _last_dynamic_persist < 5.0:
            return
    try:
        db.set_kv("dynamic_state", controller.dynamic_state_dict())
        controller.dynamic_dirty = False
        _last_dynamic_persist = now
        _persist_dense_mesh()
    except Exception:
        pass


# ===== Profundidade da câmera -> nuvem/faces + YOLOE na imagem -> âncoras com volumetria =====
class DepthConfigRequest(BaseModel):
    source: str | None = None
    fov_deg: float | None = None
    camera_pitch_deg: float | None = None
    camera_roll_deg: float | None = None
    camera_yaw_deg: float | None = None
    min_depth_m: float | None = None
    max_depth_m: float | None = None
    orb_features: int | None = None
    orb_min_baseline_m: float | None = None
    binocular_baseline_m: float | None = None
    binocular_layout: str | None = None
    binocular_num_disparities: int | None = None
    model_input_size: int | None = None
    sample_step_px: int | None = None
    model_scale: float | None = None
    surface_only: bool | None = None
    surface_voxel_m: float | None = None
    dense_mesh: bool | None = None
    pair_move_right_m: float | None = None
    pair_settle_ms: int | None = None
    pair_matcher: str | None = None
    pair_min_baseline_m: float | None = None
    pair_max_rotation_deg: float | None = None


class YoloeConfigRequest(BaseModel):
    enabled: bool | None = None
    confidence: float | None = None
    imgsz: int | None = None
    iou: float | None = None


class DepthProcessRequest(BaseModel):
    image_b64: str | None = None
    fix_anchors: bool = True


def _decode_b64_image(image_b64: str | None):
    if not image_b64:
        return None
    try:
        raw = base64.b64decode(str(image_b64).split(",")[-1])
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _ingest_depth_points(points: list[dict]) -> int:
    from .slam import CloudPoint
    if not points:
        return 0
    added = controller.slam.ingest_cloud_points([
        CloudPoint(x=float(p["x"]), y=float(p["y"]), z=float(p["z"]),
                   r=int(p.get("r", 128)), g=int(p.get("g", 128)), b=int(p.get("b", 128)), conf=1.0)
        for p in points
    ])
    if added:
        controller.dynamic_dirty = True
    return added


def _run_depth_yolo(image_bgr, pose: dict, force_yolo: bool = False) -> dict:
    """Frame -> profundidade (ORB/binocular/modelo) na nuvem/faces + YOLOE na imagem -> âncoras com volumetria."""
    out: dict = {"depth": None, "cloud_added": 0, "detections": [], "anchors_fixed": []}
    if image_bgr is None or image_bgr.size == 0:
        return out
    dres = depth_pipeline.process_frame(image_bgr, pose)
    return _ingest_mono_points(image_bgr, pose, dres.get("points") or [], dres, force_yolo=force_yolo)


def _ingest_mono_points(image_bgr, pose: dict, pts: list, meta: dict, force_yolo: bool = False,
                        src: str | None = None, anchor_pose: dict | None = None) -> dict:
    """Pontos (ja na pose dada) -> casca externa + nuvem + malha densa + YOLOE/ancoras.

    `anchor_pose` permite ancorar as amostras YOLOE na pose historica do frame
    (captura->modela); sem ela, vale o comportamento ao vivo (pose atual do EKF).
    """
    out: dict = {"depth": None, "cloud_added": 0, "detections": [], "anchors_fixed": []}
    dres = meta or {}
    # Casca externa (padrão leve): exclui pontos internos/duplicados antes de entrar na nuvem.
    if depth_pipeline.config.get("surface_only", True):
        pts_cloud = prune_interior_points(pts, float(depth_pipeline.config.get("surface_voxel_m", 0.15) or 0.15))
    else:
        pts_cloud = pts
    out["cloud_added"] = _ingest_depth_points(pts_cloud)
    out["cloud_pruned"] = max(0, len(pts) - len(pts_cloud))
    # Malha densa da grade de profundidade (faces texturizadas) — binocular e image-to-depth.
    src = str(src or dres.get("source") or depth_pipeline.config.get("source", "off"))
    if depth_pipeline.config.get("dense_mesh", True) and len(pts) >= 6 and src in ("binocular", "model"):
        step_px = int(depth_pipeline.config.get("sample_step_px", 14) or 14)
        max_edge = 1.0 if src == "binocular" else 1.2
        out["dense_mesh"] = dense_surface.add_frame(pts, step_px=step_px, max_edge_m=max_edge)
    out["depth"] = {k: v for k, v in dres.items() if k != "points"}
    out["depth"]["points_sample"] = pts[:5]
    out["depth"]["points_pruned"] = out["cloud_pruned"]
    use_yolo = force_yolo or bool(yoloe_finder.config.get("enabled"))
    if use_yolo:
        # No modo binocular o frame é o par lado a lado (ou empilhado): o YOLOE roda só na imagem
        # de referência (esquerda), a mesma em que os pontos de profundidade têm coordenadas (u,v).
        yolo_img = image_bgr
        if src == "binocular":
            if depth_pipeline.config.get("binocular_layout", "sbs") == "tb":
                yolo_img = image_bgr[: image_bgr.shape[0] // 2]
            else:
                yolo_img = image_bgr[:, : image_bgr.shape[1] // 2]
            if yolo_img is None or yolo_img.size == 0:
                yolo_img = image_bgr
        _sync_yoloe_camera_cfg()
        dets = yoloe_finder.detect(yolo_img)
        out["detections"] = [{k: v for k, v in d.items() if k != "mask_polygons"} for d in dets]
        ref_lat, ref_lon = controller.state.ref_lat, controller.state.ref_lon
        if dets and ref_lat is not None and ref_lon is not None:
            h, w = yolo_img.shape[:2]
            if anchor_pose is not None:
                pose_w = dict(anchor_pose)
            else:
                ekf = controller.ekf.snapshot()
                pose_w = {"east_m": ekf["east_m"], "north_m": ekf["north_m"], "alt_m": ekf["alt_m"],
                          "yaw_deg": ekf["yaw_deg"], "roll_deg": ekf["roll_deg"], "pitch_deg": ekf["pitch_deg"]}
            anchor_cam_kw: dict = {}
            if dres.get("camera_auto"):
                # Piso automatico ja estimou pitch/roll absolutos da camera (independe do mount)
                pose_w = {**pose_w, "pitch_deg": dres.get("camera_pitch_deg", 0.0),
                          "roll_deg": dres.get("camera_roll_deg", 0.0)}
                anchor_cam_kw = {"cam_pitch_deg": 0.0, "cam_roll_deg": 0.0, "cam_yaw_deg": 0.0}
            fixed = yoloe_finder.fix_anchors(dets, pts, pose_w, controller.anchors, ref_lat, ref_lon,
                                             controller.state.ref_alt or 0.0, image_size=(w, h),
                                             **anchor_cam_kw)
            out["anchors_fixed"] = fixed
    if out["cloud_added"] or out["anchors_fixed"] or (out.get("dense_mesh") or {}).get("faces_added"):
        _maybe_persist_dynamic()
        _persist_dense_mesh()
        _sse_publish("model", _model3d_payload())
    return out


def _mono_points_for_capture(img, pose: dict) -> tuple[list[dict], dict]:
    """Monocular de UM frame (sem par): imagem->profundidade + escala pelo piso automatico.

    Mesma matematica de DepthPipeline._process_model, mas exposta em pontos para o
    pipeline ancorar/corrigir a nuvem pela similaridade entre keyframes antes de ingerir.
    """
    if img is None or img.size == 0:
        return [], {"reason": "imagem_invalida", "source": "model"}
    disp_mono, err = depth_pipeline.model_disp_map(img)
    if err or disp_mono is None:
        return [], {"reason": err or "modelo_indisponivel", "source": "model"}
    h, w = img.shape[:2]
    auto = depth_pipeline.auto_floor_calibration(disp_mono, pose, w, h)
    cam_auto = None
    if auto is not None:
        cam_auto = depth_pipeline._absolute_camera(pose, w, h, auto["pitch_deg"], auto["roll_deg"])
    scale = float(depth_pipeline.config.get("model_scale", 0.0) or 0.0)
    calib = "config"
    if scale <= 0.0:
        if auto is not None and auto.get("scale"):
            scale = float(auto["scale"])
            calib = "auto_piso"
        else:
            scale, r = depth_pipeline._scale_from_floor(disp_mono, pose, w, h)
            if scale is None:
                return [], {"reason": r, "source": "model"}
            calib = r
    if not math.isfinite(scale) or scale <= 0:
        return [], {"reason": "escala_invalida", "source": "model"}
    pts = depth_pipeline.model_points_with_scale(img, pose, disp_mono, scale, cam=cam_auto)
    meta: dict[str, Any] = {"source": "model", "model_scale": round(scale, 4), "calibration": calib,
                            "reason": None if pts else "sem_pontos_validos"}
    if auto is not None:
        meta["camera_pitch_deg"] = auto["pitch_deg"]
        meta["camera_roll_deg"] = auto["roll_deg"]
        meta["camera_auto"] = True
    return pts, meta


def _capture_ingest(img, pose: dict, pts: list[dict], meta: dict) -> dict:
    """Ingere os pontos monoculares CORRIGIDOS ancorando YOLOE na pose ancorada do keyframe."""
    return _ingest_mono_points(img, pose, pts, meta, force_yolo=False, src="model", anchor_pose=pose)


async def _depth_ticker() -> None:
    """Durante o mapeamento: cada frame novo da câmera gera nuvem/faces (profundidade) + âncoras (YOLOE)."""
    global _last_depth_frame_ts
    while True:
        await asyncio.sleep(0.4)
        try:
            if not controller.mapping_active:
                continue
            # No mapeamento por passo em par a captura é event-driven (_pair_mapping_loop): sem polling duplicado.
            if pair_session.get("active"):
                continue
            # Captura->modela livre coleta tudo e processa ao parar: sem processar ao vivo (duplicaria a nuvem).
            if capture_model.recording or capture_model.processing:
                continue
            if depth_pipeline.config.get("source", "off") == "off" and not yoloe_finder.config.get("enabled"):
                continue
            raw = udp_receiver.latest_jpeg
            ts = udp_receiver.latest_frame_ts
            if not raw or ts == _last_depth_frame_ts:
                continue
            _last_depth_frame_ts = ts
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            ekf = controller.ekf.snapshot()
            pose = {"east_m": ekf["east_m"], "north_m": ekf["north_m"], "alt_m": ekf["alt_m"],
                    "yaw_deg": ekf["yaw_deg"], "roll_deg": ekf["roll_deg"], "pitch_deg": ekf["pitch_deg"]}
            _run_depth_yolo(img, pose)
        except Exception:
            pass


async def _capture_model_ticker() -> None:
    """Durante a gravacao livre: frame novo do slot de video + pose EKF -> coleta do pipeline."""
    while True:
        await asyncio.sleep(0.12)
        try:
            if not capture_model.recording:
                continue
            ts = udp_receiver.latest_frame_ts
            if not ts:
                continue
            img = await asyncio.to_thread(_decode_latest_frame)
            if img is None:
                continue
            pose = _ekf_pose_dict()
            await asyncio.to_thread(capture_model.collect, img, pose, float(ts))
        except Exception:
            pass


# ===== Follow: trava objeto no clique (LK + Kalman + re-detecção YOLOE) =====
def _decode_latest_frame():
    raw = udp_receiver.latest_jpeg
    if not raw:
        return None
    try:
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def _follow_pick_det_for_point(dets, px: float, py: float):
    """Escolhe a detecção que contém o ponto do clique: prefere a caixa MENOR (objeto
    específico dentro de uma caixa grande de cenário), depois a mais central/confiante."""
    best = None
    for d in (dets or []):
        b = d.get("bbox") or []
        if len(b) != 4:
            continue
        if b[0] - 2 <= px <= b[2] + 2 and b[1] - 2 <= py <= b[3] + 2:
            area = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
            dist = math.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
            conf = float(d.get("confidence") or 0.0)
            key = (round(area, 1), dist, -conf)
            if best is None or key < best[0]:
                best = (key, d)
    return best[1] if best is not None else None


def _follow_pick_det_for_class(dets, px: float, py: float, class_name: str | None, max_dist: float | None = None):
    """Detecção da mesma classe mais próxima do ponto (para refinar trava por classe)."""
    if not class_name:
        return None
    best = None
    for d in (dets or []):
        if str(d.get("class_name")) != str(class_name):
            continue
        b = d.get("bbox") or []
        if len(b) != 4:
            continue
        dist = math.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
        if max_dist is not None and dist > max_dist:
            continue
        if best is None or dist < best[0]:
            best = (dist, d)
    return best[1] if best is not None else None


async def _follow_yolo_worker() -> None:
    """YOLOE sempre ativo (quando habilitado e ha camera) fora do loop do ticker:
    1) snap do lock no frame exato do clique;
    2) detecções ao vivo publicadas para o frontend (caixas clicáveis);
    3) re-detecção/recovery do alvo no follow, adaptando o intervalo ao tempo de inferência
       (não engasga o LK/Kalman; recupera por classe quando o tracker perde)."""
    global _follow_last_yolo_s, _follow_snap_req, _follow_snap_busy, _follow_snap_state
    global _yolo_live_dets, _yolo_live_ts, _yolo_live_frame_ts, _yolo_live_ms, _yolo_live_size, _yolo_live_next_ts
    # pré-carrega o modelo no startup (1º detect leva ~8 s; depois fica ~0,7 s): o primeiro
    # clique do operador já pega o YOLOE aquecido.
    try:
        if yoloe_finder.config.get("enabled"):
            await asyncio.to_thread(yoloe_finder.detect, np.zeros((32, 32, 3), np.uint8))
    except Exception:
        pass
    while True:
        await asyncio.sleep(0.1)
        try:
            if not yoloe_finder.config.get("enabled"):
                continue
            req = _follow_snap_req
            if req is not None:
                _follow_snap_req = None
                _follow_snap_busy = True
                t0 = time.monotonic()
                try:
                    dets = await asyncio.to_thread(yoloe_finder.detect, req["frame"])
                except Exception:
                    dets = []
                finally:
                    _follow_snap_busy = False
                _yolo_live_ms = (time.monotonic() - t0) * 1000.0
                if follow_tracker.generation == req["gen"]:
                    det = _follow_pick_det_for_point(dets, req["x"], req["y"])
                    if det is None and req.get("class_name"):
                        stc = follow_tracker.status_dict()
                        c = stc.get("center") or [req["x"], req["y"]]
                        fr = stc.get("frame_size") or [1280, 720]
                        det = _follow_pick_det_for_class(
                            dets, float(c[0]), float(c[1]), req.get("class_name"),
                            max_dist=0.35 * math.hypot(float(fr[0]), float(fr[1])))
                    st = follow_tracker.apply_snap(req["gen"], det) if det is not None else None
                    if st is not None:
                        _follow_fill_target_enu()
                        _follow_snap_state = "ok"
                    else:
                        _follow_snap_state = "miss"
                    _follow_last_yolo_s = time.monotonic()
                continue
            # Camera precisa estar viva (frame recente) para o YOLOE rodar.
            ts = udp_receiver.latest_frame_ts
            now = time.monotonic()
            if not ts or (now - float(ts)) > 2.5:
                continue
            if ts == _yolo_live_frame_ts:
                continue
            # Pacing adaptativo: depois de uma inferência de D ms, espera ~0.5*D antes
            # da próxima (D~700ms -> ~1,05s entre inícios; D~250ms -> ~0,37s).
            if now < _yolo_live_next_ts:
                continue
            img = _decode_latest_frame()
            if img is None:
                continue
            gen = follow_tracker.generation
            active = bool(follow_tracker.active)
            st0 = follow_tracker.status_dict() if active else {}
            t0 = time.monotonic()
            _yolo_live_frame_ts = ts
            _yolo_live_ts = t0
            try:
                dets = await asyncio.to_thread(yoloe_finder.detect, img)
            except Exception:
                dets = []
            _yolo_live_ms = (time.monotonic() - t0) * 1000.0
            _yolo_live_next_ts = time.monotonic() + max(0.10, min(1.5, (_yolo_live_ms / 1000.0) * 0.5))
            h, w = img.shape[:2]
            _yolo_live_size = [int(w), int(h)]
            _yolo_live_dets = [
                {"class_name": d.get("class_name"), "confidence": d.get("confidence"),
                 "bbox": [float(v) for v in (d.get("bbox") or [])]}
                for d in dets if len(d.get("bbox") or []) == 4
            ]
            if active and dets and follow_tracker.active and follow_tracker.generation == gen:
                try:
                    st_new = follow_tracker.apply_async_detections(gen, dets, st0)
                    if st_new is not None:
                        _follow_fill_target_enu()
                except Exception:
                    pass
        except Exception:
            _follow_snap_busy = False


def _follow_send_rc(yaw: float, pitch: float, roll: float = 0.0, throttle: float = 0.0, force: bool = False) -> bool:
    global _follow_last_cmd, _follow_last_cmd_s
    cmd = {"yaw": round(float(yaw), 3), "pitch": round(float(pitch), 3),
           "roll": round(float(roll), 3), "throttle": round(float(throttle), 3)}
    now = time.monotonic()
    if not force and now - _follow_last_cmd_s < 0.15:
        return False
    if not force and _follow_last_cmd and all(abs(cmd[k] - _follow_last_cmd.get(k, 0.0)) < 0.02 for k in cmd) \
            and now - _follow_last_cmd_s < 1.0:
        return False
    req = RcSetpoint(**cmd)
    res = controller.set_rc(req)
    sent = False
    if res.get("accepted"):
        sent = udp_receiver.send_to_drone({"cmd": "rc", **req.model_dump(), "source": "follow"})
    _follow_last_cmd = cmd
    _follow_last_cmd_s = now
    return bool(sent)


def _follow_control_step(status: dict) -> None:
    """RC do follow: yaw centraliza o alvo; pitch (frente/trás) mantém o tamanho aparente do lock."""
    if status.get("state") == "LOST" or not status.get("center") or not status.get("frame_size"):
        _follow_send_rc(0.0, 0.0, force=True)
        return
    w, h = status["frame_size"]
    cx, cy = status["center"]
    err_x = (float(cx) - w / 2.0) / max(1.0, w / 2.0)  # -1..1 (alvo à direita = +)
    yaw = 0.0 if abs(err_x) < 0.07 else max(-0.6, min(0.6, 0.6 * err_x))
    pitch = 0.0
    size, lock = status.get("size_px") or [], status.get("lock_size_px") or []
    if len(size) == 2 and len(lock) == 2 and lock[1] > 5:
        ratio = float(size[1]) / float(lock[1])
        if ratio > 1.18:
            pitch = -0.30  # grande demais/perto: recua
        elif ratio < 0.85:
            pitch = 0.30   # pequeno/longe: avança
    _follow_send_rc(yaw, pitch)


async def _follow_ticker() -> None:
    """Loop do follow na base: frame novo da câmera -> tracker (LK/Kalman/YOLOE) -> RC opcional."""
    global _follow_last_frame_ts, _follow_frame_idx
    while True:
        await asyncio.sleep(0.08)
        try:
            if not follow_tracker.active:
                continue
            ts = udp_receiver.latest_frame_ts
            if not ts or ts == _follow_last_frame_ts:
                continue
            _follow_last_frame_ts = ts
            img = _decode_latest_frame()
            if img is None:
                continue
            _follow_frame_idx += 1
            # YOLOE fica no _follow_yolo_worker (assíncrono): aqui só o LK/Kalman rápido.
            status = follow_tracker.update(img, frame_idx=_follow_frame_idx)
            if _follow_control_enabled:
                _follow_control_step(status)
        except Exception:
            pass


# ===== Captura em par (pseudo-estéreo): baseline EKF/flow + disparidade =====
class PairProcessRequest(BaseModel):
    image1_b64: str
    image2_b64: str
    baseline_m: float | None = None
    pose1: dict[str, Any] | None = None
    pose2: dict[str, Any] | None = None
    fix_anchors: bool = True
    source: str | None = None
    matcher: str | None = None


class PairMappingRequest(BaseModel):
    step_deg: float = 45.0
    dwell_ms: int = 350
    move_right_m: float | None = None
    settle_ms: int | None = None
    steps_total: int | None = None


def _ekf_pose_dict() -> dict:
    ekf = controller.ekf.snapshot()
    return {"east_m": ekf["east_m"], "north_m": ekf["north_m"], "alt_m": ekf["alt_m"],
            "yaw_deg": ekf["yaw_deg"], "roll_deg": ekf["roll_deg"], "pitch_deg": ekf["pitch_deg"]}


def _pose_shift_right(pose: dict, meters: float) -> dict:
    """Pose deslocada `meters` para a direita da câmera (mesmo yaw/pitch/roll)."""
    yaw = math.radians(float(pose.get("yaw_deg", 0.0) or 0.0))
    p = dict(pose)
    p["east_m"] = float(pose.get("east_m", 0.0) or 0.0) + math.cos(yaw) * float(meters)
    p["north_m"] = float(pose.get("north_m", 0.0) or 0.0) - math.sin(yaw) * float(meters)
    return p


def _run_pair_yolo(img1_bgr, img2_bgr, pose1: dict, pose2: dict, b_cmd_m: float,
                   force_yolo: bool = False, source_override: str | None = None,
                   matcher_override: str | None = None) -> dict:
    """Processa um PAR (captura1, captura2 deslocada p/ direita): baseline EKF/flow + disparidade.

    - binocular (beta): disparidade do par -> z = fx·b/d (sem baseline declarada).
    - model (monocular, padrão): DA V2 gera o mapa denso e a escala métrica vem do par
      (calibrate_mono_scale), substituindo a calibração pelo piso.
    """
    out: dict[str, Any] = {"ok": False, "reason": None, "baseline": None, "motion": None,
                           "disparity": None, "calibrate": None, "depth": None,
                           "cloud_added": 0, "cloud_pruned": 0, "dense_mesh": None,
                           "detections": [], "anchors_fixed": []}
    if img1_bgr is None or img2_bgr is None or img1_bgr.size == 0 or img2_bgr.size == 0:
        out["reason"] = "imagens_invalidas"
        return out
    if img1_bgr.shape[:2] != img2_bgr.shape[:2]:
        img2_bgr = cv2.resize(img2_bgr, (img1_bgr.shape[1], img1_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    cfg = depth_pipeline.config
    fov = float(cfg.get("fov_deg", 70.0))
    cam_kw = {"cam_pitch_deg": float(cfg.get("camera_pitch_deg", 0.0) or 0.0),
              "cam_roll_deg": float(cfg.get("camera_roll_deg", 0.0) or 0.0),
              "cam_yaw_deg": float(cfg.get("camera_yaw_deg", 0.0) or 0.0)}
    h, w = img1_bgr.shape[:2]
    src = str(source_override or cfg.get("source", "model"))
    if src not in ("binocular", "model", "orb"):
        src = "model"

    base = estimate_baseline(pose1, pose2, b_cmd_m, fov, w, h,
                             min_baseline_m=float(cfg.get("pair_min_baseline_m", 0.015) or 0.015),
                             max_rotation_deg=float(cfg.get("pair_max_rotation_deg", 8.0) or 8.0),
                             **cam_kw)
    out["baseline"] = base
    if not base.get("valid"):
        out["reason"] = base.get("reason") or "baseline_invalida"
        return out
    # Movimento para a direita deve dar bx > 0 (imagem 1 = esquerda, imagem 2 = direita).
    if float(base.get("t_cam", [0, 0, 0])[0]) < 0:
        img1_bgr, img2_bgr = img2_bgr, img1_bgr
        pose1, pose2 = pose2, pose1
        base = estimate_baseline(pose1, pose2, b_cmd_m, fov, w, h,
                                 min_baseline_m=float(cfg.get("pair_min_baseline_m", 0.015) or 0.015),
                                 max_rotation_deg=float(cfg.get("pair_max_rotation_deg", 8.0) or 8.0),
                                 **cam_kw)
        out["baseline"] = base
        if not base.get("valid"):
            out["reason"] = base.get("reason") or "baseline_invalida"
            return out

    # 1) compensa rotação residual entre as capturas (IMU/EKF ΔR) -> par retificado horizontal
    img2_aligned, warp_info = warp_second_to_first(img2_bgr, pose1, pose2, fov, **cam_kw)
    out["warp"] = warp_info
    # 2) validação por imagem (ORB): precisa haver paralaxe horizontal (dx>0) e dy pequeno
    motion = image_motion_check(img1_bgr, img2_aligned)
    out["motion"] = motion
    if not motion.get("ok"):
        out["reason"] = motion.get("reason") or "par_sem_paralaxe_horizontal"
        return out

    # 3) disparidade do par (nrs-edge ONNX ou SGBM)
    matcher = str(matcher_override or cfg.get("pair_matcher", "auto") or "auto")
    disp_res = pair_matcher.disparity(img1_bgr, img2_aligned, matcher=matcher,
                                      max_disparity=int(cfg.get("binocular_num_disparities", 192) or 192))
    b_m = float(base["baseline_m"])
    out["disparity"] = {k: v for k, v in disp_res.items() if k != "disparity"}
    out["calibration"] = "pair_baseline"
    step = int(cfg.get("sample_step_px", 12) or 12)
    min_d, max_d = float(cfg.get("min_depth_m", 0.4)), float(cfg.get("max_depth_m", 25.0))

    pair_auto = None
    if src == "binocular":
        pts, meta = disparity_to_points(disp_res, img1_bgr, pose1, b_m, fov, step_px=step,
                                        min_depth_m=min_d, max_depth_m=max_d, **cam_kw)
        out["depth"] = {**meta, "source": "binocular", "calibration": "pair_baseline",
                        "baseline_m": base["baseline_m"], "baseline_sigma_m": base["sigma_m"],
                        "baseline_source": base["source"], "reason": None if pts else "sem_disparidade_valida"}
    elif src == "model":
        disp_mono, err = depth_pipeline.model_disp_map(img1_bgr)
        if err or disp_mono is None:
            out["reason"] = err or "modelo_indisponivel"
            return out
        cal = calibrate_mono_scale(disp_mono, disp_res, b_m, pose1, fov,
                                   min_depth_m=min_d, max_depth_m=max_d, step_px=max(4, step // 2),
                                   **cam_kw)
        out["calibrate"] = cal
        if not cal.get("valid"):
            out["reason"] = f"escala_par_falhou: {cal.get('reason')}"
            return out
        scale = float(cal["scale"])
        off = float(cal.get("offset", 0.0) or 0.0)
        # Escala vem do par (independe do piso); orientacao/pitch/roll absolutos da camera
        # vem do plano do piso estimado no depth monocular (independe do mount).
        pair_auto = depth_pipeline.auto_floor_calibration(disp_mono, pose1, w, h)
        cam_auto_pair = None
        if pair_auto is not None:
            cam_auto_pair = depth_pipeline._absolute_camera(pose1, w, h, pair_auto["pitch_deg"], pair_auto["roll_deg"])
        pts = depth_pipeline.model_points_with_scale(img1_bgr, pose1, disp_mono, scale, inv_c=off, cam=cam_auto_pair)
        out["depth"] = {"source": "model", "calibration": "pair_baseline", "model_scale": round(scale, 4),
                        "model_offset": round(off, 6),
                        "baseline_m": base["baseline_m"], "baseline_sigma_m": base["sigma_m"],
                        "baseline_source": base["source"], "calibrate_samples": cal.get("samples"),
                        "disparity_valid_pct": meta_valid_pct(disp_res), "reason": None if pts else "sem_pontos_validos"}
        if pair_auto is not None:
            out["depth"]["camera_pitch_deg"] = pair_auto["pitch_deg"]
            out["depth"]["camera_roll_deg"] = pair_auto["roll_deg"]
            out["depth"]["camera_auto"] = True
    else:  # orb: triangulação por pose entre as duas capturas (mesma lógica do ORB), usa baseline do par
        pts, meta = disparity_to_points(disp_res, img1_bgr, pose1, b_m, fov, step_px=step,
                                        min_depth_m=min_d, max_depth_m=max_d, **cam_kw)
        out["depth"] = {**meta, "source": "orb", "calibration": "pair_baseline",
                        "baseline_m": base["baseline_m"], "reason": None if pts else "sem_disparidade_valida"}

    if depth_pipeline.config.get("surface_only", True):
        pts_cloud = prune_interior_points(pts, float(depth_pipeline.config.get("surface_voxel_m", 0.15) or 0.15))
    else:
        pts_cloud = pts
    out["cloud_pruned"] = max(0, len(pts) - len(pts_cloud))
    out["cloud_added"] = _ingest_depth_points(pts_cloud)
    if depth_pipeline.config.get("dense_mesh", True) and len(pts) >= 6 and src in ("binocular", "model"):
        max_edge = 1.0 if src == "binocular" else 1.2
        out["dense_mesh"] = dense_surface.add_frame(pts, step_px=step, max_edge_m=max_edge)
    out["points_total"] = len(pts)

    use_yolo = force_yolo or bool(yoloe_finder.config.get("enabled"))
    if use_yolo:
        _sync_yoloe_camera_cfg()
        dets = yoloe_finder.detect(img1_bgr)
        out["detections"] = [{k: v for k, v in d.items() if k != "mask_polygons"} for d in dets]
        ref_lat, ref_lon = controller.state.ref_lat, controller.state.ref_lon
        if dets and ref_lat is not None and ref_lon is not None:
            pose_anchor = pose1
            anchor_cam_kw: dict = {}
            if pair_auto is not None:
                pose_anchor = {**pose1, "pitch_deg": pair_auto["pitch_deg"], "roll_deg": pair_auto["roll_deg"]}
                anchor_cam_kw = {"cam_pitch_deg": 0.0, "cam_roll_deg": 0.0, "cam_yaw_deg": 0.0}
            fixed = yoloe_finder.fix_anchors(dets, pts, pose_anchor, controller.anchors, ref_lat, ref_lon,
                                             controller.state.ref_alt or 0.0, image_size=(w, h),
                                             **anchor_cam_kw)
            out["anchors_fixed"] = fixed

    out["ok"] = True
    if out["cloud_added"] or out["anchors_fixed"] or (out.get("dense_mesh") or {}).get("faces_added"):
        _maybe_persist_dynamic()
        _persist_dense_mesh()
        _sse_publish("model", _model3d_payload())
    return out


def meta_valid_pct(disp_res: dict) -> float:
    try:
        d = disp_res.get("disparity")
        if d is None:
            return 0.0
        return round(float((d > 0.5).mean()) * 100.0, 1)
    except Exception:
        return 0.0


@app.post("/api/depth/process_pair")
def api_depth_process_pair(req: PairProcessRequest) -> dict:
    """Processa um par de imagens (captura1 + captura2 deslocada p/ direita) sem baseline declarada."""
    img1 = _decode_b64_image(req.image1_b64)
    img2 = _decode_b64_image(req.image2_b64)
    if img1 is None or img2 is None:
        raise HTTPException(status_code=422, detail="Imagens inválidas (image1_b64/image2_b64).")
    pose_now = _ekf_pose_dict()
    b_cmd = req.baseline_m if req.baseline_m is not None else float(depth_pipeline.config.get("pair_move_right_m", 0.12) or 0.12)
    pose1 = dict(req.pose1) if req.pose1 else pose_now
    if req.pose2:
        pose2 = dict(req.pose2)
    else:
        # sem pose2 explícita: desloca a pose1 para a direita pela baseline fornecida (teste/bench)
        pose2 = _pose_shift_right(pose1, max(0.0, float(b_cmd or 0.0)))
    res = _run_pair_yolo(img1, img2, pose1, pose2, float(b_cmd or 0.0), force_yolo=bool(req.fix_anchors),
                         source_override=req.source, matcher_override=req.matcher)
    return {**res, "cloud_total": len(controller.slam.cloud), "mesh_rev": _current_mesh_rev(),
            "anchors_total": len(controller.anchors.anchors), "matcher": pair_matcher.status()}


async def _wait_fresh_frame(prev_ts: float, timeout_s: float = 3.0) -> tuple[bytes | None, float]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        ts = udp_receiver.latest_frame_ts
        if ts and ts != prev_ts and udp_receiver.latest_jpeg:
            return udp_receiver.latest_jpeg, ts
        await asyncio.sleep(0.02)
    return None, prev_ts


async def _pair_mapping_loop(step_deg: float, dwell_s: float, move_right_m: float, settle_s: float, steps_total: int) -> None:
    """Mapeamento por passo com par pseudo-estéreo: captura1 -> desloca direita -> captura2 -> gira."""
    try:
        for k in range(steps_total):
            if not pair_session.get("active"):
                break
            # aguarda estabilizar (dwell) e captura 1
            await asyncio.sleep(max(0.0, dwell_s))
            prev_ts = udp_receiver.latest_frame_ts
            raw1, ts1 = await _wait_fresh_frame(prev_ts, timeout_s=max(1.0, dwell_s + 1.0))
            if raw1 is None:
                pair_session["last_error"] = f"passo {k}: sem frame da câmera para captura 1"
                continue
            pose1 = _ekf_pose_dict()
            img1 = cv2.imdecode(np.frombuffer(raw1, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img1 is None:
                pair_session["last_error"] = f"passo {k}: frame 1 inválido"
                continue
            # desloca para a direita (comando ao firmware/companion; EKF+fluxo medem a baseline real)
            sent = udp_receiver.send_to_drone({"cmd": "nudge_right", "meters": round(move_right_m, 3),
                                               "settle_ms": int(settle_s * 1000), "step": k})
            await asyncio.sleep(max(0.05, settle_s))
            prev_ts2 = udp_receiver.latest_frame_ts
            raw2, ts2 = await _wait_fresh_frame(prev_ts2, timeout_s=1.5)
            if raw2 is None:
                pair_session["last_error"] = f"passo {k}: sem frame da câmera para captura 2"
                continue
            pose2 = _ekf_pose_dict()
            img2 = cv2.imdecode(np.frombuffer(raw2, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img2 is None:
                pair_session["last_error"] = f"passo {k}: frame 2 inválido"
                continue
            res = await asyncio.to_thread(_run_pair_yolo, img1, img2, pose1, pose2, move_right_m, False)
            pair_session["steps_done"] = k + 1
            pair_session["last_step"] = {
                "step": k, "ts": time.time(), "nudge_sent": bool(sent),
                "ok": bool(res.get("ok")), "reason": res.get("reason"),
                "baseline": res.get("baseline"), "motion": res.get("motion"),
                "disparity": res.get("disparity"), "calibrate": res.get("calibrate"),
                "cloud_added": res.get("cloud_added"), "dense_mesh": res.get("dense_mesh"),
                "anchors_fixed": len(res.get("anchors_fixed") or []),
            }
            if not res.get("ok"):
                pair_session["last_error"] = f"passo {k}: {res.get('reason')}"
            else:
                pair_session["last_error"] = None
            _sse_publish("pair_step", dict(pair_session))
            # gira o passo para a próxima captura
            udp_receiver.send_to_drone({"cmd": "scan_step", "step_deg": step_deg, "dwell_ms": int(dwell_s * 1000),
                                        "purpose": "mapping_pair"})
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        pair_session["last_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        pair_session["active"] = False
        pair_session["finished_at"] = time.time()
        _sse_publish("pair_step", dict(pair_session))


@app.post("/api/mapping/pairs/start")
async def api_mapping_pairs_start(req: PairMappingRequest) -> dict:
    global _pair_task
    if pair_session.get("active"):
        return {"ok": True, "already_active": True, "pair_mapping": dict(pair_session)}
    cfg = depth_pipeline.config
    move_right = float(req.move_right_m if req.move_right_m is not None else cfg.get("pair_move_right_m", 0.12) or 0.12)
    settle_ms = int(req.settle_ms if req.settle_ms is not None else cfg.get("pair_settle_ms", 350) or 350)
    steps_total = int(req.steps_total) if req.steps_total else max(1, int(round(360.0 / max(1.0, float(req.step_deg)))))
    steps_total = max(1, min(72, steps_total))
    pair_session.update({
        "active": True, "step_deg": float(req.step_deg), "steps_total": steps_total, "steps_done": 0,
        "move_right_m": round(max(0.02, min(0.5, move_right)), 3), "settle_ms": int(max(50, min(5000, settle_ms))),
        "dwell_ms": int(req.dwell_ms), "last_step": None, "last_error": None,
        "started_at": time.time(), "finished_at": None,
    })
    controller.set_mapping_active(True)
    wifi_soop.mapping_active = True
    _sse_publish("pair_step", dict(pair_session))
    if _pair_task is not None and not _pair_task.done():
        _pair_task.cancel()
    _pair_task = asyncio.create_task(_pair_mapping_loop(
        float(req.step_deg), max(0.05, float(req.dwell_ms) / 1000.0),
        pair_session["move_right_m"], max(0.05, pair_session["settle_ms"] / 1000.0), steps_total))
    return {"ok": True, "pair_mapping": dict(pair_session)}


@app.post("/api/mapping/pairs/stop")
def api_mapping_pairs_stop() -> dict:
    global _pair_task
    pair_session["active"] = False
    pair_session["finished_at"] = time.time()
    if _pair_task is not None and not _pair_task.done():
        _pair_task.cancel()
    sent = udp_receiver.send_to_drone({"cmd": "scan_stop"})
    controller.set_mapping_active(False)
    wifi_soop.mapping_active = False
    _sse_publish("pair_step", dict(pair_session))
    return {"ok": True, "pair_mapping": dict(pair_session), "sent": bool(sent)}


@app.get("/api/mapping/pairs/status")
def api_mapping_pairs_status() -> dict:
    return {"ok": True, "pair_mapping": dict(pair_session), "matcher": pair_matcher.status()}


# ===== Captura -> processa -> modela (voo livre, 1 botao) =====

class CaptureModelStartRequest(BaseModel):
    config: dict[str, Any] | None = None


class CaptureModelStopRequest(BaseModel):
    process: bool = True


async def _capture_model_process_bg() -> None:
    capture_model.fov_deg = float(depth_pipeline.config.get("fov_deg", 70.0) or 70.0)

    def _progress(p: dict) -> None:
        _sse_publish("capture_model", {"stage": "processing", **p, "status": capture_model.status()})

    try:
        report = await asyncio.to_thread(capture_model.process, _progress)
        _sse_publish("capture_model", {"stage": "done", "status": capture_model.status()})
        _maybe_persist_dynamic(force=True)
        _persist_dense_mesh(force=True)
        _sse_publish("model", _model3d_payload())
        return report
    except Exception as exc:
        capture_model.last_error = f"{type(exc).__name__}: {exc}"
        _sse_publish("capture_model", {"stage": "error", "status": capture_model.status()})
        return None


@app.post("/api/capture-model/start")
def api_capture_model_start(req: CaptureModelStartRequest | None = None) -> dict:
    """Inicia a gravacao livre: a partir daqui, so voar; o pipeline coleta sozinho."""
    if capture_model.processing:
        raise HTTPException(status_code=409, detail="Processamento em andamento; aguarde o relatorio.")
    if req and req.config:
        capture_model.cfg.merge(req.config)
    capture_model.fov_deg = float(depth_pipeline.config.get("fov_deg", 70.0) or 70.0)
    controller.set_mapping_active(True)
    wifi_soop.mapping_active = True
    st = capture_model.start_recording()
    _sse_publish("capture_model", {"stage": "recording", "status": st})
    return {"ok": True, "capture_model": st}


@app.post("/api/capture-model/stop")
async def api_capture_model_stop(req: CaptureModelStopRequest | None = None) -> dict:
    """Para a gravacao e modela em background (status/SSE acompanham o progresso)."""
    global _capture_task
    st = capture_model.stop_recording()
    controller.set_mapping_active(False)
    wifi_soop.mapping_active = False
    _sse_publish("capture_model", {"stage": "stopped", "status": st})
    if req is None or req.process:
        if _capture_task is None or _capture_task.done():
            _capture_task = asyncio.create_task(_capture_model_process_bg())
        st = capture_model.status()
    return {"ok": True, "capture_model": st}


@app.get("/api/capture-model/status")
def api_capture_model_status() -> dict:
    return {"ok": True, "capture_model": capture_model.status(),
            "cloud_total": len(controller.slam.cloud), "mesh_rev": _current_mesh_rev(),
            "anchors_total": len(controller.anchors.anchors)}


@app.get("/api/depth/config")
def api_depth_config_get() -> dict:
    return {"ok": True, **depth_pipeline.status(), "pair_matcher": pair_matcher.status()}


@app.post("/api/depth/config")
def api_depth_config_set(req: DepthConfigRequest) -> dict:
    cfg = depth_pipeline.configure(req.model_dump(exclude_none=True))
    db.set_kv("depth_config", cfg)
    _sync_yoloe_camera_cfg()
    out = {"ok": True, **depth_pipeline.status(), "pair_matcher": pair_matcher.status()}
    _emit_event("depth_config", out, {"type": "depth_config", **out})
    return out


@app.post("/api/depth/process")
def api_depth_process(req: DepthProcessRequest | None = None) -> dict:
    req = req or DepthProcessRequest()
    img = _decode_b64_image(req.image_b64) if req.image_b64 else None
    if img is None:
        raw = udp_receiver.latest_jpeg
        if not raw:
            raise HTTPException(status_code=422, detail="Sem imagem: envie image_b64 ou conecte a câmera (UDP/RTSP).")
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail="Imagem inválida.")
    ekf = controller.ekf.snapshot()
    pose = {"east_m": ekf["east_m"], "north_m": ekf["north_m"], "alt_m": ekf["alt_m"],
            "yaw_deg": ekf["yaw_deg"], "roll_deg": ekf["roll_deg"], "pitch_deg": ekf["pitch_deg"]}
    res = _run_depth_yolo(img, pose, force_yolo=bool(req.fix_anchors and yoloe_finder.config.get("enabled")))
    return {"ok": True, **res, "cloud_total": len(controller.slam.cloud), "mesh_rev": _current_mesh_rev(),
            "anchors_total": len(controller.anchors.anchors)}


@app.post("/api/depth/model/download")
def api_depth_model_download() -> dict:
    ok = depth_pipeline.download_model()
    return {"ok": ok, **depth_pipeline.status()}


@app.get("/api/yoloe/status")
def api_yoloe_status() -> dict:
    return {"ok": True, **yoloe_finder.status()}


@app.post("/api/yoloe/config")
def api_yoloe_config(req: YoloeConfigRequest) -> dict:
    cfg = yoloe_finder.configure(req.model_dump(exclude_none=True))
    db.set_kv("yoloe_config", {k: cfg.get(k) for k in ("enabled", "confidence", "imgsz", "iou")})
    _sync_yoloe_camera_cfg()
    out = {"ok": True, **yoloe_finder.status()}
    _emit_event("yoloe_config", out, {"type": "yoloe_config", **out})
    return out


@app.post("/api/yoloe/anchors")
def api_yoloe_anchors(req: DepthProcessRequest | None = None) -> dict:
    """YOLOE na imagem (frame atual ou image_b64) -> âncoras visuais com bbox 2D <-> volumetria 3D."""
    req = req or DepthProcessRequest()
    img = _decode_b64_image(req.image_b64) if req.image_b64 else None
    if img is None:
        raw = udp_receiver.latest_jpeg
        if not raw:
            raise HTTPException(status_code=422, detail="Sem imagem: envie image_b64 ou conecte a câmera.")
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail="Imagem inválida.")
    ekf = controller.ekf.snapshot()
    pose = {"east_m": ekf["east_m"], "north_m": ekf["north_m"], "alt_m": ekf["alt_m"],
            "yaw_deg": ekf["yaw_deg"], "roll_deg": ekf["roll_deg"], "pitch_deg": ekf["pitch_deg"]}
    res = _run_depth_yolo(img, pose, force_yolo=True)
    return {"ok": True, **res, "anchors_total": len(controller.anchors.anchors)}


@app.on_event("startup")
async def on_startup() -> None:
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    asyncio.create_task(_status_ticker())
    asyncio.create_task(_depth_ticker())
    asyncio.create_task(_capture_model_ticker())
    asyncio.create_task(_follow_ticker())
    asyncio.create_task(_follow_yolo_worker())
    asyncio.create_task(_c3_serial_supervisor())
    host = os.getenv("E88_UDP_HOST", "0.0.0.0")
    port = int(os.getenv("E88_UDP_PORT", "8888"))
    await udp_receiver.start(host=host, port=port)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    _maybe_persist_dynamic(force=True)
    _persist_dense_mesh(force=True)
    try:
        video_source.stop()
    except Exception:
        pass
    try:
        e88_native.shutdown()
    except Exception:
        pass
    await udp_receiver.stop()


@app.get("/")
def index() -> FileResponse:
    if not WEB_HTML.exists():
        raise HTTPException(status_code=404, detail="Frontend HTML not found")
    return FileResponse(
        WEB_HTML,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/status")
def get_status() -> dict:
    return _snapshot_status()


@app.get("/api/model3d")
def api_model3d() -> dict:
    """Modelo 3D para o POV sobreposto: âncoras em ENU calculadas no backend + contadores do mapa."""
    return {"ok": True, **_model3d_payload()}


@app.get("/api/events/stream")
async def api_events_stream(request: Request) -> StreamingResponse:
    """SSE: status, modelo 3D, mapa, reconhecimento, hold e wifi_soop empurrados pelo backend."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=80)
    _sse_clients.add(queue)

    async def gen():
        try:
            yield _sse_format("status", _snapshot_status())
            yield _sse_format("model", _model3d_payload())
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event, data, eid = await asyncio.wait_for(queue.get(), timeout=10.0)
                    yield f"id: {eid}\nevent: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            _sse_clients.discard(queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/vision/config")
def api_vision_config_get() -> dict:
    return {"ok": True, **controller.status_payload().get("vision", {}),
            "usage": "fluxo_otico_mapeamento_referencia_geolocalizacao"}


@app.post("/api/vision/config")
def api_vision_config_set(req: FlowConfigRequest) -> dict:
    """Escala da entrada do fluxo óptico (reduz o frame p/ performance) e fluxo óptico opcional."""
    cfg = controller.set_flow_config(req.input_scale, req.optical_flow_enabled)
    db.set_kv("vision_config", {
        "flow_input_scale": cfg["flow_input_scale"],
        "optical_flow_enabled": cfg["optical_flow_enabled"],
    })
    sent = udp_receiver.send_to_drone({
        "cmd": "vision_config",
        "flow_input_scale": cfg["flow_input_scale"],
        "optical_flow_enabled": cfg["optical_flow_enabled"],
    })
    _emit_event("vision_config", cfg, {"type": "vision_config", **cfg, "sent_to_drone": bool(sent)})
    return {"ok": True, **cfg, **_link(sent)}


# ===== Reconhecimento de localidade por similaridade de EMBEDDINGS (CNN leve, cosseno) =====
class PlaceCaptureRequest(BaseModel):
    scene: str | None = None
    name: str | None = None
    image_b64: str | None = None


class PlaceRecognizeRequest(BaseModel):
    scene: str | None = None
    image_b64: str | None = None
    top_k: int = Field(5, ge=1, le=20)
    # Cosseno sobre embeddings centralizados: 0.50 aceita a mesma cena (0.62-0.82) e rejeita ~93% das desconhecidas.
    min_score: float = Field(0.5, ge=0.0, le=1.0)
    fuse: bool = True


_last_place_frame_ts: float = 0.0


def _latest_frame_bytes() -> bytes | None:
    return udp_receiver.latest_jpeg


def _pose_meta_for_place() -> dict:
    from .geo import enu_to_latlon
    snap = controller.ekf.snapshot()
    lat = lon = None
    if controller.state.ref_lat is not None and controller.state.ref_lon is not None:
        lat, lon, _ = enu_to_latlon(float(snap["east_m"]), float(snap["north_m"]), float(snap["alt_m"]),
                                    float(controller.state.ref_lat), float(controller.state.ref_lon),
                                    float(controller.state.ref_alt or 0.0))
    return {"pose_enu": [float(snap["east_m"]), float(snap["north_m"]), float(snap["alt_m"])],
            "lat": round(lat, 7) if lat is not None else None,
            "lon": round(lon, 7) if lon is not None else None,
            "yaw_deg": float(snap["yaw_deg"])}


def _fuse_visual_place(result: dict, weight_scale: bool = True) -> dict:
    """Soma a pose do reconhecimento visual (CNN) ao Kalman dos sensores, se habilitado."""
    result["fused_pose"] = None
    if not (result.get("matched") and result.get("pose_enu") and controller.nav_visual_enabled):
        return result
    snap = controller.ekf.snapshot()
    sim = max(0.05, min(1.0, float(result.get("similarity", 0.5))))
    wv = max(0.2, min(0.75, 0.55 * sim + 0.2)) if weight_scale else 0.6
    vp = result["pose_enu"]
    fe = wv * float(vp[0]) + (1.0 - wv) * float(snap["east_m"])
    fn = wv * float(vp[1]) + (1.0 - wv) * float(snap["north_m"])
    fu = float(vp[2]) if len(vp) > 2 else float(snap["alt_m"])
    cov = max(0.8, (1.0 - sim) * 6.0 + 1.0)
    controller.ekf.set_position_enu(fe, fn, fu, cov=cov)
    controller.dynamic_dirty = True
    result["fused_pose"] = {"east_m": round(fe, 3), "north_m": round(fn, 3), "up_m": round(fu, 3),
                            "cov": round(cov, 2), "weight": round(wv, 3), "source": "visual_place_cnn"}
    return result


@app.get("/api/place/status")
def api_place_status() -> dict:
    return {"ok": True, **place_gallery.status_full(),
            "visual_reference": bool(controller.nav_visual_enabled),
            "comparison": "cosine_embeddings_only"}


@app.get("/api/place/gallery")
def api_place_gallery(scene: str | None = None) -> dict:
    entries = place_gallery.list_entries(scene)
    return {"ok": True, "count": len(entries), "entries": entries, "summary": place_gallery.summary()}


@app.post("/api/place/capture")
def api_place_capture(req: PlaceCaptureRequest) -> dict:
    """Persiste um snapshot do mapeamento: embedding CNN + pose/ângulo (imagem só como referência)."""
    scene = (req.scene or controller.state.active_scene or "mapeamento").strip()
    meta = _pose_meta_for_place()
    frame = _latest_frame_bytes()
    entry = place_gallery.add(
        scene, image_b64=req.image_b64, image_bytes=(None if req.image_b64 else frame),
        pose_enu=meta["pose_enu"], lat=meta["lat"], lon=meta["lon"], yaw_deg=meta["yaw_deg"],
        source="mapping" if controller.mapping_active else "snapshot", name=req.name,
    )
    if entry is None:
        raise HTTPException(status_code=422, detail="Sem imagem: envie image_b64 ou gere um frame da câmera (UDP/RTSP).")
    summary = place_gallery.summary()
    _emit_event("place", {"action": "capture", "entry": entry, "summary": summary},
                {"type": "place", "action": "capture", "entry": entry, "summary": summary})
    return {"ok": True, "entry": entry, "summary": summary}


@app.post("/api/place/recognize")
def api_place_recognize(req: PlaceRecognizeRequest) -> dict:
    """Compara o embedding do frame (cosseno) com a galeria e devolve a pose do lugar conhecido."""
    scene = req.scene or controller.state.active_scene or None
    frame = None if req.image_b64 else _latest_frame_bytes()
    if frame is None and not req.image_b64:
        raise HTTPException(status_code=422, detail="Sem imagem: envie image_b64 ou gere um frame da câmera (UDP/RTSP).")
    result = place_gallery.recognize(None, image_b64=req.image_b64, image_bytes=frame,
                                     scene=scene, top_k=req.top_k, min_score=req.min_score)
    if result is None:
        raise HTTPException(status_code=404, detail="Galeria visual vazia para a cena (mapeie/capture imagens primeiro).")
    if req.fuse:
        result = _fuse_visual_place(result)
    result["ok"] = True
    result["ekf"] = controller.ekf.snapshot()
    _emit_event("place", {"action": "recognize", "result": result},
                {"type": "place", "action": "recognize", "result": result})
    return result


@app.delete("/api/place/gallery/{entry_id}")
def api_place_gallery_delete(entry_id: str, scene: str | None = None) -> dict:
    scene_name = scene or controller.state.active_scene or "mapeamento"
    removed = place_gallery.remove(scene_name, entry_id)
    return {"ok": removed, "summary": place_gallery.summary()}


@app.get("/api/place/image/{scene}/{entry_id}")
def api_place_image(scene: str, entry_id: str) -> FileResponse:
    slug = place_gallery._slug(scene)
    candidates = list((place_gallery.root / slug).glob(f"{entry_id}.*"))
    if not candidates:
        for p in place_gallery.root.glob(f"*/{entry_id}.*"):
            candidates.append(p)
            break
    if not candidates:
        raise HTTPException(status_code=404, detail="Imagem não encontrada")
    return FileResponse(candidates[0], media_type="image/jpeg")


@app.get("/api/udp/status")
def api_udp_status() -> dict:
    return udp_receiver.status()


@app.post("/api/udp/configure")
async def api_udp_configure(req: UdpConfigRequest) -> dict:
    return await udp_receiver.start(host=req.host, port=req.port)


@app.get("/stream/drone.mjpg")
async def stream_drone_mjpg() -> StreamingResponse:
    async def generator():
        last_ts = 0.0
        while True:
            frame = udp_receiver.latest_jpeg
            ts = udp_receiver.latest_frame_ts
            # MJPEG só carrega JPEG de verdade; RAW_GRAY vai só p/ WS com seu mime.
            if frame is not None and ts != last_ts and udp_receiver.latest_mime == "image/jpeg":
                last_ts = ts
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/arm")
def api_arm(req: ArmRequest) -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "arm", "arm": req.arm})
    return {**controller.set_arm(req.arm), **_link(sent)}


@app.post("/api/mode")
def api_mode(req: ModeRequest) -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "mode", "mode": req.mode.value})
    return {**controller.set_mode(req.mode), **_link(sent)}


def _native_maybe(action: str) -> dict | None:
    """Encaminha a acao ao link UDP nativo E88 quando habilitado e suportado pelo perfil."""
    st = e88_native.status()
    if not st["config"].get("enabled"):
        return None
    caps = st.get("profile_spec", {}).get("capabilities") or []
    if action not in caps:
        return {"ok": False, "error": "unsupported_by_profile", "action": action}
    return e88_native.action(action)


def _lifecycle(cmd: str, payload: dict, native_action: str | None = None) -> dict:
    sent = udp_receiver.send_to_drone(payload)
    out = {**_link(sent)}
    nat = _native_maybe(native_action) if native_action else None
    if nat is not None:
        out["native"] = nat
    return out


class TakeoffRequest(BaseModel):
    alt_m: float = Field(1.5, ge=0.3, le=30.0)


@app.post("/api/e88/ligar")
def api_e88_ligar() -> dict:
    """Botao unico 'LIGAR / PAREAR': com C3 presente e bridge saudavel usa o bridge C3
    (base fica na rede local); sem C3 usa UDP direto (base no Wi-Fi do drone). Arma/FREE,
    calibra giro (0x80) -> destrava helice (0x40) e inicia o video RTSP do perfil."""
    global _c3_manual_disconnect
    _c3_manual_disconnect = False
    # 1) serial do C3 (auto: detecta a porta pelo VID/descricao, com reconexao automatica)
    if not c3_serial.connected:
        try:
            _pref = str(db.get_kv("c3_serial_port") or "COM6")
            _port = Esp32C3SerialBridge.auto_detect_port(preferred=_pref) or _pref
            if c3_serial.connect(_port, 115200).get("ok"):
                db.set_kv("c3_serial_port", _port)
        except Exception:
            pass
    time.sleep(0.3)
    ser_st = c3_serial.status()
    c3_serial_ok = bool(ser_st.get("connected")) and ("timeout" not in str(ser_st.get("last_error") or "").lower())
    if c3_serial.connected and not c3_serial_ok:
        c3_serial.disconnect()
    # 2) ponte C3: manda a rede salva e espera conectar (se o C3 estiver presente e saudavel)
    saved = db.get_kv("c3_bridge_config")
    bridge_ok = False
    if c3_serial_ok and isinstance(saved, dict) and saved.get("ssid"):
        st = _c3_bridge_status or {}
        fresh = (time.time() - float(c3_serial.status().get("last_rx_ts") or 0.0)) < 8.0
        if not (fresh and st.get("wifi") and st.get("state") == "connected"):
            sent = c3_serial.send_packet({"type": "bridge_config", "ssid": saved["ssid"], "pass": saved.get("pass", ""),
                                          "host": saved.get("host", "192.168.1.1"), "port": int(saved.get("port", 7099)),
                                          "video_port": int(saved.get("video_port", 8888)), "video": False})
            if sent:
                for _ in range(16):
                    time.sleep(0.5)
                    st = _c3_bridge_status or {}
                    if st.get("wifi") and st.get("state") == "connected":
                        break
        bridge_ok = bool((_c3_bridge_status or {}).get("wifi") and (_c3_bridge_status or {}).get("state") == "connected"
                         and c3_serial.connected)
    # 3) link nativo: C3 bridge quando a ponte esta de pe; senao UDP direto da base
    transport = "c3" if bridge_ok else "udp"
    e88_native.configure(enabled=True, transport=transport, allow_flight_commands=True, deadman=True)
    _persist_native_config()
    # 4) arma/FREE + sequencia calibrar giro -> destravar helice
    controller.set_mode(FlightMode.FREE)
    controller.set_arm(True)
    native = e88_native.start_sequence()
    # 5) video da camera do drone (RTSP do perfil). Reconecta sozinho quando acessivel.
    try:
        spec = E88_NATIVE_PROFILES.get(str(e88_native.status()["config"].get("profile")), {})
        vurl = str(spec.get("video_url") or "")
        if vurl:
            vst = video_source.status()
            if vst.get("source_url") != vurl:
                video_source.configure(vurl)
            if not vst.get("running"):
                video_source.start(vurl)
            db.set_kv("video_source", {"url": vurl, "running": True})
    except Exception:
        pass
    return {"ok": bool(native and native.get("ok")), "armed": True, "mode": "FREE",
            "transport": transport, "bridge": dict(_c3_bridge_status), "native": native,
            "hint": "PRONTO: empurre o throttle para cima (▲ Subir) para decolar"}


@app.post("/api/unlock")
def api_unlock() -> dict:
    """Recurso DESTRAVAR HELICE (igual ao controle fisico): garante link nativo ligado,
    zera sticks, calibra giro (0x80) e envia unlock (0x40) sem decolar."""
    st = e88_native.status()
    cfg = st["config"]
    if not cfg.get("enabled"):
        e88_native.configure(enabled=True, transport=cfg.get("transport", "udp"),
                             allow_flight_commands=True, deadman=True)
        _persist_native_config()
    controller.set_mode(FlightMode.FREE)
    controller.set_arm(True)
    # Eixos neutros: o comando de unlock nao pode sair com stick/trim puxando.
    try:
        controller.set_rc(RcSetpoint())
        e88_native.set_rc(0.0, 0.0, 0.0, 0.0)
    except Exception:
        pass
    # Ordem do controle fisico: calibrar giro primeiro, depois destravar helice.
    steps = []
    cal = e88_native.action("calibrate_gyro")
    steps.append({"action": "calibrate_gyro", **cal})
    if cal.get("ok"):
        time.sleep(float(cal.get("duration_ms", 2000)) / 1000.0 + 0.12)
    native = e88_native.action("unlock")
    steps.append({"action": "unlock", **native})
    if str(cfg.get("profile")) == "e88pro_7099_legacy9":
        # TC 9 bytes: o unlock que girou na bancada foi com 0x20 apos o 0x40 (ver start_sequence).
        alt = e88_native.action("return_home")
        steps.append({"action": "return_home", **alt})
        if alt.get("ok"):
            time.sleep(float(alt.get("duration_ms", 320)) / 1000.0 + 0.12)
    ok = bool(native and native.get("ok"))
    return {"ok": ok, "armed": True, "mode": "FREE", "native": native, "steps": steps,
            "hint": ("hélices destravadas; empurre o throttle para cima para subir" if ok
                     else f"falha ao destravar: {(native or {}).get('error', 'link indisponivel')}")}


@app.post("/api/takeoff")
def api_takeoff(req: TakeoffRequest | None = None) -> dict:
    """Decolar: exige ARM previo; envia takeoff (JSON UDP) e acao nativa quando habilitada."""
    req = req or TakeoffRequest()
    if not controller.state.armed:
        raise HTTPException(status_code=409, detail="requires_armed")
    controller.set_mode(FlightMode.HOVER)
    return {"ok": True, "cmd": "takeoff", "alt_m": req.alt_m, "mode": "HOVER",
            **_lifecycle("takeoff", {"cmd": "takeoff", "alt_m": req.alt_m}, native_action="takeoff")}


@app.post("/api/land")
def api_land() -> dict:
    """Pousar (sempre permitido, mesmo desarmado): envia land; RTL/missao param."""
    controller.set_mode(FlightMode.LAND)
    return {"ok": True, "cmd": "land", "mode": "LAND",
            **_lifecycle("land", {"cmd": "land"}, native_action="land")}


@app.post("/api/hover")
def api_hover() -> dict:
    """Pairar (hover): mantem posicao/altitude."""
    controller.set_mode(FlightMode.HOVER)
    return {"ok": True, "cmd": "hover", "mode": "HOVER",
            **_lifecycle("hover", {"cmd": "hover"}, native_action="altitude_hold_on")}


@app.post("/api/rtl")
def api_rtl() -> dict:
    """Retornar para casa (RTL)."""
    controller.set_mode(FlightMode.RTL)
    return {"ok": True, "cmd": "rtl", "mode": "RTL",
            **_lifecycle("rtl", {"cmd": "rtl"}, native_action="return_home")}


@app.post("/api/emergency_stop")
def api_emergency_stop() -> dict:
    """Parada de emergencia: corta motores (pode causar queda). Sempre permitido."""
    controller.stop_all_motors()
    controller.set_mode(FlightMode.IDLE)
    controller.set_arm(False)
    return {"ok": True, "cmd": "emergency_stop", "armed": False, "mode": "IDLE",
            "warning": "corte de motores; nao equivale a pouso controlado",
            **_lifecycle("emergency_stop", {"cmd": "emergency_stop"}, native_action="emergency_stop")}


@app.post("/api/scan/stop")
def api_scan_stop() -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "scan_stop"})
    return {"ok": True, "cmd": "scan_stop", **_link(sent)}


@app.post("/api/start")
def api_start() -> dict:
    """Ligar/parear o drone (simula o botao do controle com as luzes piscando):
    arma + modo FREE no link JSON e roda a sequencia do perfil no link nativo (unlock/giro/hold)."""
    controller.set_arm(True)
    controller.set_mode(FlightMode.FREE)
    sent_arm = udp_receiver.send_to_drone({"cmd": "arm", "arm": True})
    sent_mode = udp_receiver.send_to_drone({"cmd": "mode", "mode": "FREE"})
    native = None
    if e88_native.status()["config"].get("enabled"):
        native = e88_native.start_sequence()
    return {"ok": True, "armed": True, "mode": "FREE",
            "sent_arm": bool(sent_arm), "sent_mode": bool(sent_mode),
            **_link(sent_arm or sent_mode), "native": native,
            "hint": "agora use o direcional (throttle para cima) para decolar"}


class RcPulseRequest(BaseModel):
    axis: str = Field(..., pattern="^(throttle|yaw|pitch|roll)$")
    direction: str = Field(..., pattern="^(up|down|left|right)$")
    value: float = Field(0.35, ge=0.05, le=1.0)
    duration_ms: int = Field(600, ge=80, le=4000)


_app_pulse_timer: threading.Timer | None = None


def _rc_pulse_release() -> None:
    try:
        rc = RcSetpoint()
        controller.set_rc(rc)
        udp_receiver.send_to_drone({"cmd": "rc", **rc.model_dump()})
    except Exception:
        pass
    try:
        if e88_native.status()["config"].get("enabled"):
            e88_native.set_rc(0.0, 0.0, 0.0, 0.0)
    except Exception:
        pass


@app.post("/api/rc/pulse")
def api_rc_pulse(req: RcPulseRequest) -> dict:
    """Pulso de eixo do direcional na tela (simula empurrar e soltar o stick):
    segura o valor por duration_ms e volta ao neutro. Vai p/ link JSON e nativo (se ligado)."""
    global _app_pulse_timer
    sign = -1.0 if req.direction in ("down", "left") else 1.0
    vals = {"throttle": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    vals[req.axis] = sign * float(req.value)
    rc = RcSetpoint(**vals)
    res = controller.set_rc(rc)
    sent = False
    if res.get("accepted"):
        sent = udp_receiver.send_to_drone({"cmd": "rc", **rc.model_dump()})
    native_rc = None
    if e88_native.status()["config"].get("enabled"):
        native_rc = e88_native.set_rc(vals["roll"], vals["pitch"], vals["throttle"], vals["yaw"])
    if _app_pulse_timer is not None:
        try:
            _app_pulse_timer.cancel()
        except Exception:
            pass
    _app_pulse_timer = threading.Timer(float(req.duration_ms) / 1000.0, _rc_pulse_release)
    _app_pulse_timer.daemon = True
    _app_pulse_timer.start()
    accepted = bool(res.get("accepted") or (native_rc and native_rc.get("ok")))
    return {"ok": accepted, "accepted": bool(res.get("accepted")), "rc": rc.model_dump(),
            "duration_ms": req.duration_ms, "sent_to_drone": bool(sent),
            "native_rc": native_rc, **_link(sent),
            "reason": res.get("reason") if not res.get("accepted") else None}


class E88RemoteBindingsRequest(BaseModel):
    bindings: dict[str, dict[str, str]] = Field(default_factory=dict)


@app.get("/api/e88/remote/bindings")
def api_e88_remote_bindings_get() -> dict:
    """Vinculos de teclado/gamepad do Controle E88 persistidos no banco (kv_store)."""
    saved = db.get_kv("e88_remote_bindings")
    ok = isinstance(saved, dict)
    return {"ok": True, "persisted": ok, "bindings": saved if ok else {}}


@app.post("/api/e88/remote/bindings")
def api_e88_remote_bindings_set(req: E88RemoteBindingsRequest) -> dict:
    clean: dict[str, dict[str, str]] = {}
    for act, b in (req.bindings or {}).items():
        if not isinstance(b, dict):
            continue
        clean[str(act)] = {"key": str(b.get("key") or ""), "gp": str(b.get("gp") or "")}
    db.set_kv("e88_remote_bindings", clean)
    return {"ok": True, "persisted": True, "count": len(clean), "bindings": clean}


class E88NativeConfigRequest(BaseModel):
    enabled: bool | None = None
    profile: str | None = None
    host: str | None = None
    port: int | None = None
    rate_hz: int | None = None
    gear: int | None = None
    deadman: bool | None = None
    deadman_timeout_ms: int | None = None
    allow_flight_commands: bool | None = None
    camera_front_code: int | None = None
    camera_bottom_code: int | None = None
    transport: str | None = Field(default=None, pattern="^(udp|c3)$")


class E88NativeRcRequest(BaseModel):
    roll: float = Field(0.0, ge=-1.0, le=1.0)
    pitch: float = Field(0.0, ge=-1.0, le=1.0)
    throttle: float = Field(0.0, ge=-1.0, le=1.0)
    yaw: float = Field(0.0, ge=-1.0, le=1.0)


class E88NativeActionRequest(BaseModel):
    action: str
    headless: bool = False


def _persist_native_config() -> None:
    try:
        db.set_kv("e88_native_config", dict(e88_native.status()["config"]))
    except Exception:
        pass


@app.get("/api/e88/native/status")
def api_e88_native_status() -> dict:
    return {"ok": True, **e88_native.status(), "profiles": E88_NATIVE_PROFILES}


@app.post("/api/e88/native/config")
def api_e88_native_config(req: E88NativeConfigRequest) -> dict:
    """Seleciona o perfil UDP nativo E88 (legacy9/gl21/wifi8) e liga/desliga o link."""
    try:
        st = e88_native.configure(**req.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _persist_native_config()
    return {"ok": True, **st}


@app.post("/api/e88/native/rc")
def api_e88_native_rc(req: E88NativeRcRequest) -> dict:
    """Eixos normalizados [-1,1] para o link nativo (deadman zera apos timeout)."""
    if not e88_native.status()["config"].get("enabled"):
        raise HTTPException(status_code=409, detail="native_link_disabled")
    res = e88_native.set_rc(req.roll, req.pitch, req.throttle, req.yaw)
    return {"ok": True, **res}


@app.post("/api/e88/native/action")
def api_e88_native_action(req: E88NativeActionRequest) -> dict:
    """Acao binaria nativa: takeoff, land, emergency_stop, flip, camera_front/bottom, etc."""
    res = e88_native.action(req.action, headless=req.headless)
    if not res.get("ok"):
        raise HTTPException(status_code=409, detail=res.get("error", "rejected"))
    return {"ok": True, **res}


@app.post("/api/e88/native/stop")
def api_e88_native_stop() -> dict:
    e88_native.shutdown()
    _persist_native_config()
    return {"ok": True, **e88_native.status()}


def _command_catalog() -> list[dict[str, Any]]:
    """Mapa completo dos comandos que a base sabe enviar (JSON UDP + nativo E88)."""
    return [
        # pre-flighto / link
        {"id": "arm", "phase": "preflight", "label": "Armar motores", "method": "POST", "endpoint": "/api/arm", "body": {"arm": True}, "udp": {"cmd": "arm", "arm": True}},
        {"id": "disarm", "phase": "preflight", "label": "Desarmar motores", "method": "POST", "endpoint": "/api/arm", "body": {"arm": False}, "udp": {"cmd": "arm", "arm": False}},
        {"id": "cal_imu", "phase": "preflight", "label": "Calibrar giroscópio/IMU", "method": "POST", "endpoint": "/api/calibration/gyro", "body": {}, "udp": {"cmd": "cal_imu"}},
        {"id": "cal_mag", "phase": "preflight", "label": "Calibrar bússola", "method": "POST", "endpoint": "/api/cal/mag", "body": {}, "udp": {"cmd": "cal_mag"}},
        {"id": "diag_flow", "phase": "preflight", "label": "Diagnóstico fluxo óptico", "method": "POST", "endpoint": "/api/diag/flow", "body": {}, "udp": {"cmd": "diag_flow"}},
        {"id": "diag_baro_gps", "phase": "preflight", "label": "Diagnóstico barômetro/GPS", "method": "POST", "endpoint": "/api/diag/baro_gps", "body": {}, "udp": {"cmd": "diag_baro_gps"}},
        {"id": "fw_reboot", "phase": "preflight", "label": "Reiniciar firmware", "method": "POST", "endpoint": "/api/fw/reboot", "body": {}, "udp": {"cmd": "fw_reboot"}},
        {"id": "trim", "phase": "preflight", "label": "Trim dos eixos", "method": "POST", "endpoint": "/api/trim", "body": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0}, "udp": {"cmd": "trim", "trim": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0}}},
        {"id": "motor_test", "phase": "preflight", "label": "Teste de motor (desarmado)", "method": "POST", "endpoint": "/api/motor/test", "body": {"channel": 1, "duty": 0.1, "duration_s": 1.5}, "udp": {"cmd": "motor_test", "channel": 1, "duty": 0.1, "duration_s": 1.5}},
        {"id": "motor_start_all", "phase": "preflight", "label": "Motor start all (bancada)", "method": "POST", "endpoint": "/api/motor/start_all", "body": {"throttle": 0.15}, "udp": {"cmd": "motor_start_all", "throttle": 0.15}},
        {"id": "c3_serial_connect", "phase": "preflight", "label": "Conectar ESP32-C3 (USB serial)", "method": "POST", "endpoint": "/api/c3/serial/connect", "body": {"port": "COM6", "baudrate": 115200}, "udp": None},
        {"id": "s3_sync_map", "phase": "preflight", "label": "Enviar mapa ao S3 (C3)", "method": "POST", "endpoint": "/api/s3/sync-map", "body": {"max_anchors": 48, "max_fingerprints": 64, "waypoints": []}, "udp": None},
        # ligar/parear (como botao do controle com luzes piscando)
        {"id": "start", "phase": "preflight", "label": "Ligar/Parear (botão do controle)", "method": "POST", "endpoint": "/api/start", "body": {}, "udp": {"cmd": "arm", "arm": True}, "native_action": "unlock/calibrate_gyro (sequência do perfil)"},
        {"id": "rc_pulse", "phase": "flight", "label": "Direcional na tela (throttle/yaw/pitch/roll)", "method": "POST", "endpoint": "/api/rc/pulse", "body": {"axis": "throttle", "direction": "up", "value": 0.35, "duration_ms": 600}, "udp": {"cmd": "rc", "throttle": 0.35}},
        {"id": "unlock_props", "phase": "preflight", "label": "Destravar hélices (unlock 0x40)", "method": "POST", "endpoint": "/api/unlock", "body": {}, "udp": None, "native_action": "unlock"},
        # decolagem
        {"id": "takeoff", "phase": "takeoff", "label": "Decolar (exige ARM)", "method": "POST", "endpoint": "/api/takeoff", "body": {"alt_m": 1.5}, "udp": {"cmd": "takeoff", "alt_m": 1.5}, "native_action": "takeoff"},
        {"id": "hover", "phase": "takeoff", "label": "Pairar (hover)", "method": "POST", "endpoint": "/api/hover", "body": {}, "udp": {"cmd": "hover"}, "native_action": "altitude_hold_on"},
        # voo manual / modos
        {"id": "rc", "phase": "flight", "label": "RC manual (arma + Livre/Pairar)", "method": "POST", "endpoint": "/api/rc", "body": {"throttle": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}, "udp": {"cmd": "rc", "throttle": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}},
        {"id": "mode_free", "phase": "flight", "label": "Modo Livre (IDLE/FREE)", "method": "POST", "endpoint": "/api/mode", "body": {"mode": "FREE"}, "udp": {"cmd": "mode", "mode": "FREE"}},
        {"id": "mode_route", "phase": "flight", "label": "Modo Missão (ROUTE)", "method": "POST", "endpoint": "/api/mode", "body": {"mode": "ROUTE"}, "udp": {"cmd": "mode", "mode": "ROUTE"}},
        {"id": "mode_hover", "phase": "flight", "label": "Modo HOVER", "method": "POST", "endpoint": "/api/mode", "body": {"mode": "HOVER"}, "udp": {"cmd": "mode", "mode": "HOVER"}},
        {"id": "mode_rtl", "phase": "flight", "label": "Modo RTL", "method": "POST", "endpoint": "/api/mode", "body": {"mode": "RTL"}, "udp": {"cmd": "mode", "mode": "RTL"}},
        {"id": "mode_land", "phase": "landing", "label": "Modo LAND", "method": "POST", "endpoint": "/api/mode", "body": {"mode": "LAND"}, "udp": {"cmd": "mode", "mode": "LAND"}},
        {"id": "rtl", "phase": "landing", "label": "Retornar para casa", "method": "POST", "endpoint": "/api/rtl", "body": {}, "udp": {"cmd": "rtl"}, "native_action": "return_home"},
        {"id": "scan_step", "phase": "flight", "label": "Varredura em passos (giro)", "method": "POST", "endpoint": "/api/scan/step", "body": {"step_deg": 45.0, "dwell_ms": 350, "capture_scan": True}, "udp": {"cmd": "scan_step", "step_deg": 45.0, "dwell_ms": 350, "capture_scan": True}},
        {"id": "scan_stop", "phase": "flight", "label": "Parar varredura", "method": "POST", "endpoint": "/api/scan/stop", "body": {}, "udp": {"cmd": "scan_stop"}},
        {"id": "nudge_right", "phase": "flight", "label": "Deslocar à direita (par pseudo-estéreo)", "method": "POST", "endpoint": "/api/mapping/pairs/start", "body": {"step_deg": 45.0, "dwell_ms": 350}, "udp": {"cmd": "nudge_right", "meters": 0.12, "settle_ms": 350, "step": 0}},
        {"id": "follow_lock", "phase": "flight", "label": "Travar alvo (follow, base ligada)", "method": "POST", "endpoint": "/api/follow/lock", "body": {"x": 320, "y": 240}, "udp": None},
        {"id": "follow_control", "phase": "flight", "label": "Ligar/desligar controle do follow", "method": "POST", "endpoint": "/api/follow/control", "body": {"enabled": True}, "udp": None},
        {"id": "follow_release", "phase": "flight", "label": "Soltar alvo do follow", "method": "POST", "endpoint": "/api/follow/release", "body": {}, "udp": None},
        {"id": "hold_map", "phase": "flight", "label": "Pairar mapeando", "method": "POST", "endpoint": "/api/hold/map", "body": {"step_deg": 45.0, "dwell_ms": 350, "capture_scan": True}, "udp": {"cmd": "hold"}},
        {"id": "hold_stop", "phase": "flight", "label": "Parar hold mapeando", "method": "POST", "endpoint": "/api/hold/stop", "body": {}, "udp": {"cmd": "scan_stop"}},
        {"id": "recognize_start", "phase": "flight", "label": "Reconhecer localidade", "method": "POST", "endpoint": "/api/recognize/start", "body": {"step_deg": 45.0, "dwell_ms": 350, "capture_scan": True}, "udp": {"cmd": "scan_step", "purpose": "recognition"}},
        {"id": "recognize_stop", "phase": "flight", "label": "Parar reconhecimento", "method": "POST", "endpoint": "/api/recognize/stop", "body": {}, "udp": {"cmd": "scan_stop"}},
        {"id": "route_upload", "phase": "mission", "label": "Enviar missão (waypoints)", "method": "POST", "endpoint": "/api/route/upload", "body": {"waypoints": []}, "udp": {"cmd": "route_upload", "waypoints": []}},
        {"id": "route_start", "phase": "mission", "label": "Iniciar missão", "method": "POST", "endpoint": "/api/route/start", "body": {}, "udp": {"cmd": "route_start"}},
        {"id": "route_stop", "phase": "mission", "label": "Abortar missão", "method": "POST", "endpoint": "/api/route/stop", "body": {}, "udp": {"cmd": "route_stop"}},
        # pouso / seguranca
        {"id": "land", "phase": "landing", "label": "Pousar", "method": "POST", "endpoint": "/api/land", "body": {}, "udp": {"cmd": "land"}, "native_action": "land"},
        {"id": "emergency_stop", "phase": "safety", "label": "Parada de emergência (corta motores)", "method": "POST", "endpoint": "/api/emergency_stop", "body": {}, "udp": {"cmd": "emergency_stop"}, "native_action": "emergency_stop"},
        {"id": "motor_stop_all", "phase": "safety", "label": "Parar todos os motores", "method": "POST", "endpoint": "/api/motor/stop_all", "body": {}, "udp": {"cmd": "motor_stop_all"}},
        # configuracao / nativo
        {"id": "e88_native_config", "phase": "native", "label": "Configurar perfil nativo E88", "method": "POST", "endpoint": "/api/e88/native/config", "body": {"enabled": True, "profile": "e88pro_7099_legacy9", "host": "192.168.1.1", "port": 7099, "allow_flight_commands": True}, "udp": None},
        {"id": "e88_native_action", "phase": "native", "label": "Ação nativa E88 (takeoff/land/emergency/camera/...)", "method": "POST", "endpoint": "/api/e88/native/action", "body": {"action": "takeoff"}, "udp": None},
        {"id": "e88_native_rc", "phase": "native", "label": "RC nativo E88 (frames binários)", "method": "POST", "endpoint": "/api/e88/native/rc", "body": {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}, "udp": None},
        {"id": "e88_raw", "phase": "native", "label": "Comando bruto JSON (passthrough)", "method": "POST", "endpoint": "/api/e88/command", "body": {"source": "base", "cmd": {"cmd": "raw"}}, "udp": None},
    ]


@app.get("/api/commands")
def api_commands() -> dict:
    """Catálogo completo de comandos que a base sabe enviar (do arm ao pouso)."""
    cmds = _command_catalog()
    phases: dict[str, int] = {}
    for c in cmds:
        phases[c["phase"]] = phases.get(c["phase"], 0) + 1
    return {"ok": True, "count": len(cmds), "phases": phases,
            "json_link": {"target": udp_receiver.status().get("drone_addr"),
                          "listening": udp_receiver.status().get("listening")},
            "native_link": {"enabled": bool(e88_native.status()["config"].get("enabled")),
                            "profile": e88_native.status()["config"].get("profile")},
            "commands": cmds}


class FollowLockRequest(BaseModel):
    x: float
    y: float
    class_name: str | None = None
    bbox: list[float] | None = None


class FollowControlRequest(BaseModel):
    enabled: bool


def _follow_fill_target_enu() -> dict | None:
    """Preenche alvo ENU do follow a partir de âncora com volumetria da mesma classe (se houver)."""
    st = follow_tracker.status_dict()
    if not st.get("active"):
        return None
    cls = st.get("class_name")
    ref_lat, ref_lon = controller.state.ref_lat, controller.state.ref_lon
    if ref_lat is None or ref_lon is None:
        return st.get("target_enu")
    from .geo import latlon_to_enu
    for a in controller.anchors.anchors.values():
        if str(getattr(a, "class_name", "")) != str(cls):
            continue
        sm = getattr(a, "size_m", None)
        if not sm or len(sm) != 3:
            continue
        e, n, u = latlon_to_enu(a.lat, a.lon, a.z, ref_lat, ref_lon, controller.state.ref_alt or 0.0)
        follow_tracker.set_target_enu([e, n, u], [float(v) for v in sm])
        return follow_tracker.package().get("target_enu")
    return st.get("target_enu")


@app.post("/api/follow/lock")
def api_follow_lock(req: FollowLockRequest) -> dict:
    """Trava o objeto sob o clique (x,y em pixel da câmera) NA HORA. Se o clique cai numa
    detecção YOLOE ao vivo (ou o frontend manda a caixa clicada), trava já com classe+bbox
    reais; senão cai na caixa por ponto + LK/Kalman. O snap YOLOE assíncrono refina a mesma
    trava no frame do lock (classe/tamanho/centro)."""
    global _follow_snap_req, _follow_snap_state
    frame = _decode_latest_frame()
    if frame is None:
        raise HTTPException(status_code=422, detail="Sem frame da câmera (UDP/RTSP): não dá para travar o alvo.")
    fh, fw = frame.shape[:2]
    now = time.monotonic()
    dets: list[dict] = []
    # 1) detecções YOLOE ao vivo recentes (mesmas caixas desenhadas/clicáveis no frontend)
    if (_yolo_live_dets and _yolo_live_ts and (now - _yolo_live_ts) <= 2.5
            and _yolo_live_size == [int(fw), int(fh)]):
        dets = list(_yolo_live_dets)
    # 2) caixa da detecção clicada enviada pelo frontend (mais específica; vale mesmo se
    #    a inferência acabou de completar e o cache ainda não foi atualizado)
    if req.bbox and len(req.bbox) == 4:
        try:
            b = [float(v) for v in req.bbox]
            if b[2] > b[0] and b[3] > b[1] and b[0] - 2 <= req.x <= b[2] + 2 and b[1] - 2 <= req.y <= b[3] + 2:
                dets.append({"class_name": req.class_name or "objeto", "confidence": None, "bbox": b})
        except Exception:
            pass
    status = follow_tracker.lock(frame, (req.x, req.y), dets)
    _follow_fill_target_enu()
    locked_cls = status.get("class_name")
    if yoloe_finder.config.get("enabled"):
        _follow_snap_req = {"gen": follow_tracker.generation, "frame": frame,
                            "x": float(req.x), "y": float(req.y),
                            "class_name": locked_cls if locked_cls != "ponto" else None}
        _follow_snap_state = "pending"
    else:
        _follow_snap_req = None
        _follow_snap_state = "off"
    return {"ok": True, **follow_tracker.status_dict(), "package": follow_tracker.package(),
            "snap_pending": _follow_snap_state == "pending", "snap_state": _follow_snap_state}


@app.post("/api/follow/release")
def api_follow_release() -> dict:
    global _follow_control_enabled, _follow_snap_req, _follow_snap_state
    was = _follow_control_enabled
    _follow_snap_req = None
    _follow_snap_state = "off"
    status = follow_tracker.release()
    _follow_control_enabled = False
    if was:
        _follow_send_rc(0.0, 0.0, force=True)
    return {"ok": True, **status, "control_enabled": False}


@app.get("/api/follow/status")
def api_follow_status() -> dict:
    age = (time.monotonic() - _yolo_live_ts) * 1000.0 if _yolo_live_ts else None
    return {"ok": True, **follow_tracker.status_dict(),
            "snap_pending": bool(_follow_snap_req is not None or _follow_snap_busy),
            "snap_state": _follow_snap_state,
            "yolo_enabled": bool(yoloe_finder.config.get("enabled")),
            "yolo_infer_ms": round(_yolo_live_ms, 1),
            "yolo_age_ms": round(age, 0) if age is not None else None,
            "yolo_detections": len(_yolo_live_dets),
            "control_enabled": bool(_follow_control_enabled), "last_cmd": dict(_follow_last_cmd)}


@app.get("/api/follow/detections")
def api_follow_detections() -> dict:
    """Detecções YOLOE ao vivo (caixas clicáveis no frontend) + estado do tracker."""
    now = time.monotonic()
    age = (now - _yolo_live_ts) * 1000.0 if _yolo_live_ts else None
    st = follow_tracker.status_dict()
    return {"ok": True, "enabled": bool(yoloe_finder.config.get("enabled")),
            "detections": [{k: d.get(k) for k in ("class_name", "confidence", "bbox")} for d in _yolo_live_dets],
            "frame_size": list(_yolo_live_size) if _yolo_live_size else None,
            "age_ms": round(age, 0) if age is not None else None,
            "infer_ms": round(_yolo_live_ms, 1),
            "busy": bool(_follow_snap_busy),
            "tracker": {"active": bool(st.get("active")), "state": st.get("state"),
                        "class_name": st.get("class_name"), "bbox": st.get("bbox"),
                        "center": st.get("center"), "coast": st.get("coast"),
                        "cv_tracker": st.get("cv_tracker")}}


@app.post("/api/follow/control")
def api_follow_control(req: FollowControlRequest) -> dict:
    global _follow_control_enabled
    _follow_control_enabled = bool(req.enabled)
    if not _follow_control_enabled:
        _follow_send_rc(0.0, 0.0, force=True)
    return {"ok": True, "control_enabled": _follow_control_enabled, **follow_tracker.status_dict()}


@app.get("/api/follow/package")
def api_follow_package() -> dict:
    return {"ok": True, "package": follow_tracker.package(), **follow_tracker.status_dict()}


@app.post("/api/rc")
def api_rc(req: RcSetpoint) -> dict:
    global _follow_control_enabled
    # Comando manual do operador (eixo != 0) cancela o controle do follow na hora.
    if _follow_control_enabled and max(abs(req.yaw), abs(req.pitch), abs(req.roll), abs(req.throttle)) > 0.05:
        _follow_control_enabled = False
    res = controller.set_rc(req)
    sent = False
    if res.get("accepted"):
        sent = udp_receiver.send_to_drone({"cmd": "rc", **req.model_dump()})
    native_rc = None
    if e88_native.status()["config"].get("enabled"):
        if res.get("accepted"):
            native_rc = e88_native.set_rc(req.roll, req.pitch, req.throttle, req.yaw)
        else:
            e88_native.set_rc(0.0, 0.0, 0.0, 0.0)  # garante neutro se o RC foi rejeitado
    out = {**res, **_link(sent)}
    if native_rc is not None:
        out["native_rc"] = native_rc
    return out


@app.post("/api/scan/step")
def api_scan_step(req: StepScanConfig) -> dict:
    """Mapear: gira em passos de graus (varredura) — SLAM só para construir o cenário 3D."""
    res = controller.trigger_step_scan(req)
    sent = udp_receiver.send_to_drone({"cmd": "scan_step", **req.model_dump()})
    return {**res, "purpose": "mapping", **_link(sent)}


class NavConfigRequest(BaseModel):
    wifi_reference: bool | None = None
    visual_reference: bool | None = None


@app.get("/api/nav/config")
def api_nav_config() -> dict:
    return {
        "ok": True,
        "sensor_kalman": True,
        "wifi_reference": bool(controller.nav_wifi_enabled),
        "visual_reference": bool(controller.nav_visual_enabled),
        "sources": controller.status_payload()["nav"]["sources"],
        "visual_slam_navigation": False,
    }


@app.post("/api/nav/config")
def api_nav_config_set(req: NavConfigRequest) -> dict:
    """Fontes opcionais de referência na navegação: RSSI Wi-Fi e reconhecimento visual CNN."""
    if req.wifi_reference is not None:
        controller.set_nav_wifi(req.wifi_reference)
    if req.visual_reference is not None:
        controller.set_nav_visual(req.visual_reference)
    db.set_kv("nav_config", {"wifi_reference": controller.nav_wifi_enabled,
                             "visual_reference": controller.nav_visual_enabled})
    out = {"ok": True, "sensor_kalman": True,
           "wifi_reference": bool(controller.nav_wifi_enabled),
           "visual_reference": bool(controller.nav_visual_enabled),
           "sources": controller.status_payload()["nav"]["sources"],
           "visual_slam_navigation": False}
    _emit_event("nav_config", out, {"type": "nav_config", **out})
    return out


@app.get("/api/anchors")
def api_anchors_list() -> dict:
    return {"anchors": [a.model_dump(mode="json") for a in controller.anchors.anchors.values()]}


@app.post("/api/recognize/start")
def api_recognize_start(req: StepScanConfig) -> dict:
    """Reconhecimento: varredura em graus + sensores + fingerprint Wi-Fi p/ localizar em cena conhecida."""
    rec = controller.start_recognition(req)
    sent = udp_receiver.send_to_drone({"cmd": "scan_step", **req.model_dump(), "purpose": "recognition"})
    out = {"ok": True, **rec, **_link(sent)}
    _emit_event("recognition", out, {"type": "recognition", **out})
    return out


@app.post("/api/recognize/stop")
def api_recognize_stop() -> dict:
    last = controller.stop_recognition()
    sent = udp_receiver.send_to_drone({"cmd": "scan_stop"})
    out = {"ok": True, "recognition": last, **_link(sent)}
    _emit_event("recognition", out, {"type": "recognition", **out})
    return out


@app.post("/api/hold/map")
def api_hold_map(req: StepScanConfig) -> dict:
    """Hold para mapear e encontrar âncoras: paira, gira em graus, grava fingerprint e estima APs."""
    wifi_soop.mapping_active = True
    controller.set_mapping_active(True)
    hold = controller.start_hold_map(req)
    sent_hold = udp_receiver.send_to_drone({"cmd": "hold"})
    sent_scan = udp_receiver.send_to_drone({"cmd": "scan_step", **req.model_dump(), "purpose": "hold_map"})
    out = {"ok": True, **hold, "mapping_active": True, **_link(bool(sent_hold or sent_scan))}
    _emit_event("hold", out, {"type": "hold", **out})
    return out


@app.post("/api/hold/stop")
def api_hold_stop() -> dict:
    last = controller.stop_hold_map()
    wifi_soop.mapping_active = False
    controller.set_mapping_active(False)
    sent = udp_receiver.send_to_drone({"cmd": "scan_stop"})
    out = {"ok": True, "hold": last, "mapping_active": False, **_link(sent)}
    _emit_event("hold", out, {"type": "hold", **out})
    return out


@app.get("/api/ps2/mapping")
def api_ps2_get() -> dict:
    return controller.ps2_mapping.model_dump()


@app.post("/api/ps2/mapping")
def api_ps2_set(cfg: Ps2MappingConfig) -> dict:
    controller.ps2_mapping = cfg
    db.set_kv("ps2_mapping", cfg.model_dump(mode="json"))
    return cfg.model_dump()


@app.get("/api/scenes")
def api_scenes_list() -> dict:
    return {"scenes": controller.scenes.list_scenes()}


@app.post("/api/scenes/save")
def api_scenes_save(req: SceneSaveRequest) -> dict:
    fps = [f.model_dump(mode="json") for f in wifi_soop.fingerprints[-250:]]
    out = controller.save_current_scene(req.name, fingerprints=fps)
    _sse_publish("model", _model3d_payload())
    return out


@app.post("/api/scenes/load")
def api_scenes_load(req: SceneLoadRequest) -> dict:
    dense_surface.clear()
    _persist_dense_mesh(force=True)
    res = controller.load_and_localize_scene(req.name, ranges=req.ranges or None)
    if res is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    scene_doc = controller.scenes.load_scene(req.name) or {}
    scene_fps = scene_doc.get("fingerprints") or []
    if scene_fps:
        try:
            wifi_soop.fingerprints = [FingerprintEntry(**f) for f in scene_fps]
            res["fingerprints_loaded"] = len(wifi_soop.fingerprints)
        except Exception:
            res["fingerprints_loaded"] = 0
    if controller.state.ref_lat is not None and controller.state.ref_lon is not None:
        _persist_manual_location(
            controller.state.ref_lat, controller.state.ref_lon,
            controller.state.ref_alt, True, source="scene_load",
        )
    _maybe_persist_dynamic(force=True)
    res["persisted_dynamic_state"] = True
    udp_receiver.send_to_drone({"cmd": "anchors", "anchors": [a.model_dump(mode="json") for a in controller.anchors.anchors.values()]})
    _sse_publish("model", _model3d_payload())
    return res


@app.post("/api/anchors")
def api_anchors(req: AnchorsUploadRequest) -> dict:
    count = controller.anchors.upsert_many(req.anchors)
    udp_receiver.send_to_drone({"cmd": "anchors", "anchors": [a.model_dump(mode="json") for a in req.anchors]})
    _sse_publish("model", _model3d_payload())
    return {"count": count}


@app.delete("/api/anchors/{anchor_id}")
def api_delete_anchor(anchor_id: str) -> dict:
    if not controller.anchors.remove(anchor_id):
        raise HTTPException(status_code=404, detail="Anchor not found")
    _sse_publish("model", _model3d_payload())
    return {"removed": anchor_id}


@app.post("/api/route/upload")
def api_route_upload(req: RouteUploadRequest) -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "route_upload", "waypoints": [w.model_dump(mode="json") for w in req.waypoints]})
    return {**controller.mission.set_waypoints(req.waypoints), **_link(sent)}


@app.post("/api/route/start")
def api_route_start() -> dict:
    if not controller.mission.start():
        raise HTTPException(status_code=400, detail="No waypoints uploaded")
    controller.set_mode(FlightMode.ROUTE)
    sent = udp_receiver.send_to_drone({"cmd": "route_start"})
    return {**controller.mission.summary(), **_link(sent)}


@app.post("/api/route/stop")
def api_route_stop() -> dict:
    controller.mission.stop()
    sent = udp_receiver.send_to_drone({"cmd": "route_stop"})
    return {**controller.mission.summary(), **_link(sent)}


@app.post("/api/cal/imu")
def api_cal_imu() -> dict:
    udp_receiver.send_to_drone({"cmd": "cal_imu"})
    return controller.run_diagnostic("cal_imu")


@app.post("/api/calibration/gyro")
def api_calibration_gyro() -> dict:
    # Alias: o painel PS2 chama /api/calibration/gyro (calibração de giro do IMU).
    udp_receiver.send_to_drone({"cmd": "cal_imu"})
    return controller.run_diagnostic("cal_imu")


@app.post("/api/cal/mag")
def api_cal_mag() -> dict:
    udp_receiver.send_to_drone({"cmd": "cal_mag"})
    return controller.run_diagnostic("cal_mag")


@app.post("/api/diag/flow")
def api_diag_flow() -> dict:
    udp_receiver.send_to_drone({"cmd": "diag_flow"})
    return controller.run_diagnostic("diag_flow")


@app.post("/api/diag/baro_gps")
def api_diag_baro_gps() -> dict:
    udp_receiver.send_to_drone({"cmd": "diag_baro_gps"})
    return controller.run_diagnostic("diag_baro_gps")


@app.post("/api/motor/test")
def api_motor_test(req: MotorTestRequest) -> dict:
    res = controller.test_motor(req)
    if not res.get("accepted"):
        raise HTTPException(status_code=409, detail=res.get("reason", "rejected"))
    sent = udp_receiver.send_to_drone({"cmd": "motor_test", **req.model_dump()})
    return {**res, **_link(sent)}


@app.post("/api/motor/stop_all")
def api_motor_stop_all() -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "motor_stop_all"})
    return {**controller.stop_all_motors(), **_link(sent)}


@app.post("/api/ekf/config")
def api_ekf_config(req: EkfConfigRequest) -> dict:
    sent = udp_receiver.send_to_drone({"cmd": "ekf_config", **req.model_dump()})
    return {**controller.configure_ekf(req), **_link(sent)}



@app.post("/api/location/manual")
def api_location_manual(req: ManualLocationRequest) -> dict:
    return _fix_origin_everywhere(req.lat, req.lon, req.alt_m, req.lock_gps, source="manual")



@app.post("/api/location/clear")
def api_location_clear() -> dict:
    res = controller.clear_manual_origin()
    db.delete_kv("manual_location")
    db.add_location_history(0.0, 0.0, 0.0, False, source="clear")
    sent = udp_receiver.send_to_drone({"cmd": "origin_clear"})
    return {**res, "ok": True, "cleared": True, "persisted": True, **_link(sent)}

@app.get("/api/map/geojson")
def api_map_geojson(min_hits: int = 1) -> dict:
    from .geo import enu_to_latlon
    ref_lat = controller.state.ref_lat
    ref_lon = controller.state.ref_lon
    ref_alt = controller.state.ref_alt
    cells = controller.mapper.export_cells(min_hits=min_hits)
    features = []
    for c in cells:
        coords = [float(c["x_m"]), float(c["y_m"])]
        if ref_lat is not None and ref_lon is not None:
            lat, lon, _ = enu_to_latlon(float(c["x_m"]), float(c["y_m"]), float(c["max_z"]), ref_lat, ref_lon, ref_alt)
            coords = [lon, lat]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": coords},
            "properties": c,
        })
    return {"type": "FeatureCollection", "features": features}



@app.post("/api/drone/pair")
def api_drone_pair(payload: dict | None = None) -> dict:
    cfg = payload or {}
    udp_receiver.send_to_drone({"cmd": "pair_bind", **cfg})
    controller.last_pair = cfg
    return {"ok": True, "paired": True, "config": cfg}


@app.get("/api/trim")
def api_trim_get() -> dict:
    return {"ok": True, "trim": controller.trim, "native_trim": e88_native.status().get("trim")}


@app.post("/api/trim")
def api_trim(payload: dict) -> dict:
    import json
    trim_path = controller.data_dir / "trim.json"
    cur = getattr(controller, "trim", {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0})
    if payload.get("reset"):
        cur = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0}
    else:
        for k in ("roll", "pitch", "yaw", "throttle"):
            if k in payload:
                cur[k] = round(float(cur.get(k, 0.0)) + float(payload[k]), 3)
            if f"{k}_abs" in payload:
                cur[k] = round(float(payload[f"{k}_abs"]), 3)
    controller.trim = cur
    db.set_kv("trim", cur)
    trim_path.parent.mkdir(parents=True, exist_ok=True)
    trim_path.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    udp_receiver.send_to_drone({"cmd": "trim", "trim": cur})
    native_trim = e88_native.set_trim(cur)  # desloca o neutro dos frames E88 nativos
    return {"ok": True, "trim": cur, "native_trim": native_trim}


@app.post("/api/motor/start_all")
def api_motor_start_all(payload: dict | None = None) -> dict:
    throttle = float((payload or {}).get("throttle", 0.15))
    sent = udp_receiver.send_to_drone({"cmd": "motor_start_all", "throttle": throttle})
    return {"ok": True, "throttle": throttle, **_link(sent)}



@app.get("/api/wifi/anchors")
def api_wifi_anchors_list() -> dict:
    """Wi-Fi estimados: lat/lon + ENU + direção/rumo (azimute da origem fixa e do drone) quando georreferenciados."""
    from .geo import latlon_to_enu
    ref_lat, ref_lon, ref_alt = controller.state.ref_lat, controller.state.ref_lon, controller.state.ref_alt or 0.0
    ref_ok = ref_lat is not None and ref_lon is not None
    ekf_snap = controller.ekf.snapshot()
    anchors_out: list[dict] = []
    for a in wifi_soop.anchors.values():
        d = a.model_dump(mode="json")
        d["estimated"] = bool(str(a.source).startswith("auto") or (a.samples or 0) > 0)
        if ref_ok:
            e, n, u = latlon_to_enu(a.lat, a.lon, a.z, ref_lat, ref_lon, ref_alt)
            d["enu"] = [round(e, 3), round(n, 3), round(u, 3)]
            tmp = {"enu": d["enu"]}
            _add_anchor_bearings(tmp, ekf_snap)
            d.update({k: tmp[k] for k in ("bearing_from_origin_deg", "distance_from_origin_m",
                                          "bearing_from_drone_deg", "distance_m")})
        anchors_out.append(d)
    return {
        "ok": True,
        "ref": ({"lat": ref_lat, "lon": ref_lon, "alt_m": ref_alt} if ref_ok else None),
        "georef_ready": bool(ref_ok),
        "anchors": anchors_out,
        "last_scan": wifi_soop.last_scan,
        "last_solution_enu": wifi_soop.last_solution_enu,
    }


@app.post("/api/wifi/anchors")
def api_wifi_anchors_upsert(payload: WifiAnchor) -> dict:
    saved = wifi_soop.upsert(payload)
    db.upsert_wifi_anchor(saved.model_dump(mode="json"))
    # Also register in AnchorManager as WIFI anchor so EKF / trilateration can use it
    controller.anchors.upsert_many(wifi_soop.to_generic_anchors())
    _sse_publish("model", _model3d_payload())
    return {"ok": True, "anchor": saved.model_dump(mode="json"), "count": len(wifi_soop.anchors)}


@app.delete("/api/wifi/anchors/{bssid}")
def api_wifi_anchors_delete(bssid: str) -> dict:
    norm = bssid.strip().upper().replace("-", ":")
    removed = wifi_soop.remove(norm)
    db.delete_wifi_anchor(norm)
    generic_id = f"WIFI-{norm.replace(':', '')[-6:]}"
    controller.anchors.remove(generic_id)
    _sse_publish("model", _model3d_payload())
    return {"ok": removed, "count": len(wifi_soop.anchors)}


@app.post("/api/wifi/scan")
async def api_wifi_scan_ingest(payload: dict) -> dict:
    beacons_raw = payload.get("beacons", [])
    beacons = [WifiBeacon(**b) for b in beacons_raw]
    _ref_lat = payload.get("ref_lat", controller.state.ref_lat)
    _ref_lon = payload.get("ref_lon", controller.state.ref_lon)
    if _ref_lat is None or _ref_lon is None:
        raise HTTPException(
            status_code=400,
            detail="Origem (ref_lat/ref_lon) não definida: fixe a localização primeiro ou informe ref_lat/ref_lon no payload",
        )
    ref_lat = float(_ref_lat)
    ref_lon = float(_ref_lon)
    ref_alt = float(payload.get("ref_alt", controller.state.ref_alt))
    snap = controller.ekf.snapshot()
    # Pose atual (sensores/Kalman) para gravar fingerprints e reconhecer o cenário no lugar certo.
    result = wifi_soop.process_scan(
        beacons, ref_lat, ref_lon, ref_alt,
        initial_enu=(float(snap["east_m"]), float(snap["north_m"])),
        yaw_deg=float(snap["yaw_deg"]),
    )
    wifi_nav = bool(controller.nav_wifi_enabled)
    fused = False
    # Kalman de RSSI/âncoras Wi-Fi só funde quando a referência Wi-Fi está LIGADA (opcional).
    if wifi_nav and result.get("solution_enu") and payload.get("fuse_ekf", True):
        sol = result["solution_enu"]
        controller.ekf.set_position_enu(sol["east_m"], sol["north_m"], controller.ekf.x[5],
                                        cov=max(1.5, sol.get("residual_m", 2.5)))
        fused = True
    result["wifi_nav_fused"] = fused
    result["wifi_reference"] = wifi_nav

    # Mapeamento: cada frame novo da câmera vira um snapshot da cena (embedding CNN + pose/ângulo).
    global _last_place_frame_ts
    if controller.mapping_active and udp_receiver.latest_jpeg and udp_receiver.latest_frame_ts != _last_place_frame_ts:
        _last_place_frame_ts = udp_receiver.latest_frame_ts
        try:
            meta = _pose_meta_for_place()
            scene_now = controller.state.active_scene or "mapeamento"
            ent = place_gallery.add(
                scene_now, image_bytes=udp_receiver.latest_jpeg,
                pose_enu=meta["pose_enu"], lat=meta["lat"], lon=meta["lon"],
                yaw_deg=meta["yaw_deg"], source="mapping",
            )
            if ent is not None:
                result["place_capture"] = ent
        except Exception:
            pass

    rssi_vec = {wifi_soop._norm_bssid(b.bssid): float(b.rssi_dbm) for b in beacons}
    # Reconhecimento em andamento: sensores (EKF) + fingerprint Wi-Fi + CNN visual do lugar.
    if controller.state.recognition and controller.state.recognition.get("active"):
        match = controller.scenes.recognize(rssi_vec)
        vmatch = None
        try:
            if udp_receiver.latest_jpeg:
                vmatch = place_gallery.recognize(
                    image_bytes=udp_receiver.latest_jpeg,
                    scene=controller.state.active_scene or None, top_k=4,
                )
        except Exception:
            vmatch = None
        result["recognition"] = controller.note_recognition_scan(rssi_vec, match, vmatch)
    # Hold para mapear/encontrar âncoras em andamento.
    hold_upd = controller.note_hold_scan(result.get("mapping"))
    if hold_upd:
        result["hold"] = hold_upd

    # Persistência dos fingerprints/âncoras estimadas durante mapeamento/hold.
    mapping = result.get("mapping") or {}
    if mapping:
        for est in mapping.get("estimated_bssids", []) or []:
            anc = wifi_soop.anchors.get(est["bssid"])
            if anc is not None:
                db.upsert_wifi_anchor(anc.model_dump(mode="json"))
        controller.anchors.upsert_many(wifi_soop.to_generic_anchors())
        db.set_kv("soop_fingerprints", [f.model_dump(mode="json") for f in wifi_soop.fingerprints[-250:]])

    await _broadcast_json({"type": "wifi_soop", **result})
    _sse_publish("wifi_soop", result)
    _sse_publish("model", _model3d_payload())
    return {"ok": True, **result}



@app.get("/api/db/state")
def api_db_state() -> dict:
    return {
        "ok": True,
        "summary": db.summary(),
        "manual_location": db.get_kv("manual_location"),
        "location_history": db.get_location_history(limit=20),
        "ps2_mapping": db.get_kv("ps2_mapping"),
        "trim": db.get_kv("trim"),
        "wifi_anchors": db.list_wifi_anchors(),
    }


@app.post("/api/location/set")
def api_location_set_db(payload: ManualLocationRequest) -> dict:
    # Mesmo caminho único do /manual (RAM + SQLite + drone); antes gravava em
    # atributos órfãos controller.ref_* e a UI nem chamava este endpoint.
    res = _fix_origin_everywhere(payload.lat, payload.lon, payload.alt_m, payload.lock_gps, source="manual")
    data = {"lat": float(payload.lat), "lon": float(payload.lon), "alt_m": float(payload.alt_m), "lock_gps": bool(payload.lock_gps)}
    return {"ok": True, "persisted": True, "location": data, "history": db.get_location_history(limit=10), "status": res.get("status")}



@app.post("/api/wifi/mode")
def api_wifi_mode_set(payload: dict) -> dict:
    mode = str((payload or {}).get("mode", "BASE_FUSION")).upper()
    if mode not in ("BASE_FUSION", "ESP32_SOOP_IMU", "SOOP_ONLY"):
        raise HTTPException(status_code=400, detail="Modo SoOP inválido")
    saved_mode = wifi_soop.set_flight_mode(mode)  # type: ignore[arg-type]
    db.set_kv("soop_flight_mode", saved_mode)
    udp_receiver.send_to_drone({"cmd": "soop_mode", "mode": saved_mode})
    return {"ok": True, "flight_mode": saved_mode}


@app.post("/api/wifi/mapping/toggle")
def api_wifi_mapping_toggle(payload: dict | None = None) -> dict:
    active = bool((payload or {}).get("active", not wifi_soop.mapping_active))
    wifi_soop.mapping_active = active
    # Sessão de mapeamento: fluxo óptico + SLAM visual + fingerprints/âncoras Wi-Fi.
    controller.set_mapping_active(active)
    out = {"ok": True, "mapping_active": active, "mapping_session": controller.mapping_active}
    _emit_event("mapping", out, {"type": "mapping", **out})
    return out


@app.post("/api/wifi/mapping/observe")
def api_wifi_mapping_observe(payload: dict) -> dict:
    beacons = [WifiBeacon(**b) for b in (payload or {}).get("beacons", [])]
    pose = (payload or {}).get("pose_enu", [controller.ekf.x[3], controller.ekf.x[4], controller.ekf.x[5]])
    pose_enu = (float(pose[0]), float(pose[1]), float(pose[2]))
    yaw_deg = float((payload or {}).get("yaw_deg", controller.ekf.x[2]))
    vis = list((payload or {}).get("visual_anchor_ids", list(controller.anchors.anchors.keys())))
    georef = bool((payload or {}).get("georef_enabled", True))
    _ref_lat = (payload or {}).get("ref_lat", controller.state.ref_lat)
    _ref_lon = (payload or {}).get("ref_lon", controller.state.ref_lon)
    if georef and (_ref_lat is None or _ref_lon is None):
        raise HTTPException(
            status_code=400,
            detail="Origem (ref_lat/ref_lon) não definida: fixe a localização primeiro, informe ref_lat/ref_lon ou desative o georreferenciamento",
        )
    res = wifi_soop.record_mapping_observations(
        beacons=beacons,
        pose_enu=pose_enu,
        yaw_deg=yaw_deg,
        visual_anchor_ids=vis,
        ref_lat=float(_ref_lat) if _ref_lat is not None else 0.0,
        ref_lon=float(_ref_lon) if _ref_lon is not None else 0.0,
        ref_alt=float((payload or {}).get("ref_alt", controller.state.ref_alt)),
        georef_enabled=georef,
    )
    for est in res.get("estimated_bssids", []):
        anc = wifi_soop.anchors.get(est["bssid"])
        if anc:
            db.upsert_wifi_anchor(anc.model_dump(mode="json"))
    db.set_kv("soop_fingerprints", [f.model_dump(mode="json") for f in wifi_soop.fingerprints[-250:]])
    return {"ok": True, **res}


@app.get("/api/wifi/export/esp32-s3")
def api_wifi_export_esp32_s3(max_anchors: int = 64, max_fingerprints: int = 64) -> dict:
    return {"ok": True, **wifi_soop.export_esp32_s3_map(max_anchors=max_anchors, max_fingerprints=max_fingerprints)}

@app.get("/api/slam/state")
def api_slam_state() -> dict:
    return controller.slam.summary()


@app.post("/api/slam/loop_closure")
def api_slam_loop_closure(iterations: int = 15) -> dict:
    err = controller.slam.optimize_pose_graph(iterations=max(1, min(100, iterations)))
    controller.dynamic_dirty = True
    _maybe_persist_dynamic(force=True)
    return {"graph_error_m": err, "slam": controller.slam.summary(), "persisted": True}


@app.get("/api/map/cloud")
def api_map_cloud(limit: int = 25000, since_seq: int = 0) -> dict:
    """Nuvem incremental: since_seq>0 devolve só pontos novos (seq maior), até `limit`.

    Sem isto o cliente concatenava a mesma janela repetidamente a cada poll.
    Se since_seq está além do fim (troca de cena/reinício com seq novo), devolve
    reset=True + janela mais recente para o cliente descartar a geometria antiga.
    """
    cloud = controller.slam.cloud
    lim = max(1, min(200_000, limit))
    seq_max = max((p.seq for p in cloud), default=0)
    reset = False
    if since_seq > 0 and since_seq > seq_max and cloud:
        reset = True
        pts = cloud[-lim:]
    elif since_seq > 0:
        pts = [p for p in cloud if p.seq > since_seq][:lim]
    else:
        pts = cloud[-lim:]
    return {
        "count": len(pts),
        "total": len(cloud),
        "seq": pts[-1].seq if pts else (seq_max if reset else since_seq),
        "reset": reset,
        "points": [
            {"x": p.x, "y": p.y, "z": p.z, "r": p.r, "g": p.g, "b": p.b, "conf": p.conf, "seq": p.seq}
            for p in pts
        ],
    }


@app.get("/api/map/mesh")
def api_map_mesh(faces: bool = True, max_faces: int = 12000) -> dict:
    if not faces:
        return {"vertices": [], "colors": [], "faces": [], "face_count": 0, "rev": _current_mesh_rev()}
    lim = max(100, min(50_000, max_faces))
    if dense_surface.has_faces():
        return dense_surface.mesh(max_faces=lim)
    return controller.slam.build_surface_faces(max_faces=lim)

@app.get("/api/map/cells")
def api_map_cells(min_hits: int = 1) -> dict:
    cells = controller.mapper.export_cells(min_hits=min_hits)
    return {"count": len(cells), "cells": cells}


class VideoConfigRequest(BaseModel):
    url: str = ""


@app.get("/api/video/status")
def api_video_status() -> dict:
    return {"ok": True, "video_source": video_source.status(), "udp": udp_receiver.status()}


@app.post("/api/video/config")
def api_video_config(req: VideoConfigRequest) -> dict:
    try:
        st = video_source.configure(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    db.set_kv("video_source", {"url": st["source_url"], "running": bool(st["running"])})
    return {"ok": True, "video_source": st}


@app.post("/api/video/start")
def api_video_start(req: VideoConfigRequest | None = None) -> dict:
    url = (req.url if req else "") or None
    try:
        st = video_source.start(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    db.set_kv("video_source", {"url": st["source_url"], "running": True})
    return {"ok": True, "video_source": st}


@app.post("/api/video/stop")
def api_video_stop() -> dict:
    st = video_source.stop()
    db.set_kv("video_source", {"url": st["source_url"], "running": False})
    return {"ok": True, "video_source": st}


@app.post("/api/fw/ota")
async def api_fw_ota(request: Request) -> dict:
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty firmware payload")
    OTA_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(body).hexdigest()
    target = OTA_DIR / f"firmware_{digest[:12]}.bin"
    target.write_bytes(body)
    return {"saved": target.name, "bytes": len(body), "sha256": digest}


@app.post("/api/fw/reboot")
def api_fw_reboot() -> dict:
    controller.stop_all_motors()
    controller.set_arm(False)
    udp_receiver.send_to_drone({"cmd": "fw_reboot"})
    return controller.run_diagnostic("fw_reboot")


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    ws_clients.add(ws)
    await ws.send_json({"type": "status", "status": controller.status_payload(), "udp": udp_receiver.status()})
    try:
        while True:
            raw = await ws.receive_json()
            if raw.get("type") == "rc":
                # Gamepad/RC direto por WS: {type:'rc', roll,pitch,yaw,throttle}.
                # Sem este ramo, caía em TelemetryFrame(**raw) e derrubava a conexão.
                try:
                    rc_req = RcSetpoint(
                        roll=float(raw.get("roll", 0.0)), pitch=float(raw.get("pitch", 0.0)),
                        yaw=float(raw.get("yaw", 0.0)), throttle=float(raw.get("throttle", 0.0)),
                    )
                    res = controller.set_rc(rc_req)
                    if res.get("accepted"):
                        udp_receiver.send_to_drone({"cmd": "rc", **rc_req.model_dump()})
                        if e88_native.status()["config"].get("enabled"):
                            e88_native.set_rc(rc_req.roll, rc_req.pitch, rc_req.throttle, rc_req.yaw)
                    elif e88_native.status()["config"].get("enabled"):
                        e88_native.set_rc(0.0, 0.0, 0.0, 0.0)
                except Exception:
                    continue
                continue
            if raw.get("type") == "cmd":
                path = raw.get("path", "")
                payload = raw.get("payload", {})
                if path == "/api/arm":
                    controller.set_arm(bool(payload.get("arm", False)))
                    udp_receiver.send_to_drone({"cmd": "arm", **payload})
                elif path == "/api/mode":
                    controller.set_mode(FlightMode(payload.get("mode", "IDLE")))
                    udp_receiver.send_to_drone({"cmd": "mode", **payload})
                elif path == "/api/rc":
                    res = controller.set_rc(RcSetpoint(**payload))
                    if res.get("accepted"):
                        udp_receiver.send_to_drone({"cmd": "rc", **payload})
                elif path == "/api/scan/step":
                    controller.trigger_step_scan(StepScanConfig(**payload))
                    udp_receiver.send_to_drone({"cmd": "scan_step", **payload})
                elif path == "/api/motor/stop_all":
                    controller.stop_all_motors()
                    udp_receiver.send_to_drone({"cmd": "motor_stop_all"})
                await _broadcast_json({"type": "ack", "path": path, "status": controller.status_payload()})
            else:
                try:
                    frame = TelemetryFrame(**raw)
                except Exception:
                    # Frame malformado/desconhecido: ignora sem derrubar o socket.
                    continue
                status = controller.ingest_telemetry(frame)
                _maybe_persist_dynamic()
                await _broadcast_json({"type": "status", "status": status})
    except WebSocketDisconnect:
        ws_clients.discard(ws)
        controller.stop_all_motors()
        controller.state.connected = False


class TopologyLeaseRequest(BaseModel):
    owner: Literal["base", "esp32_s3_drone"]
    ttl_s: float = 2.5

class C3RelayPacket(BaseModel):
    type: str = "telemetry"
    payload: dict[str, Any] = Field(default_factory=dict)

class S3MapSyncRequest(BaseModel):
    waypoints: list[dict[str, Any]] = Field(default_factory=list)
    max_anchors: int = 64
    max_fingerprints: int = 64

class E88DirectCommand(BaseModel):
    source: Literal["base", "esp32_s3_drone"] = "base"
    cmd: dict[str, Any] = Field(default_factory=dict)

@app.get("/api/topology/status")
def api_topology_status() -> dict:
    return {"ok": True, **topology.status()}

@app.post("/api/topology/lease")
def api_topology_lease(req: TopologyLeaseRequest) -> dict:
    return {"ok": True, **topology.claim_lease(req.owner, req.ttl_s)}

@app.post("/api/c3/uplink")
async def api_c3_uplink(pkt: C3RelayPacket) -> dict:
    norm = topology.ingest_c3_uplink(pkt.model_dump())
    if pkt.type == "wifi_scan":
        beacons = pkt.payload.get("beacons") or []
        pos = pkt.payload.get("pos") or {}
        if beacons:
            wifi_soop.ingest_scan(
                beacons,
                pos_xyz=(
                    float(pos.get("x", 0.0)),
                    float(pos.get("y", 0.0)),
                    float(pos.get("z", 0.0)),
                ),
                source="esp32_s3_drone",
            )
    await _broadcast_json({"type": "c3_uplink", "packet": norm})
    return {"ok": True, "packet": norm}

def _esp32_bbox_refs(max_refs: int = 96) -> dict:
    """Vetores de bbox (referência/obstáculo) p/ o ESP32-S3 embarcado: APENAS
    [minE, minN, minU, maxE, maxN, maxU] em metros ENU (+ meta mínima id/classe alinhada por índice).
    Sem nuvem, sem malha, sem imagens — só os vetores."""
    from .geo import latlon_to_enu
    max_refs = max(1, min(256, int(max_refs or 96)))
    refs: list[list[float]] = []
    meta: list[dict] = []
    skipped = 0
    ref_lat, ref_lon = controller.state.ref_lat, controller.state.ref_lon
    if ref_lat is None or ref_lon is None:
        return {"refs": refs, "meta": meta, "count": 0, "skipped_sem_volumetria": 0,
                "skipped_sem_georef": len(controller.anchors.anchors)}
    for a in controller.anchors.anchors.values():
        sm = getattr(a, "size_m", None)
        if not sm or len(sm) != 3:
            skipped += 1
            continue
        e, n, u = latlon_to_enu(a.lat, a.lon, a.z, ref_lat, ref_lon, controller.state.ref_alt or 0.0)
        sx, sy, sz = [float(v) for v in sm]
        refs.append([round(e - sx / 2, 3), round(n - sy / 2, 3), round(u - sz / 2, 3),
                     round(e + sx / 2, 3), round(n + sy / 2, 3), round(u + sz / 2, 3)])
        meta.append({"id": str(a.id),
                     "cls": str(getattr(a, "class_name", None) or getattr(getattr(a, "anchor_type", None), "value", a.anchor_type)),
                     "sigma": round(float(getattr(a, "sigma", 0) or 0), 2)})
        if len(refs) >= max_refs:
            break
    return {"refs": refs, "meta": meta, "count": len(refs), "skipped_sem_volumetria": skipped}


@app.get("/api/esp32/bbox-refs")
def api_esp32_bbox_refs(max_refs: int = 96) -> dict:
    """Baixa só os vetores de bbox das referências (formato compacto p/ o ESP32-S3)."""
    payload = _esp32_bbox_refs(max_refs=max_refs)
    return {"ok": True, "cmd": "anchors_bbox", "units": "m_ENU", "frame": "minE,minN,minU,maxE,maxN,maxU",
            "bytes": len(json.dumps(payload["refs"], separators=(",", ":")).encode("utf-8")), **payload}


@app.post("/api/esp32/send-bbox-refs")
def api_esp32_send_bbox_refs(max_refs: int = 48) -> dict:
    """Envia ao ESP32-S3 (UDP do drone + downlink C3) apenas os vetores de bbox."""
    payload = _esp32_bbox_refs(max_refs=max_refs)
    msg = {"cmd": "anchors_bbox", "refs": payload["refs"], "meta": payload["meta"]}
    sent = udp_receiver.send_to_drone(msg)
    queued = topology.queue_c3_downlink("anchors_bbox", msg)
    flushed = _flush_c3_outbox_serial()
    return {"ok": True, "sent_udp": bool(sent), "queued_c3": queued, "flushed_usb": flushed,
            "count": payload["count"], "skipped_sem_volumetria": payload.get("skipped_sem_volumetria", 0)}


@app.post("/api/s3/sync-map")
def api_s3_sync_map(req: S3MapSyncRequest) -> dict:
    bundle = wifi_soop.export_esp32_s3_map(
        max_anchors=req.max_anchors,
        max_fingerprints=req.max_fingerprints,
    )
    bundle["waypoints"] = req.waypoints
    bundle["collector_rule"] = "esp32_s3_drone_only_never_base"
    _bb = _esp32_bbox_refs(max_refs=64)
    bundle["bbox_refs"] = _bb["refs"]          # apenas vetores de bbox (refs/obstáculos)
    bundle["bbox_refs_meta"] = _bb["meta"]
    queued = topology.queue_c3_downlink("reference_map_sync", bundle)
    flushed_usb = _flush_c3_outbox_serial()
    return {"ok": True, "queued": queued, "flushed_usb": flushed_usb, "anchors_count": len(bundle.get("anchors", [])), "waypoints_count": len(req.waypoints), "bbox_refs_count": _bb["count"]}

@app.post("/api/e88/command")
def api_e88_command(req: E88DirectCommand) -> dict:
    allowed = topology.can_send_to_e88(req.source)
    topology.record_e88_command(req.source, req.cmd, allowed)
    if not allowed:
        return {"ok": False, "error": "lease_owned_by_other_node", "owner": topology.owner}
    sent = controller.send_raw(req.cmd)
    topology.mark_link("base_to_e88_udp" if req.source == "base" else "s3_to_e88_udp", bool(sent), str(req.cmd.get("cmd", "raw")))
    return {"ok": True, "source": req.source, "sent": bool(sent), "owner": topology.owner}


class C3SerialConnectRequest(BaseModel):
    port: str
    baudrate: int = 115200

def _flush_c3_outbox_serial() -> int:
    if not c3_serial.connected:
        return 0
    sent = 0
    remaining: list[dict[str, Any]] = []
    for pkt in topology.c3_outbox:
        if c3_serial.send_packet(pkt):
            sent += 1
        else:
            remaining.append(pkt)
    topology.c3_outbox = remaining
    return sent

@app.get("/api/c3/serial/ports")
def api_c3_serial_ports() -> dict:
    ports = Esp32C3SerialBridge.available_ports()
    pref = str(db.get_kv("c3_serial_port") or "COM6")
    return {"ok": True, "ports": ports, "auto_port": Esp32C3SerialBridge.auto_detect_port(preferred=pref),
            "status": c3_serial.status(), "bridge": dict(_c3_bridge_status)}


class C3BridgeConfigRequest(BaseModel):
    ssid: str
    pass_: str | None = Field(default=None, alias="pass")
    host: str | None = None
    port: int | None = None
    video_port: int = Field(8888, ge=1, le=65535)
    video: bool = False  # repasse de video pela USB e opcional (padrao OFF: prioriza comandos)

    model_config = {"populate_by_name": True}


@app.get("/api/c3/bridge/status")
def api_c3_bridge_status() -> dict:
    return {"ok": True, "bridge": dict(_c3_bridge_status), "serial": c3_serial.status(),
            "wifi_nearby": list(_c3_bridge_wifi),
            "transport": e88_native.status()["config"].get("transport", "udp")}


@app.post("/api/c3/bridge/scan")
def api_c3_bridge_scan() -> dict:
    """Pede ao firmware do C3 um scan Wi-Fi (para achar o AP do drone no bridge)."""
    if not c3_serial.connected:
        raise HTTPException(status_code=409, detail="c3_serial_not_connected")
    sent = c3_serial.send_packet({"type": "wifi_scan_bridge"})
    return {"ok": bool(sent), "sent": bool(sent)}


@app.post("/api/c3/bridge/config")
def api_c3_bridge_config(req: C3BridgeConfigRequest) -> dict:
    """Configura o bridge opcional do ESP32-C3 (Wi-Fi do drone + porta de video)."""
    if not c3_serial.connected:
        raise HTTPException(status_code=409, detail="c3_serial_not_connected")
    cfg = e88_native.status()["config"]
    pkt = {"type": "bridge_config", "ssid": req.ssid, "pass": req.pass_ or "",
           "host": req.host or cfg.get("host"), "port": int(req.port or cfg.get("port") or 7099),
           "video_port": int(req.video_port or 8888), "video": bool(req.video)}
    sent = c3_serial.send_packet(pkt)
    try:
        db.set_kv("c3_bridge_config", {k: pkt[k] for k in ("ssid", "pass", "host", "port", "video_port", "video")})
    except Exception:
        pass
    return {"ok": bool(sent), "sent": bool(sent), "packet": pkt, "bridge": dict(_c3_bridge_status)}


@app.post("/api/c3/probe/start")
def api_c3_probe_start() -> dict:
    """Sonda a rede do drone pelo C3 (nao-bloqueante no firmware): scan TCP + banners/FTP/HTTP."""
    if not c3_serial.connected:
        raise HTTPException(status_code=409, detail="c3_serial_not_connected")
    _c3_probe.update({"active": True, "done": False, "started_ts": time.time(),
                      "host": None, "results": {}, "error": None, "total_ms": None})
    sent = c3_serial.send_packet({"type": "net_probe"})
    if not sent:
        _c3_probe.update({"active": False, "done": True, "error": "send_failed"})
    return {"ok": bool(sent), "sent": bool(sent), "probe": dict(_c3_probe)}


@app.get("/api/c3/probe/status")
def api_c3_probe_status() -> dict:
    return {"ok": True, "probe": dict(_c3_probe), "serial": c3_serial.status(),
            "bridge": dict(_c3_bridge_status)}


_last_bridge_autocfg = 0.0


def _maybe_autoconfig_c3_bridge() -> None:
    """Reenvia a ultima rede salva ao C3 quando ele esta sem config (ex.: apos reboot/flash)."""
    global _last_bridge_autocfg
    if not c3_serial.connected:
        return
    saved = db.get_kv("c3_bridge_config")
    if not isinstance(saved, dict) or not saved.get("ssid"):
        return
    st = _c3_bridge_status or {}
    if st.get("wifi") and st.get("state") == "connected":
        return
    if st.get("ssid") == saved.get("ssid") and st.get("state") in ("connecting", "disconnected"):
        return  # firmware ja esta tentando a mesma rede
    now = time.monotonic()
    if now - _last_bridge_autocfg < 5.0:
        return
    _last_bridge_autocfg = now
    pkt = {"type": "bridge_config", "ssid": saved["ssid"], "pass": saved.get("pass", ""),
           "host": saved.get("host", "192.168.1.1"), "port": int(saved.get("port", 7099)),
           "video_port": int(saved.get("video_port", 8888)), "video": False}
    c3_serial.send_packet(pkt)


def _auto_pick_transport() -> str:
    """Prioridade automatica de conexao:
    - sem C3 presente/saudavel -> base direta (UDP)
    - com C3 e bridge conectado ao drone (S3 ausente) -> bridge C3
    - com C3 em relay S3 -> comandos pela base (UDP)
    """
    if not c3_serial.connected:
        return "udp"
    st_ser = c3_serial.status() or {}
    if "timeout" in str(st_ser.get("last_error") or "").lower():
        return "udp"
    st = _c3_bridge_status or {}
    if st.get("mode") == "s3_relay":
        return "udp"
    saved = db.get_kv("c3_bridge_config")
    if (isinstance(saved, dict) and saved.get("ssid") and st.get("mode") == "e88_bridge"
            and st.get("wifi") and st.get("state") == "connected"):
        return "c3"
    return "udp"


def _apply_auto_transport() -> None:
    try:
        cfg = e88_native.status()["config"]
        if not cfg.get("enabled"):
            return
        want = _auto_pick_transport()
        if want != cfg.get("transport"):
            e88_native.configure(transport=want)
            _persist_native_config()
    except Exception:
        pass

async def _c3_serial_supervisor() -> None:
    """Mantem a serial do C3 conectada sozinha: a cada 2s procura o C3 (VID/descricao)
    e conecta, mesmo que a porta COM mude apos reboot/replug ou o app suba antes do USB.
    Se o C3 ficar mudo (sem status por >12s), faz reset USB-JTAG e reconecta."""
    conn_ts = 0.0
    conn_port: str | None = None
    rx_mark = -1
    rx_seen_ts = 0.0
    while True:
        await asyncio.sleep(2.0)
        try:
            if _c3_manual_disconnect:
                conn_ts = 0.0
                continue
            if c3_serial.connected:
                st = c3_serial.status() or {}
                now_t = time.time()
                port_now = str(st.get("port") or "")
                rx_now = int(st.get("rx_count") or 0)
                if conn_ts <= 0.0 or port_now != conn_port or rx_now != rx_mark:
                    if conn_ts <= 0.0 or port_now != conn_port:
                        conn_ts = now_t
                        conn_port = port_now
                    if rx_now != rx_mark:
                        rx_mark = rx_now
                        rx_seen_ts = now_t
                    if rx_seen_ts <= 0.0:
                        rx_seen_ts = now_t
                # firmware emite bridge_status a cada 5-8s (mesmo em init/connecting)
                if now_t - rx_seen_ts > 12.0:
                    port = port_now
                    c3_serial.disconnect()
                    if port:
                        Esp32C3SerialBridge.reset_usb_jtag(port, 115200)
                    conn_ts = 0.0
                    rx_seen_ts = 0.0
                    rx_mark = -1
                continue
            conn_ts = 0.0
            pref = str(db.get_kv("c3_serial_port") or "COM6")
            port = Esp32C3SerialBridge.auto_detect_port(preferred=pref)
            if not port:
                continue
            res = c3_serial.connect(port, 115200)
            if res.get("ok"):
                db.set_kv("c3_serial_port", port)
                topology.mark_link("base_to_c3", True, f"usb:{port}@{115200}")
                conn_ts = time.time()
                conn_port = port
                st = c3_serial.status() or {}
                rx_mark = int(st.get("rx_count") or 0)
                rx_seen_ts = conn_ts
                try:
                    _maybe_autoconfig_c3_bridge()
                except Exception:
                    pass
        except Exception:
            pass


@app.post("/api/c3/serial/connect")
def api_c3_serial_connect(req: C3SerialConnectRequest) -> dict:
    global _c3_manual_disconnect
    _c3_manual_disconnect = False
    port = req.port
    try:
        known = {str(p.get("device", "")).upper() for p in c3_serial.available_ports()}
        if not port or str(port).upper() not in known:
            auto = Esp32C3SerialBridge.auto_detect_port(preferred=port)
            if auto:
                port = auto
    except Exception:
        pass
    res = c3_serial.connect(port, req.baudrate)
    if res.get("ok"):
        try:
            db.set_kv("c3_serial_port", port)
        except Exception:
            pass
    flushed = _flush_c3_outbox_serial() if res.get("ok") else 0
    topology.mark_link("base_to_c3", bool(res.get("ok")), f"usb:{port}@{req.baudrate}")
    return {**res, "flushed_outbox": flushed, "status": c3_serial.status()}

@app.post("/api/c3/serial/disconnect")
def api_c3_serial_disconnect() -> dict:
    global _c3_manual_disconnect
    _c3_manual_disconnect = True
    c3_serial.disconnect()
    topology.mark_link("base_to_c3", False, "usb_disconnected")
    return {"ok": True, "status": c3_serial.status()}

@app.post("/api/c3/serial/flush")
def api_c3_serial_flush() -> dict:
    sent = _flush_c3_outbox_serial()
    return {"ok": True, "sent": sent, "pending": len(topology.c3_outbox), "status": c3_serial.status()}


@app.post("/api/c3/serial/send")
def api_c3_serial_send(pkt: dict) -> dict:
    """Envia uma linha NDJSON arbitraria pela USB ao ESP32-C3 (testes de bancada/relay)."""
    if not c3_serial.connected:
        raise HTTPException(status_code=409, detail="c3_serial_not_connected")
    sent = c3_serial.send_packet(pkt)
    return {"ok": bool(sent), "sent": bool(sent), "status": c3_serial.status()}
