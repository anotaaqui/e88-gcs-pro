from __future__ import annotations

import asyncio
import base64
import hashlib
import os
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Any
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
from .udp_bridge import DroneUdpReceiver
from .topology import TopologyBridgeManager
from .c3_serial import Esp32C3SerialBridge
from .vehicle_bridge import VehicleController
from .db import GcsDatabase
from .video_source import VideoSourceManager
from .wifi_soop import FingerprintEntry, WifiAnchor, WifiBeacon, WifiSoopManager

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_HTML = BASE_DIR / "web" / "e88_gcs_pro.html"
# E88_GCS_DATA_DIR permite rodar com dados isolados (testes/outra instalação).
DATA_DIR = Path(os.environ.get("E88_GCS_DATA_DIR", str(BASE_DIR / "data")))
OTA_DIR = DATA_DIR / "ota"

app = FastAPI(title="E88 GCS Pro Backend", version="0.5.0")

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
topology = TopologyBridgeManager()

def _on_c3_serial_packet(pkt: dict[str, Any]) -> None:
    norm = topology.ingest_c3_uplink(pkt)
    if norm.get("type") == "wifi_scan":
        beacons = (norm.get("payload") or {}).get("beacons") or []
        pos = (norm.get("payload") or {}).get("pos") or {}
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
_saved_mode = db.get_kv("soop_flight_mode")
if _saved_mode in ("BASE_FUSION", "ESP32_SOOP_IMU", "SOOP_ONLY"):
    wifi_soop.flight_mode = _saved_mode  # type: ignore[assignment]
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


async def _on_udp_telemetry(frame: TelemetryFrame, addr: tuple[str, int]) -> None:
    status = controller.ingest_telemetry(frame)
    _maybe_persist_dynamic()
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
if isinstance(_saved_video, dict) and _saved_video.get("url"):
    try:
        video_source.configure(str(_saved_video["url"]))
        if _saved_video.get("running"):
            video_source.start()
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
    except Exception:
        pass


@app.on_event("startup")
async def on_startup() -> None:
    host = os.getenv("E88_UDP_HOST", "0.0.0.0")
    port = int(os.getenv("E88_UDP_PORT", "8888"))
    await udp_receiver.start(host=host, port=port)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    _maybe_persist_dynamic(force=True)
    try:
        video_source.stop()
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
    payload = controller.status_payload()
    payload["udp"] = udp_receiver.status()
    payload["video_source"] = video_source.status()
    return payload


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


@app.post("/api/rc")
def api_rc(req: RcSetpoint) -> dict:
    res = controller.set_rc(req)
    sent = False
    if res.get("accepted"):
        sent = udp_receiver.send_to_drone({"cmd": "rc", **req.model_dump()})
    return {**res, **_link(sent)}


@app.post("/api/scan/step")
def api_scan_step(req: StepScanConfig) -> dict:
    res = controller.trigger_step_scan(req)
    sent = udp_receiver.send_to_drone({"cmd": "scan_step", **req.model_dump()})
    return {**res, **_link(sent)}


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
    return controller.save_current_scene(req.name)


@app.post("/api/scenes/load")
def api_scenes_load(req: SceneLoadRequest) -> dict:
    res = controller.load_and_localize_scene(req.name, ranges=req.ranges or None)
    if res is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    if controller.state.ref_lat is not None and controller.state.ref_lon is not None:
        _persist_manual_location(
            controller.state.ref_lat, controller.state.ref_lon,
            controller.state.ref_alt, True, source="scene_load",
        )
    _maybe_persist_dynamic(force=True)
    res["persisted_dynamic_state"] = True
    udp_receiver.send_to_drone({"cmd": "anchors", "anchors": [a.model_dump(mode="json") for a in controller.anchors.anchors.values()]})
    return res


@app.post("/api/anchors")
def api_anchors(req: AnchorsUploadRequest) -> dict:
    count = controller.anchors.upsert_many(req.anchors)
    udp_receiver.send_to_drone({"cmd": "anchors", "anchors": [a.model_dump(mode="json") for a in req.anchors]})
    return {"count": count}


@app.delete("/api/anchors/{anchor_id}")
def api_delete_anchor(anchor_id: str) -> dict:
    if not controller.anchors.remove(anchor_id):
        raise HTTPException(status_code=404, detail="Anchor not found")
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
    return {"ok": True, "trim": cur}


@app.post("/api/motor/start_all")
def api_motor_start_all(payload: dict | None = None) -> dict:
    throttle = float((payload or {}).get("throttle", 0.15))
    sent = udp_receiver.send_to_drone({"cmd": "motor_start_all", "throttle": throttle})
    return {"ok": True, "throttle": throttle, **_link(sent)}



@app.get("/api/wifi/anchors")
def api_wifi_anchors_list() -> dict:
    return {
        "anchors": [a.model_dump(mode="json") for a in wifi_soop.anchors.values()],
        "last_scan": wifi_soop.last_scan,
        "last_solution_enu": wifi_soop.last_solution_enu,
    }


@app.post("/api/wifi/anchors")
def api_wifi_anchors_upsert(payload: WifiAnchor) -> dict:
    saved = wifi_soop.upsert(payload)
    db.upsert_wifi_anchor(saved.model_dump(mode="json"))
    # Also register in AnchorManager as WIFI anchor so EKF / trilateration can use it
    controller.anchors.upsert_many(wifi_soop.to_generic_anchors())
    return {"ok": True, "anchor": saved.model_dump(mode="json"), "count": len(wifi_soop.anchors)}


@app.delete("/api/wifi/anchors/{bssid}")
def api_wifi_anchors_delete(bssid: str) -> dict:
    norm = bssid.strip().upper().replace("-", ":")
    removed = wifi_soop.remove(norm)
    db.delete_wifi_anchor(norm)
    generic_id = f"WIFI-{norm.replace(':', '')[-6:]}"
    controller.anchors.remove(generic_id)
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
    result = wifi_soop.process_scan(beacons, ref_lat, ref_lon, ref_alt)
    if result.get("solution_enu") and payload.get("fuse_ekf", True):
        sol = result["solution_enu"]
        controller.ekf.set_position_enu(sol["east_m"], sol["north_m"], controller.ekf.x[5], cov=max(1.5, sol.get("residual_m", 2.5)))
    await _broadcast_json({"type": "wifi_soop", **result})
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
    return {"ok": True, "mapping_active": active}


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
        return {"vertices": [], "colors": [], "faces": [], "face_count": 0, "rev": controller.slam._mesh_rev}
    return controller.slam.build_surface_faces(max_faces=max(100, min(50_000, max_faces)))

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

@app.post("/api/s3/sync-map")
def api_s3_sync_map(req: S3MapSyncRequest) -> dict:
    bundle = wifi_soop.export_esp32_s3_map(
        max_anchors=req.max_anchors,
        max_fingerprints=req.max_fingerprints,
    )
    bundle["waypoints"] = req.waypoints
    bundle["collector_rule"] = "esp32_s3_drone_only_never_base"
    queued = topology.queue_c3_downlink("reference_map_sync", bundle)
    flushed_usb = _flush_c3_outbox_serial()
    return {"ok": True, "queued": queued, "flushed_usb": flushed_usb, "anchors_count": len(bundle.get("anchors", [])), "waypoints_count": len(req.waypoints)}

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
    return {"ok": True, "ports": Esp32C3SerialBridge.available_ports(), "status": c3_serial.status()}

@app.post("/api/c3/serial/connect")
def api_c3_serial_connect(req: C3SerialConnectRequest) -> dict:
    res = c3_serial.connect(req.port, req.baudrate)
    flushed = _flush_c3_outbox_serial() if res.get("ok") else 0
    topology.mark_link("base_to_c3", bool(res.get("ok")), f"usb:{req.port}@{req.baudrate}")
    return {**res, "flushed_outbox": flushed, "status": c3_serial.status()}

@app.post("/api/c3/serial/disconnect")
def api_c3_serial_disconnect() -> dict:
    c3_serial.disconnect()
    topology.mark_link("base_to_c3", False, "usb_disconnected")
    return {"ok": True, "status": c3_serial.status()}

@app.post("/api/c3/serial/flush")
def api_c3_serial_flush() -> dict:
    sent = _flush_c3_outbox_serial()
    return {"ok": True, "sent": sent, "pending": len(topology.c3_outbox), "status": c3_serial.status()}
