"""APIs novas 0.6.0: navegação (Wi-Fi/CNN opcionais), visão/fluxo, reconhecimento, hold, SSE e localidade CNN."""
import base64
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("E88_GCS_DATA_DIR", tempfile.mkdtemp(prefix="e88gcs-new-"))
os.environ.setdefault("E88_UDP_PORT", "18899")

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from e88_gcs.server import app  # noqa: E402

WEB = Path(__file__).resolve().parent.parent / "web" / "e88_gcs_pro.html"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _img_b64(seed: int, style: str = "scene") -> str:
    if style == "other":
        # Cena visualmente bem diferente (fundo claro, listras diagonais e círculos pretos).
        img = np.full((240, 320, 3), 235, dtype=np.uint8)
        for x in range(0, 320, 40):
            cv2.line(img, (x, 0), (x + 120, 239), (10, 10, 10), 7)
        for i in range(8):
            cv2.circle(img, (30 + i * 38, 60 + (i % 3) * 55), 22, (20, 20, 120), -1)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    rng = np.random.default_rng(seed)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:] = tuple(int(c) for c in rng.integers(20, 120, size=3))
    for _ in range(22):
        x, y = int(rng.integers(10, 300)), int(rng.integers(10, 220))
        w, h = int(rng.integers(20, 90)), int(rng.integers(20, 80))
        col = tuple(int(c) for c in rng.integers(60, 240, size=3))
        cv2.rectangle(img, (x, y), (min(319, x + w), min(239, y + h)), col, -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def test_nav_config_toggles_and_persistence(client):
    r = client.get("/api/nav/config").json()
    assert r["sensor_kalman"] is True and r["visual_slam_navigation"] is False
    r = client.post("/api/nav/config", json={"wifi_reference": False, "visual_reference": False}).json()
    assert r["wifi_reference"] is False and r["visual_reference"] is False
    assert r["sources"] == ["sensores"]
    st = client.get("/api/status").json()
    assert st["nav"]["wifi_reference"] is False and st["nav"]["visual_reference"] is False
    assert client.get("/api/db/state").json()  # db responde
    r = client.post("/api/nav/config", json={"wifi_reference": True, "visual_reference": True}).json()
    assert r["wifi_reference"] is True and r["visual_reference"] is True
    assert set(r["sources"]) == {"sensores", "wifi_ancoras_rssi", "visual_cnn_localidade"}


def test_vision_config_scale_and_optional_optical_flow(client):
    r = client.post("/api/vision/config", json={"input_scale": 0.5, "optical_flow_enabled": False}).json()
    assert r["flow_input_percent"] == 50
    assert r["optical_flow_enabled"] is False
    assert r["mapping_slam_mode"] == "somente_sensores"
    g = client.get("/api/vision/config").json()
    assert g["flow_input_scale"] == 0.5 and g["optical_flow_enabled"] is False
    r2 = client.post("/api/vision/config", json={"input_scale": 1.0, "optical_flow_enabled": True}).json()
    assert r2["flow_input_percent"] == 100 and r2["optical_flow_enabled"] is True


def test_place_capture_gallery_recognize_delete(client):
    img = _img_b64(123)
    scene = "teste_local_cnn"
    r = client.post("/api/place/capture", json={"scene": scene, "image_b64": img, "name": "snap1"})
    assert r.status_code == 200, r.text
    entry = r.json()["entry"]
    assert entry["scene"] == scene and entry["id"].startswith("PL-")
    assert "embedding" not in entry  # embedding fica no acervo, não no payload
    # Segundo snapshot do mapeamento (galeria com 2+ imagens usa cosseno centralizado).
    img2 = _img_b64(124)
    r2 = client.post("/api/place/capture", json={"scene": scene, "image_b64": img2, "name": "snap2"})
    assert r2.status_code == 200, r2.text
    lst = client.get(f"/api/place/gallery?scene={scene}").json()
    assert lst["count"] >= 2
    rec = client.post("/api/place/recognize", json={"scene": scene, "image_b64": img, "fuse": True})
    assert rec.status_code == 200, rec.text
    d = rec.json()
    assert d["matched"] is True and d["scene"] == scene
    assert d["method"].startswith("cosine_cnn_embeddings")
    assert d["similarity"] >= 0.5
    assert d["fused_pose"] is not None and d["fused_pose"]["source"] == "visual_place_cnn"
    # Imagem de outro lugar não deve reconhecer como a mesma localidade (cosseno abaixo do limiar).
    other = client.post("/api/place/recognize", json={"scene": scene, "image_b64": _img_b64(999, "other"), "fuse": True}).json()
    assert other["matched"] is False
    assert other["fused_pose"] is None
    rm = client.delete(f"/api/place/gallery/{entry['id']}?scene={scene}").json()
    assert rm["ok"] is True
    st = client.get("/api/place/status").json()
    assert st["comparison"] == "cosine_embeddings_only"
    assert st["similarity"] == "cosine_embeddings_only"


def test_recognition_sweep_with_wifi_scan(client):
    client.post("/api/location/manual", json={"lat": -23.05, "lon": -43.55, "alt_m": 0.0, "lock_gps": True})
    client.post("/api/place/capture", json={"scene": "recon_cena", "image_b64": _img_b64(55)})
    r = client.post("/api/recognize/start", json={"step_deg": 90.0, "dwell_ms": 100}).json()
    assert r["ok"] is True and r["steps_total"] == 4 and r["steps_done"] == 0 and r["active"] is True
    scan = client.post("/api/wifi/scan", json={"beacons": [
        {"bssid": "AA:BB:CC:DD:EE:01", "ssid": "ap1", "rssi_dbm": -55},
        {"bssid": "AA:BB:CC:DD:EE:02", "ssid": "ap2", "rssi_dbm": -70},
    ]}).json()
    assert scan["ok"] is True
    assert scan["recognition"]["steps_done"] == 1 and scan["recognition"]["steps_total"] == 4
    assert "wifi_reference" in scan and "wifi_nav_fused" in scan
    stop = client.post("/api/recognize/stop").json()
    assert stop["ok"] is True and stop["recognition"]["active"] is False


def test_hold_map_records_fingerprint_and_anchors_progress(client):
    client.post("/api/location/manual", json={"lat": -23.05, "lon": -43.55, "alt_m": 0.0, "lock_gps": True})
    r = client.post("/api/hold/map", json={"step_deg": 60.0, "dwell_ms": 100}).json()
    assert r["ok"] is True and r["steps_total"] == 6 and r["mapping_active"] is True
    scan = client.post("/api/wifi/scan", json={"beacons": [
        {"bssid": "AA:BB:CC:DD:EF:01", "ssid": "ap1", "rssi_dbm": -60},
    ]}).json()
    assert scan["hold"]["steps_done"] == 1
    assert scan["mapping"] is not None
    assert scan["mapping"].get("fingerprint") is not None
    stop = client.post("/api/hold/stop").json()
    assert stop["ok"] is True and stop["mapping_active"] is False
    assert client.get("/api/status").json()["wifi_soop"]["mapping_active"] is False


def test_sse_format_route_and_model3d(client):
    from e88_gcs import server as srv
    assert client.get("/api/model3d").json()["ok"] is True
    frame = srv._sse_format("status", {"connected": False})
    assert frame.startswith("id: ") and "event: status\n" in frame and "data: " in frame and frame.endswith("\n\n")
    paths = {getattr(r, "path", "") for r in srv.app.routes}
    assert "/api/events/stream" in paths
    # O ticker empurra status/modelo por SSE; sem clientes SSE não deve explodir.
    srv._sse_publish("model", {"x": 1})


def test_frontend_has_new_controls_and_no_localhost_defaults():
    html = WEB.read_text(encoding="utf-8")
    assert 'id="boxMapNav"' in html
    assert 'id="btnPlaceCapture"' in html and 'id="btnPlaceRecognize"' in html
    assert 'id="navWifiRef"' in html and 'id="navVisRef"' in html
    assert 'id="flowInputScale"' in html and 'id="flowOpticalOn"' in html
    assert "EventSource" in html and "/api/events/stream" in html
    assert "POV + Modelo" in html and 'id="povHud"' in html
    assert 'value="ws://localhost:8080/ws/telemetry"' not in html
    assert "SLAM visual (YOLO)" not in html
