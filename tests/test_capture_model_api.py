"""Captura->modela (voo livre): start coleta frames -> stop processa em background -> relatorio."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pytest

os.environ.setdefault("E88_GCS_DATA_DIR", tempfile.mkdtemp(prefix="e88gcs-cm-"))
os.environ.setdefault("E88_UDP_PORT", "18901")

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import e88_gcs.server as srv  # noqa: E402
from e88_gcs.server import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sharp(seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _pose(e=0.0):
    return {"east_m": e, "north_m": 0.0, "alt_m": 2.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}


def test_capture_model_start_stop_report(client, monkeypatch):
    calls = {"mono": 0, "ingest": 0}

    def fake_mono_points(img, pose):
        calls["mono"] += 1
        pts = [{"x": float(pose["east_m"]) + 1.0, "y": 2.0, "z": 1.0, "r": 10, "g": 20, "b": 30,
                "u": 100, "v": 100}]
        return pts, {"model_scale": 5.0, "calibration": "fake", "source": "model"}

    def fake_ingest(img, pose, pts, meta):
        calls["ingest"] += 1
        return {"cloud_added": 5, "dense_mesh": {"faces_added": 3}, "anchors_fixed": []}

    srv.capture_model._mono_points = fake_mono_points
    srv.capture_model._ingest = fake_ingest

    r = client.post("/api/capture-model/start", json={"config": {"record_max_fps": 100.0}})
    assert r.status_code == 200 and r.json()["capture_model"]["recording"] is True

    # simula o ticker coletando o voo (direita = par lateral valido)
    for k, e in enumerate([0.0, 0.15, 0.30, 0.45]):
        assert srv.capture_model.collect(_sharp(k + 1), _pose(e), 5000.0 + k, now=2000.0 + k)

    st = client.get("/api/capture-model/status").json()["capture_model"]
    assert st["frames_collected"] == 4

    r = client.post("/api/capture-model/stop", json={"process": True})
    assert r.status_code == 200

    rep = None
    for _ in range(50):
        st = client.get("/api/capture-model/status").json()["capture_model"]
        if st["report"] is not None and not st["processing"]:
            rep = st["report"]
            break
        time.sleep(0.1)
    assert rep is not None, "relatorio nao concluiu"
    assert rep["frames_collected"] == 4
    assert rep["keyframes"] >= 2
    assert rep["mode"] == "monocular_ancorado"
    assert len(rep["route_estimated"]) == rep["keyframes"]
    assert calls["mono"] >= 2 and calls["ingest"] >= 2
    assert rep["totals"]["cloud_added"] >= 5
