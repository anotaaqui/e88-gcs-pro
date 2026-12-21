"""WS de telemetria: mensagem rc do gamepad não pode derrubar a conexão."""
import os
import tempfile

os.environ.setdefault("E88_GCS_DATA_DIR", tempfile.mkdtemp(prefix="e88_gcs_test_"))

from fastapi.testclient import TestClient  # noqa: E402

from e88_gcs.server import app  # noqa: E402


def test_ws_rc_message_keeps_connection_alive() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/telemetry") as ws:
        first = ws.receive_json()
        assert first.get("type") == "status"
        ws.send_json({"type": "rc", "roll": 0.1, "pitch": -0.2, "yaw": 0.0, "throttle": 0.3})
        # Frame malformado também não derruba o socket.
        ws.send_json({"type": "status", "bogus": True})
        ws.send_json({"type": "rc", "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0})
        # Conexão segue viva para um comando cmd normal.
        r = client.post("/api/mode", json={"mode": "IDLE"})
        assert r.status_code == 200


def test_calibration_gyro_alias_exists() -> None:
    client = TestClient(app)
    r = client.post("/api/calibration/gyro")
    assert r.status_code == 200
