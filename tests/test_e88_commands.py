"""Ciclo de comandos da base (arm -> takeoff -> voo -> land/emergency) + protocolo nativo E88."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("E88_GCS_DATA_DIR", tempfile.mkdtemp(prefix="e88gcs-cmd-"))
os.environ.setdefault("E88_UDP_PORT", "18931")

from fastapi.testclient import TestClient  # noqa: E402

from e88_gcs.e88_native import (  # noqa: E402
    Axes, E88NativeLink, action_encoding, decode_telemetry, encode_frame,
    encode_gl21, encode_legacy9, encode_wifi8, xor_bytes,
)
from e88_gcs.server import app  # noqa: E402


def test_encoders_legacy_gl_wifi():
    fx = encode_legacy9(Axes(), 0x01)  # takeoff
    assert len(fx) == 9 and fx[0] == 0x03 and fx[1] == 0x66 and fx[6] == 0x01
    assert fx[7] == xor_bytes(fx[2:7]) and fx[8] == 0x99
    land = encode_legacy9(Axes(), 0x02)
    assert land[6] == 0x02 and land[7] == 0x02
    gl = encode_gl21(Axes(), 0x01, 0x02)
    assert len(gl) == 21 and gl[0] == 0x03 and gl[2] == 0x14 and gl[20] == 0x99
    assert gl[19] == xor_bytes([0x01, 0x80, 0x80, 0x80, 0x80, 0x02])
    w8 = encode_wifi8(Axes(), 0x01)
    assert len(w8) == 8 and w8[0] == 0x66 and w8[5] == 0x01 and w8[7] == 0x99
    assert encode_frame("e88pro_7099_legacy9", Axes(), flags=0x04)[6] == 0x04
    assert action_encoding("e88pro_7099_legacy9", "takeoff")["flags"] == 0x01
    assert action_encoding("e88pro_7099_legacy9", "camera_front")["payload"] == bytes([0x06, 0x01])
    assert decode_telemetry("e88pro_7099_legacy9", bytes([0x65, 1, 2, 3, 0, 0, 0x01]))["flying"] is True


def test_native_link_blocks_experimental_and_flight_until_allowed():
    link = E88NativeLink()
    link.configure(enabled=True, profile="wifi_uav20_experimental", allow_flight_commands=True)
    assert link.config["allow_flight_commands"] is False
    assert link.action("takeoff")["ok"] is False
    link.configure(enabled=True, profile="e88pro_7099_legacy9", host="127.0.0.1", port=1,
                   allow_flight_commands=False, deadman=True)
    assert link.action("takeoff") == {"ok": False, "error": "flight_commands_not_allowed"}
    link.configure(allow_flight_commands=True, rate_hz=25)
    res = link.action("takeoff")
    assert res["ok"] and res["action"] == "takeoff"
    assert link.set_rc(0.2, 0.0, 0.1, 0.0)["ok"]
    time.sleep(0.15)
    st = link.status()
    assert st["stats"]["tx"] > 0 and st["running"] is True
    link.shutdown()
    assert link.status()["config"]["enabled"] is False


def test_catalog_and_lifecycle_endpoints():
    with TestClient(app) as client:
        cat = client.get("/api/commands").json()
        ids = {c["id"] for c in cat["commands"]}
        for need in ("arm", "takeoff", "land", "hover", "rtl", "emergency_stop", "rc",
                     "mode_free", "route_upload", "route_start", "scan_step", "scan_stop",
                     "motor_stop_all", "e88_native_action"):
            assert need in ids, need

        assert client.post("/api/arm", json={"arm": False}).status_code == 200
        assert client.post("/api/takeoff", json={"alt_m": 1.5}).status_code == 409

        assert client.post("/api/arm", json={"arm": True}).json()["armed"] is True
        rc = client.post("/api/rc", json={"throttle": 0.1, "yaw": 0.0, "pitch": 0.0, "roll": 0.0})
        assert rc.status_code == 200 and rc.json()["accepted"] is True  # RC em IDLE armado (fix)

        t = client.post("/api/takeoff", json={"alt_m": 2.0})
        assert t.status_code == 200 and t.json()["mode"] == "HOVER"
        assert client.post("/api/hover").json()["mode"] == "HOVER"
        assert client.post("/api/land").json()["mode"] == "LAND"
        assert client.post("/api/rtl").json()["mode"] == "RTL"
        e = client.post("/api/emergency_stop").json()
        assert e["armed"] is False and e["mode"] == "IDLE"
        assert client.post("/api/scan/stop").json()["cmd"] == "scan_stop"

        # nativo: desligado = 409; habilitado + permite voo = 200
        assert client.post("/api/e88/native/action", json={"action": "takeoff"}).status_code == 409
        cfg = client.post("/api/e88/native/config", json={
            "enabled": True, "profile": "e88pro_7099_legacy9", "host": "127.0.0.1", "port": 1,
            "allow_flight_commands": True, "rate_hz": 25,
        }).json()
        assert cfg["config"]["enabled"] is True
        act = client.post("/api/e88/native/action", json={"action": "takeoff"})
        assert act.status_code == 200 and act.json()["action"] == "takeoff"
        rc2 = client.post("/api/e88/native/rc", json={"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.1})
        assert rc2.status_code == 200
        stop = client.post("/api/e88/native/stop")
        assert stop.status_code == 200 and stop.json()["config"]["enabled"] is False
