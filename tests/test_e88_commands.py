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
    assert action_encoding("e88pro_7099_legacy9", "unlock")["flags"] == 0x40
    assert action_encoding("e88pro_7099_legacy9", "unlock")["duration_ms"] == 800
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
    un = link.action("unlock")
    assert un["ok"] and un["action"] == "unlock" and un["duration_ms"] == 800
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
        for need in ("arm", "start", "rc_pulse", "takeoff", "land", "hover", "rtl", "emergency_stop", "rc",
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

        # ligar/parear (botao do controle) + direcional (pulso com retorno ao neutro)
        st = client.post("/api/start", json={}).json()
        assert st["ok"] and st["armed"] is True and st["mode"] == "FREE"
        up = client.post("/api/rc/pulse", json={"axis": "throttle", "direction": "up", "value": 0.35, "duration_ms": 120})
        assert up.status_code == 200 and up.json()["accepted"] is True
        time.sleep(0.25)
        from e88_gcs.server import controller as _ctrl
        assert _ctrl.state.last_rc.throttle == 0.0  # voltou ao neutro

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


def test_start_with_native_sequence_and_rc_feeds_native():
    with TestClient(app) as client:
        client.post("/api/arm", json={"arm": False})
        cfg = client.post("/api/e88/native/config", json={
            "enabled": True, "profile": "wifi_8k_8090", "host": "127.0.0.1", "port": 1,
            "allow_flight_commands": True, "rate_hz": 25,
        }).json()
        assert cfg["config"]["profile"] == "wifi_8k_8090"
        st = client.post("/api/start", json={}).json()
        assert st["ok"] and st["armed"] and st["native"]["ok"]
        steps = [s["action"] for s in st["native"]["steps"]]
        assert "unlock" in steps and "calibrate_gyro" in steps and "enter_wifi_control" in steps
        rc = client.post("/api/rc", json={"throttle": 0.2, "yaw": 0.0, "pitch": 0.0, "roll": 0.0})
        assert rc.status_code == 200 and rc.json()["accepted"] is True and rc.json().get("native_rc", {}).get("ok") is True
        client.post("/api/e88/native/stop")


def test_c3_serial_telemetry_feeds_controller():
    from e88_gcs.server import _on_c3_serial_packet, controller, topology
    tele = {
        "type": "telemetry",
        "payload": {
            "timestamp_ms": 123456, "dt_s": 0.25, "armed": True, "mode": "HOVER",
            "fw_version": "bench-c3-test", "chip": "ESP32-C3",
            "imu": {"roll_deg": 3.5, "pitch_deg": -2.0, "yaw_deg": 91.0,
                    "gx_rad_s": 0.0, "gy_rad_s": 0.0, "gz_rad_s": 0.05, "alt_m": 2.25},
            "flow": {"vx_m_s": 0.1, "vy_m_s": -0.1, "quality": 0.8},
            "gps": None, "ranges": [], "lidar2d": [], "bench": "synthetic_usb",
        },
    }
    _on_c3_serial_packet(tele)
    assert controller.state.connected is True
    assert controller.state.armed is True
    assert controller.state.chip == "ESP32-C3"
    assert controller.state.fw_version == "bench-c3-test"
    snap = controller.ekf.snapshot()
    assert abs(float(snap["alt_m"]) - 2.25) < 1.0
    assert topology.s3_telemetry.get("chip") == "ESP32-C3"
    assert topology.links["c3_to_s3"]["ok"] is True


def test_native_transport_option_default_udp_and_c3_bridge():
    from e88_gcs.e88_native import E88NativeLink
    link = E88NativeLink()
    assert link.status()["transport"] == "udp"  # padrao: base direto no drone
    sent = []
    link.set_tx_callback(lambda payload, port: sent.append((bytes(payload), port)) or True)
    link.configure(enabled=True, profile="e88pro_7099_legacy9", host="192.168.1.1", port=7099,
                   allow_flight_commands=True, transport="c3", rate_hz=25)
    assert link.status()["config"]["transport"] == "c3"
    res = link.action("takeoff")
    assert res["ok"]
    time.sleep(0.15)
    frames = [p for p, _pt in sent if len(p) == 9 and p[0] == 0x03 and p[1] == 0x66]
    assert frames, sent
    link.shutdown()
    # transporte invalido e recusado
    try:
        link.configure(transport="wifi")
        raise AssertionError("deveria recusar transporte invalido")
    except ValueError:
        pass


def test_c3_bridge_video_and_udp_rx_handlers():
    import e88_gcs.server as srv
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9"
    srv._on_c3_serial_packet({"type": "video_rx", "payload": {"len": len(jpeg), "hex": jpeg.hex(), "from": "192.168.4.1:8888"}})
    assert srv.udp_receiver.latest_jpeg == jpeg
    assert srv.topology.links["e88_to_base_video"]["ok"] is True
    hb = bytes([0x01, 0x01])
    srv._on_c3_serial_packet({"type": "udp_rx", "payload": {"len": 2, "hex": hb.hex(), "from": "192.168.1.1:7099"}})
    srv._on_c3_serial_packet({"type": "bridge_status", "payload": {"mode": "e88_bridge", "state": "connected", "ip": "192.168.10.2"}})
    assert srv._c3_bridge_status.get("mode") == "e88_bridge"


def test_c3_bridge_config_requires_serial():
    with TestClient(app) as client:
        r = client.post("/api/c3/bridge/config", json={"ssid": "E88-TEST", "pass": "12345678"})
        assert r.status_code == 409


def test_trim_endpoint_and_native_neutral_offset():
    from e88_gcs.e88_native import E88NativeLink
    link = E88NativeLink()
    sent = []
    link.set_tx_callback(lambda payload, port: sent.append(bytes(payload)) or True)
    link.configure(enabled=True, profile="e88pro_7099_legacy9", host="192.168.1.1", port=7099,
                   allow_flight_commands=True, transport="c3", rate_hz=25)
    tr = link.set_trim({"pitch": 0.25})
    assert tr["pitch"] == 0.25
    time.sleep(0.12)
    link.shutdown()
    frames = [f for f in sent if len(f) == 9 and f[0] == 0x03 and f[1] == 0x66]
    assert frames and any(f[3] > 0x80 for f in frames)  # neutro (pitch) deslocado para frente (stick frente = pitch + = byte > 0x80)
    link.set_trim(reset=True)
    assert link.set_trim()["pitch"] == 0.0
    with TestClient(app) as client:
        r = client.post("/api/trim", json={"pitch": 0.02}).json()
        assert r["ok"] and r["trim"]["pitch"] == 0.02 and r["native_trim"]["pitch"] == 0.02
        g = client.get("/api/trim").json()
        assert g["trim"]["pitch"] == 0.02
        z = client.post("/api/trim", json={"reset": True}).json()
        assert z["trim"]["pitch"] == 0.0 and z["native_trim"]["pitch"] == 0.0


def test_axis_direction_legacy9_sem_inversao():
    link = E88NativeLink()
    sent = []
    link.set_tx_callback(lambda payload, port: sent.append(bytes(payload)) or True)
    link.configure(enabled=True, profile="e88pro_7099_legacy9", host="192.168.1.1", port=7099,
                   allow_flight_commands=True, transport="c3", rate_hz=25, gear=3)
    link.set_rc(0.5, 0.5, 0.5, 0.5)  # direita, frente, cima, direita
    time.sleep(0.12)
    frames = [f for f in sent if len(f) == 9 and f[0] == 0x03 and f[1] == 0x66]
    assert frames
    f = frames[-1]
    assert f[2] > 0x80  # roll direita
    assert f[3] > 0x80  # pitch frente (avancar)
    assert f[4] > 0x80  # throttle cima
    assert f[5] > 0x80  # yaw direita
    # fundo do curso (roll esquerdo etc.) tem que ficar na faixa valida 50..200
    sent.clear()
    link.set_rc(-1.0, -1.0, 0.0, -1.0)
    time.sleep(0.12)
    link.shutdown()
    frames = [f for f in sent if len(f) == 9 and f[0] == 0x03 and f[1] == 0x66]
    assert frames
    f = frames[-1]
    assert 50 <= f[2] < 0x80  # roll esquerda (nao pode virar 0x01)
    assert 50 <= f[3] < 0x80  # pitch tras
    assert 50 <= f[5] < 0x80  # yaw esquerda


def test_unlock_endpoint_arms_and_sends_unlock_flag():
    with TestClient(app) as client:
        r = client.post("/api/unlock", json={})
        assert r.status_code == 200 and r.json()["armed"] is True and r.json()["mode"] == "FREE"
        st = client.get("/api/e88/native/status").json()
        assert st["config"]["transport"] in ("udp", "c3")
        assert client.get("/api/commands").json()["count"] >= 44


def test_remote_bindings_persist_in_db():
    with TestClient(app) as client:
        saved = client.post("/api/e88/remote/bindings", json={"bindings": {
            "throttle_up": {"key": "KeyI", "gp": "axis:1-"},
            "start_pair": {"key": "Enter", "gp": "btn:9"},
        }}).json()
        assert saved["ok"] and saved["persisted"] and saved["count"] == 2
        got = client.get("/api/e88/remote/bindings").json()
        assert got["persisted"] is True
        assert got["bindings"]["throttle_up"]["key"] == "KeyI"
        assert got["bindings"]["start_pair"]["gp"] == "btn:9"
        from e88_gcs.server import db as _db
        assert _db.get_kv("e88_remote_bindings")["start_pair"]["key"] == "Enter"
