"""Link UDP nativo para drones da familia E88 (frames binarios por perfil).

Perfis e encoders derivados do projeto e88-pro-bridge (E88_MAP_NAV_PRO_v20):
- e88pro_7099_legacy9 : UDP 7099, 9 bytes  (03 66 R P T Y FLAGS XOR 99)
- e88pro_7099_gl21    : UDP 7099, 21 bytes (03 66 14 R P T Y F1 F2 ... XOR 99)
- wifi_8k_8090        : UDP 8090, 8 bytes  (66 R P T Y FLAGS XOR 99)
- wifi_uav20_experimental: bloqueado para voo (transporte UDP nao confirmado)

O link envia os frames continuamente na taxa configurada (eixos neutros quando
sem RC/deadman), aplica flags de acao por ~320 ms e heartbeat do perfil.
Seguranca: comandos de voo exigem allow_flight_commands=True e perfil conhecido;
emergency_stop corta motores (pode causar queda).
"""
from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from typing import Any

PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "e88pro_7099_legacy9": {
        "label": "E88 Pro / UDP 7099 / Legacy 9 bytes",
        "host": "192.168.1.1", "port": 7099, "heartbeat_port": 7099,
        "frame_bytes": 9, "rate_hz": 25, "confidence": "community-capture",
        "source": "Buff220 E88 Pro reverse engineering; verify against the exact aircraft",
        "capabilities": ["takeoff", "land", "emergency_stop", "flip", "headless", "headless_on",
                         "headless_off", "unlock", "return_home", "calibrate_gyro", "camera_front",
                         "camera_bottom", "stop_flight", "telemetry_raw"],
        "camera_codes": {"front": 1, "bottom": 2},
        "heartbeat": {"payload_hex": "01 01", "interval_ms": 1000},
        "video_url": "rtsp://192.168.1.1:7070/webcam",
    },
    "e88pro_7099_gl21": {
        "label": "E88 Pro GL / UDP 7099 / GL 21 bytes",
        "host": "192.168.1.1", "port": 7099, "heartbeat_port": 7099,
        "frame_bytes": 21, "rate_hz": 20, "confidence": "community-capture",
        "source": "Buff220 E88 Pro GL reverse engineering; other KL-908 implementations differ",
        "capabilities": ["takeoff_land_flag", "takeoff", "land", "emergency_stop", "flip",
                         "headless", "headless_on", "headless_off", "altitude_hold_on",
                         "altitude_hold_off", "calibrate_gyro", "camera_front", "camera_bottom",
                         "stop_flight", "telemetry_raw"],
        "camera_codes": {"front": 1, "bottom": 2},
        "heartbeat": {"payload_hex": "01 01", "interval_ms": 50},
        "video_url": "rtsp://192.168.1.1:7070/webcam",
    },
    "wifi_8k_8090": {
        "label": "WIFI_8K_ / UDP 8090 / 8 bytes",
        "host": "192.168.4.153", "port": 8090, "heartbeat_port": 8090,
        "frame_bytes": 8, "rate_hz": 25, "confidence": "pcap-confirmed-for-WIFI_8K_Wf48702",
        "source": "Maritaca / WIFI_8K_ protocol captures; confirm SSID and IP",
        "capabilities": ["takeoff", "land", "emergency_stop", "flip", "headless", "headless_on",
                         "headless_off", "lock", "unlock", "calibrate_gyro", "wifi_control_mode",
                         "enter_wifi_control", "exit_wifi_control", "keepalive"],
        "camera_codes": {}, "heartbeat": {"payload_hex": "AA 80 80 00 80 00 80 55", "interval_ms": 790},
        "video_url": "",
    },
    "wifi_uav20_experimental": {
        "label": "WIFI UAV / 20 bytes / experimental",
        "host": "192.168.1.1", "port": 8800, "heartbeat_port": 8800,
        "frame_bytes": 20, "rate_hz": 25, "confidence": "uart-frame-derived-udp-not-confirmed",
        "source": "20-byte UART frame shape; UDP transport not proven for all E88 variants",
        "capabilities": ["takeoff", "land", "emergency_stop", "calibrate_gyro", "headless"],
        "camera_codes": {}, "heartbeat": None, "video_url": "",
        "experimental": True,
    },
}

LEGACY_FLAGS = {"takeoff": 0x01, "land": 0x02, "emergency_stop": 0x04,
                "flip": 0x08, "headless_on": 0x10, "return_home": 0x20,
                "unlock": 0x40, "calibrate_gyro": 0x80}
WIFI8_FLAGS = {"takeoff": 0x01, "land": 0x02, "emergency_stop": 0x04,
               "flip": 0x08, "headless_on": 0x10, "lock": 0x20,
               "unlock": 0x40, "calibrate_gyro": 0x80}
FLIGHT_ACTIONS = {"takeoff", "land", "emergency_stop", "flip", "headless_on", "headless_off",
                  "return_home", "altitude_hold_on", "altitude_hold_off", "stop_flight",
                  "lock", "unlock"}


@dataclass(frozen=True)
class Axes:
    roll: int = 128
    pitch: int = 128
    throttle: int = 128
    yaw: int = 128

    def checked(self) -> "Axes":
        if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 255
               for v in (self.roll, self.pitch, self.throttle, self.yaw)):
            raise ValueError("Eixos devem ser inteiros entre 0 e 255")
        return self


def xor_bytes(values: bytes | list[int] | tuple[int, ...]) -> int:
    out = 0
    for b in values:
        out ^= int(b) & 0xFF
    return out & 0xFF


def encode_legacy9(axes: Axes = Axes(), flags: int = 0) -> bytes:
    axes.checked()
    body = [0x03, 0x66, axes.roll, axes.pitch, axes.throttle, axes.yaw, flags & 0xFF]
    return bytes(body + [xor_bytes(body[2:7]), 0x99])


def encode_gl21(axes: Axes = Axes(), flags1: int = 0, flags2: int = 0x02) -> bytes:
    axes.checked()
    body = [0x03, 0x66, 0x14, axes.roll, axes.pitch, axes.throttle, axes.yaw, flags1 & 255, flags2 & 255] + [0] * 10
    return bytes(body + [xor_bytes([flags1, axes.pitch, axes.roll, axes.throttle, axes.yaw, flags2]), 0x99])


def encode_wifi8(axes: Axes = Axes(), flags: int = 0) -> bytes:
    axes.checked()
    body = [0x66, axes.roll, axes.pitch, axes.throttle, axes.yaw, flags & 255]
    return bytes(body + [xor_bytes(body[1:6]), 0x99])


def encode_wifi8_keepalive() -> bytes:
    return bytes([0xAA, 0x80, 0x80, 0x00, 0x80, 0x00, 0x80, 0x55])


def encode_wifi_uav20(axes: Axes = Axes(), command: int = 0, headless: bool = False) -> bytes:
    axes.checked()
    frame = [0] * 20
    frame[0:2] = [0x66, 0x14]
    frame[2:8] = [axes.roll, axes.pitch, axes.throttle, axes.yaw, command & 255,
                  0x03 if headless else 0x02]
    frame[18] = xor_bytes(frame[2:8])
    frame[19] = 0x99
    return bytes(frame)


def encode_frame(profile: str, axes: Axes = Axes(), *, flags: int = 0, flags2: int = 0x02,
                 command: int = 0, headless: bool = False) -> bytes:
    if profile == "e88pro_7099_legacy9":
        return encode_legacy9(axes, flags)
    if profile == "e88pro_7099_gl21":
        return encode_gl21(axes, flags, flags2)
    if profile == "wifi_8k_8090":
        return encode_wifi8(axes, flags)
    if profile == "wifi_uav20_experimental":
        return encode_wifi_uav20(axes, command, headless)
    raise ValueError(f"Perfil UDP E88 desconhecido: {profile}")


def action_encoding(profile: str, action: str, *, headless: bool = False,
                    camera_front_code: int | None = None,
                    camera_bottom_code: int | None = None) -> dict[str, Any]:
    action = action.lower()
    if profile == "e88pro_7099_legacy9":
        if action in LEGACY_FLAGS:
            # unlock (0x40) e calibracao (0x80) precisam de mais frames (~0,6-0,8 s) para o
            # drone reconhecer o botao do controle; takeoff/land/etc ficam em 320 ms.
            # Calibracao: o app oficial segura a flag por ~2 s (testado em bancada).
            # takeoff/land/emergency: o app oficial segura a flag por ~1 s (testado: sem
            # o 0x01 sustentado o drone gira no chao mas nao decola pela bridge).
            dur = (800 if action == "unlock"
                   else 2000 if action == "calibrate_gyro"
                   else 1000 if action in ("takeoff", "land", "emergency_stop")
                   else 320)
            return {"kind": "control_flag", "flags": LEGACY_FLAGS[action], "duration_ms": dur}
        if action == "headless_off":
            return {"kind": "control_flag", "flags": 0, "duration_ms": 320, "headless": False}
        if action == "camera_front":
            return {"kind": "special", "payload": bytes([0x06, camera_front_code or 1])}
        if action == "camera_bottom":
            return {"kind": "special", "payload": bytes([0x06, camera_bottom_code or 2])}
        if action == "stop_flight":
            return {"kind": "special", "payload": bytes([0x08, 0x01])}
        if action == "media_photo_ack":
            return {"kind": "special", "payload": bytes([0x09, 0x01])}
        if action == "media_video_ack":
            return {"kind": "special", "payload": bytes([0x09, 0x02])}
    elif profile == "e88pro_7099_gl21":
        gl = {"takeoff": (0x01, 0x00), "land": (0x01, 0x00), "emergency_stop": (0x02, 0x00),
              "calibrate_gyro": (0x04, 0x00), "flip": (0x08, 0x00),
              "headless_on": (0x00, 0x01), "headless_off": (0x00, 0x00),
              "altitude_hold_on": (0x00, 0x02), "altitude_hold_off": (0x00, 0x00)}
        if action in gl:
            f1, f2 = gl[action]
            return {"kind": "control_flags", "flags1": f1, "flags2": f2, "duration_ms": 320}
        if action == "camera_front":
            return {"kind": "special", "payload": bytes([0x06, camera_front_code or 1])}
        if action == "camera_bottom":
            return {"kind": "special", "payload": bytes([0x06, camera_bottom_code or 2])}
        if action == "stop_flight":
            return {"kind": "special", "payload": bytes([0x08, 0x01])}
    elif profile == "wifi_8k_8090":
        if action in WIFI8_FLAGS:
            return {"kind": "control_flag", "flags": WIFI8_FLAGS[action], "duration_ms": 320}
        if action == "headless_off":
            return {"kind": "control_flag", "flags": 0, "duration_ms": 320, "headless": False}
        if action == "enter_wifi_control":
            return {"kind": "special", "port": 8080, "payload": bytes([0x42, 0x76])}
        if action == "exit_wifi_control":
            return {"kind": "special", "port": 8080, "payload": bytes([0x42, 0x77])}
    elif profile == "wifi_uav20_experimental":
        cmds = {"takeoff": 0x01, "emergency_stop": 0x02, "land": 0x03, "calibrate_gyro": 0x04}
        if action in cmds:
            return {"kind": "control_command", "command": cmds[action], "duration_ms": 320, "headless": headless}
    raise ValueError(f"Comando '{action}' não está mapeado para o perfil '{profile}'")


def decode_telemetry(profile: str, data: bytes) -> dict[str, Any]:
    r: dict[str, Any] = {"profile": profile, "length": len(data), "hex": data.hex(" ").upper()}
    if profile.startswith("e88pro_7099") and len(data) >= 7 and data[0] == 0x65:
        r.update({"kind": "status", "device_type": data[1], "firmware_raw": data[2:4].hex().upper(),
                  "flags": data[6], "flying": bool(data[6] & 0x01)})
    elif len(data) >= 2 and data[0] in (0x4D, 0x58):
        r.update({"kind": "media_event", "event": "photo" if data[0] == 0x4D else "video"})
    else:
        r["kind"] = "raw"
    return r


def _axis_to_byte(v: float, deflection: int, throttle: bool = False) -> int:
    v = max(-1.0, min(1.0, float(v)))
    out = 128 + int(round(v * float(deflection)))
    if throttle:
        return max(0, min(255, out))
    # E88 Pro: faixa util dos eixos de atitude no controle real e 50..200 (centro 128).
    # Fora disso (ex.: 0x01/0xFF) o drone pode ignorar o comando (roll esquerdo mudo).
    return max(50, min(200, out))


class E88NativeLink:
    """Envia frames binarios E88 por UDP num thread (taxa fixa + deadman + heartbeat)."""

    # Passos de byte por gear; 3 = 72 -> 128 +/- 72 = 56..200 (dentro da faixa 50..200 do E88).
    DEFLECTIONS = {1: 40, 2: 60, 3: 72}

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self.config: dict[str, Any] = {
            "enabled": False,
            "profile": "e88pro_7099_legacy9",
            "host": "192.168.1.1",
            "port": 7099,
            "rate_hz": 20,
            "gear": 1,
            "deadman": True,
            "deadman_timeout_ms": 300,
            "allow_flight_commands": False,
            "camera_front_code": 1,
            "camera_bottom_code": 2,
            # Transporte: "udp" = base conectada direto no drone (PADRAO);
            # "c3" = opcional, frames via USB do ESP32-C3 bridge (quando a base nao usa o Wi-Fi do drone).
            "transport": "udp",
        }
        self.tx_callback = None  # usado no transporte "c3": envia o datagrama pelo USB do C3
        self._axes = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        self._trim = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        self._last_rc_ts = 0.0
        self._pending: dict[str, Any] | None = None
        self._pending_until = 0.0
        self._headless = False
        self._gl_flags1 = 0
        self._gl_flags2 = 0x02
        self._last_heartbeat = 0.0
        self._telemetry: dict[str, Any] = {}
        self._stats = {"tx": 0, "rx": 0, "last_tx_ts": 0.0, "last_rx_ts": 0.0, "last_error": None,
                       "last_payload_hex": "", "last_tx_type": "idle"}

    # ---------- config ----------
    def configure(self, **kw: Any) -> dict[str, Any]:
        with self._lock:
            cfg = dict(self.config)
            if "profile" in kw and kw["profile"] is not None:
                prof = str(kw["profile"])
                if prof not in PROFILE_SPECS:
                    raise ValueError(f"perfil desconhecido: {prof}")
                cfg["profile"] = prof
                spec = PROFILE_SPECS[prof]
                if "host" not in kw or kw.get("host") is None:
                    cfg["host"] = spec["host"]
                if "port" not in kw or kw.get("port") is None:
                    cfg["port"] = spec["port"]
                cfg["rate_hz"] = spec["rate_hz"]
            for k in ("host",):
                if k in kw and kw[k] is not None:
                    cfg[k] = str(kw[k]).strip() or cfg[k]
            for k in ("port", "rate_hz", "gear", "deadman_timeout_ms", "camera_front_code", "camera_bottom_code"):
                if k in kw and kw[k] is not None:
                    cfg[k] = int(kw[k])
            for k in ("enabled", "deadman", "allow_flight_commands"):
                if k in kw and kw[k] is not None:
                    cfg[k] = bool(kw[k])
            if "transport" in kw and kw["transport"] is not None:
                tr = str(kw["transport"]).strip().lower()
                if tr not in ("udp", "c3"):
                    raise ValueError(f"transporte desconhecido: {tr}")
                cfg["transport"] = tr
            spec = PROFILE_SPECS.get(cfg["profile"], {})
            if spec.get("experimental"):
                cfg["allow_flight_commands"] = False
            cfg["port"] = max(1, min(65535, int(cfg["port"])))
            cfg["rate_hz"] = max(1, min(50, int(cfg["rate_hz"])))
            cfg["gear"] = int(cfg["gear"]) if int(cfg["gear"]) in self.DEFLECTIONS else 1
            cfg["deadman_timeout_ms"] = max(50, min(5000, int(cfg["deadman_timeout_ms"])))
            want_on = bool(cfg["enabled"])
            was_on = bool(self.config.get("enabled"))
            tr_changed = cfg.get("transport") != self.config.get("transport")
            self.config = cfg
            if want_on and not was_on:
                self._start_locked()
            elif not want_on and was_on:
                self._stop_locked()
            elif want_on and was_on and tr_changed:
                self._stop_locked()
                self._start_locked()
            return self.status()

    def set_tx_callback(self, cb) -> None:
        """Callback do transporte 'c3': cb(payload_bytes, port) -> bool."""
        self.tx_callback = cb

    def feed_udp_rx(self, data: bytes, from_addr: str = "") -> dict[str, Any]:
        """Datagrama recebido do drone via bridge C3 (linha udp_rx do USB)."""
        with self._lock:
            prof = str(self.config["profile"])
            self._stats["rx"] += 1
            self._stats["last_rx_ts"] = time.time()
            self._telemetry = {"from": from_addr or "c3_bridge", **decode_telemetry(prof, data)}
            return dict(self._telemetry)

    def _open_socket_locked(self) -> None:
        if self._sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("0.0.0.0", 0))
            s.setblocking(False)
            self._sock = s

    def _start_locked(self) -> None:
        if str(self.config.get("transport", "udp")) == "udp":
            self._open_socket_locked()
        self._stop.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="e88-native", daemon=True)
            self._thread.start()

    def _stop_locked(self) -> None:
        self._stop.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._thread = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._pending = None
        self._axes = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        self._last_rc_ts = 0.0

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()
            self.config["enabled"] = False

    # ---------- trim ----------
    def set_trim(self, trim: dict[str, Any] | None = None, reset: bool = False) -> dict[str, Any]:
        """Trim dos eixos (desloca o neutro dos frames, como o trim do controle)."""
        with self._lock:
            if reset or trim is None:
                self._trim = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
            else:
                for k in ("roll", "pitch", "throttle", "yaw"):
                    if k in trim and trim[k] is not None:
                        self._trim[k] = max(-1.0, min(1.0, float(trim[k])))
            return dict(self._trim)

    # ---------- commands ----------
    def set_rc(self, roll: float, pitch: float, throttle: float, yaw: float) -> dict[str, Any]:
        with self._lock:
            self._axes = {"roll": float(roll), "pitch": float(pitch),
                          "throttle": float(throttle), "yaw": float(yaw)}
            self._last_rc_ts = time.monotonic()
            return {"ok": True, "rc": dict(self._axes), "deadman_ts": self._last_rc_ts}

    def action(self, action: str, headless: bool = False) -> dict[str, Any]:
        action = str(action or "").lower()
        with self._lock:
            if not self.config.get("enabled"):
                return {"ok": False, "error": "native_link_disabled"}
            prof = str(self.config["profile"])
            spec = PROFILE_SPECS.get(prof, {})
            if spec.get("experimental"):
                return {"ok": False, "error": "perfil_experimental_bloqueado"}
            if action in FLIGHT_ACTIONS and not self.config.get("allow_flight_commands"):
                return {"ok": False, "error": "flight_commands_not_allowed"}
            try:
                enc = action_encoding(prof, action, headless=headless,
                                      camera_front_code=int(self.config.get("camera_front_code", 1)),
                                      camera_bottom_code=int(self.config.get("camera_bottom_code", 2)))
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            now = time.monotonic()
            dur = float(enc.get("duration_ms", 320)) / 1000.0
            kind = enc.get("kind")
            if kind == "special":
                self._send_special_locked(bytes(enc["payload"]), port=enc.get("port"))
                self._stats["last_tx_type"] = f"special:{action}"
                return {"ok": True, "action": action, "kind": kind, "bytes": len(enc["payload"]),
                        "profile": prof, "port": enc.get("port") or self.config["port"]}
            if kind == "control_flag":
                if action == "headless_off":
                    self._headless = False
                elif action in ("headless_on", "headless"):
                    self._headless = True
                self._pending = {"kind": "flag", "flags": int(enc.get("flags", 0))}
                self._pending_until = now + dur
            elif kind == "control_flags":
                if action == "headless_off":
                    self._headless = False
                elif action == "headless_on":
                    self._headless = True
                elif action == "altitude_hold_off":
                    self._gl_flags2 = 0x00
                elif action == "altitude_hold_on":
                    self._gl_flags2 = 0x02
                self._pending = {"kind": "gl", "flags1": int(enc.get("flags1", 0)),
                                 "flags2": int(enc.get("flags2", 0))}
                self._pending_until = now + dur
            elif kind == "control_command":
                self._pending = {"kind": "cmd20", "command": int(enc.get("command", 0)),
                                 "headless": bool(enc.get("headless", headless))}
                self._pending_until = now + dur
            self._stats["last_tx_type"] = f"action:{action}"
            return {"ok": True, "action": action, "kind": kind, "profile": prof,
                    "duration_ms": int(enc.get("duration_ms", 320))}

    def start_sequence(self) -> dict[str, Any]:
        """Sequencia de 'ligar/parear' (simula o botao do controle com as luzes piscando):
        perfil wifi8 -> entra em controle Wi-Fi + unlock + calibracao de giro + altitude hold;
        gl21 -> calibrar giro + altitude hold; legacy9 -> calibrar giro. Retorna os passos."""
        with self._lock:
            if not self.config.get("enabled"):
                return {"ok": False, "error": "native_link_disabled", "steps": []}
            prof = str(self.config["profile"])
            spec = PROFILE_SPECS.get(prof, {})
            caps = spec.get("capabilities") or []
            seq: list[str] = []
            if "enter_wifi_control" in caps:
                seq.append("enter_wifi_control")
            # Ordem do controle fisico: calibrar giro primeiro (luzes piscando -> solidas)
            # e so depois liberar os motores (unlock 0x40); unlock antes da calibracao podia
            # ser cancelado pela propria calibracao no E88 Pro 9 bytes.
            if "calibrate_gyro" in caps:
                seq.append("calibrate_gyro")
            if "unlock" in caps:
                seq.append("unlock")
            if prof == "e88pro_7099_legacy9" and "return_home" in caps:
                # TC 9 bytes: 0x40 consta como "nao usado" no app oficial e o 0x20
                # (fast return/unlock) destravou na bancada via bridge C3. Envia os dois
                # na sequencia de ligar (so no chao, antes do primeiro throttle).
                seq.append("return_home")
            if prof == "e88pro_7099_gl21" and "altitude_hold_on" in caps:
                seq.append("altitude_hold_on")
        steps: list[dict[str, Any]] = []
        for act in seq:
            res = self.action(act)
            steps.append({"action": act, **res})
            if res.get("ok") and res.get("kind") in ("control_flag", "control_flags", "control_command"):
                time.sleep(float(res.get("duration_ms", 320)) / 1000.0 + 0.12)
            elif res.get("ok"):
                time.sleep(0.05)
        ok = all(s.get("ok") for s in steps) if steps else True
        return {"ok": ok, "profile": prof, "steps": steps,
                "note": "iguais aos flags do controle; depois use o direcional (throttle para cima) para decolar"}

    def _send_payload_once_locked(self, payload: bytes, port: int | None = None) -> bool:
        """Envia um datagrama pelo transporte configurado (udp direto ou c3 USB bridge)."""
        if str(self.config.get("transport", "udp")) == "c3":
            cb = self.tx_callback
            if cb is None:
                self._stats["last_error"] = "c3_tx_callback_ausente"
                return False
            try:
                ok = bool(cb(payload, int(port or self.config["port"])))
            except Exception as exc:
                self._stats["last_error"] = str(exc)
                return False
            if ok:
                self._stats["tx"] += 1
                self._stats["last_tx_ts"] = time.time()
                self._stats["last_payload_hex"] = payload.hex(" ").upper()
                self._stats["last_error"] = None
            return ok
        if self._sock is None:
            return False
        target = (self.config["host"], int(port or self.config["port"]))
        try:
            self._sock.sendto(payload, target)
            self._stats["tx"] += 1
            self._stats["last_tx_ts"] = time.time()
            self._stats["last_payload_hex"] = payload.hex(" ").upper()
            self._stats["last_error"] = None
            return True
        except OSError as exc:
            self._stats["last_error"] = str(exc)
            return False

    def _send_special_locked(self, payload: bytes, port: int | None = None) -> bool:
        ok = False
        for _ in range(3):
            ok = self._send_payload_once_locked(payload, port) or ok
            time.sleep(0.03)
        return ok

    # ---------- loop ----------
    def _build_frame_locked(self, now: float) -> tuple[bytes | None, bool, bool]:
        """Retorna (frame, usar_heartbeat, e_acao)."""
        cfg = self.config
        prof = str(cfg["profile"])
        spec = PROFILE_SPECS.get(prof, {})
        defl = self.DEFLECTIONS.get(int(cfg.get("gear", 1)), 40)
        deadman = bool(cfg.get("deadman", True))
        age = now - self._last_rc_ts
        live = (not deadman) or (self._last_rc_ts > 0 and age <= float(cfg.get("deadman_timeout_ms", 300)) / 1000.0)
        ax = self._axes if live else {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 0.0}
        tr = self._trim
        ax = {k: max(-1.0, min(1.0, float(ax[k]) + float(tr.get(k, 0.0)))) for k in ax}
        # E88 Pro: SEM inversao de eixos (roll e pitch diretos, como no encoder de
        # referencia): stick direita (roll +) = byte > 0x80; stick frente (pitch +) =
        # byte > 0x80 = avancar. O trim usa o mesmo sinal do stick.
        axes = Axes(roll=_axis_to_byte(ax["roll"], defl),
                    pitch=_axis_to_byte(ax["pitch"], defl),
                    throttle=_axis_to_byte(ax["throttle"], 127, throttle=True),
                    yaw=_axis_to_byte(ax["yaw"], defl))
        action_active = self._pending is not None and now <= self._pending_until
        if self._pending is not None and now > self._pending_until:
            if self._pending.get("kind") == "gl":
                self._gl_flags1 = 0
                self._gl_flags2 = 0x02
            self._pending = None
        if action_active:
            p = self._pending or {}
            if p.get("kind") == "flag":
                flags = int(p.get("flags", 0)) | (0x10 if self._headless and prof == "e88pro_7099_legacy9" else 0)
                return encode_frame(prof, axes, flags=flags, flags2=self._gl_flags2,
                                    headless=self._headless), False, True
            if p.get("kind") == "gl":
                f1 = int(p.get("flags1", 0))
                f2 = int(p.get("flags2", self._gl_flags2)) | (0x01 if self._headless else 0)
                return encode_gl21(axes, f1, f2), False, True
            if p.get("kind") == "cmd20":
                return encode_wifi_uav20(axes, int(p.get("command", 0)), bool(p.get("headless", False))), False, True
        if prof == "e88pro_7099_legacy9":
            flags = 0x10 if self._headless else 0
            return encode_legacy9(axes, flags), False, False
        if prof == "e88pro_7099_gl21":
            f2 = self._gl_flags2 | (0x01 if self._headless else 0)
            return encode_gl21(axes, self._gl_flags1, f2), False, False
        if prof == "wifi_8k_8090":
            flags = 0x10 if self._headless else 0
            return encode_wifi8(axes, flags), False, False
        return None, True, False

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                if not self.config.get("enabled"):
                    break
                if str(self.config.get("transport", "udp")) == "udp" and self._sock is None:
                    break
                now = time.monotonic()
                prof = str(self.config["profile"])
                spec = PROFILE_SPECS.get(prof, {})
                frame, use_hb, is_action = self._build_frame_locked(now)
                hb = spec.get("heartbeat")
                send_hb = False
                if hb and not is_action:
                    hb_interval = float(hb.get("interval_ms", 1000)) / 1000.0
                    if now - self._last_heartbeat >= hb_interval:
                        send_hb = True
                        self._last_heartbeat = now
                payload = None
                if send_hb:
                    try:
                        payload = bytes.fromhex(str(hb["payload_hex"]).replace(" ", ""))
                        if prof == "wifi_8k_8090":
                            payload = encode_wifi8_keepalive()
                        self._stats["last_tx_type"] = "heartbeat"
                    except Exception:
                        payload = None
                elif frame is not None:
                    payload = frame
                    if not is_action:
                        self._stats["last_tx_type"] = "rc" if now - self._last_rc_ts < 0.5 else "neutral"
                if payload is not None:
                    self._send_payload_once_locked(payload)
                # recebe respostas/telemetria (no transporte c3 vem pelo udp_rx do USB)
                if self._sock is not None:
                    try:
                        while True:
                            data, addr = self._sock.recvfrom(2048)
                            self._stats["rx"] += 1
                            self._stats["last_rx_ts"] = time.time()
                            self._telemetry = {"from": f"{addr[0]}:{addr[1]}", **decode_telemetry(prof, data)}
                    except BlockingIOError:
                        pass
                    except OSError:
                        pass
                rate = float(self.config.get("rate_hz", 20))
            self._stop.wait(max(0.01, 1.0 / max(1.0, rate)))

    def status(self) -> dict[str, Any]:
        with self._lock:
            cfg = dict(self.config)
            spec = PROFILE_SPECS.get(cfg["profile"], {})
            return {
                "ok": True,
                "config": cfg,
                "profile_spec": {k: v for k, v in spec.items()},
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "transport": cfg.get("transport", "udp"),
                "socket_port": self._sock.getsockname()[1] if self._sock is not None else None,
                "stats": dict(self._stats),
                "telemetry": dict(self._telemetry),
                "trim": dict(self._trim),
                "actions": [a for a in ("takeoff", "land", "emergency_stop", "flip", "headless_on",
                                         "headless_off", "return_home", "calibrate_gyro",
                                         "camera_front", "camera_bottom", "stop_flight",
                                         "altitude_hold_on", "altitude_hold_off", "lock", "unlock",
                                         "enter_wifi_control", "exit_wifi_control")
                            if a in (spec.get("capabilities") or [])],
            }
