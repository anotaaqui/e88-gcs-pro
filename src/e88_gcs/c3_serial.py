"""USB/Serial bridge for ESP32-C3 base relay (NDJSON framing)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore
except Exception:  # pragma: no cover
    serial = None
    list_ports = None


class Esp32C3SerialBridge:
    """Manages a real USB-CDC/UART serial connection to the ESP32-C3 base relay."""

    def __init__(self, on_packet: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.on_packet = on_packet
        self._lock = threading.Lock()
        self._ser: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.port: str | None = None
        self.baudrate: int = 115200
        self.connected: bool = False
        self.last_error: str | None = None
        self.tx_count: int = 0
        self.rx_count: int = 0
        self.last_rx_ts: float = 0.0
        self.last_tx_ts: float = 0.0

    @staticmethod
    def available_ports() -> list[dict[str, str]]:
        if list_ports is None:
            return []
        out: list[dict[str, str]] = []
        for p in list_ports.comports():
            out.append({
                "device": str(p.device),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
            })
        return out

    def connect(self, port: str, baudrate: int = 115200) -> dict[str, Any]:
        if serial is None:
            self.last_error = "pyserial_not_installed"
            return {"ok": False, "error": self.last_error}
        self.disconnect()
        try:
            ser = serial.Serial(port=port, baudrate=int(baudrate), timeout=0.25, write_timeout=0.15)
        except Exception as exc:
            self.last_error = str(exc)
            self.connected = False
            return {"ok": False, "error": self.last_error}

        with self._lock:
            self._ser = ser
            self.port = port
            self.baudrate = int(baudrate)
            self.connected = True
            self.last_error = None
            self._stop.clear()
            self._thread = threading.Thread(target=self._rx_loop, name="esp32-c3-serial", daemon=True)
            self._thread.start()
        return {"ok": True, "port": self.port, "baudrate": self.baudrate}

    def disconnect(self) -> None:
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=1.0)
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
            self.connected = False
            self._thread = None

    def send_packet(self, pkt: dict[str, Any]) -> bool:
        line = (json.dumps(pkt, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            if not self.connected or self._ser is None:
                return False
            ser = self._ser
        # Escrita FORA do lock: o leitor (rx_loop) nunca fica esperando um write timeout.
        try:
            ser.write(line)
            ser.flush()
        except Exception as exc:
            msg = str(exc).lower()
            with self._lock:
                self.last_error = str(exc)
            # Timeout de escrita = C3 ocupado (Wi-Fi/scan) e buffer USB cheio:
            # NAO derruba a serial; descarta o buffer de saida e tenta no proximo tick.
            if "timeout" in msg:
                try:
                    ser.reset_output_buffer()
                except Exception:
                    pass
                return False
            try:
                if not ser.is_open:
                    with self._lock:
                        self.connected = False
            except Exception:
                with self._lock:
                    self.connected = False
            return False
        with self._lock:
            self.tx_count += 1
            self.last_tx_ts = time.time()
            self.last_error = None
        return True

    def _rx_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            ser = None
            with self._lock:
                ser = self._ser
                if not self.connected or ser is None:
                    break
            try:
                chunk = ser.read(512)
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
                    self.connected = False
                break
            if not chunk:
                continue
            buf.extend(chunk)
            while b"\n" in buf:
                raw, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except Exception:
                    obj = {"type": "raw_log", "payload": {"line": text}}
                if not isinstance(obj, dict):
                    obj = {"type": "raw_log", "payload": {"data": obj}}
                with self._lock:
                    self.rx_count += 1
                    self.last_rx_ts = time.time()
                if self.on_packet is not None:
                    try:
                        self.on_packet(obj)
                    except Exception:
                        pass

    def status(self) -> dict[str, Any]:
        return {
            "pyserial_available": serial is not None,
            "connected": self.connected,
            "port": self.port,
            "baudrate": self.baudrate,
            "last_error": self.last_error,
            "tx_count": self.tx_count,
            "rx_count": self.rx_count,
            "last_rx_ts": self.last_rx_ts,
            "last_tx_ts": self.last_tx_ts,
        }
