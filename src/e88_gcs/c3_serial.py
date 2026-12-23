"""USB/Serial bridge for ESP32-C3 base relay (NDJSON framing).

Serial estavel:
- sem flush()/reset_output_buffer() (PurgeComm no Windows travava o pipe CDC);
- leitura por in_waiting (nao bloqueia escrita de outro thread);
- write_timeout curto + apos 3 falhas seguidas fecha a porta e a thread de RX
  reabre sozinha (recupera reboot/re-enumeracao do C3 sem replug manual).
"""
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


def detect_c3_port(ports: list[dict[str, str]] | None = None, preferred: str | None = None) -> str | None:
    """Detecta automaticamente a porta serial do ESP32-C3 (nao depende de ser COM6).
    Prioridade: VID Espressif 303A -> descricao USB Serial/JTAG/CH340/CP210x -> porta
    preferida salva -> unica porta serial nao-Bluetooth."""
    plist = Esp32C3SerialBridge.available_ports() if ports is None else list(ports)

    def low(v) -> str:
        return str(v or "").lower()

    def is_bluetooth(p: dict) -> bool:
        t = low(p.get("description")) + " " + low(p.get("hwid"))
        return ("bluetooth" in t) or ("bthenum" in t)

    serials = [p for p in plist if not is_bluetooth(p)]
    # 1) USB nativo do ESP32-C3 (USB Serial/JTAG): VID 303A
    for p in serials:
        hw = low(p.get("hwid"))
        if "303a" in hw:
            return str(p.get("device"))
    # 2) pontes USB-serial comuns / descricoes
    hints = ("usb jtag", "usb serial", "serial usb", "esp32", "ch340", "cp210", "usb-serial",
             "silicon labs", "usb vid")
    hinted = []
    for p in serials:
        t = low(p.get("description")) + " " + low(p.get("hwid"))
        if any(h in t for h in hints):
            hinted.append(p)
    if len(hinted) == 1:
        return str(hinted[0].get("device"))
    if hinted:
        # se houver mais de um, prefere o que nao e Bluetooth/legado
        return str(hinted[0].get("device"))
    # 3) porta preferida/salva (ex.: COM6) se ainda existir
    want = str(preferred or "").strip().upper()
    if want:
        for p in serials:
            if str(p.get("device", "")).upper() == want:
                return str(p.get("device"))
    # 4) unica porta serial disponivel
    if len(serials) == 1:
        return str(serials[0].get("device"))
    return None


class Esp32C3SerialBridge:
    """Manages a real USB-CDC/UART serial connection to the ESP32-C3 base relay."""

    WRITE_TIMEOUT = 0.10
    READ_POLL = 0.01
    REOPEN_DELAY = 0.50
    MAX_WRITE_FAILS = 3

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
        self._write_fails: int = 0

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

    @staticmethod
    def auto_detect_port(preferred: str | None = None) -> str | None:
        return detect_c3_port(Esp32C3SerialBridge.available_ports(), preferred=preferred)

    @staticmethod
    def reset_usb_jtag(port: str, baudrate: int = 115200) -> bool:
        """Reset USB-JTAG-Serial (sequencia do esptool) para destravar o C3 sem replug
        fisico quando a USB CDC dele para de responder."""
        if serial is None:
            return False
        try:
            s = serial.Serial(port=port, baudrate=int(baudrate), timeout=0.05, write_timeout=0.05)
        except Exception:
            return False
        try:
            def setrts(v: bool) -> None:
                s.rts = v
                try:
                    s.dtr = s.dtr  # workaround usbser.sys: propaga o RTS
                except Exception:
                    pass

            setrts(False)
            s.dtr = False
            time.sleep(0.1)
            s.dtr = True
            setrts(False)
            time.sleep(0.1)
            setrts(True)
            s.dtr = False
            setrts(True)
            time.sleep(0.1)
            s.dtr = False
            setrts(False)
            time.sleep(0.2)
            return True
        except Exception:
            return False
        finally:
            try:
                s.close()
            except Exception:
                pass

    def _open_locked(self) -> Any:
        ser = serial.Serial(
            port=self.port,
            baudrate=int(self.baudrate),
            timeout=0.05,
            write_timeout=self.WRITE_TIMEOUT,
        )
        try:
            ser.reset_input_buffer()
        except Exception:
            pass
        return ser

    def connect(self, port: str, baudrate: int = 115200) -> dict[str, Any]:
        if serial is None:
            self.last_error = "pyserial_not_installed"
            return {"ok": False, "error": self.last_error}
        self.disconnect()
        self.port = port
        self.baudrate = int(baudrate)
        try:
            ser = self._open_locked()
        except Exception as exc:
            self.last_error = str(exc)
            self.connected = False
            return {"ok": False, "error": self.last_error}
        with self._lock:
            self._ser = ser
            self.connected = True
            self.last_error = None
            self._write_fails = 0
            self._stop.clear()
            self._thread = threading.Thread(target=self._rx_loop, name="esp32-c3-serial", daemon=True)
            self._thread.start()
        return {"ok": True, "port": self.port, "baudrate": self.baudrate}

    def disconnect(self) -> None:
        self._stop.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        with self._lock:
            self._drop_port_locked()
            self._thread = None

    def _drop_port_locked(self) -> None:
        ser = self._ser
        self._ser = None
        self.connected = False
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def send_packet(self, pkt: dict[str, Any]) -> bool:
        line = (json.dumps(pkt, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            ser = self._ser
            if ser is None or not self.connected:
                return False
            try:
                ser.write(line)
            except Exception as exc:
                msg = str(exc)
                self.last_error = msg
                self._write_fails += 1
                # Timeout/erro repetido: porta provavelmente re-enumerou (C3 reboot) ou
                # travou. Fecha e deixa a thread de RX reabrir sozinha; NAO usa PurgeComm.
                if self._write_fails >= self.MAX_WRITE_FAILS:
                    self._write_fails = 0
                    self._drop_port_locked()
                return False
            self._write_fails = 0
            self._ser = ser
            self.tx_count += 1
            self.last_tx_ts = time.time()
            self.last_error = None
        return True

    def _rx_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            reopen = False
            chunk = b""
            with self._lock:
                ser = self._ser
                if ser is None:
                    reopen = True
                else:
                    try:
                        n = ser.in_waiting
                        if n:
                            chunk = ser.read(min(512, n))
                    except Exception as exc:
                        self.last_error = str(exc)
                        self._drop_port_locked()
                        reopen = True
            if reopen:
                time.sleep(self.REOPEN_DELAY)
                with self._lock:
                    if self._stop.is_set() or self._ser is not None or not self.port:
                        continue
                    try:
                        ser = self._open_locked()
                    except Exception as exc:
                        self.last_error = str(exc)
                        continue
                    self._ser = ser
                    self.connected = True
                    self.last_error = None
                    self._write_fails = 0
                    buf = bytearray()
                continue
            if not chunk:
                time.sleep(self.READ_POLL)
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
        with self._lock:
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
