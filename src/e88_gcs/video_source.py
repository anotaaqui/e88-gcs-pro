from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .udp_bridge import DroneUdpReceiver

_ALLOWED_SCHEMES = ("rtsp://", "http://", "https://", "udp://", "rtmp://")


class VideoSourceManager:
    """Fonte de vídeo REAL (câmera/IP/RTSP) via OpenCV, alimentando o mesmo
    slot de frame usado pelo MJPEG (/stream/drone.mjpg) e pelo WS.

    Antes a única origem de vídeo era o protocolo UDP próprio do drone
    (payload E88F vindo de um firmware externo); com isto a GCS também puxa
    uma câmera de rede padrão (rtsp/http/udp) por conta própria.
    """

    def __init__(self, receiver: "DroneUdpReceiver") -> None:
        self._receiver = receiver
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # RLock: status() pode ser chamado com o lock adquirido em start()
        # (deadlock real observado em produção com Lock comum).
        self._lock = threading.RLock()
        self.source_url: str | None = None
        self.running = False
        self.frames_rx = 0
        self.fps = 0.0
        self.last_error: str | None = None
        self._seq = 0

    @staticmethod
    def validate_url(url: str) -> str:
        url = (url or "").strip()
        if not url or not url.lower().startswith(_ALLOWED_SCHEMES):
            raise ValueError(
                "URL de vídeo inválida: use rtsp://, http(s)://, udp:// ou rtmp://"
            )
        return url

    def configure(self, url: str) -> dict:
        url = self.validate_url(url)
        with self._lock:
            self.source_url = url
        return self.status()

    def start(self, url: str | None = None) -> dict:
        if url:
            self.configure(url)
        with self._lock:
            target = self.source_url
            already_running = self._thread is not None and self._thread.is_alive()
        if already_running:
            return self.status()
        if not target:
            raise ValueError("Nenhuma fonte de vídeo configurada (configure a URL antes)")
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(target,), daemon=True, name="e88-video-source"
        )
        self._thread.start()
        return self.status()

    def stop(self) -> dict:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self.running = False
        return self.status()

    def _run(self, url: str) -> None:
        try:
            import cv2  # type: ignore
        except Exception as exc:  # pragma: no cover - depende do ambiente
            with self._lock:
                self.last_error = f"OpenCV indisponível: {exc}"
                self.running = False
            return

        with self._lock:
            self.running = True
            self.last_error = None
        cap = None
        last_t = time.monotonic()
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                # Uma nova tentativa simples (algumas câmeras demoram a responder)
                cap.release()
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {url}")
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self._stop.is_set():
                        break
                    time.sleep(0.05)
                    continue
                ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if not ok_jpg:
                    continue
                self._seq += 1
                self._receiver.store_external_frame(buf.tobytes(), "image/jpeg")
                now = time.monotonic()
                dt = now - last_t
                last_t = now
                with self._lock:
                    self.frames_rx += 1
                    if dt > 0:
                        inst = 1.0 / dt
                        self.fps = inst if self.fps <= 0 else (0.85 * self.fps + 0.15 * inst)
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            with self._lock:
                self.running = False

    def status(self) -> dict:
        with self._lock:
            return {
                "configured": self.source_url is not None,
                "source_url": self.source_url,
                "running": bool(self.running and self._thread is not None and self._thread.is_alive()),
                "frames_rx": self.frames_rx,
                "fps": round(self.fps, 2),
                "last_error": self.last_error,
            }
