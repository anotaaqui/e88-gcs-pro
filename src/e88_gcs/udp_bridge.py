from __future__ import annotations

import asyncio
import json
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Awaitable

from .models import TelemetryFrame

# Cabeçalho binário opcional para pacotes UDP do drone:
# Magic: b"E88F" (4s) | Type: 1=TELEMETRY_JSON, 2=JPEG_FRAME, 3=RAW_GRAY (B)
# Seq: uint32 (I) | ChunkIdx: uint16 (H) | ChunkTotal: uint16 (H)
HEADER_STRUCT = struct.Struct("!4sBIHH")
HEADER_SIZE = HEADER_STRUCT.size
MAGIC = b"E88F"


@dataclass
class UdpStats:
    listening: bool = False
    bind_host: str = "0.0.0.0"
    bind_port: int = 8888
    drone_ip: str | None = None
    drone_port: int | None = None
    packets_rx: int = 0
    telemetry_rx: int = 0
    video_frames_rx: int = 0
    dropped_chunks: int = 0
    last_rx_monotonic: float = 0.0
    last_frame_seq: int = 0


@dataclass
class _FrameAssembler:
    total: int
    created_at: float
    chunks: dict[int, bytes] = field(default_factory=dict)

    def complete(self) -> bytes | None:
        if len(self.chunks) != self.total:
            return None
        return b"".join(self.chunks[i] for i in range(self.total))


class DroneUdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, receiver: "DroneUdpReceiver") -> None:
        self.receiver = receiver
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]
        self.receiver.stats.listening = True

    def connection_lost(self, exc: Exception | None) -> None:
        self.receiver.stats.listening = False

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self.receiver.handle_datagram(data, addr)


class DroneUdpReceiver:
    """Recebe telemetria JSON e frames de vídeo da câmera do drone via UDP."""

    def __init__(
        self,
        on_telemetry: Callable[[TelemetryFrame, tuple[str, int]], Awaitable[None] | None] | None = None,
        on_video_frame: Callable[[bytes, str, int], Awaitable[None] | None] | None = None,
    ) -> None:
        self.on_telemetry = on_telemetry
        self.on_video_frame = on_video_frame
        self.stats = UdpStats()
        self.latest_jpeg: bytes | None = None
        self.latest_mime: str | None = None
        self.latest_frame_ts: float = 0.0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._transport: asyncio.DatagramTransport | None = None
        self._protocol: DroneUdpProtocol | None = None
        self._assemblers: dict[tuple[str, int], _FrameAssembler] = {}
        self._frame_event = asyncio.Event()

    async def start(self, host: str = "0.0.0.0", port: int = 8888) -> dict:
        await self.stop()
        self._loop = asyncio.get_running_loop()
        self.stats.bind_host = host
        self.stats.bind_port = port
        transport, protocol = await self._loop.create_datagram_endpoint(
            lambda: DroneUdpProtocol(self),
            local_addr=(host, port),
        )
        self._transport = transport
        self._protocol = protocol
        self.stats.listening = True
        return self.status()

    async def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self._protocol = None
        self.stats.listening = False
        self._assemblers.clear()

    def send_to_drone(self, payload: bytes | dict, addr: tuple[str, int] | None = None) -> bool:
        if self._transport is None:
            return False
        target = addr or (
            (self.stats.drone_ip, self.stats.drone_port)
            if self.stats.drone_ip and self.stats.drone_port
            else None
        )
        if target is None:
            return False
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self._transport.sendto(raw, target)
        return True

    def handle_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        now = time.monotonic()
        self.stats.packets_rx += 1
        self.stats.last_rx_monotonic = now
        self.stats.drone_ip, self.stats.drone_port = addr

        # 1. Pacote binário fragmentado/estruturado E88F
        if len(data) >= HEADER_SIZE and data[:4] == MAGIC:
            magic, pkt_type, seq, chunk_idx, chunk_total = HEADER_STRUCT.unpack_from(data, 0)
            if magic != MAGIC or chunk_total == 0 or chunk_idx >= chunk_total:
                self.stats.dropped_chunks += 1
                return
            payload = data[HEADER_SIZE:]
            if chunk_total == 1:
                self._dispatch_packet(pkt_type, seq, payload, addr)
                return

            key = (addr[0], seq)
            asm = self._assemblers.get(key)
            if asm is None or asm.total != chunk_total:
                asm = _FrameAssembler(total=chunk_total, created_at=now)
                self._assemblers[key] = asm
            asm.chunks[chunk_idx] = payload
            assembled = asm.complete()
            if assembled is not None:
                del self._assemblers[key]
                self._dispatch_packet(pkt_type, seq, assembled, addr)
            self._gc_assemblers(now)
            return

        # 2. JPEG direto em um único datagrama UDP
        if len(data) >= 4 and data[0:2] == b"\xff\xd8":
            self._store_video(data, "image/jpeg", self.stats.video_frames_rx + 1)
            return

        # 3. Telemetria JSON direta via UDP
        try:
            obj = json.loads(data.decode("utf-8"))
            frame = TelemetryFrame(**obj)
            self.stats.telemetry_rx += 1
            self._schedule(self.on_telemetry, frame, addr)
        except Exception:
            self.stats.dropped_chunks += 1

    def _dispatch_packet(self, pkt_type: int, seq: int, payload: bytes, addr: tuple[str, int]) -> None:
        if pkt_type == 1:
            try:
                obj = json.loads(payload.decode("utf-8"))
                frame = TelemetryFrame(**obj)
                self.stats.telemetry_rx += 1
                self._schedule(self.on_telemetry, frame, addr)
            except Exception:
                self.stats.dropped_chunks += 1
        elif pkt_type in (2, 3):
            mime = "image/jpeg" if pkt_type == 2 else "application/octet-stream"
            self._store_video(payload, mime, seq)
        else:
            self.stats.dropped_chunks += 1

    def store_external_frame(self, payload: bytes, mime: str = "image/jpeg") -> None:
        """Ponto de entrada público para fontes externas de vídeo (ex.: RTSP via cv2)."""
        self._store_video(payload, mime, self.stats.video_frames_rx + 1)

    def _store_video(self, payload: bytes, mime: str, seq: int) -> None:
        self.latest_jpeg = payload
        self.latest_mime = mime
        self.latest_frame_ts = time.monotonic()
        self.stats.video_frames_rx += 1
        self.stats.last_frame_seq = seq
        self._frame_event.set()
        self._frame_event.clear()
        self._schedule(self.on_video_frame, payload, mime, seq)

    def _gc_assemblers(self, now: float, max_age_s: float = 2.0) -> None:
        expired = [k for k, v in self._assemblers.items() if (now - v.created_at) > max_age_s]
        for k in expired:
            self._assemblers.pop(k, None)
            self.stats.dropped_chunks += 1

    def _schedule(self, cb, *args) -> None:
        if cb is None or self._loop is None or self._loop.is_closed():
            return
        res = cb(*args)
        if asyncio.iscoroutine(res):
            try:
                self._loop.create_task(res)
            except RuntimeError:
                pass

    def status(self) -> dict:
        age_s = (
            round(time.monotonic() - self.stats.last_rx_monotonic, 3)
            if self.stats.last_rx_monotonic > 0
            else None
        )
        return {
            "listening": self.stats.listening,
            "bind_host": self.stats.bind_host,
            "bind_port": self.stats.bind_port,
            "drone_addr": (
                f"{self.stats.drone_ip}:{self.stats.drone_port}"
                if self.stats.drone_ip and self.stats.drone_port
                else None
            ),
            "packets_rx": self.stats.packets_rx,
            "telemetry_rx": self.stats.telemetry_rx,
            "video_frames_rx": self.stats.video_frames_rx,
            "dropped_chunks": self.stats.dropped_chunks,
            "last_frame_seq": self.stats.last_frame_seq,
            "last_rx_age_s": age_s,
            "has_video_frame": self.latest_jpeg is not None,
            "latest_frame_mime": self.latest_mime,
        }
