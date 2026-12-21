import asyncio
import json
import struct

from e88_gcs.udp_bridge import DroneUdpReceiver, HEADER_STRUCT, MAGIC


def test_udp_reassembly_and_telemetry() -> None:
    async def runner() -> None:
        received_frames = []
        received_videos = []

        async def on_tel(frame, addr):
            received_frames.append((frame.timestamp_ms, addr[0]))

        async def on_vid(payload, mime, seq):
            received_videos.append((len(payload), mime, seq))

        rx = DroneUdpReceiver(on_telemetry=on_tel, on_video_frame=on_vid)
        status = await rx.start(host="127.0.0.1", port=0)
        port = rx._transport.get_extra_info("sockname")[1]
        assert status["listening"] is True

        # Envia telemetria JSON direta
        tel_payload = json.dumps({"timestamp_ms": 1000, "armed": False, "mode": "IDLE"}).encode("utf-8")
        rx.handle_datagram(tel_payload, ("127.0.0.1", port))

        # Envia frame JPEG fragmentado em 2 chunks com cabeçalho E88F
        jpeg_full = b"\xff\xd8" + b"A" * 50 + b"\xff\xd9"
        c0 = HEADER_STRUCT.pack(MAGIC, 2, 7, 0, 2) + jpeg_full[:26]
        c1 = HEADER_STRUCT.pack(MAGIC, 2, 7, 1, 2) + jpeg_full[26:]
        rx.handle_datagram(c0, ("127.0.0.1", port))
        rx.handle_datagram(c1, ("127.0.0.1", port))

        await asyncio.sleep(0.05)
        await rx.stop()

        assert len(received_frames) == 1
        assert received_frames[0][0] == 1000
        assert len(received_videos) == 1
        assert received_videos[0][1] == "image/jpeg"
        assert rx.latest_jpeg == jpeg_full

    asyncio.run(runner())
