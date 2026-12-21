"""4-node architecture, E88 UDP protocol reference, arbitration, and ESP32-C3/S3 sync."""
from __future__ import annotations

import time
from typing import Any, Literal

NodeId = Literal["base", "esp32_c3_base", "esp32_s3_drone", "e88_drone"]
ControlOwner = Literal["base", "esp32_s3_drone"]

E88_PROTOCOL_REFERENCE: dict[str, Any] = {
    "default_ip": "192.168.4.1",
    "control_port": 8080,
    "video_udp_port": 8888,
    "keepalive_cmd": "CMD_KEEPALIVE",
    "takeoff_cmd": "CMD_TAKEOFF",
    "land_cmd": "CMD_LAND",
    "emergency_stop_cmd": "CMD_STOP",
    "rc_frame_format": "6-axis/8-byte or CSV RC packet (throttle, yaw, pitch, roll, aux1, aux2)",
    "video_stream_notes": [
        "E88 Pro AP firmware typically streams MJPEG/JPEG over UDP/HTTP on 192.168.4.1:8080/8888",
        "Control UDP packets require periodic keepalive (~20-50 Hz) to avoid auto-hover/failsafe",
    ],
}

TOPOLOGY_NODES: dict[NodeId, dict[str, Any]] = {
    "base": {
        "role": "GCS / Base Station",
        "sends_udp_to": ["e88_drone"],
        "receives_udp_from": ["e88_drone"],
        "links_to_mcu": ["esp32_c3_base"],
        "responsibilities": [
            "Send UDP RC/flight commands directly to E88",
            "Receive UDP video/camera stream directly from E88",
            "Sync missions, anchors, Wi-Fi reference map, and arbitration lease via ESP32-C3",
        ],
    },
    "esp32_c3_base": {
        "role": "Base Telemetry & Sync Relay (ESP32-C3)",
        "receives_from": ["esp32_s3_drone", "base"],
        "sends_to": ["esp32_s3_drone", "base"],
        "responsibilities": [
            "Receive telemetry and Wi-Fi BSSID/RSSI scans from embedded ESP32-S3",
            "Forward missions, anchors, routes, and reference maps to ESP32-S3",
            "Expose serial/USB/UDP bridge to Base GCS",
        ],
    },
    "esp32_s3_drone": {
        "role": "Embedded Autonomous & SoOP Node (ESP32-S3)",
        "sends_to": ["esp32_c3_base", "e88_drone"],
        "receives_from": ["esp32_c3_base"],
        "responsibilities": [
            "Scan Wi-Fi BSSID/RSSI points in flight (never Base)",
            "Send telemetry and SoOP beacons to Base via ESP32-C3",
            "Receive reference maps (anchors, Wi-Fi, routes) and autonomous missions",
            "Send UDP guidance/assist commands to E88 when holding control lease",
        ],
    },
    "e88_drone": {
        "role": "Flight Platform / Camera Node (E88)",
        "receives_udp_from": ["base", "esp32_s3_drone"],
        "sends_udp_to": ["base"],
        "responsibilities": [
            "Receive UDP commands from Base and (when arbitrated) from ESP32-S3",
            "Stream UDP video/frames directly to Base",
        ],
    },
}


class TopologyBridgeManager:
    """Tracks 4-node link health, command arbitration, ESP32-C3 relay queue, and ESP32-S3 map sync."""

    def __init__(self, lease_ttl_s: float = 2.5) -> None:
        self.lease_ttl_s = float(lease_ttl_s)
        self.owner: ControlOwner = "base"
        self.lease_expires_at: float = time.time() + self.lease_ttl_s
        self.c3_outbox: list[dict[str, Any]] = []
        self.c3_inbox: list[dict[str, Any]] = []
        self.s3_telemetry: dict[str, Any] = {}
        self.s3_map_bundle: dict[str, Any] = {}
        self.e88_cmd_audit: list[dict[str, Any]] = []
        self.links: dict[str, dict[str, Any]] = {
            "base_to_e88_udp": {"ok": False, "last_ts": 0.0, "detail": "idle"},
            "e88_to_base_video": {"ok": False, "last_ts": 0.0, "detail": "idle"},
            "base_to_c3": {"ok": False, "last_ts": 0.0, "detail": "idle"},
            "c3_to_s3": {"ok": False, "last_ts": 0.0, "detail": "idle"},
            "s3_to_e88_udp": {"ok": False, "last_ts": 0.0, "detail": "idle"},
        }

    def mark_link(self, link_name: str, ok: bool, detail: str = "") -> None:
        if link_name in self.links:
            self.links[link_name] = {"ok": bool(ok), "last_ts": time.time(), "detail": detail}

    def claim_lease(self, owner: ControlOwner, ttl_s: float | None = None) -> dict[str, Any]:
        now = time.time()
        if owner == "base" or now >= self.lease_expires_at or self.owner == owner:
            self.owner = owner
            self.lease_expires_at = now + (ttl_s if ttl_s is not None else self.lease_ttl_s)
            return {"granted": True, "owner": self.owner, "expires_at": self.lease_expires_at}
        return {"granted": False, "owner": self.owner, "expires_at": self.lease_expires_at}

    def can_send_to_e88(self, source: ControlOwner) -> bool:
        now = time.time()
        if source == "base":
            # Base always has override authority and refreshes its lease on command
            self.owner = "base"
            self.lease_expires_at = now + self.lease_ttl_s
            return True
        if self.owner == "esp32_s3_drone" and now < self.lease_expires_at:
            return True
        if now >= self.lease_expires_at:
            self.owner = "esp32_s3_drone"
            self.lease_expires_at = now + self.lease_ttl_s
            return True
        return False

    def record_e88_command(self, source: ControlOwner, cmd: dict[str, Any], allowed: bool) -> None:
        self.e88_cmd_audit.append({
            "ts": time.time(),
            "source": source,
            "allowed": allowed,
            "cmd": cmd,
        })
        if len(self.e88_cmd_audit) > 200:
            self.e88_cmd_audit = self.e88_cmd_audit[-200:]

    def queue_c3_downlink(self, msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        pkt = {"ts": time.time(), "via": "esp32_c3_base", "target": "esp32_s3_drone", "type": msg_type, "payload": payload}
        self.c3_outbox.append(pkt)
        if len(self.c3_outbox) > 200:
            self.c3_outbox = self.c3_outbox[-200:]
        if msg_type == "reference_map_sync":
            self.s3_map_bundle = payload
        self.mark_link("base_to_c3", True, f"queued:{msg_type}")
        return pkt

    def ingest_c3_uplink(self, pkt: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        norm = {
            "ts": float(pkt.get("ts") or now),
            "source": "esp32_s3_drone",
            "relay": "esp32_c3_base",
            "type": str(pkt.get("type") or "telemetry"),
            "payload": dict(pkt.get("payload") or pkt),
        }
        self.c3_inbox.append(norm)
        if len(self.c3_inbox) > 200:
            self.c3_inbox = self.c3_inbox[-200:]
        if norm["type"] == "telemetry":
            self.s3_telemetry = norm["payload"]
        self.mark_link("c3_to_s3", True, f"rx:{norm['type']}")
        return norm

    def status(self) -> dict[str, Any]:
        now = time.time()
        return {
            "owner": self.owner,
            "lease_remaining_s": max(0.0, round(self.lease_expires_at - now, 2)),
            "nodes": TOPOLOGY_NODES,
            "protocol_reference": E88_PROTOCOL_REFERENCE,
            "links": self.links,
            "c3_outbox_pending": len(self.c3_outbox),
            "c3_inbox_count": len(self.c3_inbox),
            "s3_telemetry": self.s3_telemetry,
            "s3_map_synced": bool(self.s3_map_bundle),
            "recent_e88_commands": self.e88_cmd_audit[-10:],
            "indicators": self.build_link_indicators(),
        }

    def build_link_indicators(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        def _age(ts: float) -> float | None:
            return round(max(0.0, now - ts), 2) if ts > 0 else None

        base_e88 = self.links.get("base_to_e88_udp", {})
        vid_e88 = self.links.get("e88_to_base_video", {})
        base_c3 = self.links.get("base_to_c3", {})
        c3_s3 = self.links.get("c3_to_s3", {})
        s3_e88 = self.links.get("s3_to_e88_udp", {})

        base_e88_ok = bool(base_e88.get("ok") or vid_e88.get("ok"))
        s3_telemetry = self.s3_telemetry or {}
        radio_mode = str(s3_telemetry.get("radio_mode") or ("STA_E88_AUTO" if s3_e88.get("ok") else "AP_SYNC"))
        ap_active = radio_mode == "AP_SYNC"

        return {
            "base_e88": {
                "label": "Base ↔ E88 (UDP Cmd/Vídeo)",
                "online": base_e88_ok,
                "cmd_ok": bool(base_e88.get("ok")),
                "video_ok": bool(vid_e88.get("ok")),
                "cmd_age_s": _age(float(base_e88.get("last_ts") or 0.0)),
                "video_age_s": _age(float(vid_e88.get("last_ts") or 0.0)),
                "detail": f"cmd={base_e88.get('detail','idle')} | vid={vid_e88.get('detail','idle')}",
            },
            "base_esp32_c3": {
                "label": "Base ↔ ESP32-C3 (USB/NDJSON)",
                "online": bool(base_c3.get("ok")),
                "age_s": _age(float(base_c3.get("last_ts") or 0.0)),
                "outbox_pending": len(self.c3_outbox),
                "detail": str(base_c3.get("detail") or "idle"),
            },
            "esp32_c3_esp32_s3": {
                "label": "ESP32-C3 ↔ ESP32-S3 (AP_SYNC / Burst)",
                "online": bool(c3_s3.get("ok")),
                "age_s": _age(float(c3_s3.get("last_ts") or 0.0)),
                "ap_active_on_s3": ap_active,
                "inbox_count": len(self.c3_inbox),
                "detail": str(c3_s3.get("detail") or "idle"),
            },
            "esp32_s3_e88": {
                "label": "ESP32-S3 ↔ E88 (STA_E88_AUTO UDP)",
                "online": bool(s3_e88.get("ok")),
                "age_s": _age(float(s3_e88.get("last_ts") or 0.0)),
                "radio_mode": radio_mode,
                "lease_owner": self.owner,
                "detail": str(s3_e88.get("detail") or "idle"),
            },
        }

