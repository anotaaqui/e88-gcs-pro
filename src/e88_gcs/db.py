from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class GcsDatabase:
    """Thread-safe SQLite database for persistent GCS configuration and state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv_store (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS wifi_anchors (
                    bssid TEXT PRIMARY KEY,
                    ssid TEXT NOT NULL DEFAULT '',
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    z REAL NOT NULL DEFAULT 0.0,
                    tx_power_1m REAL NOT NULL DEFAULT -40.0,
                    path_loss_exp REAL NOT NULL DEFAULT 2.7,
                    sigma_m REAL NOT NULL DEFAULT 2.5,
                    channel INTEGER NOT NULL DEFAULT 1,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS location_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    alt_m REAL NOT NULL DEFAULT 0.0,
                    lock_gps INTEGER NOT NULL DEFAULT 1,
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at REAL NOT NULL
                );
                """
            )
            conn.commit()

    def set_kv(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_store (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, payload, now),
            )
            conn.commit()

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM kv_store WHERE key = ?",
                (key,),
            ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def delete_kv(self, key: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM kv_store WHERE key = ?", (key,))
            conn.commit()
            return cur.rowcount > 0

    def upsert_wifi_anchor(self, anchor: dict[str, Any]) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO wifi_anchors (
                    bssid, ssid, lat, lon, z, tx_power_1m, path_loss_exp,
                    sigma_m, channel, enabled, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bssid) DO UPDATE SET
                    ssid = excluded.ssid,
                    lat = excluded.lat,
                    lon = excluded.lon,
                    z = excluded.z,
                    tx_power_1m = excluded.tx_power_1m,
                    path_loss_exp = excluded.path_loss_exp,
                    sigma_m = excluded.sigma_m,
                    channel = excluded.channel,
                    enabled = excluded.enabled,
                    updated_at = excluded.updated_at
                """,
                (
                    str(anchor["bssid"]).strip().upper().replace("-", ":"),
                    str(anchor.get("ssid", "")),
                    float(anchor["lat"]),
                    float(anchor["lon"]),
                    float(anchor.get("z", 0.0)),
                    float(anchor.get("tx_power_1m", -40.0)),
                    float(anchor.get("path_loss_exp", 2.7)),
                    float(anchor.get("sigma_m", 2.5)),
                    int(anchor.get("channel", 1)),
                    1 if anchor.get("enabled", True) else 0,
                    now,
                ),
            )
            conn.commit()

    def list_wifi_anchors(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT bssid, ssid, lat, lon, z, tx_power_1m, path_loss_exp, sigma_m, channel, enabled "
                "FROM wifi_anchors ORDER BY updated_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "bssid": r["bssid"],
                "ssid": r["ssid"],
                "lat": r["lat"],
                "lon": r["lon"],
                "z": r["z"],
                "tx_power_1m": r["tx_power_1m"],
                "path_loss_exp": r["path_loss_exp"],
                "sigma_m": r["sigma_m"],
                "channel": r["channel"],
                "enabled": bool(r["enabled"]),
            })
        return out

    def delete_wifi_anchor(self, bssid: str) -> bool:
        norm = bssid.strip().upper().replace("-", ":")
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM wifi_anchors WHERE bssid = ?", (norm,))
            conn.commit()
            return cur.rowcount > 0

    def add_location_history(self, lat: float, lon: float, alt_m: float = 0.0, lock_gps: bool = True, source: str = "manual") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO location_history (lat, lon, alt_m, lock_gps, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (float(lat), float(lon), float(alt_m), 1 if lock_gps else 0, source, time.time()),
            )
            conn.commit()

    def get_location_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT lat, lon, alt_m, lock_gps, source, created_at "
                "FROM location_history ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            kv_count = conn.execute("SELECT COUNT(*) FROM kv_store").fetchone()[0]
            wifi_count = conn.execute("SELECT COUNT(*) FROM wifi_anchors").fetchone()[0]
            loc_count = conn.execute("SELECT COUNT(*) FROM location_history").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "kv_keys": kv_count,
            "wifi_anchors": wifi_count,
            "location_history": loc_count,
        }
