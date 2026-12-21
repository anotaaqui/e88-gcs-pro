from pathlib import Path
from e88_gcs.db import GcsDatabase


def test_sqlite_persistence(tmp_path: Path):
    db_file = tmp_path / "e88_test.db"
    db = GcsDatabase(db_file)

    db.set_kv("manual_location", {"lat": -22.9055, "lon": -43.5582, "alt_m": 12.0, "lock_gps": True})
    db.add_location_history(-22.9055, -43.5582, 12.0, True, "manual")
    db.set_kv("ps2_mapping", {"buttons": {"3": "scan_step_45"}, "stick_packages": {"left": "pyr_pack", "right": "dir_pack"}})
    db.upsert_wifi_anchor({"bssid": "aa-bb-cc-11-22-33", "ssid": "Casa", "lat": -22.9055, "lon": -43.5582})

    # Re-open fresh instance to prove disk persistence
    db2 = GcsDatabase(db_file)
    loc = db2.get_kv("manual_location")
    assert loc["lat"] == -22.9055
    assert loc["lon"] == -43.5582
    assert len(db2.get_location_history()) == 1
    assert db2.get_kv("ps2_mapping")["buttons"]["3"] == "scan_step_45"
    aps = db2.list_wifi_anchors()
    assert len(aps) == 1
    assert aps[0]["bssid"] == "AA:BB:CC:11:22:33"
