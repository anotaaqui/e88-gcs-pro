from e88_gcs.wifi_soop import WifiBeacon, WifiSoopManager


def test_soop_mapping_fingerprint_and_esp32_export():
    mgr = WifiSoopManager()
    mgr.set_flight_mode("ESP32_SOOP_IMU")
    ref_lat, ref_lon = -22.9055, -43.5582

    # Simulate mapping pass with RSSI history + bearing
    for i, (e, n, rssi) in enumerate([
        (0.0, 0.0, -55.0),
        (6.0, 0.0, -61.0),
        (0.0, 6.0, -62.0),
        (6.0, 6.0, -66.0),
    ]):
        res = mgr.record_mapping_observations(
            beacons=[WifiBeacon(bssid="AA:BB:CC:11:22:33", ssid="AP_SOOP", rssi_dbm=rssi, bearing_deg=45.0)],
            pose_enu=(e, n, 1.5),
            yaw_deg=10.0 * i,
            visual_anchor_ids=["VIS-1"],
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            georef_enabled=True,
        )
        assert res["total_fingerprints"] == i + 1

    assert "AA:BB:CC:11:22:33" in mgr.anchors
    assert mgr.anchors["AA:BB:CC:11:22:33"].samples == 4

    fp_match = mgr.match_fingerprint({"AA:BB:CC:11:22:33": -56.0}, visual_anchors=["VIS-1"])
    assert fp_match is not None
    assert fp_match["fp_id"].startswith("FP-")

    exported = mgr.export_esp32_s3_map()
    assert exported["target"] == "ESP32-S3"
    assert exported["flight_mode"] == "ESP32_SOOP_IMU"
    assert exported["anchors_count"] == 1
    assert "E88_SOOP_MAP_JSON" in exported["c_header"]
