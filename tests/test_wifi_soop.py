from e88_gcs.wifi_soop import WifiAnchor, WifiBeacon, WifiSoopManager, rssi_to_distance_m


def test_rssi_to_distance():
    assert abs(rssi_to_distance_m(-40.0, tx_power_1m=-40.0, path_loss_exp=2.7) - 1.0) < 0.01
    assert rssi_to_distance_m(-67.0, tx_power_1m=-40.0, path_loss_exp=2.7) > 8.0


def test_wifi_soop_trilateration():
    mgr = WifiSoopManager()
    # Three anchors around origin (-22.90, -43.55)
    mgr.upsert(WifiAnchor(bssid="AA:BB:CC:00:00:01", ssid="AP1", lat=-22.9000, lon=-43.5500))
    mgr.upsert(WifiAnchor(bssid="AA:BB:CC:00:00:02", ssid="AP2", lat=-22.9000, lon=-43.5498))
    mgr.upsert(WifiAnchor(bssid="AA:BB:CC:00:00:03", ssid="AP3", lat=-22.8998, lon=-43.5499))

    beacons = [
        WifiBeacon(bssid="AA:BB:CC:00:00:01", rssi_dbm=-67.0),
        WifiBeacon(bssid="AA:BB:CC:00:00:02", rssi_dbm=-67.0),
        WifiBeacon(bssid="AA:BB:CC:00:00:03", rssi_dbm=-67.0),
    ]
    res = mgr.process_scan(beacons, ref_lat=-22.9000, ref_lon=-43.5500)
    assert res["matched_count"] == 3
    assert res["solution_enu"] is not None
    assert res["solution_enu"]["mode"] == "wls_trilateration"
