from e88_gcs.topology import TopologyBridgeManager


def test_topology_arbitration_and_relay():
    topo = TopologyBridgeManager(lease_ttl_s=2.0)
    assert topo.can_send_to_e88("base") is True
    assert topo.owner == "base"

    # Claim lease for ESP32-S3
    res = topo.claim_lease("esp32_s3_drone", ttl_s=5.0)
    assert res["granted"] is True
    assert topo.can_send_to_e88("esp32_s3_drone") is True

    # Base always keeps override authority
    assert topo.can_send_to_e88("base") is True
    assert topo.owner == "base"

    # C3 downlink/uplink sync
    q = topo.queue_c3_downlink("reference_map_sync", {"anchors": [{"bssid": "AA:BB:CC:DD:EE:FF"}]})
    assert q["target"] == "esp32_s3_drone"
    rx = topo.ingest_c3_uplink({"type": "wifi_scan", "payload": {"beacons": [{"bssid": "AA:BB:CC:DD:EE:FF", "rssi": -55}]}})
    assert rx["source"] == "esp32_s3_drone"
    assert topo.status()["c3_inbox_count"] == 1
