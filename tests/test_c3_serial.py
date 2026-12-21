from e88_gcs.c3_serial import Esp32C3SerialBridge


def test_c3_serial_status_and_ports():
    bridge = Esp32C3SerialBridge()
    st = bridge.status()
    assert st["connected"] is False
    assert st["tx_count"] == 0
    assert st["rx_count"] == 0
    assert isinstance(Esp32C3SerialBridge.available_ports(), list)
    assert bridge.send_packet({"type": "ping"}) is False
