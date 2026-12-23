from e88_gcs.c3_serial import Esp32C3SerialBridge, detect_c3_port


def test_detecta_c3_automaticamente_por_vid_ou_descricao():
    ports = [
        {"device": "COM3", "description": "Standard Serial over Bluetooth link (COM3)", "hwid": "BTHENUM\\{0000}"},
        {"device": "COM7", "description": "USB JTAG/serial debug unit", "hwid": "USB VID:PID=303A:1001 SER=1 LOCATION=1-1"},
        {"device": "COM9", "description": "USB-SERIAL CH340 (COM9)", "hwid": "USB VID:PID=1A86:7523"},
    ]
    assert detect_c3_port(ports) == "COM7"  # prefere VID Espressif 303A
    assert detect_c3_port([ports[0], ports[2]]) == "COM9"  # senao CH340/USB serial
    assert detect_c3_port([ports[0]]) is None
    assert detect_c3_port([], preferred="COM6") is None
    assert detect_c3_port([{"device": "COM6", "description": "USB Serial", "hwid": "VID:PID=303A:1001"}], preferred="COM6") == "COM6"


def test_c3_serial_status_and_ports():
    bridge = Esp32C3SerialBridge()
    st = bridge.status()
    assert st["connected"] is False
    assert st["tx_count"] == 0
    assert st["rx_count"] == 0
    assert isinstance(Esp32C3SerialBridge.available_ports(), list)
    assert bridge.send_packet({"type": "ping"}) is False
