"""Fluxo fixar-limpar localização de ponta a ponta via HTTP.

Regressão do bug original: o botão Fixar chamava /api/location/manual, que só
gravava em memória; o endpoint que persistia nunca era chamado pela UI e a
restauração escrevia em atributos/IDs errados. Estes testes exigem que fixar
persista no SQLite (visível em /api/db/state) e que limpar apague de verdade.
"""
import os
import tempfile

import pytest

# Data dir isolado ANTES de importar o servidor (lido de E88_GCS_DATA_DIR).
_TMP_DATA = tempfile.mkdtemp(prefix="e88gcs-test-")
os.environ["E88_GCS_DATA_DIR"] = _TMP_DATA
os.environ.setdefault("E88_UDP_PORT", "18899")

pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from e88_gcs.server import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_fixar_localizacao_persiste_no_sqlite(client):
    r = client.post("/api/location/manual", json={"lat": -23.055769, "lon": -43.558785, "alt_m": 0.0, "lock_gps": True})
    assert r.status_code == 200, r.text
    assert r.json().get("persisted") is True

    st = client.get("/api/db/state").json()
    assert st["manual_location"]["lat"] == pytest.approx(-23.055769)
    assert st["manual_location"]["lon"] == pytest.approx(-43.558785)
    assert st["summary"]["location_history"] >= 1

    status = client.get("/api/status").json()
    assert status["ref"]["lat"] == pytest.approx(-23.055769)
    assert status["gps_source"] == "manual"


def test_location_set_tambem_persiste_e_hidrata_state(client):
    r = client.post("/api/location/set", json={"lat": -22.9068, "lon": -43.1729, "lock_gps": True})
    assert r.status_code == 200, r.text
    status = client.get("/api/status").json()
    assert status["ref"]["lat"] == pytest.approx(-22.9068)
    assert status["ref"]["lon"] == pytest.approx(-43.1729)


def test_limpar_apaga_do_sqlite(client):
    r = client.post("/api/location/clear", json={})
    assert r.status_code == 200, r.text
    st = client.get("/api/db/state").json()
    assert st["manual_location"] is None
    status = client.get("/api/status").json()
    assert status["ref"] is None
    assert status["gps"] is None


def test_wifi_scan_sem_origem_retorna_400_explicito(client):
    client.post("/api/location/clear", json={})
    r = client.post("/api/wifi/scan", json={"beacons": []})
    assert r.status_code == 400, r.text
    assert "Origem" in r.json()["detail"]


def test_wifi_anchor_nao_estoura_e_registra_ancora_generica(client):
    payload = {
        "bssid": "AA:BB:CC:11:22:33", "ssid": "teste", "lat": -23.0558, "lon": -43.5588,
        "z": 0.0, "tx_power_1m": -40.0, "path_loss_exp": 2.7, "sigma_m": 2.5, "channel": 1, "enabled": True,
    }
    r = client.post("/api/wifi/anchors", json=payload)
    assert r.status_code == 200, r.text
    status = client.get("/api/status").json()
    assert status["anchors_count"] >= 1


def test_ps2_mapping_persiste(client):
    cfg = client.get("/api/ps2/mapping").json()
    r = client.post("/api/ps2/mapping", json=cfg)
    assert r.status_code == 200, r.text
    st = client.get("/api/db/state").json()
    assert st["ps2_mapping"] is not None


def test_comandos_expoem_estado_do_link(client):
    # Sem drone falando em UDP, o comando é registrado mas NÃO entregue:
    # o painel precisa enxergar sent_to_drone=False em vez de silêncio.
    r = client.post("/api/arm", json={"arm": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sent_to_drone"] is False
    assert body["drone_addr"] is None
    r = client.post("/api/mode", json={"mode": "IDLE"})
    assert r.status_code == 200 and r.json()["sent_to_drone"] is False


def test_video_source_status_e_validacao(client):
    st = client.get("/api/video/status").json()
    assert st["ok"] is True
    assert "video_source" in st
    r = client.post("/api/video/config", json={"url": "ftp://cam.local/x"})
    assert r.status_code == 400
    r = client.post("/api/video/config", json={"url": "rtsp://cam.local:554/stream"})
    assert r.status_code == 200, r.text
    assert r.json()["video_source"]["source_url"] == "rtsp://cam.local:554/stream"
