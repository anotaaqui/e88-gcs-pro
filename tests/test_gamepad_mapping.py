"""Mapeamento de gamepad: padrão W3C Standard (eixos/botões) e unicidade de ações.

Referência: https://www.w3.org/TR/gamepad/ — axes[0..3]=LX,LY,RX,RY;
buttons[0..3]=baixo,direita,esquerda,topo; [4..7]=L1,R1,L2,R2; [8..11]=centro/stick press;
[12..15]=D-Pad U/D/L/R.
"""
from pathlib import Path

from e88_gcs.models import Ps2MappingConfig

WEB = Path(__file__).resolve().parent.parent / "web" / "e88_gcs_pro.html"


def test_default_axes_match_w3c_sticks() -> None:
    cfg = Ps2MappingConfig()
    assert cfg.axes == {"0": "ROLL", "1": "PITCH", "2": "YAW", "3": "THROTTLE"}


def test_default_buttons_unique_actions() -> None:
    cfg = Ps2MappingConfig()
    actions = [a for a in cfg.buttons.values() if a != "NONE"]
    assert len(actions) == len(set(actions)), f"ação duplicada nos padrões: {actions}"


def test_default_buttons_w3c_positions() -> None:
    cfg = Ps2MappingConfig()
    assert cfg.buttons["3"] == "STEP_SCAN"   # Triangle (topo)
    assert cfg.buttons["4"] == "DISARM"      # L1
    assert cfg.buttons["5"] == "ARM"         # R1
    assert cfg.buttons["15"] == "MODE_RTL"   # D-Pad Right


def test_frontend_no_localhost_defaults() -> None:
    html = WEB.read_text(encoding="utf-8")
    assert 'value="ws://localhost:8080/ws/telemetry"' not in html
    assert 'value="http://localhost:8080"' not in html
    assert "initRemoteDefaults" in html


def test_frontend_gamepad_invariants() -> None:
    html = WEB.read_text(encoding="utf-8")
    # Pacotes leem os eixos dos selects (não mais 0..3 fixos).
    assert "virtStickAxes()" in html
    # Scan step usa o campo do backend (dwell_ms), não pause_ms.
    assert "pause_ms" not in html
    # Mesh vazia limpa a antiga; nuvem respeita reset do servidor.
    assert "Mesh vazia limpa a antiga" in html
    assert "cData.reset" in html
    # Botão duplicado removido ao carregar mapeamento salvo do servidor.
    assert "Binding duplicado removido" in html
