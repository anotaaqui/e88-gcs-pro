"""Follow (base ligada): trava no clique e segue o objeto com LK + Kalman de imagem."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e88_gcs.follow_tracker import FollowTracker  # noqa: E402


def _frame_with_rect(x, y, w=90, h=60):
    img = np.full((240, 320, 3), 90, np.uint8)
    # textura dentro do retângulo (pontos p/ o LK/Kalman)
    rng = np.random.default_rng(7)
    patch = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    img[y:y + h, x:x + w] = patch
    return img


def test_lock_snap_e_track_segue_objeto_movel():
    tr = FollowTracker()
    dets = [{"class_name": "carro", "confidence": 0.9, "bbox": [50, 80, 140, 140]}]
    st = tr.lock(_frame_with_rect(50, 80), (95, 110), dets)
    assert st["active"] and st["class_name"] == "carro"
    assert st["bbox"] == [50.0, 80.0, 140.0, 140.0]
    assert st["has_template"]
    # objeto anda 60 px p/ a direita em 30 frames; o tracker acompanha (centro perto do GT)
    for i in range(1, 31):
        x = 50 + 2 * i
        st = tr.update(_frame_with_rect(x, 80))
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    gt_cx = 50 + 60 + 45
    assert abs(cx - gt_cx) < 25
    assert st["state"] == "TRACKING"
    pkg = tr.package()
    assert pkg["cls"] == "carro" and pkg["template_b64"] and pkg["hist"] and len(pkg["hist"]) == 16


def test_lock_por_ponto_sem_deteccao():
    tr = FollowTracker()
    st = tr.lock(_frame_with_rect(120, 90), (160, 120), [])
    assert st["active"] and st["class_name"] == "ponto"
    assert st["bbox"][0] <= 160 <= st["bbox"][2] and st["bbox"][1] <= 120 <= st["bbox"][3]


def test_release_volta_idle():
    tr = FollowTracker()
    tr.lock(_frame_with_rect(50, 80), (90, 110), [])
    st = tr.release()
    assert not st["active"] and st["state"] == "IDLE" and st["bbox"] is None


def test_set_target_enu_e_pacote():
    tr = FollowTracker()
    tr.lock(_frame_with_rect(50, 80), (90, 110), [{"class_name": "carro", "confidence": 0.8, "bbox": [50, 80, 140, 140]}])
    tr.set_target_enu([10.0, 5.0, 1.5], [2.0, 4.0, 1.5])
    pkg = tr.package()
    assert pkg["target_enu"] == [10.0, 5.0, 1.5]
    assert pkg["target_size"] == [2.0, 4.0, 1.5]


def test_modo_classico_sem_melhorias_tambem_segue():
    tr = FollowTracker()
    tr.configure(enhanced=False)
    st = tr.lock(_frame_with_rect(50, 80), (95, 110), [{"class_name": "carro", "confidence": 0.9, "bbox": [50, 80, 140, 140]}])
    assert st["enhanced"] is False
    assert tr.kf.use_accel is False
    for i in range(1, 21):
        st = tr.update(_frame_with_rect(50 + 2 * i, 80))
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert abs(cx - (50 + 40 + 45)) < 30
    tr.configure(enhanced=True)
    assert tr.status_dict()["enhanced"] is True


def test_oclusao_faz_coast_sem_resemeear():
    tr = FollowTracker()
    tr.lock(_frame_with_rect(50, 80), (90, 110), [{"class_name": "carro", "confidence": 0.9, "bbox": [50, 80, 140, 140]}])
    blank = np.full((240, 320, 3), 200, np.uint8)  # oclusor liso: sem textura p/ LK
    states = []
    for _ in range(35):
        states.append(tr.update(blank)["state"])
    assert "COAST" in states and states[-1] == "TRACKING" or states[-1] == "COAST" or "LOST" in states
    assert tr.coast >= 5  # predicao do Kalman sem travar no fundo
