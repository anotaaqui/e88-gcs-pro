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


def test_segue_alvo_em_frame_jpeg_comprimido():
    """Camera real manda JPEG: o erro fotometrico do LK sobe (~4-9) e nao pode cair em COAST."""
    def jpg(img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    tr = FollowTracker()
    st = tr.lock(jpg(_frame_with_rect(50, 80)), (95, 110), [])
    assert st["state"] == "TRACKING"
    for i in range(1, 16):
        st = tr.update(jpg(_frame_with_rect(50 + 2 * i, 80)))
    assert st["state"] == "TRACKING" and st["coast"] == 0
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert abs(cx - (50 + 30 + 45)) < 25


def test_lock_por_ponto_sem_deteccao():
    tr = FollowTracker()
    st = tr.lock(_frame_with_rect(120, 90), (160, 120), [])
    assert st["active"] and st["class_name"] == "ponto"
    assert st["bbox"][0] <= 160 <= st["bbox"][2] and st["bbox"][1] <= 120 <= st["bbox"][3]


def test_lock_prefere_caixa_menor_contendo_o_clique():
    """Clique numa classe detectada dentro de uma caixa grande de cenario trava o objeto
    especifico (menor caixa que contem o ponto), nao o cenario inteiro."""
    tr = FollowTracker()
    dets = [
        {"class_name": "cenario", "confidence": 0.9, "bbox": [0, 0, 300, 200]},
        {"class_name": "carro", "confidence": 0.8, "bbox": [60, 90, 120, 130]},
    ]
    st = tr.lock(_frame_with_rect(60, 90, w=60, h=40), (90, 110), dets)
    assert st["class_name"] == "carro"
    assert st["bbox"] == [60.0, 90.0, 120.0, 130.0]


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


def test_lock_imediato_e_snap_assincrono_corrige_classe_e_centro():
    tr = FollowTracker()
    # clique descentrado no alvo (x=130 de um carro que ocupa 50..140): caixa por ponto
    st = tr.lock(_frame_with_rect(50, 80), (130, 110), [])
    assert st["active"] and st["class_name"] == "ponto"
    gen = tr.generation
    # alvo anda 20 px (10 frames) antes do YOLOE terminar
    for i in range(1, 11):
        st = tr.update(_frame_with_rect(50 + 2 * i, 80))
    # snap do frame do lock: detecção em [50,80,140,140] (centro 95,110) vs centro do lock (130,110)
    st = tr.apply_snap(gen, {"class_name": "carro", "confidence": 0.91, "bbox": [50, 80, 140, 140]})
    assert st is not None and st["class_name"] == "carro" and st["confidence"] == 0.91
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert abs(cx - (50 + 20 + 45)) < 12  # recentralizou no alvo atual, não no ponto do clique
    assert st["size_px"] == [90.0, 60.0]
    # continua seguindo depois do snap
    for i in range(11, 21):
        st = tr.update(_frame_with_rect(50 + 2 * i, 80))
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert abs(cx - (50 + 40 + 45)) < 25 and st["state"] == "TRACKING"


def test_snap_de_trava_antiga_e_ignorado():
    tr = FollowTracker()
    st = tr.lock(_frame_with_rect(50, 80), (95, 110), [])
    gen_antiga = tr.generation
    tr.lock(_frame_with_rect(50, 80), (95, 110), [])
    st = tr.apply_snap(gen_antiga, {"class_name": "carro", "confidence": 0.9, "bbox": [50, 80, 140, 140]})
    assert st is None  # geração mudou: snap da trava antiga não contamina a nova
    assert tr.status_dict()["class_name"] == "ponto"


def test_redeteccao_assincrona_usa_residuo_do_frame_capturado():
    tr = FollowTracker()
    tr.lock(_frame_with_rect(50, 80), (95, 110), [])
    ref = tr.status_dict()
    for i in range(1, 11):
        tr.update(_frame_with_rect(50 + 2 * i, 80))
    gen = tr.generation
    # detecção feita no frame de `ref` (carro em 50..140); o tracker já andou 20 px
    st = tr.apply_async_detections(gen, [{"class_name": "carro", "confidence": 0.8, "bbox": [50, 80, 140, 140]}], ref)
    assert st is not None and st["state"] == "TRACKING"
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert abs(cx - (50 + 20 + 45)) < 15


def test_lock_por_ponto_em_alvo_pequeno_gera_caixa_pequena_e_segue():
    """Top view: carro com ~20x10 px. A caixa do lock por ponto tem de ser pequena,
    não a 150x110 fixa, e o LK tem de conseguir seguir com poucos cantos."""
    img = np.full((540, 960, 3), 110, np.uint8)
    rng = np.random.default_rng(11)
    small = rng.integers(0, 255, (10, 20, 3), dtype=np.uint8)
    img[300:310, 400:420] = small
    tr = FollowTracker()
    st = tr.lock(img, (410, 305), [])
    assert st["active"] and st["class_name"] == "ponto"
    bw = st["bbox"][2] - st["bbox"][0]
    bh = st["bbox"][3] - st["bbox"][1]
    assert bw <= 40 and bh <= 30, (bw, bh)
    assert st["bbox"][0] <= 410 <= st["bbox"][2] and st["bbox"][1] <= 305 <= st["bbox"][3]
    for i in range(1, 16):
        f = np.full((540, 960, 3), 110, np.uint8)
        f[300:310, 400 + 2 * i:420 + 2 * i] = small
        st = tr.update(f)
    cx = (st["bbox"][0] + st["bbox"][2]) / 2
    assert st["state"] == "TRACKING" and abs(cx - (410 + 30)) < 12


def test_snap_rejeita_deteccao_de_fundo_gigante_em_trava_por_ponto():
    """YOLOE em vídeo aéreo devolve 'morro'/'predio' do tamanho do cenário: o snap não
    pode transformar a caixa pequena do carro em meio frame."""
    img = np.full((540, 960, 3), 110, np.uint8)
    rng = np.random.default_rng(3)
    img[300:310, 400:420] = rng.integers(0, 255, (10, 20, 3), dtype=np.uint8)
    tr = FollowTracker()
    tr.lock(img, (410, 305), [])
    gen = tr.generation
    st = tr.apply_snap(gen, {"class_name": "morro", "confidence": 0.6, "bbox": [0, 0, 900, 500]})
    assert st is None
    st = tr.status_dict()
    assert st["class_name"] == "ponto"
    assert (st["bbox"][2] - st["bbox"][0]) <= 40


def test_oclusao_faz_coast_sem_resemeear():
    tr = FollowTracker()
    tr.lock(_frame_with_rect(50, 80), (90, 110), [{"class_name": "carro", "confidence": 0.9, "bbox": [50, 80, 140, 140]}])
    blank = np.full((240, 320, 3), 200, np.uint8)  # oclusor liso: sem textura p/ LK
    states = []
    for _ in range(35):
        states.append(tr.update(blank)["state"])
    assert "COAST" in states and states[-1] == "TRACKING" or states[-1] == "COAST" or "LOST" in states
    assert tr.coast >= 5  # predicao do Kalman sem travar no fundo
