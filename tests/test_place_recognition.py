"""Reconhecimento de localidade por CNN leve: embeddings persistidos e cosseno (nunca imagem raw)."""
import tempfile
from pathlib import Path

import numpy as np

from e88_gcs.place_recognition import PlaceEmbedder, PlaceGallery
from place_validation import make_room, render

PAL_A = ((90, 80, 70), (40, 45, 60), (190, 140, 70), (70, 100, 170))
PAL_B = ((60, 110, 80), (70, 50, 80), (150, 200, 210), (200, 90, 120))
ROOM_A = make_room(11, PAL_A)
ROOM_B = make_room(29, PAL_B)
CAM = (0.0, 0.0, 1.6)


def _view(room, angle, seed):
    return render(room, CAM, angle, pitch_deg=-4, seed=seed)


def _cos(u, v) -> float:
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def _center(v, mean):
    d = v - mean
    return d / (np.linalg.norm(d) + 1e-12)


def test_embedder_cosine_same_vs_other() -> None:
    emb = PlaceEmbedder()
    st = emb.status()
    assert st["similarity"] == "cosine_embeddings_only"
    assert st["dim"] >= 128
    # Ângulos próximos (a câmera vê as mesmas paredes/objetos do mesmo lugar).
    a1 = emb.embed(_view(ROOM_A, -15, 1))
    a2 = emb.embed(_view(ROOM_A, 15, 2))
    b1 = emb.embed(_view(ROOM_B, 0, 3))
    assert a1.shape == a2.shape == b1.shape
    assert abs(_cos(a1, a1) - 1.0) < 1e-4
    # Média da galeria (4+ views de 2 lugares) para centralizar — mesma regra do reconhecimento.
    gal_vecs = [emb.embed(_view(ROOM_A, a, 10 + i)) for i, a in enumerate((-75, -20, 20, 75))]
    gal_vecs += [emb.embed(_view(ROOM_B, a, 20 + i)) for i, a in enumerate((-75, -20, 20, 75))]
    mean = np.mean(gal_vecs, axis=0)
    # Mesmo lugar em ângulos diferentes deve ser mais parecido que outro lugar (cosseno de embeddings).
    same = _cos(_center(a1, mean), _center(a2, mean))
    other = _cos(_center(a1, mean), _center(b1, mean))
    assert same > other


def test_gallery_persist_recognize_and_remove() -> None:
    emb = PlaceEmbedder()
    tmp = Path(tempfile.mkdtemp(prefix="place_test_"))
    gal = PlaceGallery(tmp, embedder=emb)
    entries = []
    for i, ang in enumerate((-45, 0, 45)):
        e = gal.add("sala_teste", image=_view(ROOM_A, ang, 10 + i),
                    pose_enu=[ang / 10.0, 2.0, 1.5], yaw_deg=ang)
        assert e is not None
        entries.append(e)
    gal.add("outra_sala", image=_view(ROOM_B, 0, 30), pose_enu=[50.0, 0.0, 1.5], yaw_deg=0)
    assert gal.count("sala_teste") == 3
    # Persistência: nova instância lê o mesmo acervo do disco.
    gal2 = PlaceGallery(tmp, embedder=emb)
    assert gal2.count() == 4
    q = _view(ROOM_A, 30, 77)
    r = gal2.recognize(image=q, scene="sala_teste", top_k=3, min_score=0.0)
    assert r is not None
    assert r["scene"] == "sala_teste"
    assert r["method"].startswith("cosine_cnn_embeddings")
    assert r["best"]["cosine"] >= r["candidates"][-1]["cosine"]
    assert r["pose_enu"] is not None and len(r["pose_enu"]) == 3
    # Reconhecimento com limiar padrão (snapshot idêntico da mesma cena = cosseno ~1).
    same = gal2.recognize(image=_view(ROOM_A, 0, 11), scene="sala_teste")
    assert same["matched"] is True and same["scene"] == "sala_teste"
    assert same["similarity"] > 0.9 or same["similarity_raw"] > 0.9
    # Remoção real apaga entrada e imagem.
    assert gal2.remove("sala_teste", entries[0]["id"]) is True
    assert gal2.count("sala_teste") == 2


def test_gallery_single_entry_falls_back_to_raw_cosine() -> None:
    emb = PlaceEmbedder()
    tmp = Path(tempfile.mkdtemp(prefix="place_one_"))
    gal = PlaceGallery(tmp, embedder=emb)
    img = _view(ROOM_A, 0, 5)
    gal.add("unica", image=img, pose_enu=[1.0, 2.0, 1.5], yaw_deg=10)
    r = gal.recognize(image=img, min_score=0.5)
    assert r is not None and r["matched"] is True and r["centered"] is False
    assert r["similarity"] > 0.99
