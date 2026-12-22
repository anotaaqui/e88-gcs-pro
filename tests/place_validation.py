"""Validação da CNN de localidade (embeddings + cosseno) com lugares sintéticos 3D vistos de ângulos diferentes.

Renderiza duas salas distintas (textura/paleta/objetos diferentes) de vários yaw/posições de câmera,
extrai embeddings MobileNetV3-Small e mede:
  - cosseno intra-local (mesmo lugar, ângulos diferentes) vs inter-local (lugares diferentes)
  - acerto top-1 de reconhecimento (deixa 1 ângulo de fora e pergunta qual local é)
  - erro de pose do reconhecimento por galeria (pose dos vizinhos de cosseno)
Uso: python tests/place_validation.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from e88_gcs.place_recognition import PlaceEmbedder, PlaceGallery  # noqa: E402


def make_room(seed: int, palette: tuple) -> list[dict]:
    rng = np.random.default_rng(seed)
    boxes = []
    # paredes/porta/janela: caixas grandes formando o interior (normais apontam p/ dentro)
    R = 7.5
    H = 3.2
    boxes.append({"min": (-R, -R, 0), "max": (R, R, 0.01), "col": palette[0], "pat": 0, "name": "floor"})
    boxes.append({"min": (-R, -R, H), "max": (R, R, H + 0.01), "col": palette[1], "pat": 1, "name": "ceil"})
    boxes.append({"min": (-R - 0.2, -R, 0), "max": (-R, R, H), "col": palette[2], "pat": seed % 4, "name": "w0"})
    boxes.append({"min": (R, -R, 0), "max": (R + 0.2, R, H), "col": palette[3], "pat": (seed + 1) % 4, "name": "w1"})
    boxes.append({"min": (-R, -R - 0.2, 0), "max": (R, -R, H), "col": palette[2], "pat": (seed + 2) % 4, "name": "w2"})
    boxes.append({"min": (-R, R, 0), "max": (R, R + 0.2, H), "col": palette[3], "pat": (seed + 3) % 4, "name": "w3"})
    # mobiliário/objetos
    for i in range(11):
        cx, cy = rng.uniform(-5, 5), rng.uniform(-5, 5)
        if math.hypot(cx, cy) < 1.2:
            cx += 1.8
        sx, sy, sz = rng.uniform(0.4, 1.4), rng.uniform(0.4, 1.4), rng.uniform(0.4, 1.9)
        col = tuple(int(c) for c in rng.integers(40, 230, size=3))
        boxes.append({"min": (cx - sx / 2, cy - sy / 2, 0.01), "max": (cx + sx / 2, cy + sy / 2, 0.01 + sz),
                      "col": col, "pat": int(rng.integers(0, 4)), "name": f"obj{i}"})
    return boxes


def _pattern(u: np.ndarray, v: np.ndarray, col: np.ndarray, pat: int) -> np.ndarray:
    base = np.array(col, dtype=np.float32)[None, None, :]
    if pat == 0:  # xadrez
        m = ((np.floor(u * 2.2) + np.floor(v * 2.2)) % 2).astype(np.float32)
    elif pat == 1:  # listras verticais
        m = (np.sin(u * 9.0) > 0).astype(np.float32)
    elif pat == 2:  # tijolos deslocados
        m = (((np.floor(u * 3.0) + np.floor(v * 4.0 + (np.floor(u * 3.0) % 2) * 0.5)) % 2)).astype(np.float32)
    else:  # gradiente + senoide
        m = (0.5 + 0.5 * np.sin(u * 6.0 + v * 4.0)).astype(np.float32)
    tex = base * (0.62 + 0.55 * m[..., None])
    return tex


def render(boxes: list[dict], cam_pos, yaw_deg: float, pitch_deg: float = -4.0, W: int = 192, H: int = 144,
           fov_h_deg: float = 72.0, seed: int = 0) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    aspect = W / H
    th = math.tan(math.radians(fov_h_deg) / 2)
    tv = th / aspect
    us = (np.linspace(-1, 1, W) * th)[None, :].repeat(H, axis=0)
    vs = (np.linspace(1, -1, H) * tv)[:, None].repeat(W, axis=1)
    dirs = fwd[None, None, :] + right[None, None, :] * us[..., None] + up[None, None, :] * vs[..., None]
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    C = np.array(cam_pos, dtype=np.float64)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:] = (18, 20, 26)
    best_t = np.full((H, W), 1e9, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
        for b in boxes:
            mn = np.array(b["min"], dtype=np.float64)
            mx = np.array(b["max"], dtype=np.float64)
            t0 = (mn[None, None, :] - C[None, None, :]) * inv
            t1 = (mx[None, None, :] - C[None, None, :]) * inv
            tmin = np.minimum(t0, t1)
            tmax = np.maximum(t0, t1)
            t_enter = np.max(tmin, axis=2)
            t_exit = np.min(tmax, axis=2)
            hit = (t_exit > np.maximum(t_enter, 1e-4)) & (t_enter < best_t) & (t_enter > 0.05)
            if not np.any(hit):
                continue
            t = t_enter
            P = C[None, None, :] + dirs * t[..., None]
            # face atingida: eixo em que t_enter == t_enter (normal)
            axis = np.argmax(tmin, axis=2)
            nrm = np.zeros_like(P)
            for ax in range(3):
                sel = (axis == ax)
                nrm[..., ax] = np.where(sel, -np.sign(dirs[..., ax]), 0.0)
            # coordenadas de textura por face
            if True:
                uu = np.where(axis == 0, P[..., 1], np.where(axis == 1, P[..., 0], P[..., 0]))
                vv = np.where(axis == 2, P[..., 1], P[..., 2])
            tex = _pattern(uu, vv, b["col"], b["pat"])
            # sombreamento difuso simples + atenuação por distância
            light = np.array([0.45, 0.35, 0.82])
            light /= np.linalg.norm(light)
            ndl = np.clip(np.sum(nrm * light[None, None, :], axis=2, keepdims=True), 0.25, 1.0)
            shade = (0.55 + 0.55 * ndl) * np.clip(1.0 - t / 40.0, 0.35, 1.0)[..., None]
            col = np.clip(tex * shade, 0, 255)
            img = np.where(hit[..., None], col, img)
            best_t = np.where(hit, t, best_t)
    rng = np.random.default_rng(seed)
    img += rng.normal(0, 3.0, img.shape)
    out = np.clip(img, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    return cv2.resize(out, (640, 480), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    palette_a = ((90, 80, 70), (40, 45, 60), (190, 140, 70), (70, 100, 170))
    palette_b = ((60, 110, 80), (70, 50, 80), (150, 200, 210), (200, 90, 120))
    room_a = make_room(11, palette_a)
    room_b = make_room(29, palette_b)
    # câmera no mesmo ponto central; ângulos variados (inclui posições deslocadas)
    angles = [-75, -45, -20, 0, 20, 45, 75]
    cam = (0.0, 0.0, 1.6)
    t0 = time.time()
    emb = PlaceEmbedder()
    print("embedder:", emb.status(), "load_s:", round(time.time() - t0, 2))

    def views(boxes, seed):
        out = {}
        for i, a in enumerate(angles):
            img = render(boxes, cam, a, pitch_deg=-4 + (i % 3) * 2.0, seed=seed + i)
            out[a] = img
        return out

    va = views(room_a, 1)
    vb = views(room_b, 101)

    def embed_views(v):
        return {a: emb.embed(img) for a, img in v.items()}

    ea = embed_views(va)
    eb = embed_views(vb)

    def cos(u, v):
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

    intra_a = [cos(ea[a], ea[b]) for i, a in enumerate(angles) for b in angles[i + 1:]]
    intra_b = [cos(eb[a], eb[b]) for i, a in enumerate(angles) for b in angles[i + 1:]]
    inter = [cos(ea[a], eb[b]) for a in angles for b in angles]
    print(f"intra-local A: mean={np.mean(intra_a):.3f} min={np.min(intra_a):.3f} max={np.max(intra_a):.3f}")
    print(f"intra-local B: mean={np.mean(intra_b):.3f} min={np.min(intra_b):.3f} max={np.max(intra_b):.3f}")
    print(f"inter-local  : mean={np.mean(inter):.3f} max={np.max(inter):.3f}")

    # leave-one-out: galeria com 6 ângulos de cada sala, consulta o ângulo deixado de fora
    correct = 0
    total = 0
    margins = []
    for boxes, e_self, e_other, name in ((room_a, ea, eb, "A"), (room_b, eb, ea, "B")):
        for qa in angles:
            g_self = [e_self[a] for a in angles if a != qa]
            best_self = max(cos(e_self[qa], g) for g in g_self)
            best_other = max(cos(e_self[qa], g) for g in e_other.values())
            ok = best_self > best_other
            correct += int(ok)
            total += 1
            margins.append(best_self - best_other)
    print(f"leave-one-angle-out top-1: {correct}/{total} ({100 * correct / total:.1f}%), margem média={np.mean(margins):.3f}")

    # PlaceGallery: persistência + reconhecimento + pose (cosseno de embeddings)
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="place_val_"))
    gal = PlaceGallery(tmp, embedder=emb)
    poses_a = {a: [math.sin(math.radians(a)) * 3.0, math.cos(math.radians(a)) * 3.0, 1.6] for a in angles}
    for a in angles:
        gal.add("sala_a", image=va[a], pose_enu=poses_a[a], yaw_deg=a)
    for a in angles:
        gal.add("sala_b", image=vb[a], pose_enu=[100 + a, 0, 1.6], yaw_deg=a)
    print("galeria:", gal.summary(), "status:", gal.embedder.status()["embedder"])
    # reconhece a sala A em ângulo nova (30°, fora da galeria)
    q = render(room_a, cam, 30, pitch_deg=-2.0, seed=7)
    r = gal.recognize(image=q, top_k=3, min_score=0.35)
    print("reconhece A@30°:", {k: r[k] for k in ("matched", "scene", "similarity", "pose_enu", "embedder", "method")})
    qb = render(room_b, cam, -30, pitch_deg=-2.0, seed=88)
    rb = gal.recognize(image=qb, top_k=3, min_score=0.35)
    print("reconhece B@-30°:", {k: rb[k] for k in ("matched", "scene", "similarity", "pose_enu")})
    # teste de imagem de outro lugar (sala C nunca vista) -> não deve casar
    room_c = make_room(77, ((20, 20, 20), (240, 240, 240), (30, 160, 160), (160, 30, 160)))
    qc = render(room_c, cam, 0, seed=55)
    rc = gal.recognize(image=qc, top_k=3, min_score=0.35)
    print("lugar novo C@0°:", {k: rc[k] for k in ("matched", "scene", "similarity")})

    # robustez: brilho/compressão JPEG em cima do mesmo lugar
    img_a = va[0]
    bright = np.clip(img_a.astype(np.float32) * 1.35 + 15, 0, 255).astype(np.uint8)
    dark = np.clip(img_a.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    ok, jb = cv2.imencode(".jpg", img_a, [cv2.IMWRITE_JPEG_QUALITY, 45])
    jpeg = cv2.imdecode(jb, cv2.IMREAD_COLOR)
    for label, im in (("+35% brilho", bright), ("-35% brilho", dark), ("jpeg q45", jpeg)):
        r2 = gal.recognize(image=im, top_k=1, min_score=0.35)
        print(f"robustez {label}: scene={r2['scene']} sim={r2['similarity']}")


if __name__ == "__main__":
    main()
