"""Captura -> processa -> modela MONOCULAR ancorado por similaridade (voo livre, 1 botao).

Sem par pseudo-estereo: cada keyframe e processado sozinho pelo monocular
(image-to-depth + escala pelo piso automatico, em depth_sources), e a nuvem de
pontos e CORRIGIDA/ancorada pela similaridade com keyframes vizinhos:

  1. coleta frames do slot de video ja com a pose EKF do instante;
  2. selecao: rejeita borrados (Laplaciano), parados e duplicados (pose+ORB);
  3. monocular por keyframe: pontos 3D pela profundidade estimada;
  4. ancoragem por similaridade: ORB casa o keyframe atual com os anteriores;
     os matches sao triangulados com as poses (depth_sources._triangulate) e
     viram a referencia metrica:
       - razao de profundidades (triangulada/monocular) robusta (mediana) =>
         escala aplicada ao longo dos raios da camera atual;
       - residuo mediano (triangulado - monocular escalado) => translacao
         aplicada aos pontos e a pose ancorada do keyframe.
     A pose ancorada alimenta a triangulacao seguinte (cadeia de ancoras) e a
     rota entregue; pontos corrigidos que caem no mesmo voxel sao fundidos pela
     ingestao existente (media ponderada), fechando o modelo sem duplicar.
  5. entrega: rota ancorada, relatorio por keyframe (ancoragem aplicada ou
     motivo da recusa), totais de nuvem/faces/ancoras YOLOE.

Reuso total: profundidade/piso/malha em depth_sources, triangulacao em
depth_sources._triangulate, ingestao/faces/ancoras no server. As funcoes de
monocular e ingestao sao injetadas (testavel sem drone/camera/modelo).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .depth_sources import _triangulate, camera_pose


@dataclass
class CaptureModelConfig:
    blur_min_var: float = 30.0         # variancia do Laplaciano abaixo disto = borrado
    min_dist_m: float = 0.10           # deslocamento ENU p/ novo keyframe
    min_yaw_deg: float = 4.0           # giro p/ novo keyframe (panorama)
    min_gap_s: float = 0.35            # intervalo minimo entre keyframes
    max_frames: int = 800              # teto de frames coletados na gravacao
    record_max_fps: float = 3.0        # coleta na gravacao (selecao fina e no fim)
    max_width: int = 960               # downscale da coleta p/ caber em memoria
    similar_overlap: float = 0.80      # ORB: overlap acima disto + pose parada = duplicado
    # ancoragem por similaridade (monocular corrigido multi-vista)
    anchor_window: int = 6             # casa contra os ultimos N keyframes
    anchor_min_matches: int = 12       # matches triangulados validos p/ corrigir
    anchor_min_baseline_m: float = 0.05
    anchor_max_reproj_px: float = 3.0  # erro de reprojecao aceito na triangulacao
    anchor_max_depth_m: float = 50.0
    anchor_uv_tol_px: float = 8.0      # distancia uv ao ponto monocular mais proximo
    anchor_scale_min: float = 0.5      # clamp da razao de escala mediana
    anchor_scale_max: float = 2.0
    anchor_max_dispersion: float = 0.35  # MAD/mediana da razao acima disto = recusa
    anchor_translate_weight: float = 0.7
    anchor_max_translate_m: float = 0.75

    def merge(self, patch: dict | None) -> "CaptureModelConfig":
        if not patch:
            return self
        for k, v in patch.items():
            if v is not None and hasattr(self, k):
                setattr(self, k, type(getattr(self, k))(v))
        return self


@dataclass
class FrameRecord:
    seq: int
    ts: float
    pose: dict
    image: np.ndarray = field(repr=False)
    sharpness: float = 0.0


def frame_sharpness(img: np.ndarray | None) -> float:
    """Nitidez = variancia do Laplaciano (borrado/ tremido tende a ~0)."""
    if img is None or img.size == 0:
        return 0.0
    try:
        h, w = img.shape[:2]
        scale = min(1.0, 480.0 / max(w, h))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if scale < 0.999:
            g = cv2.resize(g, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())
    except Exception:
        return 0.0


def pose_distance(a: dict, b: dict) -> float:
    return math.sqrt(
        (float(a.get("east_m", 0.0)) - float(b.get("east_m", 0.0))) ** 2
        + (float(a.get("north_m", 0.0)) - float(b.get("north_m", 0.0))) ** 2
        + (float(a.get("alt_m", 0.0)) - float(b.get("alt_m", 0.0))) ** 2
    )


def yaw_diff_deg(a: dict, b: dict) -> float:
    return abs((float(a.get("yaw_deg", 0.0)) - float(b.get("yaw_deg", 0.0)) + 180.0) % 360.0 - 180.0)


def _orb(img: np.ndarray):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = g.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    if scale < 0.999:
        g = cv2.resize(g, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=700)
    kp, des = orb.detectAndCompute(g, None)
    # coordenadas dos keypoints na resolucao ORIGINAL (para casar com u,v dos pontos)
    if kp is not None and scale < 0.999:
        pts = np.asarray([k.pt for k in kp], dtype=np.float64) / scale
    elif kp is not None:
        pts = np.asarray([k.pt for k in kp], dtype=np.float64)
    else:
        pts = np.zeros((0, 2))
    return pts, des


def orb_matches(img_a: np.ndarray, img_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matches ORB a->b: retorna (pts_a Nx2, pts_b Nx2, distâncias N) ordenado por distancia."""
    try:
        pa, da = _orb(img_a)
        pb, db = _orb(img_b)
        if da is None or db is None or len(pa) < 8 or len(pb) < 8:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        ms = sorted(bf.match(da, db), key=lambda m: m.distance)
        if not ms:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))
        ia = np.array([m.queryIdx for m in ms])
        ib = np.array([m.trainIdx for m in ms])
        return pa[ia], pb[ib], np.array([m.distance for m in ms], dtype=np.float64)
    except Exception:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))


def orb_overlap(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fracao de recursos do menor dos dois frames com match bom no outro (0..1)."""
    try:
        pa, da = _orb(img_a)
        pb, db = _orb(img_b)
        if da is None or db is None or len(pa) < 8 or len(pb) < 8:
            return 0.0
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        good = [m for m in bf.match(da, db) if m.distance <= 48]
        return len(good) / max(1, min(len(pa), len(pb)))
    except Exception:
        return 0.0


def select_keyframes(frames: list[FrameRecord], cfg: CaptureModelConfig) -> tuple[list[FrameRecord], dict]:
    """Nitidez + pose + similaridade: devolve (selecionados, contadores de rejeicao)."""
    sel: list[FrameRecord] = []
    rej = {"borrados": 0, "parados": 0, "duplicados_similares": 0, "cedo_demais": 0}
    last: FrameRecord | None = None
    for fr in frames:
        if fr.sharpness < cfg.blur_min_var:
            rej["borrados"] += 1
            continue
        if last is None:
            sel.append(fr)
            last = fr
            continue
        if fr.ts - last.ts < cfg.min_gap_s:
            rej["cedo_demais"] += 1
            continue
        if pose_distance(fr.pose, last.pose) < cfg.min_dist_m and yaw_diff_deg(fr.pose, last.pose) < cfg.min_yaw_deg:
            if orb_overlap(fr.image, last.image) >= cfg.similar_overlap:
                rej["duplicados_similares"] += 1
            else:
                rej["parados"] += 1
            continue
        sel.append(fr)
        last = fr
    return sel, rej


def _nearest_uv(uv: np.ndarray, u: float, v: float) -> int:
    """Indice do ponto monocular mais proximo de (u,v); -1 se nao ha pontos."""
    if uv is None or len(uv) == 0:
        return -1
    d2 = (uv[:, 0] - u) ** 2 + (uv[:, 1] - v) ** 2
    return int(np.argmin(d2))


def compute_anchor_correction(matches_a: np.ndarray, matches_b: np.ndarray,
                              pose_prev: dict, pose_cur: dict,
                              xyz_prev: np.ndarray, uv_prev: np.ndarray,
                              xyz_cur: np.ndarray, uv_cur: np.ndarray,
                              fov_deg: float, w: int, h: int,
                              cfg: CaptureModelConfig) -> dict:
    """Corrige a nuvem monocular atual ancorando nos matches triangulados com o anterior.

    Retorna dict com applied, scale_ratio, dispersion, translate (deque), matches_used
    e reason. Nao altera os arrays: quem chama aplica (apply_anchor_correction).
    """
    out = {"applied": False, "reason": None, "from_matches": int(len(matches_a)),
           "matches_used": 0, "scale_ratio": None, "dispersion": None,
           "translate_m": [0.0, 0.0, 0.0], "baseline_m": 0.0}
    if xyz_cur is None or len(xyz_cur) == 0 or xyz_prev is None or len(xyz_prev) == 0:
        out["reason"] = "sem_pontos_monoculares"
        return out
    cam_prev = camera_pose(pose_prev, w, h, fov_deg)
    cam_cur = camera_pose(pose_cur, w, h, fov_deg)
    baseline = float(np.linalg.norm(cam_cur["C"] - cam_prev["C"]))
    out["baseline_m"] = round(baseline, 4)
    if baseline < cfg.anchor_min_baseline_m:
        out["reason"] = f"baseline_insuficiente ({baseline:.3f} m)"
        return out
    ratios: list[float] = []
    residuals_pre: list[np.ndarray] = []
    used_cur: list[np.ndarray] = []
    used_tri: list[np.ndarray] = []
    for (u1, v1), (u2, v2) in zip(matches_a, matches_b):
        P_tri, _depth_prev, err = _triangulate(cam_prev, float(u1), float(v1), cam_cur, float(u2), float(v2))
        if P_tri is None or err > cfg.anchor_max_reproj_px:
            continue
        xc_cur = cam_cur["Rcw"] @ (P_tri - cam_cur["C"])
        z_tri = float(xc_cur[2])
        if not (0.1 < z_tri < cfg.anchor_max_depth_m):
            continue
        ic = _nearest_uv(uv_cur, float(u2), float(v2))
        ip = _nearest_uv(uv_prev, float(u1), float(v1))
        if ic < 0 or ip < 0:
            continue
        if math.hypot(float(uv_cur[ic][0] - u2), float(uv_cur[ic][1] - v2)) > cfg.anchor_uv_tol_px:
            continue
        if math.hypot(float(uv_prev[ip][0] - u1), float(uv_prev[ip][1] - v1)) > cfg.anchor_uv_tol_px:
            continue
        p_mono = np.asarray(xyz_cur[ic], dtype=np.float64)
        z_mono = float((cam_cur["Rcw"] @ (p_mono - cam_cur["C"]))[2])
        if z_mono <= 0.05 or not math.isfinite(z_mono):
            continue
        ratios.append(z_tri / z_mono)
        used_cur.append(p_mono)
        used_tri.append(np.asarray(P_tri, dtype=np.float64))
    out["matches_used"] = len(ratios)
    if len(ratios) < cfg.anchor_min_matches:
        out["reason"] = f"poucos_matches_triangulados ({len(ratios)} < {cfg.anchor_min_matches})"
        return out
    r = np.asarray(ratios, dtype=np.float64)
    med = float(np.median(r))
    if not math.isfinite(med) or med <= 0:
        out["reason"] = "razao_invalida"
        return out
    dispersion = float(np.median(np.abs(r - med)) / med)
    out["dispersion"] = round(dispersion, 4)
    if dispersion > cfg.anchor_max_dispersion:
        out["reason"] = f"dispersao_alta ({dispersion:.2f})"
        return out
    scale = float(min(cfg.anchor_scale_max, max(cfg.anchor_scale_min, med)))
    out["scale_ratio"] = round(scale, 4)
    # residuo pos-escala: triangulado - monocular escalado (mediana = translacao)
    C = cam_cur["C"]
    res = []
    for p_mono, p_tri in zip(used_cur, used_tri):
        p_scaled = C + (p_mono - C) * scale
        res.append(p_tri - p_scaled)
    d_med = np.median(np.asarray(res), axis=0)
    d_norm = float(np.linalg.norm(d_med))
    if d_norm <= cfg.anchor_max_translate_m:
        t = d_med * float(cfg.anchor_translate_weight)
    else:
        t = np.zeros(3)
        out["translate_rejected_m"] = round(d_norm, 4)
    out["translate_m"] = [round(float(v), 4) for v in t]
    out["applied"] = True
    out["reason"] = None if d_norm <= cfg.anchor_max_translate_m else "translacao_recusada_distante"
    return out


def apply_anchor_correction(xyz: np.ndarray, pose_cur: dict, correction: dict,
                            fov_deg: float, w: int, h: int) -> tuple[np.ndarray, dict]:
    """Aplica escala (raios da camera atual) + translacao mediana; devolve (xyz, pose ancorada)."""
    pose = dict(pose_cur)
    if not correction.get("applied") or xyz is None or len(xyz) == 0:
        return xyz, pose
    cam = camera_pose(pose_cur, w, h, fov_deg)
    C = cam["C"]
    scale = float(correction.get("scale_ratio") or 1.0)
    t = np.asarray(correction.get("translate_m") or [0.0, 0.0, 0.0], dtype=np.float64)
    out = C + (np.asarray(xyz, dtype=np.float64) - C) * scale + t
    pose["east_m"] = round(float(pose.get("east_m", 0.0) or 0.0) + float(t[0]), 4)
    pose["north_m"] = round(float(pose.get("north_m", 0.0) or 0.0) + float(t[1]), 4)
    pose["alt_m"] = round(float(pose.get("alt_m", 0.0) or 0.0) + float(t[2]), 4)
    return out, pose


MonoPointsFn = Callable[..., tuple[list[dict], dict]]
IngestPointsFn = Callable[..., dict]


class CaptureModelPipeline:
    """Coleta continua + modelagem monocular ancorada ao parar. Callbacks injetados."""

    def __init__(self, mono_points: MonoPointsFn, ingest_points: IngestPointsFn,
                 fov_deg: float = 70.0) -> None:
        self._mono_points = mono_points
        self._ingest = ingest_points
        self.fov_deg = float(fov_deg)
        self.cfg = CaptureModelConfig()
        self.frames: list[FrameRecord] = []
        self.recording = False
        self.processing = False
        self.last_error: str | None = None
        self.report: dict | None = None
        self._last_collect_ts = 0.0
        self._last_frame_ts: float | None = None

    # ---------- coleta ----------
    def start_recording(self) -> dict:
        self.frames = []
        self.report = None
        self.last_error = None
        self.recording = True
        self._last_collect_ts = 0.0
        self._last_frame_ts = None
        return self.status()

    def collect(self, image: np.ndarray | None, pose: dict, frame_ts: float, now: float | None = None) -> bool:
        """Guarda 1 frame da gravacao (rate-limit + teto). True se guardou."""
        if not self.recording or image is None or image.size == 0:
            return False
        now = time.time() if now is None else float(now)
        if self._last_frame_ts is not None and float(frame_ts) == self._last_frame_ts:
            return False
        if now - self._last_collect_ts < 1.0 / max(0.1, self.cfg.record_max_fps):
            return False
        if len(self.frames) >= self.cfg.max_frames:
            return False
        img = image
        h, w = img.shape[:2]
        if w > self.cfg.max_width:
            nw = self.cfg.max_width
            img = cv2.resize(img, (nw, max(1, int(h * nw / w))), interpolation=cv2.INTER_AREA)
        self.frames.append(FrameRecord(seq=len(self.frames), ts=float(frame_ts), pose=dict(pose),
                                       image=img, sharpness=frame_sharpness(img)))
        self._last_collect_ts = now
        self._last_frame_ts = float(frame_ts)
        return True

    def stop_recording(self) -> dict:
        self.recording = False
        return self.status()

    def status(self) -> dict:
        return {
            "recording": bool(self.recording),
            "processing": bool(self.processing),
            "frames_collected": len(self.frames),
            "last_error": self.last_error,
            "config": {k: getattr(self.cfg, k) for k in vars(self.cfg)},
            "report": self.report,
        }

    # ---------- processamento monocular ancorado ----------
    def process(self, progress_cb: Callable[[dict], None] | None = None) -> dict:
        """Keyframe a keyframe: monocular -> ancoragem por similaridade -> ingestao corrigida."""
        t0 = time.time()
        frames = list(self.frames)
        sel, rej = select_keyframes(frames, self.cfg)
        anchor_poses: list[dict] = [dict(fr.pose) for fr in sel]
        cache: list[dict] = []  # por keyframe: xyz/uv CORRIGIDOS (ja ingeridos)
        items: list[dict] = []
        totals = {"cloud_added": 0, "faces_added": 0, "anchors_fixed": 0, "anchored": 0}
        anchors: list = []
        self.processing = True
        try:
            for k, fr in enumerate(sel):
                h, w = fr.image.shape[:2]
                try:
                    pts, meta = self._mono_points(fr.image, fr.pose) or ([], {})
                except Exception as exc:  # um keyframe ruim nao derruba o lote
                    pts, meta = [], {"reason": f"{type(exc).__name__}: {exc}"}
                xyz = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in pts], dtype=np.float64) \
                    if pts else np.zeros((0, 3))
                uv = np.array([[float(p.get("u", 0)), float(p.get("v", 0))] for p in pts], dtype=np.float64) \
                    if pts else np.zeros((0, 2))
                correction: dict = {"applied": False, "reason": "primeiro_keyframe" if k == 0 else "sem_base",
                                    "matches_used": 0, "from_keyframe": None}
                if k > 0 and len(xyz):
                    best: tuple[int, dict] | None = None
                    for j in range(max(0, k - self.cfg.anchor_window), k):
                        ma, mb, _dist = orb_matches(sel[j].image, fr.image)
                        if len(ma) < self.cfg.anchor_min_matches:
                            continue
                        corr = compute_anchor_correction(
                            ma, mb, anchor_poses[j], anchor_poses[k],
                            cache[j]["xyz"], cache[j]["uv"], xyz, uv,
                            self.fov_deg, w, h, self.cfg)
                        corr["from_keyframe"] = j
                        if corr.get("applied") and (best is None or corr["matches_used"] > best[1]["matches_used"]):
                            best = (j, corr)
                        elif best is None:
                            best = (j, corr)  # guarda o motivo do vizinho mais proximo
                    if best is not None:
                        correction = best[1]
                if correction.get("applied") and len(xyz):
                    xyz, anchor_poses[k] = apply_anchor_correction(xyz, anchor_poses[k], correction,
                                                                    self.fov_deg, w, h)
                    totals["anchored"] += 1
                cache.append({"xyz": xyz, "uv": uv})
                pts_corr: list[dict] = []
                for p, (x, y, z) in zip(pts, xyz):
                    q = dict(p)
                    q["x"], q["y"], q["z"] = round(float(x), 3), round(float(y), 3), round(float(z), 3)
                    pts_corr.append(q)
                try:
                    res = self._ingest(fr.image, anchor_poses[k], pts_corr, meta) or {}
                except Exception as exc:
                    res = {"reason": f"{type(exc).__name__}: {exc}", "cloud_added": 0,
                           "dense_mesh": None, "anchors_fixed": []}
                totals["cloud_added"] += int(res.get("cloud_added") or 0)
                totals["faces_added"] += int((res.get("dense_mesh") or {}).get("faces_added") or 0)
                fixed = res.get("anchors_fixed") or []
                totals["anchors_fixed"] += len(fixed)
                anchors.extend(fixed)
                items.append({"kind": "mono", "keyframe": k, "seq": fr.seq,
                              "points": len(pts), "mono_reason": meta.get("reason"),
                              "mono_scale": meta.get("model_scale"), "calibration": meta.get("calibration"),
                              "anchor": {kk: correction.get(kk) for kk in
                                         ("applied", "reason", "from_keyframe", "matches_used",
                                          "scale_ratio", "dispersion", "translate_m", "baseline_m")},
                              "cloud_added": int(res.get("cloud_added") or 0),
                              "faces_added": int((res.get("dense_mesh") or {}).get("faces_added") or 0),
                              "anchors_fixed": len(fixed)})
                if progress_cb:
                    progress_cb({"stage": "mono_anchor", "done": k + 1, "total": len(sel)})
        finally:
            self.processing = False

        self.report = {
            "ok": True,
            "mode": "monocular_ancorado",
            "frames_collected": len(frames),
            "keyframes": len(sel),
            "rejected": rej,
            "route_estimated": [{"seq": fr.seq, "ts": round(fr.ts, 3),
                                 "east_m": round(float(p.get("east_m", 0.0)), 3),
                                 "north_m": round(float(p.get("north_m", 0.0)), 3),
                                 "alt_m": round(float(p.get("alt_m", 0.0)), 3),
                                 "yaw_deg": round(float(p.get("yaw_deg", 0.0)), 2)}
                                for fr, p in zip(sel, anchor_poses)],
            "route_source": "ekf_pose_ancorada_por_similaridade",
            "items": items,
            "totals": totals,
            "anchors": anchors,
            "duration_s": round(time.time() - t0, 2),
        }
        return self.report
