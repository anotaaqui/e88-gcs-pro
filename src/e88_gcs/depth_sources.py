"""Fontes de profundidade da câmera para nuvem/faces do mapeamento (E88 GCS Pro).

Modos reais (sem dados sintéticos):
  - orb       : detecção de pontos-chave ORB + triangulação entre frames usando a pose do EKF/SLAM.
  - binocular : par estéreo (lado a lado esq|dir) com StereoSGBM e baseline conhecida -> depth = fx*b/disparidade.
  - model     : modelo leve image-to-depth (Depth-Anything-V2-Small ONNX quantizado) via ONNX Runtime,
                com escala métrica calibrada pela geometria do piso (altitude da câmera + pitch/FOV).

Saída comum: lista de pontos 3D em ENU (x=leste, y=norte, z=cima) com cor RGB da imagem, prontos p/ o SLAM.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DEFAULTS: dict = {
    "source": "model",                     # model (monocular, padrão) | binocular (beta) | orb | off
    "fov_deg": 70.0,                       # FOV horizontal (graus) da câmera usada na nuvem
    # Inclinacao da camera em relacao ao corpo do drone (a camera NAO e fixa):
    # pitch + = olhando para cima, - = olhando para baixo; roll/yaw analogos (graus).
    # Somada a atitude (roll/pitch/yaw) do EKF/IMU em camera_pose().
    "camera_pitch_deg": 0.0,
    "camera_roll_deg": 0.0,
    "camera_yaw_deg": 0.0,
    "min_depth_m": 0.4,
    "max_depth_m": 50.0,
    "orb_features": 800,
    "orb_min_baseline_m": 0.06,
    "binocular_baseline_m": 0.06,
    "binocular_layout": "sbs",             # sbs = lado a lado (esquerda|direita)
    "binocular_num_disparities": 64,
    "model_input_size": 280,
    "sample_step_px": 4,                  # grade densa (validada no KITTI: passo 12 deixava a nuvem esparsa)
    "model_scale": 0.0,                    # 0 = calibra escala pela geometria do piso
    "surface_only": True,                  # casca externa: exclui pontos internos/duplicados (padrão leve)
    "surface_voxel_m": 0.15,
    "dense_mesh": True,                    # malha triangulada da grade de profundidade (faces texturizadas)
    # Captura em par (pseudo-estéreo): captura1 -> move direita -> captura2 -> baseline EKF/flow + disparidade
    "pair_move_right_m": 0.12,
    "pair_settle_ms": 350,
    "pair_matcher": "auto",                # auto (nrs-edge se presente, senão SGBM) | nrs_edge | sgbm
    "pair_min_baseline_m": 0.015,
    "pair_max_rotation_deg": 8.0,
    "model_url": "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
}
_MODEL_FILENAME = "depth_anything_v2_small_quantized.onnx"


def default_model_path() -> Path:
    env = os.environ.get("E88_DEPTH_MODEL", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / _MODEL_FILENAME


def intrinsics(w: int, h: int, fov_deg: float) -> dict:
    f = max(0.1, (w / 2.0) / math.tan(math.radians(max(10.0, min(150.0, fov_deg))) / 2.0))
    return {"fx": f, "fy": f, "cx": w / 2.0, "cy": h / 2.0, "w": w, "h": h}


def _rot_vec(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: rotaciona o vetor v em torno de axis (unitario) por angle (rad)."""
    axis = np.asarray(axis, float)
    n = float(np.linalg.norm(axis))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.asarray(v, float).copy()
    axis = axis / n
    v = np.asarray(v, float)
    ca, sa = math.cos(angle), math.sin(angle)
    return v * ca + np.cross(axis, v) * sa + axis * float(np.dot(axis, v)) * (1.0 - ca)


def camera_pose(pose: dict, w: int, h: int, fov_deg: float, *,
                cam_pitch_deg: float = 0.0, cam_roll_deg: float = 0.0,
                cam_yaw_deg: float = 0.0) -> dict:
    """Pose da câmera no mundo ENU (x=L, y=N, z=U): centro C, Rcw (mundo->câmera) e K.

    A câmera tem angulo proprio em relacao ao corpo (cam_pitch_deg/roll/yaw):
    o ângulo muda muito a projeção no chão e a escala métrica (monocular/âncoras).
    A atitude do corpo (yaw/pitch/roll do EKF/IMU) é composta com o mount da câmera."""
    yaw = math.radians(float(pose.get("yaw_deg", 0.0) or 0.0))
    pitch = math.radians(float(pose.get("pitch_deg", 0.0) or 0.0))
    roll = math.radians(float(pose.get("roll_deg", 0.0) or 0.0))
    f = np.array([math.sin(yaw), math.cos(yaw), 0.0])       # frente (0°=N, 90°=L)
    up0 = np.array([0.0, 0.0, 1.0])
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = f * cp + up0 * sp                                # frente com pitch (pitch>0 = olhando p/ cima)
    down = f * sp - up0 * cp                               # eixo "para baixo" da imagem (perpendicular, p/ baixo)
    right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    cr, sr = math.cos(roll), math.sin(roll)
    right_r = right * cr + down * sr
    down_r = down * cr - right * sr
    B = np.stack([right_r, down_r, fwd], axis=0)           # eixos do CORPO no mundo (linhas)
    # Mount da câmera no frame do corpo: eixos da câmera em coords do corpo (linhas).
    rc = np.array([1.0, 0.0, 0.0])
    dc = np.array([0.0, 1.0, 0.0])
    fc = np.array([0.0, 0.0, 1.0])
    mp = math.radians(float(cam_pitch_deg or 0.0))
    if abs(mp) > 1e-9:
        # pitch + = camera olha para cima (-y do corpo)
        dc = _rot_vec(dc, rc, mp)
        fc = _rot_vec(fc, rc, mp)
    my = math.radians(float(cam_yaw_deg or 0.0))
    if abs(my) > 1e-9:
        # yaw + = camera olha para a direita (+x do corpo)
        rc = _rot_vec(rc, dc, my)
        fc = _rot_vec(fc, dc, my)
    mr = math.radians(float(cam_roll_deg or 0.0))
    if abs(mr) > 1e-9:
        rc = _rot_vec(rc, fc, mr)
        dc = _rot_vec(dc, fc, mr)
    R_mount = np.stack([rc, dc, fc], axis=0)
    Rcw = R_mount @ B                                       # linhas: eixos da camera no mundo
    C = np.array([float(pose.get("east_m", 0.0) or 0.0),
                  float(pose.get("north_m", 0.0) or 0.0),
                  float(pose.get("alt_m", 0.0) or 0.0)], dtype=np.float64)
    K = intrinsics(w, h, fov_deg)
    return {"C": C, "Rcw": Rcw, "K": K}


def estimate_floor_plane(disp_map: np.ndarray, w: int, h: int, fov_deg: float,
                         alt_m: float) -> dict | None:
    """Estima o plano do piso direto do mapa de inverse-depth (monocular): nao depende
    do angulo da camera. Ajusta um plano RANSAC na faixa inferior da imagem em coords
    da camera, extrai pitch/roll ABSOLUTOS da camera em relacao ao piso e a escala
    metrica usando a altura da camera (alt_m) sobre o piso.

    Convencao: pitch + = camera olhando para cima (igual camera_pose). Retorna None
    quando nao ha piso confiavel ou altitude invalida."""
    try:
        if disp_map is None or getattr(disp_map, "ndim", 0) != 2:
            return None
        alt = float(alt_m or 0.0)
        K = intrinsics(w, h, fov_deg)
        fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
        # faixa inferior central (onde o piso aparece na camera inclinada para baixo/frente)
        v0, v1 = int(h * 0.72), max(int(h * 0.73), int(h * 0.995))
        u0, u1 = int(w * 0.10), max(int(w * 0.11), int(w * 0.90))
        step_v = max(2, (v1 - v0) // 70)
        step_u = max(2, (u1 - u0) // 90)
        vs = np.arange(v0, v1, step_v)
        us = np.arange(u0, u1, step_u)
        if len(vs) < 3 or len(us) < 3:
            return None
        sub = disp_map[np.ix_(vs, us)]
        vv, uu = np.meshgrid(vs, us, indexing="ij")
        valid = np.isfinite(sub) & (sub > 1e-5)
        if int(valid.sum()) < 40:
            return None
        u = uu[valid].astype(float)
        v = vv[valid].astype(float)
        d = sub[valid].astype(float)
        z = 1.0 / d
        med_z = float(np.median(z))
        if not math.isfinite(med_z) or med_z <= 1e-9:
            return None
        # pontos em coords da camera (x direita, y baixo, z frente), normalizados p/ estabilidade
        P = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1) / med_z
        if not np.all(np.isfinite(P)):
            return None
        N = len(P)
        rng = np.random.default_rng(12345)
        thr = 0.035
        best_in = None
        best_n = None
        best_score = 0
        iters = min(160, max(60, N // 3))
        for _ in range(iters):
            idx = rng.choice(N, 3, replace=False)
            p0, p1, p2 = P[idx[0]], P[idx[1]], P[idx[2]]
            n = np.cross(p1 - p0, p2 - p0)
            nn = float(np.linalg.norm(n))
            if nn < 1e-7:
                continue
            n = n / nn
            if n[1] > 0.0:
                n = -n  # normal apontando para CIMA (y da camera e p/ baixo)
            dist = np.abs((P - p0) @ n)
            inl = dist < thr
            score = int(inl.sum())
            if score > best_score:
                best_score = score
                best_in = inl
                best_n = n
        if best_in is None or best_score < max(30, int(0.35 * N)):
            return None
        # refinamento por SVD nos inliers
        Pin = P[best_in]
        cmean = Pin.mean(axis=0)
        try:
            _, _, vt = np.linalg.svd(Pin - cmean, full_matrices=False)
            n = vt[-1]
        except Exception:
            n = best_n
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return None
        n = n / nn
        if n[1] > 0.0:
            n = -n
        dist = np.abs((Pin - cmean) @ n)
        inlier_ratio = float(len(Pin)) / float(N)
        res_med = float(np.median(dist))
        if inlier_ratio < 0.35 or res_med > 0.06:
            return None
        if abs(float(n[1])) < 0.35:
            return None  # plano muito inclinado (nao parece piso visto pela camera)
        # distancia camera->plano em unidades relativas do modelo (des-normalizando med_z)
        cnorm = float(np.mean(Pin @ n))  # negativo (normal p/ cima)
        dist_rel = -cnorm * med_z
        if not math.isfinite(dist_rel) or dist_rel <= 1e-9:
            return None
        pitch = math.degrees(math.atan2(float(n[2]), math.hypot(float(n[0]), float(n[1]))))
        roll = math.degrees(math.atan2(-float(n[0]), -float(n[1])))
        if not (-89.0 <= pitch <= 89.0):
            return None
        scale = (alt / dist_rel) if alt > 0.15 else None
        return {
            "pitch_deg": round(pitch, 2),
            "roll_deg": round(roll, 2),
            "scale": scale,
            "inlier_ratio": round(inlier_ratio, 3),
            "residual": round(res_med, 4),
            "normal": [round(float(v), 4) for v in n],
        }
    except Exception:
        return None


def _ray_cam(u: float, v: float, K: dict) -> np.ndarray:
    return np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])


def _triangulate(cam1: dict, u1: float, v1: float, cam2: dict, u2: float, v2: float) -> tuple[np.ndarray | None, float, float]:
    """Triangula o ponto 3D por interseção de raios (pose conhecida). Retorna (P_mundo, depth1, reproj_err_px)."""
    C1, R1, K = cam1["C"], cam1["Rcw"], cam1["K"]
    C2, R2 = cam2["C"], cam2["Rcw"]
    d1 = R1.T @ _ray_cam(u1, v1, K)
    d2 = R2.T @ _ray_cam(u2, v2, K)
    w = C2 - C1
    a11 = float(d1 @ d1)
    a12 = float(-(d1 @ d2))
    a22 = float(d2 @ d2)
    b1 = float(d1 @ w)
    b2 = float(-(d2 @ w))
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-10:
        return None, 0.0, 1e9
    s1 = (a22 * b1 - a12 * b2) / det
    s2 = (a11 * b2 - a12 * b1) / det
    if s1 <= 0.05 or s2 <= 0.05:
        return None, 0.0, 1e9
    P = 0.5 * ((C1 + s1 * d1) + (C2 + s2 * d2))
    # profundidade no eixo ótico da câmera 1 + reprojeção
    xc = R1 @ (P - C1)
    if xc[2] <= 0.05:
        return None, 0.0, 1e9
    pr1 = (K["fx"] * xc[0] / xc[2] + K["cx"], K["fy"] * xc[1] / xc[2] + K["cy"])
    xc2 = R2 @ (P - C2)
    if xc2[2] <= 0.05:
        return None, 0.0, 1e9
    pr2 = (K["fx"] * xc2[0] / xc2[2] + K["cx"], K["fy"] * xc2[1] / xc2[2] + K["cy"])
    err = math.hypot(pr1[0] - u1, pr1[1] - v1) + math.hypot(pr2[0] - u2, pr2[1] - v2)
    return P, float(xc[2]), float(err)


class DepthPipeline:
    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else default_model_path()
        self.config: dict = dict(DEFAULTS)
        self._lock = threading.RLock()
        self._orb = None
        self._bf = None
        self._prev = None            # frame anterior p/ ORB: dict(gray, kps, desc, cam, pose)
        self._model_sess = None
        self._model_input = None
        self._model_output = None
        self._model_size = None
        self._floor_ema: dict | None = None
        self.last_result: dict | None = None
        self.last_error: str | None = None

    def _absolute_camera(self, pose: dict, w: int, h: int, pitch_deg: float, roll_deg: float) -> dict:
        """Camera com atitude ABSOLUTA em relacao ao piso (estimada do depth map; sem mount)."""
        p = dict(pose)
        p["pitch_deg"] = float(pitch_deg)
        p["roll_deg"] = float(roll_deg)
        return camera_pose(p, w, h, float(self.config["fov_deg"]))

    def auto_floor_calibration(self, disp_map: np.ndarray, pose: dict, w: int, h: int) -> dict | None:
        """Pitch/roll da camera e escala metrica pelo plano do piso estimado do proprio
        mapa de profundidade: nao depende do angulo de montagem/inclinacao da camera."""
        fl = estimate_floor_plane(disp_map, w, h, float(self.config["fov_deg"]),
                                  float(pose.get("alt_m", 0.0) or 0.0))
        if fl is None:
            return None
        ema = self._floor_ema
        if ema and abs(fl["pitch_deg"] - ema["pitch_deg"]) < 25.0 and abs(fl["roll_deg"] - ema["roll_deg"]) < 25.0:
            a = 0.4
            sm = dict(fl)
            sm["pitch_deg"] = round(ema["pitch_deg"] * (1.0 - a) + fl["pitch_deg"] * a, 2)
            sm["roll_deg"] = round(ema["roll_deg"] * (1.0 - a) + fl["roll_deg"] * a, 2)
            try:
                if ema.get("scale") and fl.get("scale"):
                    sm["scale"] = float(math.exp(math.log(max(float(ema["scale"]), 1e-9)) * (1.0 - a)
                                                 + math.log(max(float(fl["scale"]), 1e-9)) * a))
                else:
                    sm["scale"] = fl.get("scale") or ema.get("scale")
            except Exception:
                pass
            self._floor_ema = sm
            return sm
        self._floor_ema = dict(fl)
        return fl

    def _camera(self, pose: dict, w: int, h: int) -> dict:
        c = self.config
        return camera_pose(
            pose, w, h, float(c["fov_deg"]),
            cam_pitch_deg=float(c.get("camera_pitch_deg", 0.0) or 0.0),
            cam_roll_deg=float(c.get("camera_roll_deg", 0.0) or 0.0),
            cam_yaw_deg=float(c.get("camera_yaw_deg", 0.0) or 0.0),
        )

    # ---------- configuração / status ----------
    def configure(self, patch: dict | None) -> dict:
        patch = patch or {}
        with self._lock:
            c = dict(self.config)
            if "source" in patch and str(patch["source"]).lower() in ("off", "orb", "binocular", "model"):
                c["source"] = str(patch["source"]).lower()
            if "fov_deg" in patch and patch["fov_deg"] is not None:
                c["fov_deg"] = round(max(20.0, min(140.0, float(patch["fov_deg"]))), 1)
            for key, lo, hi in (("camera_pitch_deg", -90.0, 90.0),
                                ("camera_roll_deg", -45.0, 45.0),
                                ("camera_yaw_deg", -90.0, 90.0)):
                if key in patch and patch[key] is not None:
                    c[key] = round(max(lo, min(hi, float(patch[key]))), 1)
            if "min_depth_m" in patch and patch["min_depth_m"] is not None:
                c["min_depth_m"] = round(max(0.1, min(10.0, float(patch["min_depth_m"]))), 2)
            if "max_depth_m" in patch and patch["max_depth_m"] is not None:
                c["max_depth_m"] = round(max(1.0, min(80.0, float(patch["max_depth_m"]))), 1)
            if "orb_features" in patch and patch["orb_features"] is not None:
                c["orb_features"] = int(max(100, min(3000, int(patch["orb_features"]))))
            if "orb_min_baseline_m" in patch and patch["orb_min_baseline_m"] is not None:
                c["orb_min_baseline_m"] = round(max(0.01, min(5.0, float(patch["orb_min_baseline_m"]))), 3)
            if "binocular_baseline_m" in patch and patch["binocular_baseline_m"] is not None:
                c["binocular_baseline_m"] = round(max(0.005, min(2.0, float(patch["binocular_baseline_m"]))), 3)
            if "binocular_layout" in patch and str(patch["binocular_layout"]).lower() in ("sbs", "tb"):
                c["binocular_layout"] = str(patch["binocular_layout"]).lower()
            if "binocular_num_disparities" in patch and patch["binocular_num_disparities"] is not None:
                nd = int(patch["binocular_num_disparities"])
                c["binocular_num_disparities"] = int(max(16, min(256, (nd // 16) * 16)))
            if "model_input_size" in patch and patch["model_input_size"] is not None:
                sz = int(patch["model_input_size"])
                c["model_input_size"] = int(max(126, min(518, ((sz // 14) * 14))))
            if "sample_step_px" in patch and patch["sample_step_px"] is not None:
                c["sample_step_px"] = int(max(4, min(64, int(patch["sample_step_px"]))))
            if "model_scale" in patch and patch["model_scale"] is not None:
                c["model_scale"] = max(0.0, min(1000.0, float(patch["model_scale"])))
            if "surface_only" in patch and patch["surface_only"] is not None:
                c["surface_only"] = bool(patch["surface_only"])
            if "surface_voxel_m" in patch and patch["surface_voxel_m"] is not None:
                c["surface_voxel_m"] = round(max(0.03, min(1.0, float(patch["surface_voxel_m"]))), 2)
            if "dense_mesh" in patch and patch["dense_mesh"] is not None:
                c["dense_mesh"] = bool(patch["dense_mesh"])
            if "pair_move_right_m" in patch and patch["pair_move_right_m"] is not None:
                c["pair_move_right_m"] = round(max(0.02, min(0.50, float(patch["pair_move_right_m"]))), 3)
            if "pair_settle_ms" in patch and patch["pair_settle_ms"] is not None:
                c["pair_settle_ms"] = int(max(50, min(5000, int(patch["pair_settle_ms"]))))
            if "pair_matcher" in patch and str(patch["pair_matcher"]).lower() in ("auto", "nrs_edge", "sgbm"):
                c["pair_matcher"] = str(patch["pair_matcher"]).lower()
            if "pair_min_baseline_m" in patch and patch["pair_min_baseline_m"] is not None:
                c["pair_min_baseline_m"] = round(max(0.005, min(0.5, float(patch["pair_min_baseline_m"]))), 3)
            if "pair_max_rotation_deg" in patch and patch["pair_max_rotation_deg"] is not None:
                c["pair_max_rotation_deg"] = round(max(1.0, min(45.0, float(patch["pair_max_rotation_deg"]))), 1)
            if c["max_depth_m"] <= c["min_depth_m"] + 0.5:
                c["max_depth_m"] = c["min_depth_m"] + 1.0
            changed_source = c["source"] != self.config.get("source")
            self.config = c
            if changed_source:
                self._prev = None
            return dict(self.config)

    def model_present(self) -> bool:
        return self.model_path.is_file() and self.model_path.stat().st_size > 1_000_000

    def download_model(self, url: str | None = None, timeout: int = 180) -> bool:
        url = url or self.config.get("model_url")
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.model_path.with_name(self.model_path.name + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "E88GCS/0.6"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(self.model_path)
            return self.model_present()
        except Exception as exc:
            self.last_error = f"download modelo: {type(exc).__name__}: {exc}"
            return False

    def status(self) -> dict:
        with self._lock:
            return {
                "config": dict(self.config),
                "model_path": str(self.model_path),
                "model_present": self.model_present(),
                "last_result": self.last_result,
                "last_error": self.last_error,
            }

    # ---------- processamento ----------
    def process_frame(self, image_bgr: np.ndarray, pose: dict) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            src = self.config.get("source", "off")
            if src == "off" or image_bgr is None or image_bgr.size == 0:
                return {"source": src, "points": [], "count": 0, "ms": 0.0, "reason": "off_or_empty"}
            try:
                if src == "orb":
                    res = self._process_orb(image_bgr, pose)
                elif src == "binocular":
                    res = self._process_binocular(image_bgr, pose)
                elif src == "model":
                    res = self._process_model(image_bgr, pose)
                else:
                    res = {"points": [], "reason": "unknown_source"}
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                res = {"points": [], "reason": f"error: {self.last_error}"}
            res["source"] = src
            res["count"] = len(res.get("points") or [])
            res["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            res["ts"] = time.time()
            self.last_result = {k: v for k, v in res.items() if k != "points"}
            self.last_result["count"] = res["count"]
            if res.get("reason") != "error":
                pass
            return res

    def _filter_world(self, P: np.ndarray, color: tuple[int, int, int], u: float = -1, v: float = -1,
                      max_abs: float = 80.0) -> dict | None:
        if not np.all(np.isfinite(P)):
            return None
        if abs(P[0]) > max_abs or abs(P[1]) > max_abs or P[2] < -1.5 or P[2] > 60.0:
            return None
        return {"x": round(float(P[0]), 3), "y": round(float(P[1]), 3), "z": round(float(P[2]), 3),
                "r": int(color[2]), "g": int(color[1]), "b": int(color[0]),
                "u": int(round(u)), "v": int(round(v))}

    def _process_orb(self, img: np.ndarray, pose: dict) -> dict:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self._orb is None:
            self._orb = cv2.ORB_create(nfeatures=int(self.config["orb_features"]))
            self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        kps, desc = self._orb.detectAndCompute(gray, None)
        cam = self._camera(pose, w, h)
        if desc is None or len(kps) < 16:
            return {"points": [], "reason": "poucos pontos-chave ORB"}
        if self._prev is None:
            self._prev = {"gray": gray, "kps": kps, "desc": desc, "cam": cam, "pose": dict(pose)}
            return {"points": [], "reason": "primeiro_frame_referencia"}
        prev = self._prev
        baseline = float(np.linalg.norm(cam["C"] - prev["cam"]["C"]))
        if baseline < float(self.config["orb_min_baseline_m"]):
            # sem translação suficiente: mantém a referência (não triangula)
            return {"points": [], "reason": f"baseline_insuficiente ({baseline:.3f} m)"}
        matches = self._bf.match(prev["desc"], desc)
        good = [m for m in matches if m.distance < 64]
        if len(good) < 12:
            self._prev = {"gray": gray, "kps": kps, "desc": desc, "cam": cam, "pose": dict(pose)}
            return {"points": [], "reason": "poucos matches ORB"}
        min_d, max_d = float(self.config["min_depth_m"]), float(self.config["max_depth_m"])
        pts: list[dict] = []
        step = max(1, len(good) // 900)
        for m in good[::step]:
            k1 = prev["kps"][m.queryIdx].pt
            k2 = kps[m.trainIdx].pt
            P, depth1, err = _triangulate(prev["cam"], k1[0], k1[1], cam, k2[0], k2[1])
            if P is None or err > 3.0 or depth1 < min_d or depth1 > max_d:
                continue
            u, v = int(round(k2[0])), int(round(k2[1]))
            u = max(0, min(w - 1, u)); v = max(0, min(h - 1, v))
            b, g, r = img[v, u]
            item = self._filter_world(P, (int(r), int(g), int(b)))
            if item is not None:
                pts.append(item)
        # rotaciona referência (keyframe mais recente)
        self._prev = {"gray": gray, "kps": kps, "desc": desc, "cam": cam, "pose": dict(pose)}
        return {"points": pts, "reason": None if pts else "sem_triangulacao_valida", "baseline_m": round(baseline, 3),
                "matches": len(good)}

    def _process_binocular(self, img: np.ndarray, pose: dict) -> dict:
        h, w = img.shape[:2]
        if self.config.get("binocular_layout", "sbs") == "tb":
            half = h // 2
            left, right = img[:half], img[half:2 * half]
        else:
            half = w // 2
            left, right = img[:, :half], img[:, half:2 * half]
        if left.shape[:2] != right.shape[:2] or left.size == 0:
            return {"points": [], "reason": "frame_estereo_invalido"}
        lh, lw = left.shape[:2]
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        nd = int(self.config["binocular_num_disparities"])
        nd = max(16, min(256, nd, (lw // 2 // 16) * 16 or 16))
        block = 5
        sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block,
                                     P1=8 * block * block, P2=32 * block * block, uniquenessRatio=10,
                                     speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1)
        disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
        K = intrinsics(lw, lh, float(self.config["fov_deg"]))
        fx = K["fx"]
        baseline = float(self.config["binocular_baseline_m"])
        cam = self._camera(pose, lw, lh)
        right_axis = np.array([math.cos(math.radians(float(pose.get("yaw_deg", 0.0) or 0.0))),
                               -math.sin(math.radians(float(pose.get("yaw_deg", 0.0) or 0.0))), 0.0])
        C_left = cam["C"] - right_axis * (baseline / 2.0)   # câmera esquerda do par
        Rcw = cam["Rcw"]
        min_d, max_d = float(self.config["min_depth_m"]), float(self.config["max_depth_m"])
        step = int(self.config["sample_step_px"])
        pts: list[dict] = []
        for v in range(step // 2, lh, step):
            for u in range(step // 2, lw, step):
                d = float(disp[v, u])
                if d <= 0.5:
                    continue
                z = fx * baseline / d
                if z < min_d or z > max_d:
                    continue
                xc = np.array([(u - K["cx"]) * z / fx, (v - K["cy"]) * z / fx, z])
                P = C_left + Rcw.T @ xc
                b, g, r = left[v, u]
                item = self._filter_world(P, (int(r), int(g), int(b)), u, v)
                if item is not None:
                    pts.append(item)
                if len(pts) >= 25000:
                    break
            if len(pts) >= 25000:
                break
        return {"points": pts, "reason": None if pts else "sem_disparidade_valida",
                "baseline_m": baseline, "num_disparities": nd}

    # ---------- modelo image-to-depth ----------
    def _ensure_model(self) -> bool:
        if self._model_sess is not None:
            return True
        if not self.model_present():
            if not self.download_model():
                return False
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("E88_PLACE_THREADS", "2") or 2)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._model_sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._model_input = self._model_sess.get_inputs()[0].name
        self._model_output = self._model_sess.get_outputs()[0].name
        return True

    def _infer_model_disp(self, img: np.ndarray) -> tuple[np.ndarray | None, str | None]:
        """Roda o image-to-depth (DA V2 Small ONNX) e devolve o mapa de inverse-depth em (w,h) da imagem."""
        if not self._ensure_model():
            return None, f"modelo_indisponivel: {self.last_error}"
        h, w = img.shape[:2]
        sz = int(self.config["model_input_size"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inp_img = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.transpose((inp_img - mean) / std, (2, 0, 1))[None, ...].astype(np.float32)
        with self._lock:
            out = self._model_sess.run([self._model_output], {self._model_input: x})[0]
        disp_map = np.squeeze(out).astype(np.float32)
        if disp_map.ndim != 2 or disp_map.size < 16:
            return None, "saida_modelo_invalida"
        disp_map = cv2.resize(disp_map, (w, h), interpolation=cv2.INTER_LINEAR)
        return disp_map, None

    def _scale_from_floor(self, disp_map: np.ndarray, pose: dict, w: int, h: int) -> tuple[float | None, str]:
        """Fallback legado: escala métrica pelo pixel de piso (altitude + pitch/roll + FOV)."""
        cam = self._camera(pose, w, h)
        C = cam["C"]; K = cam["K"]
        u_g, v_g = int(w * 0.5), int(h * 0.98)
        ray_cam = _ray_cam(u_g, v_g, K)
        ray_world = cam["Rcw"].T @ ray_cam
        if C[2] <= 0.15 or ray_world[2] >= -1e-3:
            return None, "escala_indisponivel_sem_altitude_ou_piso"
        z_ref = -C[2] / ray_world[2]
        d_ref = float(disp_map[v_g, u_g])
        if d_ref <= 1e-6:
            return None, "disparidade_referencia_invalida"
        return z_ref * d_ref, "piso"

    def _build_model_points(self, img: np.ndarray, pose: dict, disp_map: np.ndarray, scale: float,
                            inv_c: float = 0.0, cam: dict | None = None) -> list[dict]:
        """Pontos ENU do modelo monocular com escala fornecida (pair baseline ou piso/config).

        depth = scale / (disp + inv_c·scale)  (inv_c=0 => depth = scale/disp, caso clássico).
        `cam` opcional: pose de camera absoluta (ex.: pitch/roll estimados pelo piso).
        """
        h, w = img.shape[:2]
        if cam is None:
            cam = self._camera(pose, w, h)
        min_d, max_d = float(self.config["min_depth_m"]), float(self.config["max_depth_m"])
        step = int(self.config["sample_step_px"])
        K = cam["K"]; Rcw = cam["Rcw"]; C = cam["C"]
        # 1/z = a·disp + c com a = 1/scale e c = inv_c (afim em inverse-depth quando o par calibra)
        a = 1.0 / max(float(scale), 1e-12)
        c = float(inv_c or 0.0)
        pts: list[dict] = []
        for v in range(step // 2, h, step):
            for u in range(step // 2, w, step):
                dv = float(disp_map[v, u])
                if dv <= 1e-6:
                    continue
                denom = a * dv + c
                if denom <= 1e-9:
                    continue
                z = 1.0 / denom
                if z < min_d or z > max_d:
                    continue
                xc = np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z])
                P = C + Rcw.T @ xc
                b, g, r = img[v, u]
                item = self._filter_world(P, (int(r), int(g), int(b)), u, v)
                if item is not None:
                    pts.append(item)
        return pts

    def model_disp_map(self, img: np.ndarray) -> tuple[np.ndarray | None, str | None]:
        """Público: mapa inverse-depth do monocular (para calibrar a escala com o par)."""
        return self._infer_model_disp(img)

    def model_points_with_scale(self, img: np.ndarray, pose: dict, disp_map: np.ndarray, scale: float,
                                inv_c: float = 0.0, cam: dict | None = None) -> list[dict]:
        """Público: pontos do monocular com escala externa (baseline/disparidade do par) e offset afim."""
        return self._build_model_points(img, pose, disp_map, scale, inv_c=inv_c, cam=cam)

    def _process_model(self, img: np.ndarray, pose: dict) -> dict:
        disp_map, err = self._infer_model_disp(img)
        if err or disp_map is None:
            return {"points": [], "reason": err or "modelo_indisponivel"}
        h, w = img.shape[:2]
        # Disparidade/inverse-depth: maior = mais perto. Escala métrica:
        # (a) configurada (model_scale>0); (b) piso automatico do depth map (nao depende
        # do angulo da camera); (c) fallback legado pelo pixel de piso com pose configurada.
        scale = float(self.config.get("model_scale", 0.0) or 0.0)
        calib = "config"
        auto = self.auto_floor_calibration(disp_map, pose, w, h)
        cam_auto = None
        if auto is not None:
            cam_auto = self._absolute_camera(pose, w, h, auto["pitch_deg"], auto["roll_deg"])
        if scale <= 0.0:
            if auto is not None and auto.get("scale"):
                scale = float(auto["scale"])
                calib = "auto_piso"
            else:
                scale, r = self._scale_from_floor(disp_map, pose, w, h)
                if scale is None:
                    return {"points": [], "reason": r}
                calib = r
        if not np.isfinite(scale) or scale <= 0:
            return {"points": [], "reason": "escala_invalida"}
        pts = self._build_model_points(img, pose, disp_map, scale, cam=cam_auto)
        out = {"points": pts, "reason": None if pts else "sem_pontos_validos", "model_scale": round(scale, 4),
               "calibration": calib}
        if auto is not None:
            out["camera_pitch_deg"] = auto["pitch_deg"]
            out["camera_roll_deg"] = auto["roll_deg"]
            out["camera_auto"] = True
            out["floor_inlier_ratio"] = auto.get("inlier_ratio")
        return out


def prune_interior_points(points: list[dict], voxel_m: float = 0.15) -> list[dict]:
    """Casca externa (surface-only): deduplica por voxel e remove pontos cercados pelos 6 vizinhos.

    Descarta pontos internos/duplicados do volume (o miolo não aparece na câmera), deixando a nuvem
    mais leve. Em superfícies planas (solo/parede) os vizinhos verticais não existem, então o
    ponto é preservado; o que sai é o interior de volumes fechados/espessos.
    """
    if not points:
        return []
    vox = max(0.02, float(voxel_m or 0.15))
    occ: dict[tuple[int, int, int], dict] = {}
    for p in points:
        try:
            k = (math.floor(float(p["x"]) / vox), math.floor(float(p["y"]) / vox), math.floor(float(p["z"]) / vox))
        except Exception:
            continue
        if k not in occ:
            occ[k] = p
    if len(occ) < 8:
        return list(occ.values())
    dirs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    out: list[dict] = []
    for k, p in occ.items():
        if all((k[0] + dx, k[1] + dy, k[2] + dz) in occ for dx, dy, dz in dirs):
            continue
        out.append(p)
    return out


class DenseSurfaceBuilder:
    """Malha triangulada a partir da grade de profundidade (u,v) acumulada entre frames.

    Gera triângulos só entre células vizinhas com continuidade de profundidade (corte em
    descontinuidades), preservando solo, relevo e obstáculos — não é height-map. Cada vértice
    guarda a cor RGB da imagem (textura por vértice); a deduplicação por voxel mantém a casca
    externa leve. `rev` incrementa quando novas faces entram (o frontend recarrega a malha).
    """

    def __init__(self, voxel_m: float = 0.10, max_vertices: int = 60_000,
                 max_faces: int = 80_000, max_edge_m: float = 1.2) -> None:
        # voxel de deduplicacao: TEM de ser menor que o espacamento da grade amostrada
        # (passo 4 px a ~3 m = ~0,026 m); com 0,06 m vertices vizinhos fundiam e os
        # triangulos ficavam degenerados (area zero -> invisiveis no render 3D).
        self.voxel_m = max(0.005, float(voxel_m or 0.10))
        self.max_vertices = max(1000, int(max_vertices))
        self.max_faces = max(1000, int(max_faces))
        self.default_max_edge_m = max(0.1, float(max_edge_m or 1.2))
        self._lock = threading.RLock()
        self._vertices: list[list[float]] = []
        self._colors: list[list[int]] = []
        self._faces: list[list[int]] = []
        self._vindex: dict[tuple[int, int, int], int] = {}
        self._fkeys: set[tuple[int, int, int]] = set()
        self.rev = 0

    def clear(self) -> None:
        with self._lock:
            self._vertices.clear(); self._colors.clear(); self._faces.clear()
            self._vindex.clear(); self._fkeys.clear()
            self.rev += 1

    def has_faces(self) -> bool:
        with self._lock:
            return bool(self._faces)

    def counts(self) -> dict:
        with self._lock:
            return {"vertices": len(self._vertices), "faces": len(self._faces), "rev": self.rev}

    def serialize_state(self) -> dict:
        """Estado completo p/ persistencia (sobreviver a restart): vertices/cores/faces/rev."""
        with self._lock:
            return {"version": 2, "voxel_m": self.voxel_m, "max_vertices": self.max_vertices,
                    "max_faces": self.max_faces, "default_max_edge_m": self.default_max_edge_m,
                    "vertices": [list(v) for v in self._vertices],
                    "colors": [list(c) for c in self._colors],
                    "faces": [list(f) for f in self._faces], "rev": int(self.rev)}

    def restore_state(self, data: dict) -> bool:
        """Restaura o estado serializado (reconstrói indice de voxels e chaves de faces)."""
        try:
            if not isinstance(data, dict):
                return False
            if int(data.get("version", 1) or 1) < 2:
                return False  # v1: deduplicacao grossa gerava triangulos degenerados
            verts = data.get("vertices") or []
            cols = data.get("colors") or []
            faces = data.get("faces") or []
            if len(cols) != len(verts):
                return False
            clean_faces: list[list[int]] = []
            for f in faces:
                if isinstance(f, (list, tuple)) and len(f) == 3 and all(
                        isinstance(int(i), int) and 0 <= int(i) < len(verts) for i in f):
                    clean_faces.append([int(f[0]), int(f[1]), int(f[2])])
            with self._lock:
                self._vertices = [[float(v[0]), float(v[1]), float(v[2])] for v in verts]
                self._colors = [[int(c[0]), int(c[1]), int(c[2])] for c in cols]
                self._faces = clean_faces
                self._vindex = {}
                for idx, v in enumerate(self._vertices):
                    k = (int(round(v[0] / self.voxel_m)), int(round(v[1] / self.voxel_m)),
                         int(round(v[2] / self.voxel_m)))
                    self._vindex.setdefault(k, idx)
                self._fkeys = {tuple(sorted(f)) for f in self._faces}
                try:
                    self.rev = int(data.get("rev", 0) or 0)
                except Exception:
                    self.rev = 0
            return True
        except Exception:
            return False

    def _vid(self, p: dict) -> int:
        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])
        k = (int(round(x / self.voxel_m)), int(round(y / self.voxel_m)), int(round(z / self.voxel_m)))
        idx = self._vindex.get(k)
        if idx is not None:
            return idx
        if len(self._vertices) >= self.max_vertices:
            return -1
        idx = len(self._vertices)
        self._vindex[k] = idx
        self._vertices.append([round(x, 3), round(y, 3), round(z, 3)])
        self._colors.append([int(p.get("r", 128)), int(p.get("g", 128)), int(p.get("b", 128))])
        return idx

    def add_frame(self, points: list[dict], step_px: int = 14, max_edge_m: float | None = None) -> dict:
        """Acrescenta a malha da grade (u,v) de UM frame. Retorna {'faces_added','faces_total','rev'}."""
        step = max(2, int(step_px or 14))
        max_edge = max(0.1, float(max_edge_m if max_edge_m is not None else self.default_max_edge_m))
        if not points or len(points) < 6:
            return {"faces_added": 0, "faces_total": len(self._faces), "rev": self.rev}
        cells: dict[tuple[int, int], dict] = {}
        for p in points:
            try:
                # gu/gv = coordenadas da grade no referencial do matcher (p.ex. par nrs-edge 640x480);
                # u/v ficam na imagem original (para a máscara do YOLOE). Sem gu/gv usa u/v.
                u = int(p.get("gu", p.get("u", -1)))
                v = int(p.get("gv", p.get("v", -1)))
            except Exception:
                continue
            if u < 0 or v < 0:
                continue
            cells.setdefault((u // step, v // step), p)
        if len(cells) < 4:
            return {"faces_added": 0, "faces_total": len(self._faces), "rev": self.rev}

        def _close(a: dict, b: dict) -> bool:
            try:
                return math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) <= max_edge
            except Exception:
                return False

        added = 0
        with self._lock:
            if len(self._faces) >= self.max_faces:
                return {"faces_added": 0, "faces_total": len(self._faces), "rev": self.rev}
            for (gx, gy), p0 in cells.items():
                p1 = cells.get((gx + 1, gy)); p2 = cells.get((gx + 1, gy + 1)); p3 = cells.get((gx, gy + 1))
                if p1 is None or p2 is None or p3 is None:
                    continue
                # corte de descontinuidade: só liga pixels vizinhos contínuos (objeto x fundo)
                if not (_close(p0, p1) and _close(p1, p2) and _close(p2, p3) and _close(p3, p0)):
                    continue
                a, b, c, d = self._vid(p0), self._vid(p1), self._vid(p2), self._vid(p3)
                if min(a, b, c, d) < 0:
                    continue
                for tri in ((a, b, c), (a, c, d)):
                    if len({a, b, c, d} & set(tri)) < 3 or len(set(tri)) < 3:
                        continue  # triangulo degenerado (vertices fundidos pelo voxel)
                    key = tuple(sorted(tri))
                    if key in self._fkeys:
                        continue
                    self._fkeys.add(key)
                    self._faces.append(list(tri))
                    added += 1
                    if len(self._faces) >= self.max_faces:
                        break
                if len(self._faces) >= self.max_faces:
                    break
            if added:
                self.rev += 1
            return {"faces_added": added, "faces_total": len(self._faces), "rev": self.rev}

    def mesh(self, max_faces: int = 12_000) -> dict:
        """Malha pronta p/ o frontend (três índices por triângulo + cor por vértice)."""
        with self._lock:
            lim = max(100, min(self.max_faces, int(max_faces or 12_000)))
            faces = self._faces[:lim]
            if not faces:
                return {"vertices": [], "colors": [], "faces": [], "face_count": 0, "rev": self.rev, "source": "dense_depth"}
            # só os vértices usados pelas faces retornadas
            remap: dict[int, int] = {}
            verts: list[list[float]] = []
            cols: list[list[int]] = []
            out_faces: list[list[int]] = []
            for f in faces:
                nf = []
                for idx in f:
                    ni = remap.get(idx)
                    if ni is None:
                        ni = len(verts)
                        remap[idx] = ni
                        verts.append(self._vertices[idx])
                        cols.append(self._colors[idx])
                    nf.append(ni)
                out_faces.append(nf)
            return {"vertices": verts, "colors": cols, "faces": out_faces,
                    "face_count": len(out_faces), "rev": self.rev, "source": "dense_depth"}
