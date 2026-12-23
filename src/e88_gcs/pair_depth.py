"""Captura em par (pseudo-estéreo) com baseline estimada pelo EKF/Kalman + fluxo óptico.

Protocolo de mapeamento por passo:
    captura 1 -> desloca para a direita (alguns cm) -> captura 2 -> processa o par -> gira o passo.

NÃO existe câmera estéreo nem baseline declarada: a baseline vetorial vem da diferença de pose
do EKF (acc/giro + fluxo óptico + barômetro + bússola fundidos no Kalman), fundida com o
deslocamento comandado (prior) e validada por imagem (ORB/consistência de paralaxe) com
incerteza (sigma_m) propagada para a profundidade.

- Fonte binocular: a disparidade do par (nrs-edge ONNX compacto ou SGBM fallback) -> z = fx*b/d.
- Fonte monocular (principal): o modelo image-to-depth (DA V2 Small) continua gerando o mapa
  denso, mas a escala métrica vem da baseline/disparidade do par (substitui a calibração pelo piso).
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .depth_sources import camera_pose

NRS_W, NRS_H = 640, 480


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


def default_pair_model_path() -> Path:
    env = os.environ.get("E88_PAIR_MODEL", "").strip()
    if env:
        return Path(env)
    return _models_dir() / "nrs-edge_w640h480_fp32.onnx"


def _rot_angle_deg(R: np.ndarray) -> float:
    try:
        c = (float(np.trace(R)) - 1.0) / 2.0
        c = max(-1.0, min(1.0, c))
        return math.degrees(math.acos(c))
    except Exception:
        return 180.0


def estimate_baseline(pose1: dict, pose2: dict, b_cmd_m: float, fov_deg: float, w: int, h: int,
                      min_baseline_m: float = 0.015, max_rotation_deg: float = 8.0,
                      cmd_weight: float = 0.30, cam_pitch_deg: float = 0.0,
                      cam_roll_deg: float = 0.0, cam_yaw_deg: float = 0.0) -> dict:
    """Baseline vetorial entre as duas capturas (frame da câmera 1) com incerteza.

    Retorna dict com:
      valid, baseline_m (fundida), baseline_measured_m (EKF+fluxo), baseline_cmd_m, sigma_m,
      t_cam [bx, by, bz] (metros, frame câmera 1: x=direita, y=baixo, z=frente),
      rot_deg, source, reason, direction (+1/-1).
    """
    out = {"valid": False, "reason": None, "baseline_m": 0.0, "baseline_measured_m": 0.0,
           "baseline_cmd_m": round(max(0.0, float(b_cmd_m or 0.0)), 4), "sigma_m": 0.0,
           "t_cam": [0.0, 0.0, 0.0], "rot_deg": 0.0, "source": "none", "direction": 1}
    try:
        cam1 = camera_pose(pose1, w, h, fov_deg, cam_pitch_deg=cam_pitch_deg,
                           cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
        cam2 = camera_pose(pose2, w, h, fov_deg, cam_pitch_deg=cam_pitch_deg,
                           cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
    except Exception as exc:
        out["reason"] = f"pose_invalida: {type(exc).__name__}"
        return out
    C1, C2 = cam1["C"], cam2["C"]
    R1, R2 = cam1["Rcw"], cam2["Rcw"]
    dp_world = C2 - C1
    t_cam = R1 @ dp_world                       # translação no referencial da câmera 1
    R_rel = R2 @ R1.T                           # rotação relativa câmera1 -> câmera2
    rot_deg = _rot_angle_deg(R_rel)
    bx, by, bz = float(t_cam[0]), float(t_cam[1]), float(t_cam[2])
    out["t_cam"] = [round(bx, 4), round(by, 4), round(bz, 4)]
    out["rot_deg"] = round(rot_deg, 2)
    out["direction"] = -1 if bx < 0 else 1
    b_meas = abs(bx)
    out["baseline_measured_m"] = round(b_meas, 4)
    cmd = max(0.0, float(b_cmd_m or 0.0))

    rot_ok = rot_deg <= max(1.0, float(max_rotation_deg))
    min_b = max(0.003, float(min_baseline_m))
    # componentes fora do eixo horizontal (vertical/câmera frente) devem ser pequenos
    lateral_ok = (abs(by) <= max(0.025, 0.35 * b_meas)) and (abs(bz) <= max(0.03, 0.35 * b_meas))
    measured_ok = (b_meas >= min_b) and lateral_ok

    if not rot_ok:
        out["reason"] = f"rotacao_entre_capturas_alta ({rot_deg:.1f} deg > {max_rotation_deg} deg)"
        out["source"] = "rejected_rotation"
        return out

    if measured_ok and cmd > 0:
        ratio = b_meas / cmd
        if 0.40 <= ratio <= 1.80:
            b_fused = (1.0 - cmd_weight) * b_meas + cmd_weight * cmd
            sigma = max(0.005, 0.10 * b_fused + 0.02 * cmd)
            source = "ekf_flow+cmd"
        else:
            # EKF divergiu muito do comando: não descarta, mas mistura 50/50 com incerteza maior.
            b_fused = 0.5 * b_meas + 0.5 * cmd
            sigma = max(0.012, 0.25 * b_fused)
            source = "ekf_cmd_divergente"
    elif measured_ok:
        b_fused = b_meas
        sigma = max(0.006, 0.12 * b_fused)
        source = "ekf_flow"
    elif cmd > 0:
        b_fused = cmd
        sigma = max(0.010, 0.25 * cmd)
        source = "cmd_only"
    else:
        out["reason"] = f"sem_baseline (medida {b_meas:.3f} m < {min_b:.3f} m e sem comando)"
        return out

    if b_fused < min_b:
        out["reason"] = f"baseline_insuficiente ({b_fused:.3f} m < {min_b:.3f} m)"
        return out
    out.update({"valid": True, "reason": None, "baseline_m": round(b_fused, 4),
                "sigma_m": round(sigma, 4), "source": source})
    return out


def warp_second_to_first(img2_bgr: np.ndarray, pose1: dict, pose2: dict, fov_deg: float,
                         cam_pitch_deg: float = 0.0, cam_roll_deg: float = 0.0,
                         cam_yaw_deg: float = 0.0) -> tuple[np.ndarray, dict]:
    """Compensa a rotação relativa entre as capturas: alinha a imagem 2 à orientação da 1.

    H (pixel1 -> pixel2) = K · R21 · K⁻¹; warpPerspective com WARP_INVERSE_MAP faz dst(p1)=src(H·p1).
    """
    h, w = img2_bgr.shape[:2]
    cam1 = camera_pose(pose1, w, h, fov_deg, cam_pitch_deg=cam_pitch_deg,
                       cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
    cam2 = camera_pose(pose2, w, h, fov_deg, cam_pitch_deg=cam_pitch_deg,
                       cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
    K = np.array([[cam1["K"]["fx"], 0.0, cam1["K"]["cx"]],
                  [0.0, cam1["K"]["fy"], cam1["K"]["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    R21 = cam2["Rcw"] @ cam1["Rcw"].T
    H12 = K @ R21 @ np.linalg.inv(K)
    H12 = H12 / H12[2, 2] if abs(H12[2, 2]) > 1e-12 else H12
    warped = cv2.warpPerspective(img2_bgr, H12, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return warped, {"rot_deg": round(_rot_angle_deg(R21), 2), "H": [[round(float(v), 6) for v in row] for row in H12]}


def image_motion_check(img1_bgr: np.ndarray, img2_aligned_bgr: np.ndarray, min_matches: int = 12) -> dict:
    """Valida o par por ORB: movimento horizontal esperado (direita) e desalinhamento vertical baixo."""
    out = {"matches": 0, "dx_median": 0.0, "dy_median": 0.0, "validated": False, "ok": True}
    try:
        h, w = img1_bgr.shape[:2]
        scale = min(1.0, 960.0 / max(w, h))
        if scale < 0.999:
            a = cv2.resize(img1_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            b = cv2.resize(img2_aligned_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            a, b = img1_bgr, img2_aligned_bgr
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=700)
        ka, da = orb.detectAndCompute(ga, None)
        kb, db = orb.detectAndCompute(gb, None)
        if da is None or db is None or len(ka) < min_matches or len(kb) < min_matches:
            out["reason"] = "poucos_recursos_para_validar"
            return out
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(da, db), key=lambda m: m.distance)[:200]
        if len(matches) < min_matches:
            out["reason"] = "poucos_matches"
            return out
        dxs, dys = [], []
        for m in matches:
            p1 = ka[m.queryIdx].pt
            p2 = kb[m.trainIdx].pt
            dxs.append(p1[0] - p2[0])   # imagem 2 deslocou para a direita => objeto anda para a esquerda (dx>0)
            dys.append(p1[1] - p2[1])
        dx = float(np.median(dxs))
        dy = float(np.median(dys))
        out.update({"matches": len(matches), "dx_median": round(dx, 2), "dy_median": round(dy, 2), "validated": True})
        # Com paralaxe horizontal válida: dx > 0.3 px e vertical pequeno em relação ao horizontal.
        out["ok"] = bool(dx > 0.3 and abs(dy) <= max(2.0, 0.35 * abs(dx)))
        if not out["ok"]:
            out["reason"] = f"movimento_inconsistente (dx={dx:.1f}px dy={dy:.1f}px)"
    except Exception as exc:
        out["reason"] = f"erro: {type(exc).__name__}"
    return out


class PairStereoMatcher:
    """Disparidade do par pseudo-estéreo: nrs-edge ONNX (LiteAnyStereo v2-S, 24 MB, Apache-2.0)
    como padrão equilibrado precisão/tempo; SGBM como fallback rápido/ausente modelo."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else default_pair_model_path()
        self._sess = None
        self._names: list[str] = []
        self._lock = threading.RLock()
        self.last_error: str | None = None
        self.last_result: dict | None = None
        self._threads = int(os.environ.get("E88_PAIR_THREADS", "2") or 2)

    def model_present(self) -> bool:
        try:
            return self.model_path.is_file() and self.model_path.stat().st_size > 1_000_000
        except Exception:
            return False

    def status(self) -> dict:
        return {"matcher_model": str(self.model_path), "matcher_model_present": self.model_present(),
                "matcher_model_mb": round(self.model_path.stat().st_size / 1e6, 1) if self.model_present() else 0.0,
                "last_error": self.last_error, "last_result": self.last_result}

    def _ensure(self) -> bool:
        if self._sess is not None:
            return True
        if not self.model_present():
            self.last_error = f"modelo nrs-edge ausente: {self.model_path}"
            return False
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(8, self._threads))
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self._names = [i.name for i in self._sess.get_inputs()[:2]]
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._sess = None
            return False

    def disparity(self, img1_bgr: np.ndarray, img2_bgr: np.ndarray, matcher: str = "auto",
                  max_disparity: int = 192) -> dict:
        matcher = str(matcher or "auto").lower()
        if matcher in ("auto", "nrs", "nrs_edge", "nrs-edge"):
            if self.model_present() and self._ensure():
                try:
                    return self._nrs_edge(img1_bgr, img2_bgr)
                except Exception as exc:
                    self.last_error = f"nrs-edge: {type(exc).__name__}: {exc}"
            if matcher != "auto":
                # usuário pediu nrs-edge e falhou -> deixa claro e cai no SGBM (se auto) ou retorna sgbm com flag
                res = self._sgbm(img1_bgr, img2_bgr, max_disparity)
                res["fallback"] = True
                res["fallback_reason"] = self.last_error
                return res
        return self._sgbm(img1_bgr, img2_bgr, max_disparity)

    def _nrs_edge(self, img1_bgr: np.ndarray, img2_bgr: np.ndarray) -> dict:
        with self._lock:
            l = cv2.resize(img1_bgr, (NRS_W, NRS_H), interpolation=cv2.INTER_AREA)
            r = cv2.resize(img2_bgr, (NRS_W, NRS_H), interpolation=cv2.INTER_AREA)
            lf = np.transpose(cv2.cvtColor(l, cv2.COLOR_BGR2RGB).astype(np.float32), (2, 0, 1))[None]
            rf = np.transpose(cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32), (2, 0, 1))[None]
            t0 = time.perf_counter()
            out = self._sess.run(None, {self._names[0]: lf, self._names[1]: rf})[0]
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            disp = np.squeeze(out).astype(np.float32)
            if disp.shape != (NRS_H, NRS_W):
                disp = cv2.resize(disp, (NRS_W, NRS_H), interpolation=cv2.INTER_LINEAR)
            res = {"disparity": disp, "width": NRS_W, "height": NRS_H, "matcher": "nrs_edge", "ms": ms}
            self.last_result = {k: v for k, v in res.items() if k != "disparity"}
            return res

    def _sgbm(self, img1_bgr: np.ndarray, img2_bgr: np.ndarray, max_disparity: int = 192) -> dict:
        h0, w0 = img1_bgr.shape[:2]
        w, h = w0, h0
        a, b = img1_bgr, img2_bgr
        scale = 1.0
        if w > 960:
            scale = 960.0 / w
            w, h = 960, max(64, int(round(h * scale)))
            a = cv2.resize(img1_bgr, (w, h), interpolation=cv2.INTER_AREA)
            b = cv2.resize(img2_bgr, (w, h), interpolation=cv2.INTER_AREA)
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        max_nd = max(16, ((w // 2) // 16) * 16)
        nd = max(16, min(256, max_nd, (max(16, int(max_disparity)) // 16) * 16))
        t0 = time.perf_counter()
        sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=5, P1=8 * 25, P2=32 * 25,
                                     uniquenessRatio=12, speckleWindowSize=120, speckleRange=2,
                                     disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        disp = sgbm.compute(ga, gb).astype(np.float32) / 16.0
        disp[disp < 0.5] = 0.0
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        res = {"disparity": disp, "width": w, "height": h, "matcher": "sgbm", "ms": ms, "scale": round(scale, 4)}
        self.last_result = {k: v for k, v in res.items() if k != "disparity"}
        return res


def disparity_to_points(disp_result: dict, img1_bgr: np.ndarray, pose1: dict, baseline_m: float,
                        fov_deg: float, step_px: int = 10, min_depth_m: float = 0.4, max_depth_m: float = 25.0,
                        min_disp: float = 0.5, max_points: int = 30_000,
                        cam_pitch_deg: float = 0.0, cam_roll_deg: float = 0.0,
                        cam_yaw_deg: float = 0.0) -> tuple[list[dict], dict]:
    """Backproject da disparidade do par: z = fx · b / d -> pontos ENU coloridos com (u,v) na imagem 1."""
    disp = disp_result["disparity"]
    mh, mw = disp.shape[:2]
    cam = camera_pose(pose1, mw, mh, fov_deg, cam_pitch_deg=cam_pitch_deg,
                      cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
    K, Rcw, C = cam["K"], cam["Rcw"], cam["C"]
    fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    h_orig, w_orig = img1_bgr.shape[:2]
    sx, sy = w_orig / float(mw), h_orig / float(mh)
    step = max(2, int(step_px or 10))
    pts: list[dict] = []
    valid_disp = 0
    seen = 0
    depths: list[float] = []
    for v in range(step // 2, mh, step):
        for u in range(step // 2, mw, step):
            d = float(disp[v, u])
            if not (math.isfinite(d) and d > min_disp):
                continue
            valid_disp += 1
            z = fx * float(baseline_m) / d
            if z < min_depth_m or z > max_depth_m:
                continue
            xc = (u - cx) * z / fx
            yc = (v - cy) * z / fy
            P = C + Rcw.T @ np.array([xc, yc, z], dtype=np.float64)
            if not np.all(np.isfinite(P)):
                continue
            if abs(P[0]) > 80.0 or abs(P[1]) > 80.0 or P[2] < -1.5 or P[2] > 60.0:
                continue
            uo = min(w_orig - 1, max(0, int(round((u + 0.5) * sx))))
            vo = min(h_orig - 1, max(0, int(round((v + 0.5) * sy))))
            b, g, r = img1_bgr[vo, uo]
            pts.append({"x": round(float(P[0]), 3), "y": round(float(P[1]), 3), "z": round(float(P[2]), 3),
                        "r": int(r), "g": int(g), "b": int(b), "u": uo, "v": vo,
                        "gu": int(u), "gv": int(v)})
            depths.append(z)
            if len(pts) >= max_points:
                break
        if len(pts) >= max_points:
            break
    total_sampled = max(1, len(range(step // 2, mh, step)) * len(range(step // 2, mw, step)))
    meta = {"matcher": disp_result.get("matcher"), "matcher_ms": disp_result.get("ms"),
            "disparity_shape": [mw, mh], "disparity_valid_pct": round(valid_disp / total_sampled * 100.0, 1),
            "points": len(pts),
            "depth_median_m": round(float(np.median(depths)), 2) if depths else None,
            "baseline_m": round(float(baseline_m), 4), "fx": round(float(fx), 2), "fov_deg": fov_deg}
    return pts, meta


def calibrate_mono_scale(disp_mono: np.ndarray, disp_result: dict, baseline_m: float, pose1: dict,
                         fov_deg: float, min_depth_m: float = 0.4, max_depth_m: float = 25.0,
                         step_px: int = 8, min_disp: float = 0.5, min_samples: int = 12,
                         cam_pitch_deg: float = 0.0, cam_roll_deg: float = 0.0,
                         cam_yaw_deg: float = 0.0) -> dict:
    """Escala métrica do modelo monocular ancorada pela baseline/disparidade do par.

    A profundidade estéreo z_st = fx·b/d do par é comparada com o disp_mono nos mesmos pixels.
    O modelo relativo tende a ser afim em inverse-depth:
        depth_mono = 1 / (a·disp_mono + c)
    (z = scale/disp é o caso particular c=0). Ajustamos a e c de forma robusta (mínimos quadrados
    com corte de outliers) e devolvemos scale=1/a e offset=c, de modo que:
        z = scale / (disp + offset·scale).
    Substitui a calibração pelo piso (nenhuma suposição de plano do solo).
    """
    out = {"valid": False, "reason": None, "scale": None, "offset": 0.0, "samples": 0, "dispersion": None}
    try:
        h_orig, w_orig = disp_mono.shape[:2]
        disp = disp_result["disparity"]
        mh, mw = disp.shape[:2]
        cam = camera_pose(pose1, mw, mh, fov_deg, cam_pitch_deg=cam_pitch_deg,
                          cam_roll_deg=cam_roll_deg, cam_yaw_deg=cam_yaw_deg)
        fx = cam["K"]["fx"]
        step = max(2, int(step_px or 8))
        sx, sy = w_orig / float(mw), h_orig / float(mh)
        pairs: list[tuple[float, float]] = []
        for v in range(step // 2, mh, step):
            for u in range(step // 2, mw, step):
                d = float(disp[v, u])
                if not (math.isfinite(d) and d > min_disp):
                    continue
                z_st = fx * float(baseline_m) / d
                if z_st < min_depth_m or z_st > max_depth_m:
                    continue
                uo = min(w_orig - 1, max(0, int(round((u + 0.5) * sx))))
                vo = min(h_orig - 1, max(0, int(round((v + 0.5) * sy))))
                dm = float(disp_mono[vo, uo])
                if not (math.isfinite(dm) and dm > 1e-6):
                    continue
                pairs.append((dm, z_st))
        if len(pairs) < min_samples:
            out["reason"] = f"poucos_pixels_validos ({len(pairs)} < {min_samples})"
            out["samples"] = len(pairs)
            return out
        arr = np.asarray(pairs, dtype=np.float64)
        dm_v = arr[:, 0]
        z_v = arr[:, 1]
        # 1) estimativa robusta inicial por razão (scale = z * disp) só p/ baseline de dispersão
        ratios = z_v * dm_v
        med_r = float(np.median(ratios))
        mad_r = float(np.median(np.abs(ratios - med_r)))
        kept = ratios[np.abs(ratios - med_r) <= max(3.0 * 1.4826 * mad_r, 0.25 * med_r)]
        if len(kept) < min_samples:
            kept = ratios
        scale_ratio = float(np.median(kept))
        disp_rel = float(np.median(np.abs(kept - scale_ratio)) / max(scale_ratio, 1e-9))
        # 2) ajuste afim em inverse-depth: 1/z = a · disp + c (com 3 passadas de corte de outliers)
        X = np.stack([dm_v, np.ones_like(dm_v)], axis=1)
        y = 1.0 / np.maximum(z_v, 1e-6)
        coef = np.array([1.0 / max(scale_ratio, 1e-9), 0.0], dtype=np.float64)
        for _ in range(3):
            try:
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            except Exception:
                break
            if not (math.isfinite(float(coef[0])) and math.isfinite(float(coef[1]))):
                coef = np.array([1.0 / max(scale_ratio, 1e-9), 0.0])
                break
            a_tmp = float(coef[0]); c_tmp = float(coef[1])
            if a_tmp <= 1e-9:
                coef = np.array([1.0 / max(scale_ratio, 1e-9), 0.0])
                break
            pred_z = 1.0 / np.maximum(a_tmp * dm_v + c_tmp, 1e-6)
            errv = np.abs(pred_z - z_v)
            thr = float(np.percentile(errv, 80))
            mask = errv <= max(thr, 1e-4)
            if int(mask.sum()) < min_samples:
                break
            X_k, y_k = X[mask], y[mask]
            X, y = X_k, y_k
            dm_v, z_v = dm_v[mask], z_v[mask]
        a = float(coef[0]); c = float(coef[1])
        if (not math.isfinite(a)) or a <= 1e-9:
            a = 1.0 / max(scale_ratio, 1e-9); c = 0.0
        scale = 1.0 / a
        # validação de ordem de grandeza da profundidade no mapa monocular
        dpos = disp_mono[np.isfinite(disp_mono) & (disp_mono > 1e-6)]
        if len(dpos):
            z_all = 1.0 / np.maximum(a * dpos + c, 1e-6)
            z_all = z_all[np.isfinite(z_all) & (z_all > 0)]
            med_depth = float(np.median(z_all)) if len(z_all) else 0.0
        else:
            med_depth = 0.0
        out.update({"scale": round(scale, 5), "offset": round(c, 6), "samples": int(len(ratios)),
                    "inliers": int(len(X)), "dispersion": round(disp_rel, 4),
                    "mono_depth_median_m": round(med_depth, 2)})
        if not (min_depth_m * 0.5 <= med_depth <= max_depth_m * 3.0):
            out["reason"] = f"escala_fora_do_intervalo (mediana {med_depth:.2f} m)"
            return out
        if disp_rel > 0.9:
            out["reason"] = f"dispersao_alta ({disp_rel:.2f})"
            return out
        out["valid"] = True
        return out
    except Exception as exc:
        out["reason"] = f"erro: {type(exc).__name__}: {exc}"
        return out
