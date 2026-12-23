import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e88_gcs.capture_model import (
    CaptureModelConfig,
    CaptureModelPipeline,
    FrameRecord,
    apply_anchor_correction,
    compute_anchor_correction,
    frame_sharpness,
    select_keyframes,
)
from e88_gcs.depth_sources import camera_pose


def _pose(e=0.0, n=0.0, alt=2.0, yaw=0.0):
    return {"east_m": e, "north_m": n, "alt_m": alt, "yaw_deg": yaw, "pitch_deg": 0.0, "roll_deg": 0.0}


def _sharp(seed=3, h=240, w=320):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _blurred():
    return cv2.GaussianBlur(_sharp(), (31, 31), 0)


def _fr(seq, ts, pose, img):
    return FrameRecord(seq=seq, ts=ts, pose=pose, image=img, sharpness=frame_sharpness(img))


def test_sharpness_rejects_blur():
    assert frame_sharpness(_sharp()) > frame_sharpness(_blurred()) * 5
    assert frame_sharpness(_blurred()) < 30.0


def test_selection_drops_blur_stationary_and_duplicates():
    img = _sharp()
    frames = [
        _fr(0, 0.0, _pose(e=0.0), img),
        _fr(1, 1.0, _pose(e=0.0), _blurred()),
        _fr(2, 2.0, _pose(e=0.01), img.copy()),
        _fr(3, 3.0, _pose(e=0.30), _sharp(seed=9)),
        _fr(4, 4.0, _pose(e=0.32, yaw=30.0), _sharp(seed=11)),
    ]
    sel, rej = select_keyframes(frames, CaptureModelConfig())
    assert [f.seq for f in sel] == [0, 3, 4]
    assert rej["borrados"] == 1
    assert rej["duplicados_similares"] + rej["parados"] == 1


def _project(cam, P):
    xc = cam["Rcw"] @ (P - cam["C"])
    K = cam["K"]
    return np.array([K["fx"] * xc[0] / xc[2] + K["cx"], K["fy"] * xc[1] / xc[2] + K["cy"]])


def _synthetic_anchor_scene(scale_err=0.8, offset=(0.0, 0.0, 0.0)):
    """Pontos verdadeiros projetados nas 2 cameras; mono atual com erro de escala ao longo do raio + offset."""
    w, h, fov = 320, 240, 70.0
    p_prev, p_cur = _pose(e=0.0), _pose(e=0.25)
    cam_prev = camera_pose(p_prev, w, h, fov)
    cam_cur = camera_pose(p_cur, w, h, fov)
    rng = np.random.default_rng(5)
    P_true = np.stack([rng.uniform(-2, 2, 40), rng.uniform(2.5, 4.5, 40), rng.uniform(0.5, 3.0, 40)], axis=1)
    ma = np.array([_project(cam_prev, P) for P in P_true])
    mb = np.array([_project(cam_cur, P) for P in P_true])
    xyz_prev = P_true.copy()
    xyz_cur = np.array([cam_cur["C"] + (P - cam_cur["C"]) * scale_err + np.asarray(offset) for P in P_true])
    return ma, mb, p_prev, p_cur, xyz_prev, ma.copy(), xyz_cur, mb.copy(), w, h


def test_anchor_correction_recovers_scale_and_translation():
    cfg = CaptureModelConfig()
    # caso puro: erro so de escala ao longo do raio -> razao exata e erro ~0 apos corrigir
    ma, mb, p_prev, p_cur, xyz_prev, uv_prev, xyz_cur, uv_cur, w, h = _synthetic_anchor_scene(scale_err=0.8)
    corr = compute_anchor_correction(ma, mb, p_prev, p_cur, xyz_prev, uv_prev, xyz_cur, uv_cur, 70.0, w, h, cfg)
    assert corr["applied"] is True, corr
    assert abs(corr["scale_ratio"] - 1.25) < 0.03
    xyz_corr, pose_corr = apply_anchor_correction(xyz_cur, p_cur, corr, 70.0, w, h)
    assert np.median(np.linalg.norm(xyz_corr - xyz_prev, axis=1)) < 0.02
    assert abs(pose_corr["east_m"] - (p_cur["east_m"] + corr["translate_m"][0])) < 1e-3
    # com offset lateral: escala continua ~1.25 e o erro cai muito vs mono cru (translacao ponderada 0.7)
    ma, mb, p_prev, p_cur, xyz_prev, uv_prev, xyz_cur, uv_cur, w, h = _synthetic_anchor_scene(
        scale_err=0.8, offset=(0.24, 0.0, 0.08))
    corr = compute_anchor_correction(ma, mb, p_prev, p_cur, xyz_prev, uv_prev, xyz_cur, uv_cur, 70.0, w, h, cfg)
    assert corr["applied"] is True, corr
    assert abs(corr["scale_ratio"] - 1.25) < 0.03
    xyz_corr, _ = apply_anchor_correction(xyz_cur, p_cur, corr, 70.0, w, h)
    err_raw = float(np.median(np.linalg.norm(xyz_cur - xyz_prev, axis=1)))
    err = float(np.median(np.linalg.norm(xyz_corr - xyz_prev, axis=1)))
    assert err < err_raw * 0.4


def test_anchor_correction_rejects_no_baseline_and_few_matches():
    ma, mb, p_prev, _p, xyz_prev, uv_prev, xyz_cur, uv_cur, w, h = _synthetic_anchor_scene()
    cfg = CaptureModelConfig()
    corr = compute_anchor_correction(ma, mb, p_prev, p_prev, xyz_prev, uv_prev, xyz_cur, uv_cur, 70.0, w, h, cfg)
    assert corr["applied"] is False and "baseline" in corr["reason"]
    corr2 = compute_anchor_correction(ma[:5], mb[:5], p_prev, _pose(e=0.25), xyz_prev, uv_prev,
                                      xyz_cur, uv_cur, 70.0, w, h, cfg)
    assert corr2["applied"] is False and "poucos_matches" in corr2["reason"]


def _mono_plane_points(img, pose, scale_err=0.85):
    """Falso monocular: grade de pontos num plano a ~3 m, com erro de escala ao longo do raio."""
    h, w = img.shape[:2]
    cam = camera_pose(pose, w, h, 70.0)
    K, Rcw, C = cam["K"], cam["Rcw"], cam["C"]
    pts = []
    for v in range(20, h, 16):
        for u in range(20, w, 16):
            z = 3.0
            xc = np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z])
            P = C + Rcw.T @ (xc * scale_err)
            b, g, r = img[v, u]
            pts.append({"x": float(P[0]), "y": float(P[1]), "z": float(P[2]),
                        "r": int(r), "g": int(g), "b": int(b), "u": int(u), "v": int(v)})
    return pts, {"model_scale": 5.0, "calibration": "fake"}


def _shifted_texture(dx, seed=7, h=240, w=320):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w + 80, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    return base[:, 40 + dx:40 + dx + w].copy()


def test_pipeline_mono_anchored_end_to_end():
    ingested = []

    def fake_ingest(img, pose, pts, meta):
        ingested.append((dict(pose), [dict(p) for p in pts]))
        return {"cloud_added": len(pts) // 10, "dense_mesh": {"faces_added": 4}, "anchors_fixed": []}

    pipe = CaptureModelPipeline(_mono_plane_points, fake_ingest, fov_deg=70.0)
    pipe.start_recording()
    t = 1000.0
    for k, (e, dx) in enumerate([(0.0, 0), (0.25, 12), (0.5, 24)]):
        assert pipe.collect(_shifted_texture(dx), _pose(e=e), t + k, now=t + k)
    pipe.stop_recording()
    rep = pipe.process()
    assert rep["mode"] == "monocular_ancorado"
    assert rep["keyframes"] == 3
    assert len(rep["route_estimated"]) == 3
    assert len(ingested) == 3
    # frames 2.. devem vir com alguma tentativa de ancoragem registrada (aplicada ou motivo claro)
    for item in rep["items"][1:]:
        a = item["anchor"]
        assert a["applied"] is True or a["reason"], a
    # ingestao nunca recebe os pontos monoculares crus identicos ao mono puro no frame ancorado
    raw, _ = _mono_plane_points(_shifted_texture(12), _pose(e=0.25))
    got = ingested[1][1]
    same = all(abs(g["x"] - r["x"]) < 1e-6 and abs(g["y"] - r["y"]) < 1e-6 for g, r in zip(got, raw))
    assert not same or rep["items"][1]["anchor"]["applied"] is False
    assert rep["totals"]["cloud_added"] > 0


def test_recorder_rate_limit_and_cap():
    pipe = CaptureModelPipeline(lambda img, p: ([], {}), lambda *a, **k: {})
    pipe.cfg.record_max_fps = 3.0
    pipe.cfg.max_frames = 2
    pipe.start_recording()
    img = _sharp()
    assert pipe.collect(img, _pose(), 1.0, now=10.0) is True
    assert pipe.collect(img, _pose(), 1.0, now=11.0) is False
    assert pipe.collect(img, _pose(), 2.0, now=10.1) is False
    assert pipe.collect(img, _pose(), 2.0, now=11.0) is True
    assert pipe.collect(img, _pose(), 3.0, now=12.0) is False
    assert len(pipe.frames) == 2
