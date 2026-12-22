import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e88_gcs.pair_depth import (
    calibrate_mono_scale,
    disparity_to_points,
    estimate_baseline,
    image_motion_check,
    warp_second_to_first,
)


def _pose(e=0.0, n=0.0, alt=2.0, yaw=0.0, pitch=0.0, roll=0.0):
    return {"east_m": e, "north_m": n, "alt_m": alt, "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll}


def test_estimate_baseline_right_move_fuses_ekf_and_cmd():
    b = estimate_baseline(_pose(), _pose(e=0.12), 0.12, 70.0, 640, 480)
    assert b["valid"] is True
    assert b["direction"] == 1
    assert abs(b["baseline_m"] - 0.12) < 0.01
    assert abs(b["t_cam"][0] - 0.12) < 0.01
    assert b["source"] == "ekf_flow+cmd"
    assert b["sigma_m"] > 0


def test_estimate_baseline_respects_yaw_right_axis():
    # yaw=90° (frente=L): "direita" da câmera é o sul (-north)
    b = estimate_baseline(_pose(yaw=90.0), _pose(n=-0.15, yaw=90.0), 0.15, 70.0, 640, 480)
    assert b["valid"] is True
    assert abs(b["t_cam"][0] - 0.15) < 0.01
    assert b["direction"] == 1


def test_estimate_baseline_rejects_rotation_and_small_baseline():
    r = estimate_baseline(_pose(), _pose(e=0.12, yaw=40.0), 0.12, 70.0, 640, 480)
    assert r["valid"] is False and "rotacao" in (r["reason"] or "")
    r2 = estimate_baseline(_pose(), _pose(), 0.0, 70.0, 640, 480)
    assert r2["valid"] is False
    # sem movimento medido, usa o comando como prior com incerteza maior
    r3 = estimate_baseline(_pose(), _pose(), 0.12, 70.0, 640, 480)
    assert r3["valid"] is True and r3["source"] == "cmd_only" and r3["sigma_m"] >= 0.02


def test_warp_second_to_first_identity_when_same_pose():
    img = np.zeros((40, 60, 3), np.uint8)
    img[10:20, 15:30] = (255, 120, 0)
    w, info = warp_second_to_first(img, _pose(), _pose(), 70.0)
    assert info["rot_deg"] < 1e-6
    assert np.array_equal(w, img)


def test_image_motion_check_detects_horizontal_parallax():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    img1 = np.ascontiguousarray(base)
    img2 = np.ascontiguousarray(np.roll(base, -8, axis=1))  # objeto anda 8 px p/ esquerda na imagem 2
    out = image_motion_check(img1, img2)
    assert out["validated"] is True
    assert out["ok"] is True
    assert out["dx_median"] > 4.0


def test_disparity_to_points_metric_depth():
    disp = np.full((48, 64), 20.0, np.float32)
    res = {"disparity": disp, "width": 64, "height": 48, "matcher": "test"}
    img = np.zeros((48, 64, 3), np.uint8)
    pts, meta = disparity_to_points(res, img, _pose(alt=0.0), baseline_m=0.12, fov_deg=90.0,
                                    step_px=4, min_depth_m=0.05, max_depth_m=10.0)
    assert len(pts) > 50
    # fx = 32 px (64 px, FOV 90): z = 32*0.12/20 = 0.192 m -> frente = +north
    expect_z = 32.0 * 0.12 / 20.0
    assert abs(meta["depth_median_m"] - expect_z) < 0.01
    ys = [p["y"] for p in pts]
    assert abs(float(np.median(ys)) - expect_z) < 0.02


def test_calibrate_mono_scale_recovers_scale_from_pair():
    h, w = 48, 64
    fx = 32.0  # w=64, FOV 90
    b = 0.12
    xs = np.arange(w, dtype=np.float32)
    z_true = 1.5 + (xs / (w - 1)) * 2.5  # 1.5..4.0 m variando com u (constante em v)
    z_map = np.tile(z_true, (h, 1))
    disp_stereo = fx * b / z_map
    S_TRUE = 5.0
    disp_mono = S_TRUE / z_map
    res = {"disparity": disp_stereo.astype(np.float32), "width": w, "height": h, "matcher": "test"}
    cal = calibrate_mono_scale(disp_mono.astype(np.float32), res, b, _pose(alt=0.0), 90.0,
                               min_depth_m=0.2, max_depth_m=20.0, step_px=4)
    assert cal["valid"] is True
    assert abs(cal["scale"] - S_TRUE) / S_TRUE < 0.02
    assert cal["samples"] >= 12
