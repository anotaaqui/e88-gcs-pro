"""Angulo da camera (mount) afeta projecao no chao e estimativas; deve compor com a atitude."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e88_gcs.depth_sources import DepthPipeline, camera_pose  # noqa: E402


def test_mount_pitch_compoe_com_atitude_do_corpo():
    pose0 = {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "east_m": 0.0, "north_m": 0.0, "alt_m": 2.0}
    pose_p = {**pose0, "pitch_deg": 12.0}
    a = camera_pose(pose0, 1280, 720, 70.0, cam_pitch_deg=12.0)
    b = camera_pose(pose_p, 1280, 720, 70.0)
    assert np.allclose(a["Rcw"], b["Rcw"], atol=1e-9)


def test_camera_pitch_muda_muito_raio_no_chao():
    w, h, fov, alt = 1280, 720, 70.0, 2.0
    # pixel perto do pe da imagem (mesmo usado p/ calibrar escala pelo piso)
    u, v = w * 0.5, h * 0.98

    def ground_dist(cam_pitch):
        pose = {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "east_m": 0.0, "north_m": 0.0, "alt_m": alt}
        cam = camera_pose(pose, w, h, fov, cam_pitch_deg=cam_pitch)
        K = cam["K"]
        ray = cam["Rcw"].T @ np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])
        t = -alt / ray[2]
        P = cam["C"] + ray * t
        return math.hypot(P[0], P[1])

    d0 = ground_dist(0.0)
    d_baixo = ground_dist(-15.0)   # camera inclinada para baixo
    d_cima = ground_dist(15.0)     # camera inclinada para cima
    assert d_baixo < d0 * 0.7       # bem mais perto (erro grosseiro se ignorar)
    assert d_cima > d0 * 1.5        # bem mais longe
    # diferenca relativa de 10 graus ja e grande
    assert abs(ground_dist(-10.0) - d0) / d0 > 0.25


def test_depth_pipeline_aplica_angulo_configurado():
    dp = DepthPipeline()
    dp.configure({"camera_pitch_deg": -10.0, "camera_roll_deg": 0.0, "camera_yaw_deg": 0.0})
    pose = {"yaw_deg": 30.0, "pitch_deg": 0.0, "roll_deg": 0.0, "east_m": 0.0, "north_m": 0.0, "alt_m": 2.0}
    a = dp._camera(pose, 1280, 720)
    b = camera_pose(pose, 1280, 720, float(dp.config["fov_deg"]), cam_pitch_deg=-10.0)
    assert np.allclose(a["Rcw"], b["Rcw"], atol=1e-9)
