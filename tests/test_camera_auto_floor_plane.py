"""Angulo da camera: estimativa automatica pelo plano do piso (sem depender do mount)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e88_gcs.depth_sources import DepthPipeline, camera_pose, estimate_floor_plane, intrinsics  # noqa: E402


def _synthetic_ground_disp(w=320, h=240, fov=70.0, alt=2.0, pitch=-18.0, roll=4.0, k=2.5):
    pose = {"yaw_deg": 0.0, "pitch_deg": pitch, "roll_deg": roll, "east_m": 0.0, "north_m": 0.0, "alt_m": alt}
    cam = camera_pose(pose, w, h, fov)
    K = cam["K"]
    Rcw = cam["Rcw"]
    C = cam["C"]
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays_cam = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)], axis=-1)
    rays_world = rays_cam @ Rcw  # (Rcw.T @ ray) para cada pixel
    disp = np.zeros((h, w), dtype=np.float32)
    down = rays_world[..., 2] < -1e-4
    t = np.where(down, -alt / np.where(down, rays_world[..., 2], -1.0), 0.0)
    z_cam = t * rays_cam[..., 2]
    good = down & (t > 0.2) & (t < 40.0) & (z_cam > 0.05)
    disp[good] = (k / z_cam[good]).astype(np.float32)
    return disp


def test_estimativa_automatica_de_piso_recupera_pitch_roll_e_escala():
    w, h, fov, alt, pitch, roll, k = 320, 240, 70.0, 2.0, -18.0, 4.0, 2.5
    disp = _synthetic_ground_disp(w=w, h=h, fov=fov, alt=alt, pitch=pitch, roll=roll, k=k)
    fl = estimate_floor_plane(disp, w, h, fov, alt)
    assert fl is not None
    assert abs(fl["pitch_deg"] - pitch) < 1.5, fl
    assert abs(fl["roll_deg"] - roll) < 1.5, fl
    assert abs(fl["scale"] - k) / k < 0.08, fl


def test_process_model_usa_piso_automatico_e_nao_depende_do_angulo_configurado():
    dp = DepthPipeline()
    w, h, fov, alt, pitch, roll, k = 320, 240, 70.0, 2.0, -18.0, 4.0, 2.5
    disp = _synthetic_ground_disp(w=w, h=h, fov=fov, alt=alt, pitch=pitch, roll=roll, k=k)
    pose = {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "east_m": 0.0, "north_m": 0.0, "alt_m": alt}
    # camera configurada errada (0 graus) nao deve importar: o piso automatico acha -18/4
    ca = dp.auto_floor_calibration(disp, pose, w, h)
    assert ca is not None
    assert abs(ca["pitch_deg"] - pitch) < 1.5 and abs(ca["roll_deg"] - roll) < 1.5
    cam = dp._absolute_camera(pose, w, h, ca["pitch_deg"], ca["roll_deg"])
    # ponto no centro do chao deve projetar em z~0 (mundo) e escala metrica coerente
    P = cam["Rcw"].T @ np.array([0.0, 0.8, 1.0])  # raio para baixo/frente
    z = float(P[2])
    t = -alt / z
    world = cam["C"] + P * t
    assert abs(world[2]) < 1e-6
