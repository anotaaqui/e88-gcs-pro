from pathlib import Path

from e88_gcs.ekf import SensorFusionEKF
from e88_gcs.models import Anchor, LidarPoint2D, RangeMeasurement, Waypoint
from e88_gcs.scenes import SceneManager
from e88_gcs.vehicle_bridge import VehicleController


def test_ekf_yaw_wrap_and_gate() -> None:
    ekf = SensorFusionEKF()
    ekf.predict_imu(0.0, 0.0, 179.0, 0.0, 0.0, 0.0, 5.0, 0.02)
    assert ekf.snapshot()["yaw_deg"] >= 170.0
    assert ekf.update_flow(500.0, 500.0, 0.9).accepted is False


def test_scene_save_load_and_relocalize(tmp_path: Path) -> None:
    ctrl = VehicleController(data_dir=tmp_path)
    anchors = [
        Anchor(id="A1", lat=-22.9068, lon=-43.1729, z=0.0, sigma=0.2),
        Anchor(id="A2", lat=-22.9068, lon=-43.1720, z=0.0, sigma=0.2),
        Anchor(id="A3", lat=-22.9060, lon=-43.1724, z=0.0, sigma=0.2),
    ]
    ctrl.anchors.upsert_many(anchors)
    ctrl.state.ref_lat = -22.9068
    ctrl.state.ref_lon = -43.1729
    ctrl.mapper.ingest_points([LidarPoint2D(x=1.0, y=2.0, z=0.5)])
    ctrl.mission.set_waypoints([Waypoint(lat=-22.9065, lon=-43.1725, alt_m=12.0)])
    ctrl.save_current_scene("hangar_1")

    ctrl2 = VehicleController(data_dir=tmp_path)
    res = ctrl2.load_and_localize_scene(
        "hangar_1",
        ranges=[
            RangeMeasurement(anchor_id="A1", distance_m=40.0),
            RangeMeasurement(anchor_id="A2", distance_m=55.0),
            RangeMeasurement(anchor_id="A3", distance_m=60.0),
        ],
    )
    assert res is not None
    assert res["relocalization"] is not None
    assert len(res["relocalization"]["matched_anchors"]) == 3


def test_step_scan_config(tmp_path: Path) -> None:
    ctrl = VehicleController(data_dir=tmp_path)
    from e88_gcs.models import StepScanConfig
    out = ctrl.trigger_step_scan(StepScanConfig(step_deg=22.5, dwell_ms=250))
    assert out["steps"] == 16
