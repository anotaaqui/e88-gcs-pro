from pathlib import Path
from e88_gcs.models import LidarPoint2D
from e88_gcs.vehicle_bridge import VehicleController


def test_manual_origin_and_gnssless_tracking(tmp_path: Path) -> None:
    ctrl = VehicleController(data_dir=tmp_path)
    res = ctrl.set_manual_origin(-22.9068, -43.1729, alt_m=12.0, lock_gps=True)
    assert res["gps_locked"] is True
    assert ctrl.state.ref_lat == -22.9068

    ctrl.ekf.set_position_enu(10.0, 5.0, 12.0)
    ctrl.mapper.ingest_points([LidarPoint2D(x=2.0, y=0.0, z=1.0)], origin_x=10.0, origin_y=5.0, yaw_deg=0.0)
    cells = ctrl.mapper.export_cells()
    assert len(cells) == 1
