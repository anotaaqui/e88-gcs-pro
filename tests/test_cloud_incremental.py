"""Nuvem incremental: seq monotônico, rev da mesh e corte em descontinuidade vertical."""
from e88_gcs.slam import CloudPoint, PoseGraphSLAM


def _grid(slam: PoseGraphSLAM, z: float = 1.0) -> None:
    pts = [
        CloudPoint(x=0.0, y=0.0, z=z),
        CloudPoint(x=1.0, y=0.0, z=z),
        CloudPoint(x=1.0, y=1.0, z=z),
        CloudPoint(x=0.0, y=1.0, z=z),
    ]
    assert slam.ingest_cloud_points(pts) == 4


def test_seq_monotonic_and_rev_bumps() -> None:
    slam = PoseGraphSLAM(voxel_size_m=0.25)
    _grid(slam)
    seqs = [p.seq for p in slam.cloud]
    assert seqs == sorted(seqs) and seqs[0] >= 1
    rev1 = slam._mesh_rev
    assert rev1 >= 1
    # Correção no mesmo voxel: não adiciona ponto, mas invalida a mesh.
    slam.ingest_cloud_points([CloudPoint(x=0.01, y=0.0, z=1.0, conf=2.0)])
    assert len(slam.cloud) == 4
    assert slam._mesh_rev > rev1
    mesh = slam.build_surface_faces()
    assert mesh["rev"] == slam._mesh_rev


def test_mesh_empty_carries_rev() -> None:
    slam = PoseGraphSLAM(voxel_size_m=0.25)
    mesh = slam.build_surface_faces()
    assert mesh["faces"] == []
    assert mesh["rev"] == slam._mesh_rev


def test_no_face_across_vertical_discontinuity() -> None:
    slam = PoseGraphSLAM(voxel_size_m=1.0)
    pts = [
        CloudPoint(x=0.0, y=0.0, z=0.0),
        CloudPoint(x=1.0, y=0.0, z=10.0),
        CloudPoint(x=1.0, y=1.0, z=10.0),
        CloudPoint(x=0.0, y=1.0, z=0.0),
    ]
    slam.ingest_cloud_points(pts)
    mesh = slam.build_surface_faces()
    assert mesh["face_count"] == 0


def test_serialize_restore_keeps_seq() -> None:
    slam = PoseGraphSLAM(voxel_size_m=0.25)
    _grid(slam)
    data = slam.serialize()
    assert all("seq" in p for p in data["cloud"])
    slam2 = PoseGraphSLAM(voxel_size_m=0.25)
    assert slam2.restore(data) is True
    assert [p.seq for p in slam2.cloud] == [p.seq for p in slam.cloud]
    slam2.ingest_cloud_points([CloudPoint(x=5.0, y=5.0, z=1.0)])
    assert slam2.cloud[-1].seq > max(p.seq for p in slam.cloud)


def test_since_seq_filter_semantics() -> None:
    """Replica a semântica do endpoint: seq>since, na ordem, sem duplicar."""
    slam = PoseGraphSLAM(voxel_size_m=0.25)
    _grid(slam)
    cursor = slam.cloud[-1].seq
    slam.ingest_cloud_points([CloudPoint(x=3.0, y=3.0, z=1.0), CloudPoint(x=4.0, y=4.0, z=1.0)])
    fresh = [p for p in slam.cloud if p.seq > cursor]
    assert len(fresh) == 2
    assert all(p.seq > cursor for p in fresh)
