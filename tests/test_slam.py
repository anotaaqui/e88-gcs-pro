from e88_gcs.slam import CloudPoint, PoseGraphSLAM


def test_pose_graph_loop_closure_and_faces() -> None:
    slam = PoseGraphSLAM(keyframe_dist_m=1.0, loop_radius_m=3.0, min_loop_gap=2, voxel_size_m=1.0)
    slam.add_keyframe(0.0, 0.0, 1.0, 0.0, anchor_ids=["A1"])
    slam.add_keyframe(2.0, 0.0, 1.0, 0.0, anchor_ids=["A1"])
    slam.add_keyframe(4.0, 0.0, 1.0, 0.0, anchor_ids=["A1"])
    kf_loop, loops = slam.add_keyframe(0.2, 0.1, 1.0, 0.0, anchor_ids=["A1"])
    assert kf_loop.kf_id == 3
    assert len(loops) >= 1
    assert slam.loop_closures_count >= 1

    pts = [
        CloudPoint(x=0.0, y=0.0, z=1.0),
        CloudPoint(x=1.0, y=0.0, z=1.2),
        CloudPoint(x=1.0, y=1.0, z=1.1),
        CloudPoint(x=0.0, y=1.0, z=1.0),
    ]
    added = slam.ingest_cloud_points(pts)
    assert added == 4
    mesh = slam.build_surface_faces()
    assert mesh["face_count"] >= 1
