import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e88_gcs.depth_sources import DenseSurfaceBuilder, prune_interior_points
from e88_gcs.yoloe_anchors import YoloeAnchorFinder, _normalize_polygons


def _grid_points(step=2, n=6, depth=3.0):
    pts = []
    for gy in range(n):
        for gx in range(n):
            u, v = gx * step + step // 2, gy * step + step // 2
            pts.append({"x": (gx - n / 2) * 0.1, "y": depth, "z": -(gy - n / 2) * 0.1,
                        "r": 200, "g": 100, "b": 50, "u": u, "v": v})
    return pts


def test_normalize_polygons_single_and_list():
    poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert len(_normalize_polygons(poly)) == 1
    assert _normalize_polygons(poly)[0].shape == (4, 2)
    assert len(_normalize_polygons([poly, poly])) == 2
    assert _normalize_polygons([]) == []
    assert _normalize_polygons([[0, 0], [1, 1]]) == []


def test_prune_interior_points_keeps_shell():
    # cubo 5x5x5 preenchido: centro cercado nos 6 vizinhos deve sair; casca fica.
    pts = []
    for x in range(5):
        for y in range(5):
            for z in range(5):
                pts.append({"x": x * 0.15, "y": y * 0.15, "z": z * 0.15})
    out = prune_interior_points(pts, voxel_m=0.15)
    assert len(out) == 125 - 27  # 3x3x3 internos removidos
    keys = {(round(p["x"] / 0.15), round(p["y"] / 0.15), round(p["z"] / 0.15)) for p in out}
    assert (2, 2, 2) not in keys and (0, 0, 0) in keys


def test_dense_surface_builder_grid_mesh_and_dedup():
    b = DenseSurfaceBuilder(voxel_m=0.05)
    pts = _grid_points(step=2, n=6, depth=3.0)
    r1 = b.add_frame(pts, step_px=2, max_edge_m=1.0)
    assert r1["faces_added"] == 2 * 5 * 5  # (n-1)^2 células * 2 triângulos
    assert b.has_faces()
    m = b.mesh(max_faces=1000)
    assert m["source"] == "dense_depth"
    assert m["face_count"] == 50
    assert all(len(f) == 3 for f in m["faces"])
    assert len(m["vertices"]) == 36 and len(m["colors"]) == 36
    # mesmo frame de novo não duplica triângulos
    r2 = b.add_frame(pts, step_px=2, max_edge_m=1.0)
    assert r2["faces_added"] == 0


def test_dense_surface_builder_cuts_depth_discontinuity():
    b = DenseSurfaceBuilder(voxel_m=0.05)
    pts = _grid_points(step=2, n=6, depth=3.0)
    # coluna do meio salta 5 m (objeto x fundo): nenhum triângulo deve atravessar o corte.
    for p in pts:
        if p["u"] // 2 >= 3:
            p["y"] = 8.0
    r = b.add_frame(pts, step_px=2, max_edge_m=0.8)
    m = b.mesh(max_faces=1000)
    assert r["faces_added"] > 0
    for f in m["faces"]:
        ys = [m["vertices"][i][1] for i in f]
        assert max(ys) - min(ys) < 1.0


def test_fix_anchors_uses_mask_points_for_volumetry(tmp_path):
    yf = YoloeAnchorFinder(tmp_path / "nao_existe.onnx", tmp_path / "nope.json")
    yf.configure({"fov_deg": 70.0})
    # máscara triangular: só pontos dentro do polígono entram na volumetria
    poly = [[0.0, 0.0], [20.0, 0.0], [10.0, 20.0]]
    inside = [{"x": 1.0 + i * 0.01, "y": 5.0, "z": 2.0, "u": 10, "v": 10} for i in range(8)]
    outside = [{"x": 9.0, "y": 5.0, "z": 20.0, "u": 1, "v": 19} for _ in range(8)]
    det = {"class_name": "vaso de planta", "confidence": 0.4, "bbox": [0, 0, 20, 20], "mask_polygons": poly}
    fixed = yf.fix_anchors([det], inside + outside, {"east_m": 0, "north_m": 0, "alt_m": 1.6},
                           _FakeAnchors(), -23.0, -43.0, 0.0, image_size=(100, 100))
    assert len(fixed) == 1
    f = fixed[0]
    assert f["mask_used"] is True
    assert f["method"] == "depth_points_volumetry"
    # z não pode ter sido contaminado pelo ponto fora da máscara (z=20)
    assert f["size_m"][2] < 1.0


class _FakeAnchors:
    def __init__(self):
        self.anchors = {}
        self.saved = []

    def upsert_many(self, items):
        for a in items:
            self.anchors[a.id] = a
            self.saved.append(a)
