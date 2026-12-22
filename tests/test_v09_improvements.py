import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("E88_GCS_DATA_DIR", tempfile.mkdtemp(prefix="e88gcs-v09-"))
os.environ.setdefault("E88_UDP_PORT", "18898")

from e88_gcs.yoloe_anchors import YoloeAnchorFinder  # noqa: E402
from e88_gcs.anchors import AnchorManager  # noqa: E402


def _finder(tmp_path):
    yf = YoloeAnchorFinder(tmp_path / "nao_existe.onnx", tmp_path / "nope.json")
    yf.configure({"fov_deg": 70.0})
    return yf


def test_detect_tiled_offsets_masks_on_panorama(tmp_path):
    yf = _finder(tmp_path)
    yf._model = object()  # faz _ensure_model() retornar True sem carregar o ONNX

    def stub(tile):
        return [{"class_name": "carro", "confidence": 0.9, "bbox": [10, 10, 100, 50],
                 "mask_polygons": [[10, 10], [100, 10], [100, 50], [10, 50]]}]

    yf._detect_single = stub
    img = np.zeros((375, 1242, 3), dtype=np.uint8)
    dets = yf.detect(img)
    assert [d["bbox"][0] for d in dets] == [10.0, 394.0, 740.0]
    assert dets[1]["mask_polygons"][0][0] == 394.0
    # imagem nao panoramica: caminho single (1 deteccao)
    dets2 = yf.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(dets2) == 1 and dets2[0]["bbox"][0] == 10.0


class _FakeAnchors:
    def __init__(self):
        self.anchors = {}

    def upsert_many(self, items):
        for a in items:
            self.anchors[a.id] = a


def test_fix_anchors_cluster_excludes_background(tmp_path):
    yf = _finder(tmp_path)
    det = {"class_name": "carro", "confidence": 0.9, "bbox": [0, 0, 100, 100], "mask_polygons": []}
    cluster = [{"x": 1.0 + i * 0.01, "y": 5.0, "z": 1.0, "u": 50, "v": 50} for i in range(16)]
    background = [{"x": 9.0, "y": 25.0, "z": 8.0, "u": 60, "v": 60} for _ in range(6)]
    fixed = yf.fix_anchors([det], cluster + background,
                           {"east_m": 0, "north_m": 0, "alt_m": 1.6},
                           _FakeAnchors(), -23.0, -43.0, 0.0, image_size=(200, 200))
    assert len(fixed) == 1
    f = fixed[0]
    # sem o cluster, o norte iria ate ~25 m (fundo); com o cluster fica no objeto (~5 m)
    assert abs(f["enu"][1] - 5.0) < 0.6
    assert f["size_m"][1] < 1.0
    assert f["size_m"][2] < 1.0


def test_faces_toggle_actually_loads_mesh():
    # Regressao: showFaces nasce false e o toggle so alternava visible de uma malha nunca
    # buscada (meshSurfaceObj null) -> so apareciam cloud points. O handler tem de buscar a malha.
    html = (Path(__file__).resolve().parent.parent / "web" / "e88_gcs_pro.html").read_text(encoding="utf-8")
    i = html.find("$('btnToggleFaces').onclick")
    assert i >= 0
    trecho = html[i:i + 400]
    assert "refreshMapData()" in trecho
    assert "max_faces=30000" in html
    assert "showFaces: true" in html  # faces visiveis por padrao ao abrir o app
    assert "_meshFramed" in html and "controls3d.target.set" in html  # camera enquadra a malha ao carregar
    assert "droneGroup3d" in html and "AxesHelper" in html  # marcador da camera-drone no Orbit
    assert "axesDial" in html and "drawAxesDial" in html and "compassGroup3d" in html  # bussola 3D + mostrador de eixos
    assert "droneCone" not in html  # sem cone laranja no marcador do drone
    assert "compassGroup3d.position.set(ex, az, -ny)" in html  # bussola segue o drone em X/Y/Z (altitude inclusa)
    assert "cam3d.position.add(delta)" in html  # Orbit segue o EKF mesmo sem cena mapeada
    assert "orbitGyro" not in html  # sem horizonte artificial no painel 3D
    # Regressao: indices literais [0,1,2] desenhava sempre os 3 primeiros vertices (patch de 3 cm)
    assert "[[q[0], q[1], q[2]], [q[0], q[2], q[3]]]" in html


def _grid_points(step=2, n=6):
    return [{"x": (gx - n / 2) * 0.1, "y": 3.0, "z": -(gy - n / 2) * 0.1,
             "r": 200, "g": 100, "b": 50, "u": gx * step + 1, "v": gy * step + 1,
             "gu": gx * step + 1, "gv": gy * step + 1} for gy in range(n) for gx in range(n)]


def test_dense_builder_state_roundtrip():
    from e88_gcs.depth_sources import DenseSurfaceBuilder
    b = DenseSurfaceBuilder(voxel_m=0.05)
    r = b.add_frame(_grid_points(), step_px=2, max_edge_m=1.0)
    assert r["faces_added"] == 50
    data = b.serialize_state()
    b2 = DenseSurfaceBuilder(voxel_m=0.05)
    assert b2.restore_state(data) is True
    assert b2.counts() == b.counts()
    assert b2.mesh(max_faces=1000)["face_count"] == 50
    # dedupe continua apos restore (mesmo frame nao duplica faces)
    assert b2.add_frame(_grid_points(), step_px=2, max_edge_m=1.0)["faces_added"] == 0


def test_dense_mesh_persist_restore_files(tmp_path, monkeypatch):
    from e88_gcs import server
    orig = server.dense_surface.serialize_state()
    try:
        monkeypatch.setattr(server, "DATA_DIR", str(tmp_path))
        server.dense_surface.clear()
        server.dense_surface.add_frame(_grid_points(), step_px=2, max_edge_m=1.0)
        assert server.dense_surface.has_faces()
        server._persist_dense_mesh(force=True)
        assert (tmp_path / "dense_mesh.json.gz").is_file()
        server.dense_surface.clear()
        assert not server.dense_surface.has_faces()
        assert server._restore_dense_mesh() is True
        assert server.dense_surface.has_faces()
        assert server.dense_surface.counts()["faces"] == 50
    finally:
        server.dense_surface.restore_state(orig)


def test_ekf_state_roundtrip_and_dynamic_cloud_persists(tmp_path):
    # Regressao: dynamic_state_dict chamava ekf.state_dict() inexistente -> a persistencia da
    # nuvem falhava em silencio (_maybe_persist_dynamic) e o restore nem chegava ao SLAM.
    from e88_gcs.ekf import SensorFusionEKF
    from e88_gcs.vehicle_bridge import VehicleController
    from e88_gcs.slam import CloudPoint

    ekf = SensorFusionEKF()
    ekf.set_position_enu(3.0, 7.0, 1.6, cov=1.2)
    ekf.x[6], ekf.x[7] = 0.4, -0.2
    ekf2 = SensorFusionEKF()
    assert ekf2.restore_state(ekf.state_dict()) is True
    assert ekf2.x == ekf.x and ekf2.initialized_pos is True

    c = VehicleController(data_dir=tmp_path)
    c.slam.ingest_cloud_points([CloudPoint(x=1.0, y=2.0, z=0.5, r=10, g=20, b=30)])
    data = c.dynamic_state_dict()  # nao pode lancar (era AttributeError)
    assert len(data["slam"]["cloud"]) == 1
    c2 = VehicleController(data_dir=tmp_path / "outro")
    assert c2.restore_dynamic_state(data) is True
    assert len(c2.slam.cloud) == 1


def test_dense_builder_near_grid_not_degenerate():
    # Regressao: voxel 0,06 fundia vertices da grade (passo ~0,03 m a 3 m) -> triangulos
    # degenerados (area zero) removidos no render; so os cloud points apareciam.
    from e88_gcs.depth_sources import DenseSurfaceBuilder
    b = DenseSurfaceBuilder(voxel_m=0.01)
    pts = []
    for gy in range(6):
        for gx in range(6):
            pts.append({"x": gx * 0.03, "y": 3.0, "z": gy * 0.03, "r": 200, "g": 100, "b": 50,
                        "u": gx * 4 + 2, "v": gy * 4 + 2, "gu": gx * 4 + 2, "gv": gy * 4 + 2})
    r = b.add_frame(pts, step_px=4, max_edge_m=1.0)
    assert r["faces_added"] == 50
    m = b.mesh(max_faces=1000)
    assert all(len(set(f)) == 3 for f in m["faces"])


def test_esp32_bbox_refs_only_vectors():
    from e88_gcs import server
    from e88_gcs.models import Anchor, AnchorType

    st = server.controller.state
    old_lat, old_lon = st.ref_lat, st.ref_lon
    ids = ["VIS-teste-v09", "VIS-semvol-v09"]
    try:
        st.ref_lat, st.ref_lon, st.ref_alt = -23.0554, -43.5581, 0.0
        server.controller.anchors.upsert_many([
            Anchor(id="VIS-teste-v09", anchor_type=AnchorType.OPTICAL, lat=-23.0554, lon=-43.5581,
                   z=1.0, class_name="carro", bbox_2d=[0, 0, 10, 10], size_m=[2.0, 4.0, 1.5]),
            Anchor(id="VIS-semvol-v09", anchor_type=AnchorType.OPTICAL, lat=-23.0554, lon=-43.5581,
                   z=0.0, class_name="poste"),
        ])
        payload = server._esp32_bbox_refs(max_refs=96)
        meta_ids = [m["id"] for m in payload["meta"]]
        assert "VIS-teste-v09" in meta_ids
        assert "VIS-semvol-v09" not in meta_ids  # sem size_m nao vira vetor
        idx = meta_ids.index("VIS-teste-v09")
        vec = payload["refs"][idx]
        assert len(vec) == 6 and all(isinstance(v, float) for v in vec)
        assert abs((vec[3] - vec[0]) - 2.0) < 0.01  # largura (E)
        assert abs((vec[4] - vec[1]) - 4.0) < 0.01  # comprimento (N)
        assert abs((vec[5] - vec[2]) - 1.5) < 0.01  # altura (U)
        assert payload["meta"][idx]["cls"] == "carro"
    finally:
        for aid in ids:
            server.controller.anchors.anchors.pop(aid, None)
        st.ref_lat, st.ref_lon = old_lat, old_lon
