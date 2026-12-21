from __future__ import annotations

import math
from dataclasses import dataclass, field


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


@dataclass
class Keyframe:
    kf_id: int
    x: float
    y: float
    z: float
    yaw_deg: float
    descriptor: list[float] = field(default_factory=list)
    anchor_ids: list[str] = field(default_factory=list)


@dataclass
class PoseEdge:
    src: int
    dst: int
    dx: float
    dy: float
    dz: float
    weight: float = 1.0
    is_loop: bool = False


@dataclass
class CloudPoint:
    x: float
    y: float
    z: float
    r: int = 56
    g: int = 189
    b: int = 248
    conf: float = 1.0
    seq: int = 0
    kf_id: int = 0


class PoseGraphSLAM:
    """SLAM de grafos de poses com detecção e fechamento de laço (loop closure) real.

    - Mantém keyframes com descritores leves / âncoras observadas.
    - Detecta candidatos a loop closure por proximidade espacial + similaridade de cosseno.
    - Otimiza o grafo via Gauss-Newton iterativo (sem simulação ou geometria sintética).
    """

    def __init__(
        self,
        keyframe_dist_m: float = 1.2,
        loop_radius_m: float = 2.5,
        min_loop_gap: int = 6,
        max_points: int = 120_000,
        voxel_size_m: float = 0.25,
    ) -> None:
        self.keyframe_dist_m = max(0.2, keyframe_dist_m)
        self.loop_radius_m = max(0.5, loop_radius_m)
        self.min_loop_gap = max(1, min_loop_gap)
        self.max_points = max(1000, max_points)
        self.voxel_size_m = max(0.05, voxel_size_m)

        self.keyframes: list[Keyframe] = []
        self.edges: list[PoseEdge] = []
        self.cloud: list[CloudPoint] = []
        self._voxel_index: dict[tuple[int, int, int], int] = {}
        self._cloud_seq: int = 0
        self._mesh_rev: int = 0
        self.loop_closures_count: int = 0
        self.last_graph_error: float = 0.0
        self.external_engine_url: str | None = None

    def add_keyframe(
        self,
        x: float,
        y: float,
        z: float,
        yaw_deg: float,
        descriptor: list[float] | None = None,
        anchor_ids: list[str] | None = None,
    ) -> tuple[Keyframe, list[PoseEdge]]:
        desc = descriptor or []
        ancs = list(anchor_ids or [])

        if not self.keyframes:
            kf = Keyframe(0, x, y, z, _wrap_deg(yaw_deg), desc, ancs)
            self.keyframes.append(kf)
            return kf, []

        prev = self.keyframes[-1]
        dist = math.sqrt((x - prev.x) ** 2 + (y - prev.y) ** 2 + (z - prev.z) ** 2)
        yaw_diff = abs(_wrap_deg(yaw_deg - prev.yaw_deg))
        if dist < self.keyframe_dist_m and yaw_diff < 22.5:
            return prev, []

        kf = Keyframe(len(self.keyframes), x, y, z, _wrap_deg(yaw_deg), desc, ancs)
        self.keyframes.append(kf)
        self.edges.append(
            PoseEdge(
                src=prev.kf_id,
                dst=kf.kf_id,
                dx=kf.x - prev.x,
                dy=kf.y - prev.y,
                dz=kf.z - prev.z,
                weight=1.0,
                is_loop=False,
            )
        )

        new_loops = self._detect_loop_closures(kf)
        if new_loops:
            self.edges.extend(new_loops)
            self.loop_closures_count += len(new_loops)
            self.optimize_pose_graph(iterations=12)

        return kf, new_loops

    def _detect_loop_closures(self, current: Keyframe) -> list[PoseEdge]:
        loops: list[PoseEdge] = []
        for cand in self.keyframes:
            if current.kf_id - cand.kf_id < self.min_loop_gap:
                continue
            d = math.sqrt(
                (current.x - cand.x) ** 2
                + (current.y - cand.y) ** 2
                + (current.z - cand.z) ** 2
            )
            if d > self.loop_radius_m:
                continue

            shared_anchors = set(current.anchor_ids) & set(cand.anchor_ids)
            sim = self._cosine_similarity(current.descriptor, cand.descriptor)
            if shared_anchors or sim >= 0.85:
                weight = 2.0 if shared_anchors else max(0.5, sim)
                loops.append(
                    PoseEdge(
                        src=cand.kf_id,
                        dst=current.kf_id,
                        dx=current.x - cand.x,
                        dy=current.y - cand.y,
                        dz=current.z - cand.z,
                        weight=weight,
                        is_loop=True,
                    )
                )
        return loops

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return dot / (na * nb)

    def optimize_pose_graph(self, iterations: int = 12) -> float:
        n = len(self.keyframes)
        if n < 2 or not self.edges:
            self.last_graph_error = 0.0
            return 0.0

        # Fixa keyframe 0 como gauge/âncora de referência
        for _ in range(iterations):
            grad_x = [0.0] * n
            grad_y = [0.0] * n
            grad_z = [0.0] * n
            deg = [1.0] * n
            total_err = 0.0

            for e in self.edges:
                a = self.keyframes[e.src]
                b = self.keyframes[e.dst]
                ex = (b.x - a.x) - e.dx
                ey = (b.y - a.y) - e.dy
                ez = (b.z - a.z) - e.dz
                total_err += e.weight * (ex * ex + ey * ey + ez * ez)

                step = 0.35 * e.weight
                if e.src != 0:
                    grad_x[e.src] += step * ex
                    grad_y[e.src] += step * ey
                    grad_z[e.src] += step * ez
                    deg[e.src] += e.weight
                if e.dst != 0:
                    grad_x[e.dst] -= step * ex
                    grad_y[e.dst] -= step * ey
                    grad_z[e.dst] -= step * ez
                    deg[e.dst] += e.weight

            for i in range(1, n):
                scale = 1.0 / max(1.0, deg[i] * 0.5)
                self.keyframes[i].x += grad_x[i] * scale
                self.keyframes[i].y += grad_y[i] * scale
                self.keyframes[i].z += grad_z[i] * scale

            self.last_graph_error = math.sqrt(total_err / max(1, len(self.edges)))

        return self.last_graph_error

    def ingest_cloud_points(self, points: list[CloudPoint]) -> int:
        added = 0
        changed = False
        vs = self.voxel_size_m
        for pt in points:
            if not (math.isfinite(pt.x) and math.isfinite(pt.y) and math.isfinite(pt.z)):
                continue
            key = (
                int(round(pt.x / vs)),
                int(round(pt.y / vs)),
                int(round(pt.z / vs)),
            )
            idx = self._voxel_index.get(key)
            if idx is not None and idx < len(self.cloud):
                existing = self.cloud[idx]
                w = existing.conf + pt.conf
                if w > 1e-6:
                    existing.x = (existing.x * existing.conf + pt.x * pt.conf) / w
                    existing.y = (existing.y * existing.conf + pt.y * pt.conf) / w
                    existing.z = (existing.z * existing.conf + pt.z * pt.conf) / w
                    existing.r = int((existing.r + pt.r) / 2)
                    existing.g = int((existing.g + pt.g) / 2)
                    existing.b = int((existing.b + pt.b) / 2)
                    existing.conf = min(10.0, w)
                    # Ponto corrigido pode mudar de voxel: reindexa para não acumular duplicados.
                    new_key = (
                        int(round(existing.x / vs)),
                        int(round(existing.y / vs)),
                        int(round(existing.z / vs)),
                    )
                    if new_key != key:
                        if self._voxel_index.get(key) == idx:
                            del self._voxel_index[key]
                        if new_key not in self._voxel_index:
                            self._voxel_index[new_key] = idx
                    changed = True
                continue

            if len(self.cloud) >= self.max_points:
                # Evict oldest 10% in one batch to amortize re-indexing
                drop = max(1, self.max_points // 10)
                del self.cloud[:drop]
                self._voxel_index = {
                    (
                        int(round(p.x / vs)),
                        int(round(p.y / vs)),
                        int(round(p.z / vs)),
                    ): i
                    for i, p in enumerate(self.cloud)
                }

            self._voxel_index[key] = len(self.cloud)
            self._cloud_seq += 1
            pt.seq = self._cloud_seq
            self.cloud.append(pt)
            added += 1
        if added or changed:
            self._mesh_rev += 1
        return added

    def build_surface_faces(self, max_faces: int = 12_000) -> dict:
        """Extrai faces de superfície (quads/triângulos) a partir de clusters espaciais reais."""
        if len(self.cloud) < 4:
            return {"vertices": [], "colors": [], "faces": [], "face_count": 0, "rev": self._mesh_rev}

        # Agrupa por célula XY de resolução do voxel para construir malha de altura/superfície real
        xy_buckets: dict[tuple[int, int], list[CloudPoint]] = {}
        vs = self.voxel_size_m
        for p in self.cloud:
            k = (int(round(p.x / vs)), int(round(p.y / vs)))
            xy_buckets.setdefault(k, []).append(p)

        vertices: list[list[float]] = []
        colors: list[list[int]] = []
        key_to_vid: dict[tuple[int, int], int] = {}

        for k, pts in xy_buckets.items():
            mean_z = sum(p.z for p in pts) / len(pts)
            mean_r = int(sum(p.r for p in pts) / len(pts))
            mean_g = int(sum(p.g for p in pts) / len(pts))
            mean_b = int(sum(p.b for p in pts) / len(pts))
            vid = len(vertices)
            vertices.append([round(k[0] * vs, 3), round(k[1] * vs, 3), round(mean_z, 3)])
            colors.append([mean_r, mean_g, mean_b])
            key_to_vid[k] = vid

        faces: list[list[int]] = []
        for (gx, gy), v0 in key_to_vid.items():
            v1 = key_to_vid.get((gx + 1, gy))
            v2 = key_to_vid.get((gx + 1, gy + 1))
            v3 = key_to_vid.get((gx, gy + 1))
            if v1 is not None and v2 is not None and v3 is not None:
                # Verifica continuidade espacial para não criar faces atravessando o vazio
                p0, p2 = vertices[v0], vertices[v2]
                if math.dist((p0[0], p0[1]), (p2[0], p2[1])) <= vs * 2.2 and abs(p0[2] - p2[2]) <= vs * 4:
                    # Sem faces atravessando descontinuidades verticais (paredes/degraus):
                    # corta a malha em vez de criar rampas externas entre superfícies.
                    faces.append([v0, v1, v2, v3])
                    if len(faces) >= max_faces:
                        break

        return {
            "vertices": vertices,
            "colors": colors,
            "faces": faces,
            "face_count": len(faces),
            "rev": self._mesh_rev,
        }

    def summary(self) -> dict:
        return {
            "keyframes": len(self.keyframes),
            "edges": len(self.edges),
            "loop_closures": self.loop_closures_count,
            "graph_error_m": round(self.last_graph_error, 4),
            "cloud_points": len(self.cloud),
            "voxel_size_m": self.voxel_size_m,
            "external_engine_url": self.external_engine_url,
        }

    def serialize(self, max_cloud_points: int = 20_000) -> dict:
        """Grafo + nuvem (limitada) serializáveis para persistência."""
        pts = self.cloud[-max_cloud_points:] if max_cloud_points > 0 else list(self.cloud)
        return {
            "keyframes": [
                {
                    "kf_id": k.kf_id, "x": k.x, "y": k.y, "z": k.z,
                    "yaw_deg": k.yaw_deg, "descriptor": list(k.descriptor),
                    "anchor_ids": list(k.anchor_ids),
                }
                for k in self.keyframes
            ],
            "edges": [
                {
                    "src": e.src, "dst": e.dst, "dx": e.dx, "dy": e.dy, "dz": e.dz,
                    "weight": e.weight, "is_loop": e.is_loop,
                }
                for e in self.edges
            ],
            "loop_closures_count": self.loop_closures_count,
            "last_graph_error": self.last_graph_error,
            "cloud": [
                {"x": p.x, "y": p.y, "z": p.z, "r": p.r, "g": p.g, "b": p.b, "conf": p.conf, "seq": p.seq, "kf_id": p.kf_id}
                for p in pts
            ],
        }

    def restore(self, data: dict) -> bool:
        try:
            kfs = []
            for i, k in enumerate(data.get("keyframes", [])):
                kfs.append(Keyframe(
                    kf_id=int(k.get("kf_id", i)),
                    x=float(k["x"]), y=float(k["y"]), z=float(k["z"]),
                    yaw_deg=float(k.get("yaw_deg", 0.0)),
                    descriptor=[float(v) for v in k.get("descriptor", [])],
                    anchor_ids=[str(a) for a in k.get("anchor_ids", [])],
                ))
            edges = []
            for e in data.get("edges", []):
                edges.append(PoseEdge(
                    src=int(e["src"]), dst=int(e["dst"]),
                    dx=float(e["dx"]), dy=float(e["dy"]), dz=float(e["dz"]),
                    weight=float(e.get("weight", 1.0)), is_loop=bool(e.get("is_loop", False)),
                ))
            cloud = [
                CloudPoint(x=float(p["x"]), y=float(p["y"]), z=float(p["z"]),
                           r=int(p.get("r", 56)), g=int(p.get("g", 189)), b=int(p.get("b", 248)),
                           conf=float(p.get("conf", 1.0)), seq=int(p.get("seq", i + 1)), kf_id=int(p.get("kf_id", 0)))
                for i, p in enumerate(data.get("cloud", []))
                if math.isfinite(float(p.get("x", 0))) and math.isfinite(float(p.get("y", 0))) and math.isfinite(float(p.get("z", 0)))
            ]
        except Exception:
            return False
        kf_ids = {k.kf_id for k in kfs}
        self.keyframes = kfs
        self.edges = [e for e in edges if e.src in kf_ids and e.dst in kf_ids]
        self.loop_closures_count = int(data.get("loop_closures_count", 0))
        self.last_graph_error = float(data.get("last_graph_error", 0.0))
        self.cloud = cloud
        vs = self.voxel_size_m
        self._voxel_index = {
            (int(round(p.x / vs)), int(round(p.y / vs)), int(round(p.z / vs))): i
            for i, p in enumerate(self.cloud)
        }
        self._cloud_seq = max((p.seq for p in self.cloud), default=0)
        self._mesh_rev += 1
        return True
