"""YOLOE-26n-seg na IMAGEM: detecta objetos (bbox + máscara) e fixa âncoras visuais no mundo.

Fluxo: frame da câmera -> YOLOE (segmentação, prompts configurados) -> para cada detecção:
  - usa os pontos de profundidade do frame dentro da bbox (u,v) -> posição 3D (mediana);
  - se não houver profundidade na bbox, interseção do raio do pé da bbox com o piso (z=0);
  - converte ENU -> lat/lon pela origem fixa e grava como Anchor OPTICAL (visível no 2D/3D).
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .depth_sources import camera_pose
from .geo import enu_to_latlon, latlon_to_enu
from .models import Anchor, AnchorType


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


def _normalize_polygons(mask_polygons) -> list[np.ndarray]:
    """Aceita o formato do detect() (UM polígono = lista de pontos [[x,y], ...]) ou lista de polígonos."""
    if not mask_polygons:
        return []
    try:
        arr = np.asarray(mask_polygons, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
            return [arr]
    except Exception:
        pass
    out: list[np.ndarray] = []
    for poly in mask_polygons:
        try:
            a = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(a) >= 3:
                out.append(a)
        except Exception:
            pass
    return out


class YoloeAnchorFinder:
    def __init__(self, model_path: Path | None = None, prompts_path: Path | None = None) -> None:
        env_m = os.environ.get("E88_YOLOE_ONNX", "").strip()
        self.model_path = Path(model_path) if model_path else (Path(env_m) if env_m else _models_dir() / "yoloe-26n-seg.onnx")
        env_p = os.environ.get("E88_YOLOE_PROMPTS", "").strip()
        self.prompts_path = Path(prompts_path) if prompts_path else (Path(env_p) if env_p else _models_dir() / "yoloe-26n-seg.prompts.json")
        self.config = {"enabled": False, "confidence": 0.30, "imgsz": 640, "iou": 0.5, "fov_deg": 70.0,
                       "camera_pitch_deg": 0.0, "camera_roll_deg": 0.0, "camera_yaw_deg": 0.0}
        self._model = None
        self._names: list[str] = []
        self._lock = threading.RLock()
        self.last_error: str | None = None
        self.last_result: dict | None = None
        self._anchor_seq = 0

    def configure(self, patch: dict | None) -> dict:
        patch = patch or {}
        c = dict(self.config)
        if "enabled" in patch:
            c["enabled"] = bool(patch["enabled"])
        if "confidence" in patch and patch["confidence"] is not None:
            c["confidence"] = round(max(0.05, min(0.95, float(patch["confidence"]))), 2)
        if "imgsz" in patch and patch["imgsz"] is not None:
            sz = int(patch["imgsz"])
            c["imgsz"] = int(max(320, min(960, (sz // 32) * 32)))
        if "iou" in patch and patch["iou"] is not None:
            c["iou"] = round(max(0.1, min(0.95, float(patch["iou"]))), 2)
        if "fov_deg" in patch and patch["fov_deg"] is not None:
            c["fov_deg"] = round(max(20.0, min(140.0, float(patch["fov_deg"]))), 1)
        for key, lo, hi in (("camera_pitch_deg", -90.0, 90.0),
                            ("camera_roll_deg", -45.0, 45.0),
                            ("camera_yaw_deg", -90.0, 90.0)):
            if key in patch and patch[key] is not None:
                c[key] = round(max(lo, min(hi, float(patch[key]))), 1)
        with self._lock:
            self.config = c
            return dict(c)

    def _load_prompts(self) -> list[str]:
        try:
            import json
            d = json.loads(self.prompts_path.read_text(encoding="utf-8"))
            classes = d.get("classes") or d.get("prompts") or []
            return [str(c) for c in classes]
        except Exception:
            return []

    def model_present(self) -> bool:
        return self.model_path.is_file() and self.model_path.stat().st_size > 1_000_000

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if not self.model_present():
            self.last_error = f"modelo YOLOE ausente: {self.model_path}"
            return False
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(self.model_path), task="segment")
            self._names = self._load_prompts()
            try:
                nm = self._model.names
                if isinstance(nm, dict):
                    model_names = [str(nm[k]) for k in sorted(nm.keys())]
                    # ONNX promptado pode vir com nomes genéricos (0..N); nesse caso usa a lista de prompts.
                    if model_names and not all(x.strip().isdigit() for x in model_names):
                        if not self._names:
                            self._names = model_names
            except Exception:
                pass
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._model = None
            return False

    def status(self) -> dict:
        return {
            "config": dict(self.config),
            "model_path": str(self.model_path),
            "model_present": self.model_present(),
            "prompts_present": self.prompts_path.is_file(),
            "prompts": len(self._load_prompts()),
            "loaded": self._model is not None,
            "last_result": self.last_result,
            "last_error": self.last_error,
        }

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """YOLOE na imagem: lista de detecções {class_name, confidence, bbox [x1,y1,x2,y2], mask_polygons}.
        Imagem panorâmica (proporção > 1,6) usa tiles de 512 px sobrepostos: num panorama inteiro o
        letterbox reduz os objetos a ~20 px e o modelo quase não detecta (validado no KITTI)."""
        with self._lock:
            if not self._ensure_model():
                return []
            if image_bgr is None or image_bgr.size == 0:
                return []
            h, w = image_bgr.shape[:2]
            if w >= 900 and w / max(h, 1) > 1.6:
                return self._detect_tiled(image_bgr, w, h)
            return self._detect_single(image_bgr)

    def _detect_tiled(self, image_bgr: np.ndarray, w: int, h: int) -> list[dict]:
        """Detecta em tiles de 512 px (stride 384, overlap 128) e funde com NMS por classe."""
        tw = 512
        step = tw - 128
        starts = list(range(0, max(1, w - tw + 1), step))
        if not starts:
            starts = [0]
        elif starts[-1] != w - tw:
            starts.append(max(0, w - tw))
        raw: list[dict] = []
        for sx in starts:
            tile = image_bgr[:, sx:sx + tw]
            for d in self._detect_single(tile):
                polys: list = []
                for poly in _normalize_polygons(d.get("mask_polygons")):
                    arr = np.asarray(poly, dtype=float)
                    if len(arr):
                        arr = arr.copy()
                        arr[:, 0] += float(sx)
                        polys.append(arr.tolist())
                raw.append({
                    "class_name": d["class_name"], "confidence": d["confidence"],
                    "bbox": [round(float(d["bbox"][0]) + sx, 1), d["bbox"][1],
                             round(float(d["bbox"][2]) + sx, 1), d["bbox"][3]],
                    "mask_polygons": polys[0] if len(polys) == 1 else polys,
                })
        raw.sort(key=lambda x: -x["confidence"])
        keep: list[dict] = []
        for d in raw:
            dup = False
            for k in keep:
                if k["class_name"] != d["class_name"]:
                    continue
                a, b = d["bbox"], k["bbox"]
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                if ua > 0 and inter / ua > 0.45:
                    dup = True
                    break
            if not dup:
                keep.append(d)
        self.last_result = {"detections": len(keep), "classes": sorted({d["class_name"] for d in keep}),
                            "ts": time.time(), "tiled": True, "tiles": len(starts)}
        return keep

    def _detect_single(self, image_bgr: np.ndarray) -> list[dict]:
        """Uma passada do YOLOE (imgsz configurado) numa imagem/tile."""
        if True:
            h, w = image_bgr.shape[:2]
            try:
                results = self._model.predict(source=image_bgr, conf=float(self.config["confidence"]),
                                              iou=float(self.config["iou"]), imgsz=int(self.config["imgsz"]),
                                              retina_masks=True, verbose=False)
            except Exception as exc:
                self.last_error = f"inferência: {type(exc).__name__}: {exc}"
                return []
            if not results:
                return []
            res = results[0]
            out: list[dict] = []
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                return []
            xyxy = boxes.xyxy.cpu().tolist() if boxes.xyxy is not None else []
            cls_ids = boxes.cls.cpu().tolist() if boxes.cls is not None else []
            confs = boxes.conf.cpu().tolist() if boxes.conf is not None else []
            names = {}
            try:
                rn = getattr(res, "names", None) or getattr(self._model, "names", None)
                if isinstance(rn, dict):
                    names = {int(k): str(v) for k, v in rn.items()}
            except Exception:
                names = {}
            mask_polys = []
            try:
                if getattr(res, "masks", None) is not None and res.masks.xy is not None:
                    mask_polys = [np.asarray(poly, dtype=float).reshape(-1, 2).tolist() for poly in res.masks.xy]
            except Exception:
                mask_polys = []
            for i, coords in enumerate(xyxy):
                cid = int(cls_ids[i])
                cname = names.get(cid)
                if (not cname) or cname.strip().isdigit():
                    cname = self._names[cid] if cid < len(self._names) else f"classe_{cid}"
                x1, y1, x2, y2 = [float(v) for v in coords]
                mask = mask_polys[i] if i < len(mask_polys) else []
                out.append({
                    "class_name": cname, "confidence": round(float(confs[i]), 3),
                    "bbox": [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(w, x2), 1), round(min(h, y2), 1)],
                    "mask_polygons": mask,
                })
            self.last_result = {"detections": len(out), "classes": sorted({d["class_name"] for d in out}),
                                "ts": time.time()}
            return out

    def fix_anchors(self, detections: list[dict], depth_points: list[dict], pose: dict,
                    anchors_manager, ref_lat: float, ref_lon: float, ref_alt: float = 0.0,
                    image_size: tuple[int, int] | None = None,
                    cam_pitch_deg: float | None = None, cam_roll_deg: float | None = None,
                    cam_yaw_deg: float | None = None) -> list[dict]:
        """Fixa âncoras visuais (Anchor OPTICAL georreferenciada) a partir das detecções na imagem.
        O bounding box 2D (+máscara) do YOLOE corresponde à VOLUMETRIA 3D: AABB dos pontos de
        profundidade dentro da bbox/máscara -> centro = âncora, size_m = (dx,dy,dz), bbox_2d salvo."""
        fixed: list[dict] = []
        if not detections or ref_lat is None or ref_lon is None:
            return fixed
        for det in detections:
            x1, y1, x2, y2 = det.get("bbox") or [0, 0, 0, 0]
            polys = _normalize_polygons(det.get("mask_polygons"))
            in_bbox: list[dict] = []
            in_mask: list[dict] = []
            for p in (depth_points or []):
                u, v = float(p.get("u", -1)), float(p.get("v", -1))
                if not (x1 - 2 <= u <= x2 + 2 and y1 - 2 <= v <= y2 + 2):
                    continue
                in_bbox.append(p)
                if polys:
                    for poly in polys:
                        try:
                            if cv2.pointPolygonTest(poly, (u, v), False) >= 0:
                                in_mask.append(p)
                                break
                        except Exception:
                            pass
            mask_used = len(in_mask) >= 6
            inside = in_mask if mask_used else in_bbox
            # Cluster de profundidade: remove fundo atrás / solo à frente que vazam na bbox/máscara
            # (validado no KITTI: sem isto a AABB volumétrica estica para o fundo e erra o volume).
            if len(inside) >= 20:
                _ys_all = np.array([float(q["y"]) for q in inside])
                _med = float(np.median(_ys_all))
                _gate = max(1.2, 0.35 * abs(_med))
                _kept = [q for q in inside if abs(float(q["y"]) - _med) <= _gate]
                if len(_kept) >= 6:
                    inside = _kept
            pos = None
            size = None
            method = None
            if len(inside) >= 6:
                xs = [float(q["x"]) for q in inside]; ys = [float(q["y"]) for q in inside]; zs = [float(q["z"]) for q in inside]
                if len(inside) >= 20:
                    # AABB robusto: percentis 5-95 (após o cluster) descartam bordas/outliers.
                    lo = [float(np.percentile(v, 5)) for v in (xs, ys, zs)]
                    hi = [float(np.percentile(v, 95)) for v in (xs, ys, zs)]
                else:
                    lo = [min(xs), min(ys), min(zs)]; hi = [max(xs), max(ys), max(zs)]
                pos = ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)
                size = [round(max(0.15, hi[i] - lo[i]), 3) for i in range(3)]
                method = "depth_points_volumetry" if mask_used else "bbox_points_volumetry"
            elif image_size is not None:
                # sem profundidade na bbox: raio do pé da bbox até o piso z=0 (altitude + pitch/FOV)
                w, h = image_size
                cp = self.config.get("camera_pitch_deg", 0.0) if cam_pitch_deg is None else cam_pitch_deg
                cr = self.config.get("camera_roll_deg", 0.0) if cam_roll_deg is None else cam_roll_deg
                cyw = self.config.get("camera_yaw_deg", 0.0) if cam_yaw_deg is None else cam_yaw_deg
                cam = camera_pose(pose, w, h, float(self.config.get("fov_deg", 70.0)),
                                  cam_pitch_deg=float(cp or 0.0),
                                  cam_roll_deg=float(cr or 0.0),
                                  cam_yaw_deg=float(cyw or 0.0))
                K = cam["K"]; C = cam["C"]; Rc = cam["Rcw"]
                u = (x1 + x2) / 2.0; v = y2
                ray_w = Rc.T @ np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])
                if C[2] > 0.15 and ray_w[2] < -1e-3:
                    t = -C[2] / ray_w[2]
                    if 0.3 <= t <= 60.0:
                        P = C + ray_w * t
                        pos = (float(P[0]), float(P[1]), 0.0)
                        method = "ground_ray_sem_volumetria"
            if pos is None:
                continue
            lat, lon, alt = enu_to_latlon(pos[0], pos[1], pos[2], ref_lat, ref_lon, ref_alt or 0.0)
            cname = str(det.get("class_name") or "objeto")
            slug = "".join(ch if ch.isalnum() else "-" for ch in cname.lower())[:18].strip("-") or "obj"
            prefix = f"VIS-{slug}-"
            existing = None
            for a in anchors_manager.anchors.values():
                if not str(a.id).startswith(prefix) or a.anchor_type != AnchorType.OPTICAL:
                    continue
                ae, an, _ = latlon_to_enu(a.lat, a.lon, a.z, ref_lat, ref_lon, ref_alt or 0.0)
                if math.hypot(ae - pos[0], an - pos[1]) <= 2.0:
                    existing = a
                    break
            if existing is not None:
                ae, an, _ = latlon_to_enu(existing.lat, existing.lon, existing.z, ref_lat, ref_lon, ref_alt or 0.0)
                ne = 0.5 * (ae + pos[0]); nn = 0.5 * (an + pos[1]); nu = 0.5 * (existing.z + pos[2])
                nlat, nlon, nz = enu_to_latlon(ne, nn, nu, ref_lat, ref_lon, ref_alt or 0.0)
                size_out = ([round(0.5 * (existing.size_m[i] + size[i]), 3) for i in range(3)]
                            if (existing.size_m and size and len(existing.size_m) == 3) else (size or existing.size_m))
                anchor = Anchor(id=existing.id, anchor_type=AnchorType.OPTICAL, lat=nlat, lon=nlon, z=nz,
                                sigma=0.8, class_name=cname, bbox_2d=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                size_m=size_out)
                action = "updated"
            else:
                self._anchor_seq += 1
                aid = f"{prefix}{self._anchor_seq:02d}"
                anchor = Anchor(id=aid, anchor_type=AnchorType.OPTICAL, lat=lat, lon=lon, z=alt, sigma=0.8,
                                class_name=cname, bbox_2d=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                size_m=size)
                action = "created"
            anchors_manager.upsert_many([anchor])
            fixed.append({"id": anchor.id, "class_name": cname, "action": action,
                          "enu": [round(pos[0], 3), round(pos[1], 3), round(pos[2], 3)],
                          "lat": anchor.lat, "lon": anchor.lon, "confidence": det.get("confidence"),
                          "size_m": anchor.size_m, "bbox_2d": anchor.bbox_2d, "method": method,
                          "mask_used": mask_used})
        return fixed
