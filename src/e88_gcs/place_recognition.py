"""Reconhecimento de localidade por similaridade de EMBEDDINGS (CNN leve) — E88 GCS Pro.

Regra: a comparação é SEMPRE cosseno entre embeddings extraídos por rede neural (nunca imagem raw).
- Extrator: MobileNetV3-Small (torchvision, ImageNet) -> features -> pooling GeM suave -> vetor L2.
- Galeria persistida por cena (snapshot do mapeamento): embedding + pose/ângulo (ENU/lat/lon/yaw).
- Reconhecimento: cosseno do embedding do frame atual contra a galeria da cena; top-k agrega a pose
  para somar ao Kalman dos sensores (fonte visual opcional na navegação).
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

_SAFE = re.compile(r"[^a-zA-Z0-9_-]+")
EMBED_DIM_MOBILENET = 1024  # penúltimo bloco (classifier[0] após avgpool do MobileNetV3-Small)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_onnx_export_lock = threading.Lock()


def _default_onnx_path() -> Path:
    env = os.environ.get("E88_PLACE_ONNX", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / "place_mobilenet_v3_small_embed.onnx"


def ensure_embed_onnx(path: Path | None = None) -> Path | None:
    """Exporta (uma vez) o embedding 1024-d do MobileNetV3-Small para ONNX.
    O grafo tem 1 saída ("embedding") já no penúltimo bloco — o ORT entrega o vetor direto."""
    target = Path(path) if path else _default_onnx_path()
    if target.is_file() and target.stat().st_size > 100_000:
        return target
    with _onnx_export_lock:
        if target.is_file() and target.stat().st_size > 100_000:
            return target
        try:
            import torch
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

            class _EmbedNet(torch.nn.Module):
                def __init__(self, net) -> None:
                    super().__init__()
                    self.features = net.features
                    self.fc = net.classifier[0]

                def forward(self, x):
                    f = self.features(x)
                    f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
                    return torch.nn.functional.relu(self.fc(f))

            net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
            model = _EmbedNet(net).eval()
            dummy = torch.randn(1, 3, 224, 224)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            kwargs = dict(opset_version=17, input_names=["input"], output_names=["embedding"],
                          dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}})
            try:
                torch.onnx.export(model, dummy, str(tmp), dynamo=False, **kwargs)
            except TypeError:
                torch.onnx.export(model, dummy, str(tmp), **kwargs)
            tmp.replace(target)
            return target
        except Exception:
            return None


class _OrtBackend:
    """Extrator CNN via ONNX Runtime (mesmo embedding 1024-d do PyTorch; TTA flip)."""
    name = "mobilenet_v3_small_ort"

    def __init__(self) -> None:
        import onnxruntime as ort
        path = ensure_embed_onnx()
        if path is None:
            raise RuntimeError("ONNX do embedder indisponível (export falhou)")
        opts = ort.SessionOptions()
        th_env = os.environ.get("E88_PLACE_THREADS", "").strip()
        if th_env:
            threads = max(1, min(8, int(th_env)))
        else:
            cpu = os.cpu_count() or 2
            threads = 1 if cpu <= 4 else 2  # evita contenção/thrashing em CPU pequena/carregada
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self._output = self._sess.get_outputs()[0].name
        out_shape = self._sess.get_outputs()[0].shape
        self.dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else EMBED_DIM_MOBILENET
        self.threads = threads
        self.onnx_path = str(path)

    @staticmethod
    def _preprocess(image_bgr: np.ndarray) -> np.ndarray:
        """Igual ao torchvision weights.transforms(): Resize(shorter=256, PIL bilinear) ->
        CenterCrop(224) -> ToTensor -> Normalize(ImageNet) -> NCHW."""
        from PIL import Image
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        if h <= w:
            nh = 256
            nw = int(256 * w / h)
        else:
            nw = 256
            nh = int(256 * h / w)
        pil = pil.resize((nw, nh), Image.BILINEAR)
        top = int(round((nh - 224) / 2.0))
        left = int(round((nw - 224) / 2.0))
        pil = pil.crop((left, top, left + 224, top + 224))
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        x = self._preprocess(image_bgr)
        xf = x[..., ::-1].copy()  # flip horizontal (TTA)
        try:
            outs = self._sess.run([self._output], {self._input: np.concatenate([x, xf], axis=0)})[0]
            v1, v2 = outs[0].astype(np.float32), outs[1].astype(np.float32)
        except Exception:
            v1 = self._sess.run([self._output], {self._input: x})[0][0].astype(np.float32)
            v2 = self._sess.run([self._output], {self._input: xf})[0][0].astype(np.float32)
        n1 = float(np.linalg.norm(v1))
        if n1 > 1e-9:
            v1 = v1 / n1
        n2 = float(np.linalg.norm(v2))
        if n2 > 1e-9:
            v2 = v2 / n2
        out = v1 + v2
        n = float(np.linalg.norm(out))
        return (out / n).astype(np.float32) if n > 1e-9 else out.astype(np.float32)


class _TorchBackend:
    name = "mobilenet_v3_small"

    def __init__(self) -> None:
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self._torch = torch
        self._weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self._preprocess = self._weights.transforms()
        net = mobilenet_v3_small(weights=self._weights).eval()
        self._features = net.features
        self._fc = net.classifier[0]  # 576 -> 1024 (penúltimo bloco, feature semântica de lugar)
        self.dim = EMBED_DIM_MOBILENET

    def _forward_one(self, pil) -> np.ndarray:
        import torch.nn.functional as F
        torch = self._torch
        x = self._preprocess(pil).unsqueeze(0)
        f = self._features(x)                       # [1, 576, 7, 7]
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
        v = self._fc(pooled).relu().squeeze(0).detach().cpu().numpy().astype(np.float32)
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-9 else v

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        torch = self._torch
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = _to_pil(rgb)
        with torch.no_grad():
            # TTA: original + espelhada (robustez a ângulos/variações do mesmo lugar)
            v1 = self._forward_one(pil)
            v2 = self._forward_one(pil.transpose(0))
        out = v1 + v2
        n = float(np.linalg.norm(out))
        return (out / n).astype(np.float32) if n > 1e-9 else out.astype(np.float32)


class _FallbackEmbeddingBackend:
    """Fallback leve sem torch (ainda embedding + cosseno, nunca comparação de pixels crus).
    Usa um banco de filtros Gabor/gradientes em múltiplas orientações e escalas — descritor vetorial."""

    name = "gabor_fallback"

    def __init__(self) -> None:
        self.dim = 4 * 6 * 8  # 4 quadrantes x 6 orientações x 8 bins de magnitude = 192

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        img = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) + math.pi) % math.pi
        feat = []
        for qy in range(2):
            for qx in range(2):
                qm = mag[qy * 64:(qy + 1) * 64, qx * 64:(qx + 1) * 64].ravel()
                qa = ang[qy * 64:(qy + 1) * 64, qx * 64:(qx + 1) * 64].ravel()
                bins = np.zeros(6, dtype=np.float32)
                idx = np.minimum(5, (qa / math.pi * 6).astype(np.int32))
                np.add.at(bins, idx, qm)
                # distribuição espacial 2x2 por quadrante (posição relativa do gradiente)
                for sy in range(2):
                    for sx in range(2):
                        sub = qm.reshape(32, 2, 32, 2)[sy::2, sx::2].mean() if qm.size else 0.0
                        feat.append(float(sub))
                feat.extend(bins.tolist())
        v = np.array(feat, dtype=np.float32)
        v = np.concatenate([v, np.maximum(v, 0) ** 0.5])
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32) if n > 1e-9 else v


def _to_pil(rgb: np.ndarray):
    from PIL import Image
    return Image.fromarray(rgb)


class PlaceEmbedder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.backend = None
        self.error = None

    def _ensure(self) -> None:
        if self.backend is not None:
            return
        # Preferência: ONNX Runtime (se exportável/disponível) -> PyTorch -> fallback vetorial.
        # E88_PLACE_BACKEND=ort|torch|auto (default auto); E88_PLACE_THREADS limita threads.
        pref = os.environ.get("E88_PLACE_BACKEND", "auto").strip().lower() or "auto"
        errors: list[str] = []
        if pref in ("auto", "ort", "onnx", "onnxruntime"):
            try:
                self.backend = _OrtBackend()
                return
            except Exception as exc:
                errors.append(f"ort: {type(exc).__name__}: {exc}")
        if pref in ("auto", "torch", "pytorch"):
            try:
                self.backend = _TorchBackend()
                return
            except Exception as exc:  # sem torch/torchvision/pesos -> fallback vetorial
                errors.append(f"torch: {type(exc).__name__}: {exc}")
        self.error = " | ".join(errors) if errors else "backend forçado indisponível"
        self.backend = _FallbackEmbeddingBackend()

    @property
    def name(self) -> str:
        self._ensure()
        return getattr(self.backend, "name", "unknown")

    @property
    def dim(self) -> int:
        self._ensure()
        return int(getattr(self.backend, "dim", 0))

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            self._ensure()
            return self.backend.embed(image_bgr)

    def status(self) -> dict:
        self._ensure()
        nm = self.name
        runtime = "ort" if nm.endswith("_ort") else ("torch" if nm == "mobilenet_v3_small" else "fallback")
        out = {"embedder": nm, "runtime": runtime, "dim": self.dim,
               "cnn": nm in ("mobilenet_v3_small", "mobilenet_v3_small_ort"),
               "fallback_reason": self.error, "similarity": "cosine_embeddings_only"}
        if runtime == "ort":
            out["onnx_threads"] = int(getattr(self.backend, "threads", 0))
            out["onnx_model"] = os.path.basename(getattr(self.backend, "onnx_path", ""))
        return out


class PlaceGallery:
    """Acervo visual persistido por cena: embeddings + pose/ângulo + snapshots do mapeamento."""

    def __init__(self, root: Path, embedder: PlaceEmbedder | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or PlaceEmbedder()
        self._lock = threading.RLock()
        self._cache: dict[str, dict] = {}  # scene -> {"entries":[...], "mat": np.array}
        self._summary_cache: tuple[float, dict] | None = None

    @staticmethod
    def _slug(scene: str) -> str:
        return _SAFE.sub("_", (scene or "default").strip()).strip("_") or "default"

    def _scene_dir(self, scene: str) -> Path:
        d = self.root / self._slug(scene)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _load_scene(self, scene: str) -> dict:
        slug = self._slug(scene)
        if slug in self._cache:
            return self._cache[slug]
        d = self._scene_dir(scene)
        meta_path = d / "gallery.json"
        entries: list[dict] = []
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                entries = list(data.get("entries") or [])
            except Exception:
                entries = []
        mat = None
        if entries:
            try:
                mat = np.stack([np.array(e["embedding"], dtype=np.float32) for e in entries])
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                mat = mat / np.maximum(norms, 1e-9)
            except Exception:
                mat = None
        obj = {"slug": slug, "dir": d, "entries": entries, "mat": mat}
        self._cache[slug] = obj
        return obj

    def _save_scene(self, obj: dict) -> None:
        meta = {"scene": obj["slug"], "updated_at": time.time(),
                "embedder": self.embedder.name, "dim": self.embedder.dim,
                "entries": obj["entries"]}
        (obj["dir"] / "gallery.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _decode_image(image_bgr: np.ndarray | None, image_b64: str | None, image_bytes: bytes | None) -> np.ndarray | None:
        if image_bgr is not None:
            return image_bgr
        raw = image_bytes
        if raw is None and image_b64:
            try:
                raw = base64.b64decode(image_b64.split(",")[-1])
            except Exception:
                return None
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def add(self, scene: str, image: np.ndarray | None = None, *, image_b64: str | None = None,
            image_bytes: bytes | None = None, pose_enu: list[float] | None = None,
            lat: float | None = None, lon: float | None = None, yaw_deg: float | None = None,
            source: str = "mapping", name: str | None = None, save_image: bool = True) -> dict | None:
        img = self._decode_image(image, image_b64, image_bytes)
        if img is None or img.size == 0:
            return None
        emb = self.embedder.embed(img)
        with self._lock:
            obj = self._load_scene(scene)
            eid = f"PL-{int(time.time() * 1000)}-{len(obj['entries']) + 1}"
            img_file = None
            if save_image:
                img_file = f"{eid}.jpg"
                try:
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        (obj["dir"] / img_file).write_bytes(buf.tobytes())
                except Exception:
                    img_file = None
            entry = {
                "id": eid,
                "scene": scene,
                "name": name or eid,
                "ts": time.time(),
                "pose_enu": [round(float(v), 3) for v in pose_enu] if pose_enu else None,
                "lat": lat,
                "lon": lon,
                "yaw_deg": round(float(yaw_deg), 2) if yaw_deg is not None else None,
                "source": source,
                "image_file": img_file,
                "embedder": self.embedder.name,
                "embedding": [round(float(x), 5) for x in emb.tolist()],
            }
            obj["entries"].append(entry)
            mat = np.array(entry["embedding"], dtype=np.float32)
            n = float(np.linalg.norm(mat))
            if n > 1e-9:
                mat = mat / n
            obj["mat"] = mat.reshape(1, -1) if obj["mat"] is None else np.vstack([obj["mat"], mat.reshape(1, -1)])
            self._save_scene(obj)
            self._summary_cache = None
            return {k: v for k, v in entry.items() if k != "embedding"}

    def list_entries(self, scene: str | None = None) -> list[dict]:
        out = []
        if scene:
            scenes = [scene]
        else:
            scenes = [p.name for p in self.root.iterdir() if p.is_dir()]
        for sc in scenes:
            obj = self._load_scene(sc)
            out.extend([{k: v for k, v in e.items() if k != "embedding"} for e in obj["entries"]])
        return out

    def remove(self, scene: str, entry_id: str) -> bool:
        with self._lock:
            obj = self._load_scene(scene)
            keep = [e for e in obj["entries"] if e.get("id") != entry_id]
            if len(keep) == len(obj["entries"]):
                return False
            removed = [e for e in obj["entries"] if e.get("id") == entry_id]
            for e in removed:
                f = obj["dir"] / str(e.get("image_file") or "")
                try:
                    if e.get("image_file") and f.exists():
                        f.unlink()
                except Exception:
                    pass
            obj["entries"] = keep
            obj["mat"] = None if not keep else np.stack([np.array(e["embedding"], dtype=np.float32) for e in keep])
            if obj["mat"] is not None:
                obj["mat"] = obj["mat"] / np.maximum(np.linalg.norm(obj["mat"], axis=1, keepdims=True), 1e-9)
            self._save_scene(obj)
            self._summary_cache = None
            return True

    def count(self, scene: str | None = None) -> int:
        return len(self.list_entries(scene))

    def recognize(self, image: np.ndarray | None = None, *, image_b64: str | None = None,
                  image_bytes: bytes | None = None, scene: str | None = None,
                  top_k: int = 5, min_score: float = 0.5) -> dict | None:
        """Compara o embedding do frame atual (cosseno) com a galeria e devolve pose + confiança.

        Comparação: SOMENTE cosseno entre embeddings L2-normalizados e centralizados pela média
        da galeria (nunca imagem raw). A centralização remove o viés comum dos embeddings e
        melhora a rejeição de lugares desconhecidos.
        """
        img = self._decode_image(image, image_b64, image_bytes)
        if img is None or img.size == 0:
            return None
        q = self.embedder.embed(img)
        qn = float(np.linalg.norm(q))
        if qn < 1e-9:
            return None
        q = q / qn
        with self._lock:
            if scene:
                scenes = [self._slug(scene)]
            else:
                scenes = [p.name for p in self.root.iterdir() if p.is_dir()]
            entries: list[dict] = []
            mats: list[np.ndarray] = []
            for sc in scenes:
                obj = self._load_scene(sc)
                if obj["mat"] is None or not obj["entries"]:
                    continue
                mats.append(obj["mat"])
                entries.extend(obj["entries"])
            if not entries:
                return None
            raw = np.vstack(mats)  # linhas já L2-normalizadas
            raw_sims = raw @ q
            centered_used = False
            sims = raw_sims
            if len(entries) >= 2:
                mean = raw.mean(axis=0)
                centered = raw - mean
                norm = np.linalg.norm(centered, axis=1, keepdims=True)
                qc = q - mean
                qcn = float(np.linalg.norm(qc))
                if float(norm.min()) > 1e-6 and qcn > 1e-6:
                    centered = centered / np.maximum(norm, 1e-9)
                    qc = qc / qcn
                    # Cosseno (produto interno de vetores unitários) — NUNCA comparação de imagem raw.
                    sims = centered @ qc
                    centered_used = True
        order = np.argsort(-sims)[:max(1, top_k)]
        best_entries = [entries[int(i)] for i in order]
        best_sims = sims[order]
        top = best_entries[0]
        top_score = float(best_sims[0])
        candidates = []
        wsum = 0.0
        pose_acc = np.zeros(3)
        seen_scenes: dict[str, float] = {}
        for sim, ent in zip(best_sims, best_entries):
            sim = float(sim)
            scn = str(ent.get("scene"))
            if scn not in seen_scenes:
                seen_scenes[scn] = sim
            candidates.append({
                "id": ent.get("id"), "scene": ent.get("scene"), "cosine": round(sim, 4),
                "pose_enu": ent.get("pose_enu"), "yaw_deg": ent.get("yaw_deg"),
                "lat": ent.get("lat"), "lon": ent.get("lon"), "ts": ent.get("ts"),
                "image_file": ent.get("image_file"),
            })
            if sim >= min_score and ent.get("pose_enu"):
                w = max(0.0, sim) ** 2
                pose_acc += w * np.array(ent["pose_enu"][:3], dtype=np.float64)
                wsum += w
        pose = None
        if wsum > 1e-9:
            pose = [round(float(v), 3) for v in (pose_acc / wsum).tolist()]
        matched = top_score >= min_score
        best_scene = top.get("scene")
        return {
            "matched": bool(matched),
            "scene": best_scene if matched else None,
            "similarity": round(top_score, 4),
            "similarity_raw": round(float(raw_sims[order[0]]), 4),
            "threshold": min_score,
            "pose_enu": pose if matched else None,
            "yaw_deg": top.get("yaw_deg") if matched else None,
            "lat": top.get("lat") if matched else None,
            "lon": top.get("lon") if matched else None,
            "best": candidates[0] if candidates else None,
            "candidates": candidates,
            "scene_scores": {k: round(v, 4) for k, v in seen_scenes.items()},
            "centered": bool(centered_used),
            "method": ("cosine_cnn_embeddings_centered" if centered_used else "cosine_cnn_embeddings"),
            "embedder": self.embedder.name,
            "gallery_count": len(entries),
        }

    def summary(self) -> dict:
        """Resumo leve (sem carregar a CNN): contagens por cena, cache de 3 s."""
        now = time.time()
        if self._summary_cache and now - self._summary_cache[0] < 3.0:
            return dict(self._summary_cache[1])
        by_scene: dict[str, int] = {}
        total = 0
        for p in self.root.iterdir():
            if not p.is_dir():
                continue
            meta = p / "gallery.json"
            n = 0
            if meta.exists():
                try:
                    n = len(json.loads(meta.read_text(encoding="utf-8")).get("entries") or [])
                except Exception:
                    n = 0
            if n:
                by_scene[p.name] = n
                total += n
        out = {"entries": total, "by_scene": by_scene}
        self._summary_cache = (now, dict(out))
        return out

    def status_full(self) -> dict:
        """Resumo + informações do extrator (pode carregar a CNN na primeira chamada)."""
        out = self.summary()
        out.update(self.embedder.status())
        return out
