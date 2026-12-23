"""Follow (travar e seguir objeto na câmera): LK + Kalman de imagem + re-detecção YOLOE.

Fluxo: clique na visão -> trava bbox/classe -> a cada frame, pontos Lucas-Kanade dentro
da caixa sao rastreados (mediana do deslocamento) e fundidos num Kalman 2D (centro+velocidade);
o YOLOE re-detecta periodicamente (ou ao perder) e recalibra. Na oclusao/perda, o Kalman
faz coast (predicao) sem re-semeear pontos no oclusor; a re-detecao usa gate que alarga
com o coast ate reaquircar.

Pacote p/ o ESP32-S3 (autonomo, sem YOLO onboard): template cinza 48x48 do alvo no lock,
histograma HSV (16 bins), tamanho da caixa e vetor ENU do alvo (quando ha profundidade) —
o embarcado acompanha por matching do template/histograma ou pelo vetor de posicao.
"""
from __future__ import annotations

import base64
import math
import threading

import cv2
import numpy as np


class Kalman2D:
    """Kalman de imagem pos/vel (velocidade constante), dt=1 frame."""

    def __init__(self, x: float, y: float):
        self.x = np.array([x, y, 0.0, 0.0], float)
        self.P = np.diag([4.0, 4.0, 25.0, 25.0])
        self.Q = np.diag([0.05, 0.05, 0.8, 0.8])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def predict(self):
        self.x = self.F @ self.x
        self.x[2:4] = np.clip(self.x[2:4], -120.0, 120.0)  # trava p/ coast longo não explodir
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z, r_var: float = 9.0):
        z = np.asarray(z, float)
        yv = z - self.H @ self.x
        R = np.diag([r_var, r_var])
        S = self.H @ self.P @ self.H.T + R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        self.x = self.x + K @ yv
        self.P = (np.eye(4) - K @ self.H) @ self.P


_LK = dict(winSize=(21, 21), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class FollowTracker:
    """Trava um objeto (bbox+classe) e o segue na imagem. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._gen: int = getattr(self, "_gen", 0) + 1
            self.state: str = "IDLE"  # IDLE | TRACKING | COAST | LOST
            self.bbox: list[float] | None = None
            self.class_name: str | None = None
            self.confidence: float | None = None
            self.kf: Kalman2D | None = None
            self.pts = None
            self.coast = 0
            self.frame_size: tuple[int, int] | None = None
            self.lock_size: tuple[float, float] | None = None
            self._template_b64: str | None = None
            self._hist: list[float] | None = None
            self._target_enu: list[float] | None = None
            self._target_size: list[float] | None = None
            self._last_err_px: float | None = None
            self._prev_gray = None
            self._frame_idx = 0
            # centro da caixa no lock: referência para o snap YOLOE assíncrono (offset alvo-clique)
            self._snap_ref: tuple[float, float] | None = None
            self._snap_done: bool = False
            # Tracker nativo do OpenCV (CSRT/KCF/MIL): recupera o alvo entre falhas do LK
            # antes de cair em COAST/LOST, validado por aparencia (histograma) e gate.
            self._cv_tracker = None
            self._cv_name: str | None = None
            self._cv_box: list[float] | None = None
            self._cv_reinit: bool = False

    @property
    def active(self) -> bool:
        return self.state != "IDLE"

    @property
    def generation(self) -> int:
        """Troca a cada lock/release: descarta resultados YOLOE de uma trava antiga."""
        with self._lock:
            return int(self._gen)

    # ---------- lock ----------
    def _seed_points(self, gray, box):
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # alvos pequenos (carro visto de cima: ~10-30 px): inset/minDistance proporcionais
        # à caixa; com 4/8 px fixos a máscara ficava vazia ou sem cantos.
        inset = max(1, min(4, int(round(0.12 * min(bw, bh)))))
        min_dist = max(2, min(8, int(round(0.10 * min(bw, bh)))))
        mask = np.zeros(gray.shape, np.uint8)
        h, w = gray.shape[:2]
        cv2.rectangle(mask, (max(0, int(x1 + inset)), max(0, int(y1 + inset))),
                      (min(w - 1, int(x2 - inset)), min(h - 1, int(y2 - inset))), 255, -1)
        if not mask.any():
            return None
        pts = cv2.goodFeaturesToTrack(gray, 120, 0.01, min_dist, mask=mask)
        return pts

    @staticmethod
    def _auto_point_box(frame_bgr, px: float, py: float) -> list[float]:
        """Caixa inicial por ponto adaptada ao objeto sob o clique.
        Pega uma janela local, separa do fundo pela cor (mediana da borda da janela) e usa
        o componente conectado que contém o clique; se falhar, cai numa caixa pequena
        proporcional ao frame (~4,5% x 6%). Para carros vistos de cima (poucos pixels)
        evita a caixa fixa 150x110, que pegava meio cenário."""
        h, w = frame_bgr.shape[:2]
        R = int(max(18, min(64, round(0.09 * min(w, h)))))
        x0, y0 = max(0, int(px) - R), max(0, int(py) - R)
        x1, y1 = min(w, int(px) + R + 1), min(h, int(py) + R + 1)
        patch = frame_bgr[y0:y1, x0:x1]
        if patch.size:
            try:
                lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
                strips = [lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3),
                          lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)]
                bg = np.median(np.concatenate(strips, axis=0), axis=0)
                d = np.sqrt(((lab - bg) ** 2).sum(axis=2))
                dn = np.clip(d * 2.0, 0, 255).astype(np.uint8)
                t, _ = cv2.threshold(dn, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thr = max(18.0, float(t) / 2.0)
                mask = (d > thr).astype(np.uint8) * 255
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                cx, cy = int(round(px - x0)), int(round(py - y0))
                n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
                lbl = labels[cy, cx] if 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1] else 0
                if lbl == 0:
                    best = None
                    for i in range(1, n):
                        sx, sy, sw, sh, area = stats[i]
                        if area < 8:
                            continue
                        if sx - 4 <= cx <= sx + sw + 4 and sy - 4 <= cy <= sy + sh + 4:
                            dist = math.hypot(float(cents[i][0]) - cx, float(cents[i][1]) - cy)
                            if best is None or dist < best[0]:
                                best = (dist, i)
                    if best is not None:
                        lbl = best[1]
                if lbl > 0:
                    sx, sy, sw, sh, area = stats[lbl]
                    if 4 <= sw <= 2 * R and 4 <= sh <= 2 * R and area >= 8:
                        pad = 2
                        return [float(max(0, x0 + sx - pad)), float(max(0, y0 + sy - pad)),
                                float(min(w, x0 + sx + sw + pad)), float(min(h, y0 + sy + sh + pad))]
            except Exception:
                pass
        bw = max(14.0, min(80.0, round(w * 0.045)))
        bh = max(10.0, min(64.0, round(h * 0.06)))
        bx1 = min(max(0.0, px - bw / 2), max(0.0, w - bw))
        by1 = min(max(0.0, py - bh / 2), max(0.0, h - bh))
        return [float(bx1), float(by1), float(bx1 + bw), float(by1 + bh)]

    def _init_cv_tracker(self, frame_bgr, bbox) -> None:
        """Tracker nativo do OpenCV (CSRT/KCF se houver, senao MIL) para segurar o alvo
        quando o LK perde pontos e o YOLOE ainda nao re-detectou."""
        self._cv_tracker = None
        self._cv_name = None
        self._cv_box = None
        if frame_bgr is None or bbox is None:
            return
        try:
            h, w = frame_bgr.shape[:2]
            x1 = max(0, min(w - 2, int(round(float(bbox[0])))))
            y1 = max(0, min(h - 2, int(round(float(bbox[1])))))
            bw = max(2, min(w - x1, int(round(float(bbox[2]) - float(bbox[0])))))
            bh = max(2, min(h - y1, int(round(float(bbox[3]) - float(bbox[1])))))
            for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
                fn = getattr(cv2, name, None)
                if fn is None:
                    continue
                try:
                    tr = fn()
                    tr.init(frame_bgr, (x1, y1, bw, bh))
                    self._cv_tracker = tr
                    self._cv_name = name
                    self._cv_box = [float(x1), float(y1), float(x1 + bw), float(y1 + bh)]
                    return
                except Exception:
                    continue
        except Exception:
            self._cv_tracker = None
            self._cv_name = None
            self._cv_box = None

    def _hist_corr(self, crop_bgr) -> float:
        """Similaridade de histograma de matiz (0..1) entre o recorte e o alvo do lock."""
        try:
            if not self._hist or crop_bgr is None or crop_bgr.size == 0:
                return 1.0
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).reshape(-1).astype(float)
            total = float(hist.sum()) or 1.0
            hist /= total
            ref = np.asarray(self._hist, float)
            den = float(np.linalg.norm(hist) * np.linalg.norm(ref))
            return float(np.dot(hist, ref) / den) if den > 1e-9 else 1.0
        except Exception:
            return 1.0

    def _cv_measure_valid(self, frame_bgr, cv_box, pred, bw: float, bh: float, coast: int):
        """Valida a caixa do tracker OpenCV: tamanho, gate perto da predicao e aparencia."""
        if cv_box is None:
            return None
        try:
            h, w = frame_bgr.shape[:2]
            x1 = max(0, int(round(cv_box[0])))
            y1 = max(0, int(round(cv_box[1])))
            x2 = min(w, int(round(cv_box[2])))
            y2 = min(h, int(round(cv_box[3])))
            cw, ch = x2 - x1, y2 - y1
            if cw < 4 or ch < 4:
                return None
            lock = self.lock_size or (bw, bh)
            if not (0.35 * lock[0] <= cw <= 2.5 * lock[0] and 0.35 * lock[1] <= ch <= 2.5 * lock[1]):
                return None
            mcx, mcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            gate = min(320.0, max(60.0, 1.5 * max(bw, bh)) + coast * 6.0)
            if math.hypot(mcx - float(pred[0]), mcy - float(pred[1])) > gate:
                return None
            if self._hist_corr(frame_bgr[y1:y2, x1:x2]) < 0.60:
                return None
            return (mcx, mcy), (float(cw), float(ch)), [float(x1), float(y1), float(x2), float(y2)]
        except Exception:
            return None

    def lock(self, frame_bgr, point_xy, detections=None) -> dict:
        with self._lock:
            self.reset()
            h, w = frame_bgr.shape[:2]
            self.frame_size = (int(w), int(h))
            px, py = float(point_xy[0]), float(point_xy[1])
            # Clique em objeto detectado: prefere a caixa MENOR que contem o ponto
            # (objeto especifico dentro de uma caixa grande de cenario), depois a mais central.
            best = None
            for d in (detections or []):
                b = d.get("bbox") or []
                if len(b) != 4:
                    continue
                if b[0] - 2 <= px <= b[2] + 2 and b[1] - 2 <= py <= b[3] + 2:
                    area = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
                    dist = math.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
                    conf = float(d.get("confidence") or 0.0)
                    key = (round(area, 1), dist, -conf)
                    if best is None or key < best[0]:
                        best = (key, d)
            if best is not None:
                d = best[1]
                self.bbox = [float(v) for v in d["bbox"]]
                self.class_name = str(d.get("class_name") or "objeto")
                self.confidence = float(d["confidence"]) if d.get("confidence") is not None else None
            else:
                self.bbox = self._auto_point_box(frame_bgr, px, py)
                self.class_name = "ponto"
            bw = self.bbox[2] - self.bbox[0]
            bh = self.bbox[3] - self.bbox[1]
            self.lock_size = (bw, bh)
            cx = (self.bbox[0] + self.bbox[2]) / 2
            cy = (self.bbox[1] + self.bbox[3]) / 2
            self.kf = Kalman2D(cx, cy)
            self._snap_ref = (float(cx), float(cy))
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            self._prev_gray = gray
            self._frame_idx = 0
            self.pts = self._seed_points(gray, self.bbox)
            self._capture_signature(frame_bgr)
            self._init_cv_tracker(frame_bgr, self.bbox)
            self.state = "TRACKING" if (self.pts is not None and len(self.pts) >= 4) else "COAST"
            self.coast = 0 if self.state == "TRACKING" else 1
            return self._status_locked()

    def _capture_signature(self, frame_bgr) -> None:
        try:
            x1, y1, x2, y2 = [int(v) for v in self.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame_bgr.shape[1], max(x1 + 1, x2))
            y2 = min(frame_bgr.shape[0], max(y1 + 1, y2))
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                return
            gray48 = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
            self._template_b64 = base64.b64encode(gray48.tobytes()).decode("ascii")
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).reshape(-1).astype(float)
            total = float(hist.sum()) or 1.0
            self._hist = [round(float(v / total), 4) for v in hist]
        except Exception:
            self._template_b64 = None
            self._hist = None

    def set_target_from_depth(self, depth_points) -> None:
        """Vetor ENU do alvo a partir dos pontos de profundidade dentro da bbox (mediana+AABB)."""
        with self._lock:
            if not self.active or not depth_points or self.bbox is None:
                return
            x1, y1, x2, y2 = self.bbox
            inside = [p for p in depth_points if x1 - 2 <= float(p.get("u", -1)) <= x2 + 2
                      and y1 - 2 <= float(p.get("v", -1)) <= y2 + 2]
            if len(inside) < 6:
                return
            xs = np.array([float(p["x"]) for p in inside]); ys = np.array([float(p["y"]) for p in inside]); zs = np.array([float(p["z"]) for p in inside])
            lo = [float(np.percentile(v, 5)) for v in (xs, ys, zs)]
            hi = [float(np.percentile(v, 95)) for v in (xs, ys, zs)]
            self._target_enu = [round((lo[i] + hi[i]) / 2, 3) for i in range(3)]
            self._target_size = [round(max(0.15, hi[i] - lo[i]), 3) for i in range(3)]

    def set_target_enu(self, center_enu, size_m) -> None:
        """Vetor ENU do alvo (ex.: de uma âncora com volumetria): centro + tamanho em metros."""
        with self._lock:
            if center_enu and len(center_enu) == 3:
                self._target_enu = [round(float(v), 3) for v in center_enu]
            if size_m and len(size_m) == 3:
                self._target_size = [round(max(0.15, float(v)), 3) for v in size_m]

    def package(self) -> dict:
        """Pacote compacto p/ o ESP32-S3: template 48x48 (b64) + histograma + vetor ENU (sem YOLO onboard)."""
        with self._lock:
            return {
                "cls": self.class_name,
                "template_b64": self._template_b64,
                "template_w": 48, "template_h": 48,
                "hist": self._hist,
                "bbox_size_px": [round(float(self.bbox[2] - self.bbox[0]), 1), round(float(self.bbox[3] - self.bbox[1]), 1)] if self.bbox else None,
                "desired_h_px": round(float(self.lock_size[1]), 1) if self.lock_size else None,
                "target_enu": self._target_enu,
                "target_size": self._target_size,
            }

    # ---------- update ----------
    def update(self, frame_bgr, detect_fn=None, frame_idx: int = 0) -> dict:
        with self._lock:
            if not self.active or frame_bgr is None or frame_bgr.size == 0:
                return self._status_locked()
            h, w = frame_bgr.shape[:2]
            self.frame_size = (int(w), int(h))
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            bw = self.bbox[2] - self.bbox[0]
            bh = self.bbox[3] - self.bbox[1]
            meas = None
            healthy = False
            self._frame_idx += 1
            quality = 1.0
            if self.pts is not None and len(self.pts) >= 4:
                meas, healthy, new_pts, scale, quality = self._lk_measure(self._prev_gray, gray)
                if healthy:
                    self.pts = new_pts
                    bw = min(max(bw * scale, 0.5 * self.lock_size[0]), 2.0 * self.lock_size[0])
                    bh = min(max(bh * scale, 0.5 * self.lock_size[1]), 2.0 * self.lock_size[1])
            # Tracker nativo do OpenCV roda todo frame; so e usado quando o LK falha,
            # com validacao de tamanho/gate/aparencia para nao travar no oclusor.
            cv_box = None
            if self._cv_tracker is not None:
                try:
                    ok_cv, cbox = self._cv_tracker.update(frame_bgr)
                    if ok_cv and cbox is not None:
                        xc, yc, wc, hc = [float(v) for v in cbox]
                        if wc >= 3.0 and hc >= 3.0:
                            cv_box = [xc, yc, xc + wc, yc + hc]
                            self._cv_box = cv_box
                except Exception:
                    self._cv_tracker = None
                    self._cv_name = None
                    self._cv_box = None
                    cv_box = None
            pred = self.kf.predict()
            if meas is not None and healthy:
                self.kf.update(meas)
                self.coast = 0
                self.state = "TRACKING"
                cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
            else:
                # Recupera pelo tracker nativo antes de entrar em COAST (target ainda visivel).
                cvm = self._cv_measure_valid(frame_bgr, cv_box, pred, bw, bh, self.coast)
                if cvm is not None:
                    (mcx, mcy), (cw, ch), cbbox = cvm
                    self.kf.update([mcx, mcy], r_var=12.0)
                    cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
                    bw = 0.6 * bw + 0.4 * cw
                    bh = 0.6 * bh + 0.4 * ch
                    self.coast = 0
                    self.state = "TRACKING"
                    seeded = self._seed_points(gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                    self.pts = seeded if seeded is not None and len(seeded) >= 4 else None
                else:
                    self.coast += 1
                    self.state = "COAST" if self.coast <= 30 else "LOST"
                    cx, cy = float(pred[0]), float(pred[1])
                    self.pts = None  # nao re-semeia durante coast (evita travar no oclusor/fundo)
            # re-deteccao periodica / perdida (gate alarga com o coast)
            if detect_fn is not None and (frame_idx % 15 == 0 or self.coast >= 8):
                try:
                    dets = detect_fn(frame_bgr) or []
                except Exception:
                    dets = []
                d = self._select_detection(dets, cx, cy, bw, bh, self.coast, self.class_name)
                if d is not None:
                    b = d["bbox"]
                    self.kf.update([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], r_var=16.0)
                    cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
                    bw = 0.5 * bw + 0.5 * float(b[2] - b[0])
                    bh = 0.5 * bh + 0.5 * float(b[3] - b[1])
                    if d.get("confidence") is not None:
                        self.confidence = float(d["confidence"])
                    self.coast = 0
                    self.state = "TRACKING"
                    new_pts = self._seed_points(gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                    if new_pts is not None and len(new_pts) >= 4:
                        self.pts = new_pts
                    self._cv_reinit = True
            # re-semeia so em tracking saudavel
            if self.state == "TRACKING" and (self.pts is None or len(self.pts) < 8):
                np_ = self._seed_points(gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                if np_ is not None and len(np_) >= 4:
                    self.pts = np_
            cx = min(max(cx, 0.0), float(w))
            cy = min(max(cy, 0.0), float(h))
            self.bbox = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            # mantem o tracker OpenCV alinhado (re-inicia apos snap/YOLOE ou se divergir)
            need_reinit = bool(self._cv_reinit) or self._cv_tracker is None
            if not need_reinit and self._cv_box is not None and self.coast == 0:
                ab, bb = self._cv_box, self.bbox
                ix1, iy1 = max(ab[0], bb[0]), max(ab[1], bb[1])
                ix2, iy2 = min(ab[2], bb[2]), min(ab[3], bb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ua = (ab[2] - ab[0]) * (ab[3] - ab[1]) + bw * bh - inter
                if ua > 0 and inter / ua < 0.20:
                    need_reinit = True
            if need_reinit and self.state == "TRACKING":
                self._init_cv_tracker(frame_bgr, self.bbox)
                self._cv_reinit = False
            self._prev_gray = gray
            return self._status_locked()

    def _select_detection(self, dets, cx: float, cy: float, bw: float, bh: float,
                          coast: int, class_name: str | None):
        """Escolhe a detecção mais próxima da caixa prevista dentro do gate (alarga no coast).
        Lock por 'ponto' exige IoU>=0,20 com a caixa prevista (detecção vizinha não sequestra).
        Alvo com classe em LOST (coast>30) pode ser re-adquirido por qualquer detecção da
        mesma classe (mais próxima da última predição)."""
        gate = (1e9 if (coast > 30 and class_name and class_name != "ponto")
                else min(320.0, 100.0 + coast * 10.0))
        best = None
        for d in (dets or []):
            if class_name and class_name != "ponto" and str(d.get("class_name")) != class_name:
                continue
            b = d.get("bbox") or []
            if len(b) != 4:
                continue
            dcx, dcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dist = math.hypot(dcx - cx, dcy - cy)
            if class_name == "ponto":
                ix1, iy1 = max(b[0], cx - bw / 2), max(b[1], cy - bh / 2)
                ix2, iy2 = min(b[2], cx + bw / 2), min(b[3], cy + bh / 2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = bw * bh + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
                contains = (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                            and (float(b[2]) - float(b[0])) <= 12.0 * bw
                            and (float(b[3]) - float(b[1])) <= 12.0 * bh)
                if not contains and (union <= 0 or inter / union < 0.20):
                    continue
            if dist < gate and (best is None or dist < best[0]):
                best = (dist, d)
        return best[1] if best is not None else None

    def apply_snap(self, gen: int, det: dict) -> dict | None:
        """Snap YOLOE assíncrono do lock: classe + tamanho reais, centro corrigido pelo offset
        detecção-centro do lock (feito no frame do lock, enquanto o tracker já seguiu o alvo).
        Só aplica se a trava ainda é a mesma (gen). Não mexe nos pontos LK se não houver como
        re-semear com segurança; o alvo e o centro do Kalman passam a ser os do YOLOE."""
        with self._lock:
            if not self.active or gen != self._gen or self._snap_done or self.bbox is None:
                return None
            b = det.get("bbox") or []
            if len(b) != 4 or self._snap_ref is None or self.kf is None:
                return None
            dw = float(b[2]) - float(b[0])
            dh = float(b[3]) - float(b[1])
            if dw < 4.0 or dh < 4.0:
                return None
            # trava por ponto (alvo pequeno): não deixa uma detecção de fundo gigante
            # (ex.: YOLOE vendo 'morro'/'predio' em vídeo aéreo) trocar a caixa do carro
            # por meio cenário; só aceita detecção compatível (até 6x a caixa inicial).
            if self.class_name == "ponto" and self.lock_size:
                lw, lh = float(self.lock_size[0]), float(self.lock_size[1])
                if dw > 10.0 * lw or dh > 10.0 * lh:
                    return None
            dcx, dcy = (float(b[0]) + float(b[2])) / 2, (float(b[1]) + float(b[3])) / 2
            offx, offy = dcx - self._snap_ref[0], dcy - self._snap_ref[1]
            cx, cy = float(self.kf.x[0]) + offx, float(self.kf.x[1]) + offy
            if self.frame_size:
                w, h = self.frame_size
                dw = min(dw, float(w))
                dh = min(dh, float(h))
                cx = min(max(cx, dw / 2), max(dw / 2, w - dw / 2))
                cy = min(max(cy, dh / 2), max(dh / 2, h - dh / 2))
            self.kf.x[0], self.kf.x[1] = cx, cy
            self.bbox = [cx - dw / 2, cy - dh / 2, cx + dw / 2, cy + dh / 2]
            self.lock_size = (dw, dh)
            self.class_name = str(det.get("class_name") or "objeto")
            if det.get("confidence") is not None:
                self.confidence = float(det["confidence"])
            self._snap_done = True
            if self._prev_gray is not None and self.state == "TRACKING":
                np_ = self._seed_points(self._prev_gray, self.bbox)
                if np_ is not None and len(np_) >= 4:
                    self.pts = np_
            self._cv_reinit = True
            return self._status_locked()

    def apply_async_detections(self, gen: int, dets, ref: dict) -> dict | None:
        """Re-detecção YOLOE fora do loop do ticker (não bloqueia o LK enquanto o modelo roda).
        `ref` é o status no instante em que o frame foi capturado para a detecção: o centro
        atual pode ter andado; aplica-se só o resíduo (detecção - centro de referência)."""
        with self._lock:
            if not self.active or gen != self._gen or self.bbox is None or self.kf is None or not ref:
                return None
            rc = ref.get("center") or []
            rs = ref.get("size_px") or []
            if len(rc) != 2 or len(rs) != 2:
                return None
            d = self._select_detection(dets, float(rc[0]), float(rc[1]), float(rs[0]), float(rs[1]),
                                       int(ref.get("coast") or 0), self.class_name)
            if d is None:
                return None
            b = d.get("bbox") or []
            if len(b) != 4:
                return None
            dcx, dcy = (float(b[0]) + float(b[2])) / 2, (float(b[1]) + float(b[3])) / 2
            ox, oy = dcx - float(rc[0]), dcy - float(rc[1])
            cx, cy = float(self.kf.x[0]) + ox, float(self.kf.x[1]) + oy
            dw, dh = float(b[2]) - float(b[0]), float(b[3]) - float(b[1])
            bw, bh = float(rs[0]), float(rs[1])
            self.kf.update([cx, cy], r_var=16.0)
            cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
            bw = 0.5 * bw + 0.5 * dw
            bh = 0.5 * bh + 0.5 * dh
            if d.get("confidence") is not None:
                self.confidence = float(d["confidence"])
            self.coast = 0
            self.state = "TRACKING"
            if self._prev_gray is not None:
                np_ = self._seed_points(self._prev_gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                if np_ is not None and len(np_) >= 4:
                    self.pts = np_
            self._cv_reinit = True
            if self.frame_size:
                w, h = self.frame_size
                cx = min(max(cx, 0.0), float(w))
                cy = min(max(cy, 0.0), float(h))
            self.bbox = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            return self._status_locked()

    def _lk_measure(self, prev_gray, gray):
        """Retorna (centro_medido, saudavel, novos_pontos, escala, qualidade 0..1)."""
        if self.pts is None or prev_gray is None or prev_gray.shape != gray.shape:
            return None, False, None, 1.0, 0.0
        try:
            nxt, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, self.pts, None, **_LK)
            if nxt is None:
                return None, False, None, 1.0, 0.0
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **_LK)
        except Exception:
            return None, False, None, 1.0, 0.0
        p0 = self.pts.reshape(-1, 2)
        p1 = nxt.reshape(-1, 2)
        fb = np.linalg.norm(p0 - back.reshape(-1, 2), axis=1)
        # err e o erro fotometrico do patch LK: em JPEG (q<=78) fica ~4-9 mesmo com movimento
        # correto; o limite antigo (3.0) rejeitava quase todos os pontos e jogava em COAST.
        good = (status.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.5) & (err.reshape(-1) < 12.0)
        # alvos pequenos têm poucos cantos (~4-15): exige 4 bons em vez de 6 fixos
        min_good = 4 if len(p0) <= 24 else 6
        if int(good.sum()) < min_good or float(good.mean()) < 0.35:
            return None, False, None, 1.0, 0.0
        gp0, gp1 = p0[good], p1[good]
        disp = np.median(gp1 - gp0, axis=0)
        quality = 1.0
        center = np.array([(self.bbox[0] + self.bbox[2]) / 2 + disp[0],
                           (self.bbox[1] + self.bbox[3]) / 2 + disp[1]])
        # escala pelo espalhamento dos pontos (limitada por frame)
        scale = 1.0
        try:
            rx = float(np.std(gp1[:, 0]) / max(1e-6, np.std(gp0[:, 0])))
            ry = float(np.std(gp1[:, 1]) / max(1e-6, np.std(gp0[:, 1])))
            scale = float(min(1.02, max(0.98, math.sqrt(max(0.0, rx * ry)))))
        except Exception:
            scale = 1.0
        return center, True, gp1.reshape(-1, 1, 2).astype(np.float32), scale, quality

    def release(self) -> dict:
        with self._lock:
            self.reset()
            return self._status_locked()

    def _status_locked(self) -> dict:
        return {
            "active": bool(self.active),
            "state": self.state,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": [round(float(v), 1) for v in self.bbox] if self.bbox else None,
            "center": [round(float(self.kf.x[0]), 1), round(float(self.kf.x[1]), 1)] if self.kf is not None else None,
            "coast": int(self.coast),
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "has_template": bool(self._template_b64),
            "cv_tracker": self._cv_name,
            "target_enu": self._target_enu,
            "size_px": [round(float(self.bbox[2] - self.bbox[0]), 1), round(float(self.bbox[3] - self.bbox[1]), 1)] if self.bbox else None,
            "lock_size_px": [round(float(self.lock_size[0]), 1), round(float(self.lock_size[1]), 1)] if self.lock_size else None,
        }

    def status_dict(self) -> dict:
        with self._lock:
            return self._status_locked()
