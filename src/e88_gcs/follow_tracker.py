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
    """Kalman de imagem em 2 modos (dt=1 frame):
    - use_accel=True (melhorias): pos/vel/acel — prevê curva;
    - use_accel=False (clássico): pos/vel — prevê reta."""

    def __init__(self, x: float, y: float, use_accel: bool = True):
        self.use_accel = bool(use_accel)
        if self.use_accel:
            self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0], float)
            self.P = np.diag([4.0, 4.0, 25.0, 25.0, 9.0, 9.0])
            self.Q = np.diag([0.02, 0.02, 0.2, 0.2, 0.8, 0.8])
            self.F = np.array([[1, 0, 1, 0, 0.5, 0],
                               [0, 1, 0, 1, 0, 0.5],
                               [0, 0, 1, 0, 1, 0],
                               [0, 0, 0, 1, 0, 1],
                               [0, 0, 0, 0, 1, 0],
                               [0, 0, 0, 0, 0, 1]], float)
            self.H = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], float)
        else:
            self.x = np.array([x, y, 0.0, 0.0], float)
            self.P = np.diag([4.0, 4.0, 25.0, 25.0])
            self.Q = np.diag([0.05, 0.05, 0.8, 0.8])
            self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
            self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self._n = len(self.x)

    def predict(self):
        self.x = self.F @ self.x
        # travas de segurança p/ coast longo não explodir
        self.x[2:4] = np.clip(self.x[2:4], -120.0, 120.0)
        if self.use_accel:
            self.x[4:6] = np.clip(self.x[4:6], -30.0, 30.0)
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
        self.P = (np.eye(self._n) - K @ self.H) @ self.P


_LK_ENH = dict(winSize=(31, 31), maxLevel=4,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
_LK_LEGACY = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class FollowTracker:
    """Trava um objeto (bbox+classe) e o segue na imagem. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # Melhorias ligáveis: LK em grade+inliers guiados, Kalman com aceleração, R adaptativo,
        # reaquisição por template. Medição no cenário de oclusão (bench_follow): o clássico
        # (cantos + mediana + Kalman CV) foi melhor (erro 22 vs 94 px) — por isso o padrão é
        # DESLIGADO; a opção continua p/ teste A/B. Vale a partir do próximo lock.
        self.enhanced: bool = False
        self.reset()

    def configure(self, enhanced: bool | None = None) -> dict:
        with self._lock:
            if enhanced is not None:
                self.enhanced = bool(enhanced)
            return self._status_locked()

    def reset(self) -> None:
        with self._lock:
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
            self._template_arr = None
            self._hist: list[float] | None = None
            self._target_enu: list[float] | None = None
            self._target_size: list[float] | None = None
            self._last_err_px: float | None = None
            self._prev_gray = None
            self._frame_idx = 0

    @property
    def active(self) -> bool:
        return self.state != "IDLE"

    # ---------- lock ----------
    def _seed_points(self, gray, box):
        x1, y1, x2, y2 = [float(v) for v in box]
        mask = np.zeros(gray.shape, np.uint8)
        h, w = gray.shape[:2]
        cv2.rectangle(mask, (max(0, int(x1 + 4)), max(0, int(y1 + 4))),
                      (min(w - 1, int(x2 - 4)), min(h - 1, int(y2 - 4))), 255, -1)
        if not mask.any():
            return None
        pts = cv2.goodFeaturesToTrack(gray, 120, 0.01, 8, mask=mask)
        if getattr(self, "enhanced", True):
            # grade regular dentro da caixa: garante pontos mesmo em regiões fracas de canto
            gx = np.arange(x1 + 8, x2 - 4, 14, dtype=np.float32)
            gy = np.arange(y1 + 8, y2 - 4, 14, dtype=np.float32)
            if len(gx) and len(gy):
                grid = np.array([[float(px), float(py)] for py in gy for px in gx], np.float32).reshape(-1, 1, 2)
                pts = grid if pts is None else np.vstack([pts, grid])
        return pts

    def lock(self, frame_bgr, point_xy, detections=None) -> dict:
        with self._lock:
            self.reset()
            h, w = frame_bgr.shape[:2]
            self.frame_size = (int(w), int(h))
            px, py = float(point_xy[0]), float(point_xy[1])
            best = None
            for d in (detections or []):
                b = d.get("bbox") or []
                if len(b) != 4:
                    continue
                if b[0] - 2 <= px <= b[2] + 2 and b[1] - 2 <= py <= b[3] + 2:
                    dist = math.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
                    if best is None or dist < best[0]:
                        best = (dist, d)
            if best is not None:
                d = best[1]
                self.bbox = [float(v) for v in d["bbox"]]
                self.class_name = str(d.get("class_name") or "objeto")
                self.confidence = float(d["confidence"]) if d.get("confidence") is not None else None
            else:
                bw, bh = 150.0, 110.0
                x1 = min(max(0.0, px - bw / 2), max(0.0, w - bw))
                y1 = min(max(0.0, py - bh / 2), max(0.0, h - bh))
                self.bbox = [x1, y1, min(float(w), x1 + bw), min(float(h), y1 + bh)]
                self.class_name = "ponto"
            bw = self.bbox[2] - self.bbox[0]
            bh = self.bbox[3] - self.bbox[1]
            self.lock_size = (bw, bh)
            cx = (self.bbox[0] + self.bbox[2]) / 2
            cy = (self.bbox[1] + self.bbox[3]) / 2
            self.kf = Kalman2D(cx, cy, use_accel=self.enhanced)
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            self._prev_gray = gray
            self._frame_idx = 0
            self.pts = self._seed_points(gray, self.bbox)
            self._capture_signature(frame_bgr)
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
            self._template_arr = gray48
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
            pred = self.kf.predict()
            if meas is not None and healthy:
                # R adaptativo: medição LK fraca (poucos inliers) vale menos no Kalman
                self.kf.update(meas, r_var=4.0 + (1.0 - quality) * 20.0)
                self.coast = 0
                self.state = "TRACKING"
                cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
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
                gate = min(320.0, 100.0 + self.coast * 10.0)
                best = None
                for d in dets:
                    if self.class_name and self.class_name != "ponto" and str(d.get("class_name")) != self.class_name:
                        continue
                    b = d.get("bbox") or []
                    if len(b) != 4:
                        continue
                    dcx, dcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    dist = math.hypot(dcx - cx, dcy - cy)
                    if self.class_name == "ponto":
                        # lock por ponto: qualquer classe vale, mas exige sobreposição com a
                        # caixa prevista (senão uma detecção vizinha sequestra a trava)
                        ix1, iy1 = max(b[0], cx - bw / 2), max(b[1], cy - bh / 2)
                        ix2, iy2 = min(b[2], cx + bw / 2), min(b[3], cy + bh / 2)
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        union = bw * bh + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
                        if union <= 0 or inter / union < 0.20:
                            continue
                    if dist < gate and (best is None or dist < best[0]):
                        best = (dist, d)
                if best is not None:
                    d = best[1]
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
            # reaquisição por template (só melhorias): procura o desenho do lock na ROI ao redor
            # da previsão do Kalman — recupera de oclusão mesmo quando o YOLO não detecta a classe.
            if getattr(self, "enhanced", True) and self.state in ("COAST", "LOST") and self.coast >= 3 and self._template_arr is not None:
                found = self._template_search(gray, cx, cy, bw, bh)
                if found is not None:
                    score, tcx, tcy = found
                    if score > 0.55:
                        self.kf.update([tcx, tcy], r_var=25.0)
                        cx, cy = float(self.kf.x[0]), float(self.kf.x[1])
                        self.coast = 0
                        self.state = "TRACKING"
                        new_pts = self._seed_points(gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                        if new_pts is not None and len(new_pts) >= 4:
                            self.pts = new_pts
            # re-semeia so em tracking saudavel
            if self.state == "TRACKING" and (self.pts is None or len(self.pts) < 8):
                np_ = self._seed_points(gray, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                if np_ is not None and len(np_) >= 4:
                    self.pts = np_
            cx = min(max(cx, 0.0), float(w))
            cy = min(max(cy, 0.0), float(h))
            self.bbox = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            self._prev_gray = gray
            return self._status_locked()

    def _template_search(self, gray, cx: float, cy: float, bw: float, bh: float):
        """matchTemplate (TM_CCOEFF_NORMED) do template do lock numa ROI ao redor da previsão.
        Retorna (score, centro_x, centro_y) em coords da imagem, ou None. Template limitado a
        ~72 px no maior lado (busca barata); ROI = caixa prevista expandida ~2,2x."""
        try:
            tw = max(12, int(round(bw))); th = max(12, int(round(bh)))
            s = min(1.0, 72.0 / max(tw, th))
            tw2, th2 = max(8, int(round(tw * s))), max(8, int(round(th * s)))
            tmpl = cv2.resize(self._template_arr, (tw2, th2), interpolation=cv2.INTER_AREA)
            h, w = gray.shape[:2]
            x1 = int(max(0, cx - bw * 1.1)); x2 = int(min(w, cx + bw * 1.1))
            y1 = int(max(0, cy - bh * 1.1)); y2 = int(min(h, cy + bh * 1.1))
            if x2 - x1 < tw2 + 4 or y2 - y1 < th2 + 4:
                return None
            roi = gray[y1:y2, x1:x2]
            if s < 0.99:
                roi_s = cv2.resize(roi, (max(tw2 + 2, int(round((x2 - x1) * s))),
                                         max(th2 + 2, int(round((y2 - y1) * s)))),
                                   interpolation=cv2.INTER_AREA)
            else:
                roi_s = roi
            if roi_s.shape[0] < th2 or roi_s.shape[1] < tw2:
                return None
            res = cv2.matchTemplate(roi_s, tmpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(res)
            tcx = x1 + (loc[0] + tw2 / 2.0) / s
            tcy = y1 + (loc[1] + th2 / 2.0) / s
            return float(best), float(tcx), float(tcy)
        except Exception:
            return None

    def _lk_measure(self, prev_gray, gray):
        """Retorna (centro_medido, saudavel, novos_pontos, escala, qualidade 0..1)."""
        if self.pts is None or prev_gray is None or prev_gray.shape != gray.shape:
            return None, False, None, 1.0, 0.0
        enh = bool(getattr(self, "enhanced", True))
        lk = _LK_ENH if enh else _LK_LEGACY
        try:
            nxt, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, self.pts, None, **lk)
            if nxt is None:
                return None, False, None, 1.0, 0.0
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **lk)
        except Exception:
            return None, False, None, 1.0, 0.0
        p0 = self.pts.reshape(-1, 2)
        p1 = nxt.reshape(-1, 2)
        fb = np.linalg.norm(p0 - back.reshape(-1, 2), axis=1)
        fb_max = 2.0 if enh else 1.5
        good = (status.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < fb_max) & (err.reshape(-1) < 3.0)
        if int(good.sum()) < 6 or (not enh and float(good.mean()) < 0.4):
            return None, False, None, 1.0, 0.0
        gp0, gp1 = p0[good], p1[good]
        if enh:
            all_disp = gp1 - gp0
            med = np.median(all_disp, axis=0)
            # refinamento por inliers: descarta deslocamentos fora do movimento dominante (fundo/oclusor)
            resid = np.linalg.norm(all_disp - med, axis=1)
            inl = resid < 2.5
            # guia pelo Kalman: se a velocidade prevista é clara, exige também proximidade dela
            # (separa o cluster do alvo do cluster do fundo quando a mediana cai no lugar errado)
            try:
                if self.kf is not None and float(np.linalg.norm(self.kf.x[2:4])) > 1.0:
                    exp_disp = self.kf.x[2:4] + (0.5 * self.kf.x[4:6] if getattr(self.kf, "use_accel", False) else 0.0)
                    inl_exp = inl & (np.linalg.norm(all_disp - exp_disp, axis=1) < 4.0)
                    if int(inl_exp.sum()) >= 6:
                        inl = inl_exp
            except Exception:
                pass
            if int(inl.sum()) < 6 or float(inl.mean()) < 0.35:
                return None, False, None, 1.0, 0.0
            gp0, gp1 = gp0[inl], gp1[inl]
            disp = np.mean(gp1 - gp0, axis=0)
            quality = float(min(1.0, inl.mean() * (len(gp0) / 60.0) + 0.25 * inl.mean()))
        else:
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
            "enhanced": bool(getattr(self, "enhanced", True)),
            "has_template": bool(self._template_b64),
            "target_enu": self._target_enu,
            "size_px": [round(float(self.bbox[2] - self.bbox[0]), 1), round(float(self.bbox[3] - self.bbox[1]), 1)] if self.bbox else None,
            "lock_size_px": [round(float(self.lock_size[0]), 1), round(float(self.lock_size[1]), 1)] if self.lock_size else None,
        }

    def status_dict(self) -> dict:
        with self._lock:
            return self._status_locked()
