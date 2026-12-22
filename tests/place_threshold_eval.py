import sys, math, tempfile
from pathlib import Path
sys.path.insert(0, r"C:\Users\Admin\AppData\Local\Temp\opencode\e88_gcs_pro_work\src")
sys.path.insert(0, r"C:\Users\Admin\AppData\Local\Temp\opencode\e88_gcs_pro_work\tests")
import numpy as np
from e88_gcs.place_recognition import PlaceEmbedder, PlaceGallery
from place_validation import make_room, render

pal_a = ((90, 80, 70), (40, 45, 60), (190, 140, 70), (70, 100, 170))
pal_b = ((60, 110, 80), (70, 50, 80), (150, 200, 210), (200, 90, 120))
pal_c = ((20, 20, 20), (240, 240, 240), (30, 160, 160), (160, 30, 160))
pal_d = ((200, 200, 120), (120, 60, 30), (80, 80, 220), (220, 80, 80))
rooms = {"A": make_room(11, pal_a), "B": make_room(29, pal_b), "C": make_room(77, pal_c), "D": make_room(53, pal_d)}
emb = PlaceEmbedder()
tmp = Path(tempfile.mkdtemp(prefix="place_thr_"))
gal = PlaceGallery(tmp, embedder=emb)
cam = (0.0, 0.0, 1.6)
for i, a in enumerate([-75, -45, -15, 15, 45, 75]):
    gal.add("sala_a", image=render(rooms["A"], cam, a, pitch_deg=-4 + (i % 3) * 2, seed=10 + i), pose_enu=[a / 10.0, 2.0, 1.6], yaw_deg=a)
same_scores, unknown_scores = [], []
for a in [-60, -30, 0, 30, 60]:
    im = render(rooms["A"], cam, a, pitch_deg=-3, seed=700 + a)
    r = gal.recognize(image=im, min_score=0.0)
    same_scores.append((a, r["similarity"], r["similarity_raw"], r["matched"] if False else None))
for nm in ("B", "C", "D"):
    for a in [-60, -30, 0, 30, 60]:
        im = render(rooms[nm], cam, a, pitch_deg=-3, seed=800 + a)
        r = gal.recognize(image=im, min_score=0.0)
        unknown_scores.append((nm, a, r["similarity"], r["similarity_raw"]))
ss = [s[1] for s in same_scores]
us = [u[2] for u in unknown_scores]
print("SAME (sala_a nova em angulos variados):", [(a, sim) for a, sim, raw, _ in same_scores])
print(f"  same: min={min(ss):.3f} mean={np.mean(ss):.3f} max={max(ss):.3f}")
print(f"  unknown: min={min(us):.3f} mean={np.mean(us):.3f} max={max(us):.3f}")
for t in (0.35, 0.40, 0.45, 0.50, 0.55):
    tpr = sum(1 for v in ss if v >= t) / len(ss)
    fpr = sum(1 for v in us if v >= t) / len(us)
    print(f"  threshold {t:.2f}: aceita mesma cena {tpr*100:.0f}% · falso positivo {fpr*100:.0f}%")
