"""Figura cualitativa: un cuadro de prueba con el sistema final (modo completo),
cajas coloreadas por especie (gris = sin clasificar). -> results/fig_ejemplo.jpg
    python scripts/make_figure.py --frame <cuadro de prueba>
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiled_infer import TiledDetector  # noqa: E402
from video_pipeline import SpeciesClassifier  # noqa: E402

COL = [(40, 40, 220), (200, 120, 0), (0, 200, 255), (60, 200, 60), (40, 90, 140)]  # BGR por especie
NAMES = ["pino", "cipres/cedro", "nativa", "latifoliada", "seco"]

ap = argparse.ArgumentParser()
ap.add_argument("--frame", required=True)
ap.add_argument("--conf", type=float, default=0.175)  # umbral de operación elegido en validación
ap.add_argument("--crop", type=int, nargs=4, default=None, help="x0 y0 x1 y1 de la región a mostrar")
ap.add_argument("--width", type=int, default=1800)
ap.add_argument("--det", default=str(ROOT / "runs/c_y26m/weights/best.pt"))
ap.add_argument("--species", default=str(ROOT / "runs/species_dinov2s/best.pt"))
ap.add_argument("--out", default=str(ROOT / "results/fig_ejemplo.jpg"))
a = ap.parse_args()
fr = cv2.imread(a.frame)
det = TiledDetector(a.det, tile=640, overlap=160, conf=a.conf, imgsz=1280)
clf = SpeciesClassifier(a.species)
b, s, _ = det(fr)
big = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) >= 40
lab = np.full(len(b), 5)
if big.any():
    lab[big] = clf(fr, b[big]).argmax(1)
out = fr.copy()
for (x1, y1, x2, y2), c in zip(b.astype(int), lab):
    cv2.rectangle(out, (x1, y1), (x2, y2), COL[c] if c < 5 else (170, 170, 170), 3)
if a.crop:
    x0, y0, x1, y1 = a.crop
    out = out[y0:y1, x0:x1]
h = int(out.shape[0] * a.width / out.shape[1])
out = cv2.resize(out, (a.width, h), interpolation=cv2.INTER_AREA)
cv2.rectangle(out, (8, 8), (290, 262), (255, 255, 255), -1)
y = 18
for n, c in zip(NAMES + ["sin clasificar"], COL + [(170, 170, 170)]):
    cv2.rectangle(out, (20, y), (50, y + 30), c, -1)
    cv2.putText(out, n, (62, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2, cv2.LINE_AA)
    y += 40
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(len(b), "árboles;", {n: int((lab == k).sum()) for k, n in enumerate(NAMES + ["sin clasificar"])})
