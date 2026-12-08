"""Tipología de falsos positivos al umbral de operación (results/preds de evaluate_crops.py).

dup: duplica un árbol ya emparejado (IoU>=0.5); group: cubre >=2 árboles del GT (>70 % de
cada uno); partial: solapa un árbol (IoU 0.1-0.5, caja mal ajustada o fragmento); bg: fondo.
    python scripts/fp_analysis.py  -> results/fp_analysis.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (A[:, None] + B[None] - inter + 1e-9), inter / (B[None] + 1e-9)


def analyse(d):
    cats = {"dup": 0, "group": 0, "partial": 0, "bg": 0}
    for im in d["images"]:
        G = np.array([xyxy(a["bbox"]) for a in d["annotations"] if a["image_id"] == im["id"]]).reshape(-1, 4)
        D = sorted([x for x in d["dets"] if x["image_id"] == im["id"] and x["score"] >= d["conf"]],
                   key=lambda x: -x["score"])
        P = np.array([xyxy(x["bbox"]) for x in D]).reshape(-1, 4)
        if not len(P):
            continue
        I, cov = iou(P, G) if len(G) else (np.zeros((len(P), 0)), np.zeros((len(P), 0)))
        used = set()
        for i in range(len(P)):
            j = int(I[i].argmax()) if I.shape[1] else -1
            if j >= 0 and I[i, j] >= 0.5 and j not in used:
                used.add(j)
            elif I.shape[1] and (cov[i] > 0.7).sum() >= 2:
                cats["group"] += 1
            elif j >= 0 and I[i, j] >= 0.5:
                cats["dup"] += 1
            elif I.shape[1] and I[i].max() >= 0.1:
                cats["partial"] += 1
            else:
                cats["bg"] += 1
    return {"FP": sum(cats.values()), **cats}


out = {}
for split, suf in (("test", "_fixed"), ("val", "")):
    for m in ("c_rtdetr", "c_y26m", "c_y26m_native", "gdino"):
        f = ROOT / f"results/preds/eval_{split}__{m}{suf}.json"
        if not f.exists():  # p. ej. Grounding DINO no evaluado
            continue
        out[f"{split}__{m}"] = r = analyse(json.loads(f.read_text()))
        print(split, m, r)
(ROOT / "results/fp_analysis.json").write_text(json.dumps(out, indent=1))
