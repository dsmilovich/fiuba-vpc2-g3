"""Evaluación sobre el ground truth "gold" (recortes 640x640 anotados con cuidado).

Para reflejar el uso real, el detector corre sobre el FRAME 4K COMPLETO (inferencia
por tiles) y luego se toman las predicciones cuyo centro cae dentro de cada recorte.
Las cajas (GT y predichas) con centro en zonas "ignore" (bosque indistinguible,
guía de etiquetado regla 5) no cuentan ni como acierto ni como error.

Métricas: COCO mAP@50, mAP@50-95, AP por tamaño (small < 32² px, medium, large > 96²),
Precisión/Recall/F1 @IoU 0.5 en el umbral que maximiza F1 (o --conf fijo), error
de conteo por recorte (MAE, MAPE, sesgo) y latencia por frame 4K.

    python scripts/evaluate_crops.py --weights runs/x/weights/best.pt --root data/eval_test --conf 0.3
    python scripts/evaluate_crops.py --zeroshot gdino --root data/eval_test     # baseline zero-shot
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import match  # noqa: E402


def in_zones(b, zones):
    if len(b) == 0 or not zones:
        return np.zeros(len(b), bool)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    m = np.zeros(len(b), bool)
    for x1, y1, x2, y2 in zones:
        m |= (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    return m


def make_detector(args):
    if args.zeroshot:
        from autolabel import ZeroShotTreeDetector
        from PIL import Image
        zs = ZeroShotTreeDetector(args.zeroshot, "tree.")

        def run(frame_bgr):
            img = Image.fromarray(frame_bgr[:, :, ::-1])
            b, s = zs.detect_tiled(img, tile=1280, overlap=448, box_thr=0.1)
            return b, s, np.zeros(len(b), int)
        return run
    from tiled_infer import TiledDetector
    return TiledDetector(args.weights, tile=args.tile, overlap=args.overlap, conf=0.01, half=not args.fp32,
                         imgsz=args.imgsz, tta=args.tta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--zeroshot", choices=["gdino", "mmgdino"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--imgsz", type=int, default=None, help="tamaño de entrada a la red (> tile = ampliar)")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    crops = json.loads((args.root / "crops.json").read_text())
    gt = json.loads((args.root / "gt_boxes.json").read_text())
    det = make_detector(args)
    by_frame: dict[str, list] = {}
    for c in crops:
        by_frame.setdefault(c["frame"], []).append(c)

    images, anns, dets, per_crop, times = [], [], [], [], []
    for fp, cs in by_frame.items():
        frame = cv2.imread(str(fp if Path(fp).is_absolute() else ROOT / fp))
        if not times:
            det(frame)  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        b, s, _ = det(frame)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        for c in cs:
            x0, y0 = c["offset"]
            S = c["size"]
            g = gt[c["name"]]
            G = np.array([x["xyxy"] for x in g["boxes"]], float).reshape(-1, 4)
            zones = g.get("ignore", [])
            G = G[~in_zones(G, zones)]
            # El GT del recorte incluye árboles truncados por su borde: las predicciones del
            # frame completo se RECORTAN al recorte y se conservan si >= 20 % de su área cae
            # dentro (filtrar por centro descartaba árboles mayormente visibles).
            P = (b - np.array([x0, y0, x0, y0])).clip(0, S)
            a_full = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            a_in = (P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1])
            k = a_in >= 0.2 * np.maximum(a_full, 1e-6)
            P, ps = P[k], s[k]
            keep = ~in_zones(P, zones)
            P, ps = P[keep], ps[keep]
            o = np.argsort(-ps)
            P, ps = P[o], ps[o]
            iid = len(images)
            images.append({"id": iid, "width": S, "height": S, "file_name": c["name"]})
            for x in G:
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 0, "iscrowd": 0,
                             "bbox": [x[0], x[1], x[2] - x[0], x[3] - x[1]], "area": (x[2] - x[0]) * (x[3] - x[1])})
            for x, sc in zip(P, ps):
                dets.append({"image_id": iid, "category_id": 0, "score": float(sc),
                             "bbox": [float(x[0]), float(x[1]), float(x[2] - x[0]), float(x[3] - x[1])]})
            per_crop.append((P, ps, G))

    with contextlib.redirect_stdout(io.StringIO()):
        C = COCO()
        C.dataset = {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "arbol"}]}
        C.createIndex()
        D = C.loadRes(dets) if dets else None
        E = COCOeval(C, D, "bbox")
        E.params.maxDets = [100, 300, 1000]
        E.evaluate()
        E.accumulate()
        E.summarize()
    st = E.stats
    res = {"model": args.name or args.weights or args.zeroshot, "split": args.root.name,
           "crops": len(per_crop), "gt_trees": len(anns),
           "gt_by_size": {"small": int(sum(a["area"] < 32 ** 2 for a in anns)),
                          "medium": int(sum(32 ** 2 <= a["area"] < 96 ** 2 for a in anns)),
                          "large": int(sum(a["area"] >= 96 ** 2 for a in anns))},
           "mAP50": st[1], "mAP50_95": st[0], "AP_small": st[3], "AP_medium": st[4], "AP_large": st[5],
           "AR_small": st[9], "latency_ms_4k": 1000 * float(np.median(times))}
    grid = [args.conf] if args.conf is not None else [round(x, 3) for x in np.arange(0.05, 0.9, 0.025)]
    best = None
    for thr in grid:
        TP = FP = FN = 0
        ce = []
        for P, ps, G in per_crop:
            k = ps >= thr
            tp, fp, fn = match(P[k], G)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            ce.append((int(k.sum()) - len(G), len(G)))
        Pr, Rc = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
        e = np.array(ce, float)
        row = {"conf": float(thr), "precision": Pr, "recall": Rc, "F1": 2 * Pr * Rc / max(Pr + Rc, 1e-9),
               "TP": TP, "FP": FP, "FN": FN,
               "count_MAE": float(np.abs(e[:, 0]).mean()),
               "count_rel_err_total": float(abs(e[:, 0].sum()) / max(e[:, 1].sum(), 1)),
               "count_bias": float(e[:, 0].mean())}
        if best is None or row["F1"] > best["F1"]:
            best = row
    res["at_conf"] = best
    print(json.dumps(res, indent=1, ensure_ascii=False))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = (f"{res['split']}__{args.name or (Path(str(res['model'])).parts[-3] if args.weights else res['model'])}"
            f"{'' if args.conf is None else '_fixed'}")
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    # predicciones crudas por recorte, para intervalos de confianza por bootstrap (scripts/bootstrap_ci.py)
    (out / "preds").mkdir(exist_ok=True)
    (out / "preds" / f"{stem}.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "dets": dets, "conf": best["conf"]}))


if __name__ == "__main__":
    main()
