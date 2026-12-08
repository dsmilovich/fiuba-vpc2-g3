"""Evaluación a nivel FRAME COMPLETO (4K) con inferencia por tiles.

Métricas (todas sobre frames enteros, no sobre tiles, para reflejar el uso real):
  * COCO: mAP@50, mAP@50-95, AP por tamaño (small < 32², medium, large > 96² px)
  * AP@50 por clase
  * Precisión / Recall / F1 @IoU 0.5 en el umbral de confianza que maximiza F1
    (el umbral se elige en VAL y se reutiliza en TEST con --conf)
  * Conteo: MAE y error relativo (MAPE) del número de árboles por frame
  * Latencia: ms por frame 4K (inferencia por tiles en batch, GPU)

Uso:
    python scripts/evaluate.py --weights runs/y26m/weights/best.pt --split val
    python scripts/evaluate.py --weights ... --split test --conf 0.31 --agnostic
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
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tiled_infer import TiledDetector  # noqa: E402


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match(pred, gt, thr=0.5):
    """Matching greedy por score. Devuelve TP, FP, FN (clase-agnóstico)."""
    if len(pred) == 0:
        return 0, 0, len(gt)
    if len(gt) == 0:
        return 0, len(pred), 0
    iou = iou_matrix(pred, gt)
    used = np.zeros(len(gt), bool)
    tp = 0
    for i in range(len(pred)):  # pred ya viene ordenado por score
        j = np.argmax(np.where(used, -1, iou[i]))
        if iou[i, j] >= thr and not used[j]:
            used[j] = True
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def coco_eval(gt_json, dets, agnostic=False, cat_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(gt_json)
        if agnostic:
            for a in gt.dataset["annotations"]:
                a["category_id"] = 0
            gt.dataset["categories"] = [{"id": 0, "name": "arbol"}]
            gt.createIndex()
        dt = gt.loadRes(dets) if dets else None
    if dt is None:
        return {}
    E = COCOeval(gt, dt, "bbox")
    E.params.maxDets = [100, 500, 2000]
    if cat_ids is not None:
        E.params.catIds = cat_ids
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats
    out = {"mAP50_95": s[0], "mAP50": s[1], "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5]}
    # AP50 por clase
    prec = E.eval["precision"]  # [T, R, K, A, M]
    per = {}
    for k, cid in enumerate(E.params.catIds):
        p = prec[0, :, k, 0, -1]
        per[gt.cats[cid]["name"]] = float(np.mean(p[p > -1])) if np.any(p > -1) else float("nan")
    out["AP50_per_class"] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/dataset_det"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--conf", type=float, default=None, help="umbral fijo (si no, se busca el de mejor F1)")
    ap.add_argument("--agnostic", action="store_true", help="evaluar detección 'árbol' sin especie")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    gt_json = str(args.data_dir / f"frames_{args.split}.json")
    gt = json.loads(Path(gt_json).read_text())
    det = TiledDetector(args.weights, tile=args.tile, overlap=args.overlap, conf=0.01)
    dets, per_frame, times = [], [], []
    for im in gt["images"]:
        frame = cv2.imread(im["file_name"])
        if not times:  # warm-up
            det(frame)
        t0 = time.perf_counter()
        b, s, c = det(frame)
        import torch
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        o = np.argsort(-s)
        b, s, c = b[o], s[o], c[o]
        for bb, ss, cc in zip(b, s, c):
            dets.append({"image_id": im["id"], "category_id": 0 if args.agnostic else int(cc),
                         "bbox": [float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])],
                         "score": float(ss)})
        g = np.array([a["bbox"] for a in gt["annotations"] if a["image_id"] == im["id"]], float).reshape(-1, 4)
        g[:, 2:] += g[:, :2]
        per_frame.append((b, s, g))

    res = {"weights": args.weights, "split": args.split, "frames": len(gt["images"]),
           "gt_boxes": len(gt["annotations"]), "agnostic": args.agnostic}
    res.update(coco_eval(gt_json, dets, agnostic=args.agnostic))
    # Barrido de umbral: P/R/F1 y conteo (clase-agnóstico, que es lo que importa para contar)
    grid = [args.conf] if args.conf is not None else list(np.round(np.arange(0.05, 0.9, 0.025), 3))
    best = None
    for thr in grid:
        TP = FP = FN = 0
        cerr = []
        for b, s, g in per_frame:
            k = s >= thr
            tp, fp, fn = match(b[k], g)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            cerr.append((k.sum() - len(g), len(g)))
        P = TP / max(TP + FP, 1)
        R = TP / max(TP + FN, 1)
        F1 = 2 * P * R / max(P + R, 1e-9)
        e = np.array(cerr, float)
        row = {"conf": float(thr), "precision": P, "recall": R, "F1": F1,
               "count_MAE": float(np.mean(np.abs(e[:, 0]))),
               "count_MAPE": float(np.mean(np.abs(e[:, 0]) / np.maximum(e[:, 1], 1))),
               "count_bias": float(np.mean(e[:, 0]))}
        if best is None or row["F1"] > best["F1"]:
            best = row
    res["at_best_conf"] = best
    res["latency_ms_per_4k_frame"] = 1000 * float(np.median(times))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    out = args.out or Path(args.weights).parents[1] / f"eval_{args.split}{'_agn' if args.agnostic else ''}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
