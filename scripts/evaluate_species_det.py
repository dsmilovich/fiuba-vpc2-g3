"""Detección POR ESPECIE en el test gold: detector directo de 6 clases vs dos etapas.

GT: cajas del test gold con especie etiquetada a ciegas (data/species_test/items.json,
árboles >= 40 px). Las cajas sin especie (< 40 px, 'indeterminado') se marcan como
iscrowd=1 en COCO: una predicción sobre ellas no suma ni resta.

  * dos etapas : detector de árbol (agnóstico) + clasificador de especie. Cada caja
                 >= 40 px se emite una vez por especie con score = conf * p(especie)
                 (salida multi-etiqueta estándar de un clasificador en cascada).
  * directo    : detector de 6 clases; se emiten sus cajas de las 5 especies.

Métrica: mAP50 y AP50 por especie (COCO), sobre los recortes del test con la misma
regla de recorte de evaluate_crops.py.

    python scripts/evaluate_species_det.py --det runs/r1_y26m/weights/best.pt \
        --species runs/species_dinov2s/best.pt --name two_stage
    python scripts/evaluate_species_det.py --det runs/r2_y26m_sp6_bal/weights/best.pt --name direct_bal
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiled_infer import TiledDetector  # noqa: E402
from video_pipeline import SPECIES, SpeciesClassifier  # noqa: E402

LETTER = {"P": 0, "C": 1, "N": 2, "L": 3, "S": 4, "I": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--species", default=None, help="si se da: modo dos etapas")
    ap.add_argument("--root", type=Path, default=ROOT / "data/eval_test")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--min-side", type=int, default=40)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    crops = json.loads((args.root / "crops.json").read_text())
    gt = json.loads((args.root / "gt_boxes.json").read_text())
    items = json.loads((ROOT / "data/species_test/items.json").read_text())
    labels = np.load(ROOT / "data/species_test/labels.npy")
    # especie por COORDENADAS (los índices de caja cambian si se audita el GT)
    off = {c["name"]: c["offset"] for c in crops}
    sp = {(x["crop"], tuple(round(v - o, 1) for v, o in zip(x["xyxy_frame"], off[x["crop"]] * 2))):
          int(labels[x["idx"]]) for x in items}

    det = TiledDetector(args.det, tile=args.tile, overlap=args.overlap, conf=0.01, imgsz=args.imgsz)
    clf = SpeciesClassifier(args.species) if args.species else None
    n_det_cls = len(det.names)

    images, anns, dets = [], [], []
    cache = {}
    for i, c in enumerate(crops):
        fp = c["frame"]
        if fp not in cache:
            frame = cv2.imread(str(fp if Path(fp).is_absolute() else ROOT / fp))
            b, s, k = det(frame)
            if clf is not None:
                P = np.zeros((len(b), 6))
                big = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) >= args.min_side
                if big.any():
                    P[big] = clf(frame, b[big])
                rows = [(bb, ss * P[j, cc], cc) for j, (bb, ss) in enumerate(zip(b, s)) if big[j]
                        for cc in range(5)]
            else:
                assert n_det_cls == 6, "el detector directo debe tener 6 clases"
                rows = [(bb, ss, int(kk)) for bb, ss, kk in zip(b, s, k) if kk < 5]
            cache[fp] = rows
        x0, y0 = c["offset"]
        S = c["size"]
        g = gt[c["name"]]
        images.append({"id": i, "width": S, "height": S})
        for j, bx in enumerate(g["boxes"]):
            x1, y1, x2, y2 = bx["xyxy"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in g.get("ignore", [])):
                continue
            lab = sp.get((c["name"], tuple(round(v, 1) for v in bx["xyxy"])), 5)
            crowd = int(lab == 5)
            for cc in ([lab] if not crowd else range(5)):  # ignorada para todas las especies
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(cc), "iscrowd": crowd,
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
        for bb, ss, cc in cache[fp]:
            p = (np.asarray(bb) - [x0, y0, x0, y0]).clip(0, S)
            a0 = (bb[2] - bb[0]) * (bb[3] - bb[1])
            a1 = (p[2] - p[0]) * (p[3] - p[1])
            if a1 < 0.2 * max(a0, 1e-6) or ss < 1e-4:
                continue
            dets.append({"image_id": i, "category_id": int(cc), "score": float(ss),
                         "bbox": [float(p[0]), float(p[1]), float(p[2] - p[0]), float(p[3] - p[1])]})

    with contextlib.redirect_stdout(io.StringIO()):
        C = COCO()
        C.dataset = {"images": images, "annotations": anns,
                     "categories": [{"id": k, "name": n} for k, n in enumerate(SPECIES[:5])]}
        C.createIndex()
        E = COCOeval(C, C.loadRes(dets), "bbox")
        E.params.maxDets = [100, 300, 1000]
        E.evaluate()
        E.accumulate()
        E.summarize()
    prec = E.eval["precision"]  # [T, R, K, A, M]
    ap50 = {}
    for k, n in enumerate(SPECIES[:5]):
        pk = prec[0, :, k, 0, -1]
        pk = pk[pk > -1]
        ap50[n] = float(pk.mean()) if len(pk) else None
    n_gt = {n: int(sum(1 for a in anns if a["category_id"] == k and not a["iscrowd"]))
            for k, n in enumerate(SPECIES[:5])}
    res = {"name": args.name, "det": args.det, "species": args.species, "mAP50": float(E.stats[1]),
           "mAP50_95": float(E.stats[0]), "AP50_per_species": ap50, "gt_per_species": n_gt}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / "results" / f"species_det_test__{args.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / "results" / "preds").mkdir(exist_ok=True)  # para scripts/bootstrap_species.py
    (ROOT / "results" / "preds" / f"species_det_test__{args.name}.json").write_text(
        json.dumps({"images": images, "annotations": anns, "dets": dets}))


if __name__ == "__main__":
    main()
