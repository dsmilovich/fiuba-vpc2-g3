"""Intervalos de confianza por bootstrap (remuestreo de recortes gold) para métricas de
detección y diferencias PAREADAS entre modelos (mismos recortes remuestreados para ambos).

Lee results/preds/<split>__<nombre>[_fixed].json (escritos por evaluate_crops.py).
    python scripts/bootstrap_ci.py --split test --pairs c_y26m:r1_y26m c_y26m:c_y26m_native
Escribe results/bootstrap_<split>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import match  # noqa: E402


def load(split, name):
    for suf in ("_fixed", ""):
        p = ROOT / "results" / "preds" / f"eval_{split}__{name}{suf}.json"
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"{split}__{name}")


def per_image(d):
    """Agrupa GT y detecciones por recorte -> lista indexada por image_id."""
    n = len(d["images"])
    G = [[] for _ in range(n)]
    D = [[] for _ in range(n)]
    for a in d["annotations"]:
        G[a["image_id"]].append(a["bbox"])
    for x in d["dets"]:
        D[x["image_id"]].append((x["bbox"], x["score"]))
    return G, D


def metrics(G, D, idx, conf):
    """mAP50 y AP_S (COCO) + F1 y error relativo de conteo al umbral fijo, sobre los recortes idx."""
    images, anns, dets = [], [], []
    TP = FP = FN = 0
    dn = gn = 0
    for new, i in enumerate(idx):
        images.append({"id": new, "width": 640, "height": 640})
        for b in G[i]:
            anns.append({"id": len(anns) + 1, "image_id": new, "category_id": 0, "iscrowd": 0,
                         "bbox": b, "area": b[2] * b[3]})
        for b, s in D[i]:
            dets.append({"image_id": new, "category_id": 0, "score": s, "bbox": b})
        g = np.array([[x, y, x + w, y + h] for x, y, w, h in G[i]], float).reshape(-1, 4)
        p = np.array([[x, y, x + w, y + h] for (x, y, w, h), s in D[i] if s >= conf], float).reshape(-1, 4)
        tp, fp, fn = match(p, g)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        dn, gn = dn + len(p), gn + len(g)
    with contextlib.redirect_stdout(io.StringIO()):
        C = COCO()
        C.dataset = {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "arbol"}]}
        C.createIndex()
        E = COCOeval(C, C.loadRes(dets), "bbox")
        E.params.maxDets = [100, 300, 1000]
        E.evaluate()
        E.accumulate()
        E.summarize()
    P, R = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    return {"mAP50": E.stats[1], "AP_small": E.stats[3], "F1": 2 * P * R / max(P + R, 1e-9),
            "count_err": (dn - gn) / max(gn, 1)}


class FastMetrics:
    """Mismas métricas que metrics(), ~100x más rápido y con resultado idéntico.

    COCOeval empareja predicciones y GT imagen por imagen (evaluate) y recién después junta
    todas las imágenes (accumulate). El emparejamiento de un recorte no depende de los demás,
    así que se calcula UNA vez y cada remuestreo sólo repite la acumulación sobre los
    recortes elegidos (con repeticiones), en el mismo orden en que los vería COCOeval.
    """

    def __init__(self, G, D, conf):
        n = len(G)
        images, anns, dets = [], [], []
        self.cnt = []
        for i in range(n):
            images.append({"id": i, "width": 640, "height": 640})
            for b in G[i]:
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 0, "iscrowd": 0,
                             "bbox": b, "area": b[2] * b[3]})
            for b, sc in D[i]:
                dets.append({"image_id": i, "category_id": 0, "score": sc, "bbox": b})
            g = np.array([[x, y, x + w, y + h] for x, y, w, h in G[i]], float).reshape(-1, 4)
            p = np.array([[x, y, x + w, y + h] for (x, y, w, h), sc in D[i] if sc >= conf], float).reshape(-1, 4)
            self.cnt.append((*match(p, g), len(p), len(g)))
        self.cnt = np.array(self.cnt, float)
        with contextlib.redirect_stdout(io.StringIO()):
            C = COCO()
            C.dataset = {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "arbol"}]}
            C.createIndex()
            E = COCOeval(C, C.loadRes(dets), "bbox")
            E.params.maxDets = [100, 300, 1000]
            E.evaluate()
        P = E.params
        self.rec, self.maxdet = P.recThrs, P.maxDets[-1]
        lbl = list(P.areaRngLbl)
        self.ev = {a: [E.evalImgs[lbl.index(a) * n + i] for i in range(n)] for a in ("all", "small")}

    def _ap(self, area, idx, thr):
        E = [e for e in (self.ev[area][i] for i in idx) if e is not None]
        if not E:
            return -1.0
        md = self.maxdet
        sc = np.concatenate([e["dtScores"][0:md] for e in E])
        o = np.argsort(-sc, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][:, 0:md] for e in E], axis=1)[:, o]
        dtig = np.concatenate([e["dtIgnore"][:, 0:md] for e in E], axis=1)[:, o]
        gtig = np.concatenate([e["gtIgnore"] for e in E])
        npig = np.count_nonzero(gtig == 0)
        if npig == 0:
            return -1.0
        tps = np.cumsum(np.logical_and(dtm, ~dtig), axis=1).astype(float)
        fps = np.cumsum(np.logical_and(~dtm.astype(bool), ~dtig), axis=1).astype(float)
        qs = []
        for t in thr:
            tp, fp = tps[t], fps[t]
            rc = tp / npig
            pr = (tp / (fp + tp + np.spacing(1))).tolist()
            for i in range(len(tp) - 1, 0, -1):
                if pr[i] > pr[i - 1]:
                    pr[i - 1] = pr[i]
            q = np.zeros(len(self.rec))
            ii = np.searchsorted(rc, self.rec, side="left")
            try:
                for ri, pi in enumerate(ii):
                    q[ri] = pr[pi]
            except IndexError:
                pass
            qs.append(q)
        return float(np.mean(qs))

    def __call__(self, idx):
        tp, fp, fn, dn, gn = self.cnt[list(idx)].sum(0)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return {"mAP50": self._ap("all", idx, [0]), "AP_small": self._ap("small", idx, range(10)),
                "F1": 2 * P * R / max(P + R, 1e-9), "count_err": (dn - gn) / max(gn, 1)}


def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B -> diferencia A - B pareada")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slow", action="store_true", help="COCOeval completo por remuestreo (verificación)")
    args = ap.parse_args()
    names = sorted(set(args.models) | {m for p in args.pairs for m in p.split(":")})
    data = {m: load(args.split, m) for m in names}
    prep = {m: per_image(d) for m, d in data.items()}
    n_img = len(next(iter(data.values()))["images"])
    assert all(len(d["images"]) == n_img for d in data.values())
    rng = np.random.default_rng(args.seed)
    samples = [rng.integers(0, n_img, n_img) for _ in range(args.n)]
    full = list(range(n_img))
    if args.slow:  # implementación original: un COCOeval completo por remuestreo
        boot = {m: [metrics(*prep[m], s, data[m]["conf"]) for s in samples] for m in names}
        point = {m: metrics(*prep[m], full, data[m]["conf"]) for m in names}
    else:
        fast = {m: FastMetrics(*prep[m], data[m]["conf"]) for m in names}
        boot = {m: [fast[m](s) for s in samples] for m in names}
        point = {m: fast[m](full) for m in names}
    keys = ["mAP50", "AP_small", "F1", "count_err"]
    out = {"split": args.split, "crops": n_img, "n_boot": args.n, "models": {}, "pairs": {}}
    for m in names:
        # AP_S = -1 si un remuestreo no tiene árboles chicos: se descarta ese remuestreo
        out["models"][m] = {k: {"point": point[m][k],
                                "ci95": ci([b[k] for b in boot[m] if k == "count_err" or b[k] >= 0])} for k in keys}
    for p in args.pairs:
        a, b = p.split(":")
        out["pairs"][p] = {}
        for k in keys:
            diff = [x[k] - y[k] for x, y in zip(boot[a], boot[b]) if k == "count_err" or (x[k] >= 0 and y[k] >= 0)]
            lo, hi = ci(diff)
            out["pairs"][p][k] = {"diff": point[a][k] - point[b][k], "ci95": [lo, hi],
                                  "p_A_better": float(np.mean([d > 0 for d in diff]))}
    (ROOT / "results" / f"bootstrap_{args.split}.json").write_text(json.dumps(out, indent=1))
    for m in names:
        print(f"{m:24s} " + "  ".join(f"{k} {point[m][k]:.3f} [{out['models'][m][k]['ci95'][0]:.3f},"
                                      f"{out['models'][m][k]['ci95'][1]:.3f}]" for k in keys))
    for p, r in out["pairs"].items():
        print(f"{p:36s} " + "  ".join(f"Δ{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
                                      for k, v in r.items()))


if __name__ == "__main__":
    main()
