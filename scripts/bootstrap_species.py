"""Bootstrap pareado (remuestreo de recortes) del mAP50 por especie entre enfoques.

Lee results/preds/species_det_test__<nombre>.json (evaluate_species_det.py).
    python scripts/bootstrap_species.py c_two_stage_bal:c_direct_nobal ...
Escribe results/bootstrap_species.json.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]


def map50(d, idx):
    imgs, anns, dets = [], [], []
    by_img_a, by_img_d = {}, {}
    for a in d["annotations"]:
        by_img_a.setdefault(a["image_id"], []).append(a)
    for x in d["dets"]:
        by_img_d.setdefault(x["image_id"], []).append(x)
    for new, i in enumerate(idx):
        imgs.append({"id": new, "width": 640, "height": 640})
        for a in by_img_a.get(i, []):
            anns.append({**a, "id": len(anns) + 1, "image_id": new})
        for x in by_img_d.get(i, []):
            dets.append({**x, "image_id": new})
    with contextlib.redirect_stdout(io.StringIO()):
        C = COCO()
        C.dataset = {"images": imgs, "annotations": anns, "categories": [{"id": k} for k in range(5)]}
        C.createIndex()
        E = COCOeval(C, C.loadRes(dets), "bbox")
        E.params.maxDets = [100, 300, 1000]
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E.stats[1]


class FastMap50:
    """map50() exacto sin repetir COCOeval.evaluate por remuestreo: el emparejamiento es por
    recorte y por especie, así que se calcula una vez y sólo se repite la acumulación."""

    def __init__(self, d):
        n = len(d["images"])
        anns = [{**a, "id": j + 1} for j, a in enumerate(d["annotations"])]
        with contextlib.redirect_stdout(io.StringIO()):
            C = COCO()
            C.dataset = {"images": [{"id": i, "width": 640, "height": 640} for i in range(n)], "annotations": anns,
                         "categories": [{"id": k} for k in range(5)]}
            C.createIndex()
            E = COCOeval(C, C.loadRes(d["dets"]), "bbox")
            E.params.maxDets = [100, 300, 1000]
            E.evaluate()
        P = E.params
        nA = len(P.areaRng)
        self.rec, self.md = P.recThrs, P.maxDets[-1]
        self.ev = [[E.evalImgs[k * nA * n + i] for i in range(n)] for k in range(len(P.catIds))]

    def _ap50(self, evk, idx):
        E = [e for e in (evk[i] for i in idx) if e is not None]
        if not E:
            return None
        sc = np.concatenate([e["dtScores"][0:self.md] for e in E])
        o = np.argsort(-sc, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][0, 0:self.md] for e in E])[o]
        dtig = np.concatenate([e["dtIgnore"][0, 0:self.md] for e in E])[o].astype(bool)
        npig = np.count_nonzero(np.concatenate([e["gtIgnore"] for e in E]) == 0)
        if npig == 0:
            return None
        tp = np.cumsum(np.logical_and(dtm, ~dtig)).astype(float)
        fp = np.cumsum(np.logical_and(~dtm.astype(bool), ~dtig)).astype(float)
        rc, pr = tp / npig, (tp / (fp + tp + np.spacing(1))).tolist()
        for i in range(len(tp) - 1, 0, -1):
            if pr[i] > pr[i - 1]:
                pr[i - 1] = pr[i]
        q = np.zeros(len(self.rec))
        try:
            for ri, pi in enumerate(np.searchsorted(rc, self.rec, side="left")):
                q[ri] = pr[pi]
        except IndexError:
            pass
        return q

    def __call__(self, idx):
        qs = [q for q in (self._ap50(evk, idx) for evk in self.ev) if q is not None]
        return float(np.mean(qs)) if qs else -1.0


def main():
    pairs = sys.argv[1:]
    names = sorted({m for p in pairs for m in p.split(":")})
    D = {m: json.loads((ROOT / "results/preds" / f"species_det_test__{m}.json").read_text())
         for m in {m for p in pairs if p != "--slow" for m in p.split(":")}}
    n = len(next(iter(D.values()))["images"])
    rng = np.random.default_rng(0)
    S = [rng.integers(0, n, n) for _ in range(1000)]
    full = list(range(n))
    slow = "--slow" in pairs  # implementación original (verificación)
    pairs = [p for p in pairs if p != "--slow"]
    names = sorted({m for p in pairs for m in p.split(":")})
    f = {m: (lambda idx, m=m: map50(D[m], idx)) if slow else FastMap50(D[m]) for m in names}
    boot = {m: np.array([f[m](s) for s in S]) for m in names}
    out = {"models": {m: {"point": f[m](full), "ci95": np.percentile(boot[m], [2.5, 97.5]).tolist()}
                      for m in names}, "pairs": {}}
    for p in pairs:
        a, b = p.split(":")
        ok = (boot[a] >= 0) & (boot[b] >= 0)
        d = boot[a][ok] - boot[b][ok]
        out["pairs"][p] = {"diff": out["models"][a]["point"] - out["models"][b]["point"],
                           "ci95": np.percentile(d, [2.5, 97.5]).tolist(), "p_A_better": float((d > 0).mean())}
    (ROOT / "results/bootstrap_species.json").write_text(json.dumps(out, indent=1))
    for m, r in out["models"].items():
        print(f"{m:20s} mAP50 {r['point']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]")
    for p, r in out["pairs"].items():
        print(f"{p:36s} Δ {r['diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] P(A>B)={r['p_A_better']:.2f}")


if __name__ == "__main__":
    main()
