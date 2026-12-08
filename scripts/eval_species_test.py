"""Evalúa clasificadores de especie sobre el TEST gold (recortes >= 40 px del set de
prueba, especie etiquetada a ciegas). Escribe results/species_test__<run>.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from video_pipeline import SPECIES, SpeciesClassifier  # noqa: E402


def main():
    crops = np.load(ROOT / "data/species_test/crops.npy")
    y = np.load(ROOT / "data/species_test/labels.npy")
    for run in sys.argv[1:]:
        clf = SpeciesClassifier(str(ROOT / "runs" / run / "best.pt"))
        # los recortes ya están en 224x224 RGB: se pasan como "frame" con caja completa
        P = np.concatenate([clf(np.ascontiguousarray(c[:, :, ::-1]), [[0, 0, 224, 224]]) for c in crops])
        p = P.argmax(1)
        sp = y != 5
        rep = classification_report(y, p, labels=range(6), target_names=SPECIES, digits=3, zero_division=0,
                                    output_dict=True)
        res = {"run": run, "n": int(len(y)), "acc": float((p == y).mean()),
               "macro_f1": float(f1_score(y, p, average="macro")),
               "acc_identificables": float((p[sp] == y[sp]).mean()),
               "coverage": float((p[sp] != 5).mean()),
               "acc_when_answers": float((p[sp & (p != 5)] == y[sp & (p != 5)]).mean()),
               "per_class": {k: rep[k] for k in SPECIES},
               "confusion": confusion_matrix(y, p, labels=range(6)).tolist()}
        (ROOT / "results" / f"species_test__{run}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(run, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
