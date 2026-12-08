"""Latencia por cuadro 4K con la GPU dedicada (las latencias de evaluate_crops.py pueden
estar infladas si había entrenamientos en paralelo). Escribe results/latency.json.

    python scripts/bench_latency.py c_y26m:runs/c_y26m/weights/best.pt:640:160:1280 ...
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiled_infer import TiledDetector  # noqa: E402


def main():
    crops = json.loads((ROOT / "data/eval_test/crops.json").read_text())
    frames = [cv2.imread(str(f if Path(f).is_absolute() else ROOT / f)) for f in sorted({c["frame"] for c in crops})]
    out = ROOT / "results/latency.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for spec in sys.argv[1:]:
        name, w, tile, ov, imgsz = spec.split(":")
        d = TiledDetector(w, tile=int(tile), overlap=int(ov), conf=0.2, imgsz=int(imgsz) if imgsz else None)
        for f in frames[:2]:
            d(f)
        ts = []
        for _ in range(3):
            for f in frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                d(f)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
        res[name] = {"ms_median": 1000 * float(np.median(ts)), "tiles": tile, "imgsz": imgsz or tile,
                     "gpu": torch.cuda.get_device_name(0)}
        print(name, f"{res[name]['ms_median']:.0f} ms")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
