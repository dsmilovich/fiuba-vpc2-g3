"""Fine-tuning de detectores pre-entrenados (COCO) sobre el dataset de árboles.

Ejemplos:
    python scripts/train.py --model yolo26m.pt  --name y26m_species
    python scripts/train.py --model rtdetr-l.pt --name rtdetr_species --batch 8

Decisiones:
  * imgsz=1280 sobre tiles nativos de 1280: no se pierde resolución en árboles chicos.
  * Augmentation geométrica moderada (vista oblicua: no rotamos 90°/flipud, porque
    el "arriba" de la imagen es el horizonte y la perspectiva es informativa).
  * HSV moderado: el video tiene iluminación nublada homogénea; las fotos DJI
    (atardecer, noche) aportan variación real.
  * close_mosaic: las últimas épocas sin mosaico para ajustar a la distribución real.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import RTDETR, YOLO

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/dataset_det/data.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--single-cls", action="store_true", help="variante 'árbol' (conteo)")
    ap.add_argument("--lr0", type=float, default=None)
    args = ap.parse_args()

    # pesos base: ruta local, carpeta ../weights del equipo o descarga automática de Ultralytics
    w = args.model if Path(args.model).exists() or not (WEIGHTS / args.model).exists() \
        else str(WEIGHTS / args.model)
    is_detr = "rtdetr" in args.model.lower()
    model = (RTDETR if is_detr else YOLO)(w)
    kw = dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.patience, project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
        single_cls=args.single_cls, seed=0, deterministic=False, workers=8, cos_lr=True,
        close_mosaic=15, degrees=5.0, translate=0.1, scale=0.4, shear=0.0, perspective=0.0,
        fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.35,
        max_det=1000, plots=True,
    )
    if args.lr0 is not None:
        kw["lr0"] = args.lr0
    if is_detr:
        # RT-DETR: optimizador AdamW con lr bajo (recomendación de los autores)
        kw.update(optimizer="AdamW", lr0=args.lr0 or 1e-4, warmup_epochs=3, amp=True)
    model.train(**kw)


if __name__ == "__main__":
    main()
