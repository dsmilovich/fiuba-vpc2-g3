"""Pre-etiquetado automático de árboles con detectores de vocabulario abierto.

Por qué: etiquetar a mano cientos de árboles por frame 4K (muchos de 10-30 px)
es inviable en el plazo del TP. Usamos detectores "zero-shot" guiados por texto
(Grounding DINO / OWLv2) sobre tiles de alta resolución para proponer cajas, que
luego un humano valida en la página de revisión (review/app.py).

Salida: un JSON por imagen con cajas en píxeles absolutos:
    {"image": "...", "width": W, "height": H,
     "boxes": [{"xyxy": [x1, y1, x2, y2], "score": s, "src": "gdino"}, ...]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODELS = {
    "gdino": "IDEA-Research/grounding-dino-base",
    "mmgdino": "openmmlab-community/mm_grounding_dino_large_all",
    "owlv2": "google/owlv2-large-patch14-ensemble",
}


def tile_grid(w: int, h: int, tile: int, overlap: int):
    """Genera coordenadas (x0, y0, x1, y1) de tiles con solapamiento que cubren toda la imagen."""
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step))
    ys = list(range(0, max(h - tile, 0) + 1, step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    for y in ys:
        for x in xs:
            yield x, y, min(x + tile, w), min(y + tile, h)


class ZeroShotTreeDetector:
    def __init__(self, name: str = "gdino", prompt: str = "tree.", device: str = "cuda"):
        self.name = name
        self.prompt = prompt
        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODELS[name])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODELS[name]).to(device).eval()

    @torch.inference_mode()
    def detect(self, img: Image.Image, box_thr: float = 0.2, text_thr: float = 0.2):
        if self.name == "owlv2":
            labels = [[p.strip() for p in self.prompt.split(".") if p.strip()]]
        else:
            labels = [self.prompt]
        inputs = self.processor(images=img, text=labels, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        if self.name == "owlv2":
            res = self.processor.post_process_grounded_object_detection(
                out, threshold=box_thr, target_sizes=[img.size[::-1]], text_labels=labels)[0]
        else:
            res = self.processor.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=box_thr, text_threshold=text_thr,
                target_sizes=[img.size[::-1]])[0]
        return res["boxes"].float().cpu(), res["scores"].float().cpu()

    def detect_tiled(self, img: Image.Image, tile: int = 1024, overlap: int = 256,
                     box_thr: float = 0.2, iou: float = 0.5, max_rel_area: float = 0.5):
        """Detección por tiles + NMS global. Descarta cajas que cubren casi todo el tile
        (típico falso positivo 'bosque entero' de los modelos zero-shot)."""
        w, h = img.size
        all_b, all_s = [], []
        m = 3  # margen (px) para considerar que una caja "toca" el borde del tile
        for x0, y0, x1, y1 in tile_grid(w, h, tile, overlap):
            crop = img.crop((x0, y0, x1, y1))
            b, s = self.detect(crop, box_thr=box_thr)
            if len(b) == 0:
                continue
            tw, th = x1 - x0, y1 - y0
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            keep = area < max_rel_area * tw * th
            # Cajas truncadas por el corte del tile: se descartan si tocan un borde
            # interno (no un borde real de la imagen); el solapamiento garantiza que
            # el árbol aparece entero en el tile vecino.
            if x0 > 0:
                keep &= b[:, 0] > m
            if y0 > 0:
                keep &= b[:, 1] > m
            if x1 < w:
                keep &= b[:, 2] < tw - m
            if y1 < h:
                keep &= b[:, 3] < th - m
            b, s = b[keep], s[keep]
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            all_b.append(b)
            all_s.append(s)
        if not all_b:
            return np.zeros((0, 4)), np.zeros(0)
        b = torch.cat(all_b)
        s = torch.cat(all_s)
        keep = nms(b, s, iou)
        b, s = b[keep].numpy(), s[keep].numpy()
        keep = suppress_group_boxes(b)
        return b[keep], s[keep]


def suppress_group_boxes(b: np.ndarray, contain: float = 0.8, min_children: int = 2) -> np.ndarray:
    """Elimina cajas 'grupo' que encierran a >= min_children cajas más chicas.

    Los detectores zero-shot suelen proponer, además de cada copa, una caja que
    abarca un bosquecillo entero. Para conteo por individuo esas cajas son FP.
    """
    n = len(b)
    if n == 0:
        return np.zeros(0, dtype=bool)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1 = np.maximum(b[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(b[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(b[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    # frac[i, j] = fracción de la caja j contenida en la caja i
    frac = inter / area[None, :]
    smaller = area[None, :] < 0.7 * area[:, None]
    children = ((frac > contain) & smaller).sum(1)
    return children < min_children


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gdino", choices=list(MODELS))
    ap.add_argument("--prompt", default="tree.")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--thr", type=float, default=0.2)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det = ZeroShotTreeDetector(args.model, args.prompt)
    for p in args.images:
        img = Image.open(p).convert("RGB")
        b, s = det.detect_tiled(img, args.tile, args.overlap, args.thr)
        rec = {"image": str(Path(p).resolve()), "width": img.width, "height": img.height,
               "boxes": [{"xyxy": [round(float(v), 1) for v in bb], "score": round(float(sc), 4),
                          "src": args.model} for bb, sc in zip(b, s)]}
        (out / (Path(p).stem + ".json")).write_text(json.dumps(rec))
        print(f"{Path(p).name}: {len(b)} cajas")


if __name__ == "__main__":
    main()
