"""Inferencia por tiles a resolución nativa para frames 4K (estilo SAHI, en batch).

Por qué: los detectores se entrenan con tiles de 1280 px a resolución nativa.
Reescalar un frame 3840x2160 a 1280 reduce un árbol de 12 px a 4 px (indetectable).
Cortamos el frame en tiles solapados, los pasamos en UN solo batch por la GPU
(más rápido que SAHI tile por tile) y fusionamos con NMS por clase, descartando
detecciones truncadas por bordes internos de tile (el árbol aparece entero en el
tile vecino gracias al solapamiento).
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import batched_nms


def tile_origins(w: int, h: int, tile: int, overlap: int):
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step))
    ys = list(range(0, max(h - tile, 0) + 1, step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    return [(x, y) for y in ys for x in xs]


class TiledDetector:
    def __init__(self, weights: str, tile: int = 1280, overlap: int = 256, conf: float = 0.05,
                 iou: float = 0.5, device: str = "cuda:0", half: bool = True, edge_margin: int = 4,
                 imgsz: int | None = None, tta: bool = False):
        from ultralytics import RTDETR, YOLO
        self.model = (RTDETR if "rtdetr" in weights.lower() else YOLO)(weights)
        self.names = self.model.names
        self.tile, self.overlap, self.conf, self.iou = tile, overlap, conf, iou
        self.device, self.half, self.m = device, half, edge_margin
        # imgsz > tile = se AMPLÍA cada tile antes de la red (árboles chicos se ven más grandes)
        self.imgsz, self.tta = imgsz or tile, tta

    @torch.inference_mode()
    def __call__(self, frame_bgr: np.ndarray):
        """frame_bgr: HxWx3 uint8 (OpenCV). Devuelve (xyxy[N,4], conf[N], cls[N])."""
        H, W = frame_bgr.shape[:2]
        t = self.tile
        origins = tile_origins(W, H, t, self.overlap)
        crops = [frame_bgr[y:y + t, x:x + t] for x, y in origins]
        res = []
        bs = 16
        for i in range(0, len(crops), bs):
            res += self.model.predict(crops[i:i + bs], imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                      device=self.device, half=self.half, verbose=False, max_det=1000,
                                      augment=self.tta)
        B, S, C = [], [], []
        for (x0, y0), r in zip(origins, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.float()
            th, tw = r.orig_shape
            keep = torch.ones(len(b), dtype=torch.bool, device=b.device)
            if x0 > 0:
                keep &= b[:, 0] > self.m
            if y0 > 0:
                keep &= b[:, 1] > self.m
            if x0 + tw < W:
                keep &= b[:, 2] < tw - self.m
            if y0 + th < H:
                keep &= b[:, 3] < th - self.m
            b = b[keep]
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            B.append(b)
            S.append(r.boxes.conf[keep].float())
            C.append(r.boxes.cls[keep].long())
        if not B:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
        b, s, c = torch.cat(B), torch.cat(S), torch.cat(C)
        k = batched_nms(b, s, c, self.iou)
        # NMS agnóstica suave: un mismo árbol no debería tener dos clases distintas
        b, s, c = b[k], s[k], c[k]
        k = batched_nms(b, s, torch.zeros_like(c), 0.7)
        return b[k].cpu().numpy(), s[k].cpu().numpy(), c[k].cpu().numpy()
