"""Datos de la etapa 2 (clasificación de especie): recortes + embeddings.

  extract : recorta cada árbol etiquetado (>= --min-side px) de una fuente y guarda
            recortes 224x224 (con 10 % de contexto) + embeddings DINOv2 en un .npz
  sheets  : hojas de contacto por clase PREDICHA, numeradas, para revisión por comparación

Fuentes:
  dji     : data/species_dji (items con especie asignada y revisada)
  video   : data/species_video/items (cajas silver del video; especie desconocida = -1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["pino", "cipres_cedro", "nativa", "latifoliada", "seco"]


def frame_t(path: str) -> float | None:
    st = Path(path).stem
    return (int(st.split("_")[-1]) - 1) / 2.0 if st.startswith("f_") else None


def load_boxes(src: str, items_dir: Path):
    out = []
    for ip in sorted(items_dir.glob("*.json")):
        it = json.loads(ip.read_text())
        sp = items_dir.parent / "state" / ip.name
        boxes = json.loads(sp.read_text())["boxes"] if sp.exists() else it["boxes"]
        for b in boxes:
            if b.get("status", "ok") != "ok":
                continue
            out.append({"src": src, "image": it["image"], "xyxy": b["xyxy"],
                        "cls": int(b["cls"]) if src == "dji" else -1, "t": frame_t(it["image"])})
    return out


def crop(img: Image.Image, xyxy, size=224):
    x1, y1, x2, y2 = xyxy
    p = 0.1 * max(x2 - x1, y2 - y1)
    c = img.crop((max(0, x1 - p), max(0, y1 - p), min(img.width, x2 + p), min(img.height, y2 + p)))
    s = size / max(c.size)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
    return canvas


def extract(args):
    recs = load_boxes(args.src, args.items)
    recs = [r for r in recs if min(r["xyxy"][2] - r["xyxy"][0], r["xyxy"][3] - r["xyxy"][1]) >= args.min_side]
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval().half()
    crops, feats, cache = [], [], {}
    for r in recs:
        if r["image"] not in cache:
            cache.clear()
            cache[r["image"]] = Image.open(r["image"]).convert("RGB")
        crops.append(crop(cache[r["image"]], r["xyxy"]))
    with torch.inference_mode():
        for i in range(0, len(crops), 64):
            x = proc(images=crops[i:i + 64], return_tensors="pt").to("cuda")
            o = model(pixel_values=x["pixel_values"].half())
            f = torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).float()
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
    F = torch.cat(feats).numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, feats=F, crops=np.stack([np.asarray(c) for c in crops]),
                        meta=np.array([json.dumps(r) for r in recs]))
    print(len(recs), "recortes ->", args.out)


def sheets(args):
    d = np.load(args.npz)
    pred = np.load(args.pred)
    crops = d["crops"]
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    TH, COLS, PER = 128, 10, 80
    for c, name in enumerate(CLASSES):
        idx = np.where(pred["cls"] == c)[0]
        idx = idx[np.argsort(pred["conf"][idx])]  # menos seguros primero
        for pg in range(0, len(idx), PER):
            page = idx[pg:pg + PER]
            rows = (len(page) + COLS - 1) // COLS
            sh = Image.new("RGB", (COLS * TH, rows * TH + 22), (25, 25, 25))
            dr = ImageDraw.Draw(sh)
            dr.text((4, 3), f"PRED {name}  n={len(idx)}  pag {pg // PER + 1} (menos seguros primero)",
                    fill=(255, 255, 0), font=font)
            for j, i in enumerate(page):
                x, y = (j % COLS) * TH, (j // COLS) * TH + 22
                sh.paste(Image.fromarray(crops[i]).resize((TH - 2, TH - 2)), (x + 1, y + 1))
                dr.rectangle([x, y, x + 44, y + 16], fill=(0, 0, 0))
                dr.text((x + 2, y), str(i), fill=(255, 255, 255), font=font)
                dr.text((x + 2, y + TH - 18), f"{pred['conf'][i]:.2f}", fill=(0, 255, 255), font=font)
            sh.save(args.out / f"{name}_p{pg // PER:02d}.jpg", quality=88)
    print("hojas en", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "sheets"])
    ap.add_argument("--src", choices=["dji", "video"])
    ap.add_argument("--items", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-side", type=int, default=40)
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--pred", type=Path)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else sheets(a)
