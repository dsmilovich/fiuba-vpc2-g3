"""Detección + clasificación + seguimiento + conteo de árboles en video de dron.

    python src/video_pipeline.py VIDEO.MP4 --weights runs/.../best.pt --out demo.mp4

Etapas por frame:
  1. Detección por tiles a resolución nativa (TiledDetector).
  2. Seguimiento multi-objeto con BoT-SORT (ByteTrack + compensación de movimiento
     de cámara, GMC por flujo óptico): el dron se desplaza y gira, por lo que todo el
     fondo "se mueve"; GMC estima esa transformación global y la descuenta antes de
     asociar por IoU, reduciendo cambios de ID (que inflarían el conteo).
  3. Conteo de ÚNICOS: un árbol cuenta una sola vez (por ID), sólo si su track
     dura >= --min-hits frames (filtra falsos positivos fugaces).
  4. Especie por votación temporal: la clase final de un track es la más votada
     (ponderada por confianza) a lo largo de su vida -> corrige errores puntuales.

Salida: video anotado (HUD con conteo por especie) + CSV/JSON con cada track.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiled_infer import TiledDetector  # noqa: E402

# Paleta por clase (BGR)
COLORS = {"pino": (40, 90, 230), "cipres_cedro": (170, 60, 140), "nativa": (40, 200, 240),
          "latifoliada": (80, 200, 60), "seco": (90, 110, 140), "arbol": (80, 200, 60),
          "sin_clasificar": (220, 220, 220)}
LABELS_ES = {"pino": "Pino", "cipres_cedro": "Cipres/Cedro", "nativa": "Nativa",
             "latifoliada": "Latifoliada", "seco": "Seco", "arbol": "Arbol",
             "sin_clasificar": "Sin clasificar"}
SPECIES = ["pino", "cipres_cedro", "nativa", "latifoliada", "seco", "indeterminado"]


def amp_dtype():
    """bf16 si la GPU lo soporta en hardware (Ampere o posterior); fp16 en T4/Turing."""
    import torch
    try:
        ok = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        ok = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if ok else torch.float16


class SpeciesClassifier:
    """Etapa 2: clasifica el recorte de un árbol (>= min_side px). Devuelve probabilidades
    sobre SPECIES (incluye 'indeterminado' para abstenerse)."""

    def __init__(self, ckpt: str, device="cuda"):
        import timm
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        kw = {"img_size": 224} if "dinov2" in ck["arch"] else {}
        self.m = timm.create_model(ck["arch"], pretrained=False, num_classes=len(ck["names"]), **kw)
        self.m.load_state_dict(ck["state"])
        self.m = self.m.to(device).eval()
        self.mean = torch.tensor(ck["mean"]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(ck["std"]).view(1, 3, 1, 1).to(device)
        self.device, self.torch, self.dtype = device, torch, amp_dtype()

    def __call__(self, frame_bgr, boxes):
        torch = self.torch
        if len(boxes) == 0:
            return np.zeros((0, len(SPECIES)))
        H, W = frame_bgr.shape[:2]
        batch = []
        for x1, y1, x2, y2 in boxes:
            p = 0.1 * max(x2 - x1, y2 - y1)
            a, b = int(max(0, x1 - p)), int(max(0, y1 - p))
            c, d = int(min(W, x2 + p)), int(min(H, y2 + p))
            crop = cv2.cvtColor(frame_bgr[b:d, a:c], cv2.COLOR_BGR2RGB)
            sc = 224 / max(crop.shape[:2])
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))),
                              interpolation=cv2.INTER_CUBIC)
            canvas = np.zeros((224, 224, 3), np.uint8)
            oy, ox = (224 - crop.shape[0]) // 2, (224 - crop.shape[1]) // 2
            canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
            batch.append(canvas)
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().to(self.device) / 255
        x = (x - self.mean) / self.std
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
            return self.m(x).float().softmax(1).cpu().numpy()


class Dets:
    """Contenedor mínimo con la interfaz que esperan los trackers de Ultralytics."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.concatenate([(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], 1) \
            if len(xyxy) else np.zeros((0, 4))

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, k):
        return Dets(self.xyxy[k], self.conf[k], self.cls[k])


def make_tracker(conf, fps):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import IterableSimpleNamespace
    cfg = dict(tracker_type="botsort", track_high_thresh=conf, track_low_thresh=0.1,
               new_track_thresh=conf, track_buffer=int(fps * 1.5), match_thresh=0.8, fuse_score=True,
               gmc_method="sparseOptFlow", proximity_thresh=0.5, appearance_thresh=0.8,
               with_reid=False, model="auto")
    return BOTSORT(IterableSimpleNamespace(**cfg))  # track_buffer ya está en frames


def draw_hud(img, now: dict, total: dict, names, frame_i, fps_proc, scale):
    pad = int(14 * scale)
    lh = int(30 * scale)
    w = int(430 * scale)
    h = pad * 2 + lh * (len(names) + 3)
    ov = img.copy()
    cv2.rectangle(ov, (pad, pad), (pad + w, pad + h), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.65, img, 0.35, 0, img)
    fs = 0.75 * scale
    th = max(1, int(2 * scale))
    y = pad + lh
    font = cv2.FONT_HERSHEY_SIMPLEX
    x_name, x_now, x_tot = pad * 2, pad * 2 + int(250 * scale), pad * 2 + int(340 * scale)

    def right(txt, x_right, yy, color, thick, f=fs):
        (tw, _), _ = cv2.getTextSize(txt, font, f, thick)
        cv2.putText(img, txt, (x_right - tw, yy), font, f, color, thick)

    cv2.putText(img, "ESPECIE", (x_name, y), font, fs * 0.8, (200, 200, 200), th)
    right("EN VISTA", x_now + int(20 * scale), y, (200, 200, 200), th, fs * 0.8)
    right("UNICOS", x_tot + int(60 * scale), y, (200, 200, 200), th, fs * 0.8)
    for n in names:
        y += lh
        cv2.rectangle(img, (x_name, y - int(18 * scale)), (x_name + int(18 * scale), y), COLORS.get(n, (255, 255, 255)), -1)
        cv2.putText(img, LABELS_ES.get(n, n), (x_name + int(28 * scale), y), font, fs, (255, 255, 255), th)
        right(str(now.get(n, 0)), x_now + int(20 * scale), y, (255, 255, 255), th)
        right(str(total.get(n, 0)), x_tot + int(60 * scale), y, (255, 255, 255), th)
    y += lh
    cv2.putText(img, "TOTAL", (x_name, y), font, fs, (0, 255, 255), th + 1)
    right(str(sum(now.values())), x_now + int(20 * scale), y, (0, 255, 255), th + 1)
    right(str(sum(total.values())), x_tot + int(60 * scale), y, (0, 255, 255), th + 1)
    y += lh
    cv2.putText(img, f"frame {frame_i}  |  {fps_proc:.1f} fps proc.", (pad * 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 0.7, (170, 170, 170), th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3,
                    help="umbral por defecto; el elegido en validación por F1 es 0.225 (rápido) o 0.175 (completo)")
    ap.add_argument("--stride", type=int, default=2, help="procesar 1 de cada N frames (60fps -> 30fps)")
    ap.add_argument("--min-hits", type=int, default=6, help="frames mínimos para contar un track")
    ap.add_argument("--out-width", type=int, default=1920)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--imgsz", type=int, default=None, help="entrada a la red (> tile = ampliar)")
    ap.add_argument("--species", default=None, help="checkpoint del clasificador de especie (etapa 2)")
    ap.add_argument("--min-side", type=int, default=40, help="tamaño mínimo (px) para clasificar especie")
    ap.add_argument("--cls-every", type=int, default=5, help="clasificar cada track cada N frames procesados")
    args = ap.parse_args()

    det = TiledDetector(args.weights, tile=args.tile, overlap=args.tile // 4, conf=0.1,
                        imgsz=args.imgsz)  # conf baja: 2da etapa de asociación de ByteTrack
    cls2 = SpeciesClassifier(args.species) if args.species else None
    names = SPECIES[:5] + ["sin_clasificar"] if cls2 else [det.names[i] for i in sorted(det.names)]
    sp_votes = defaultdict(lambda: np.zeros(len(SPECIES)))
    last_cls = {}
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    out_fps = fps / args.stride
    ow, oh = args.out_width, int(round(H * args.out_width / W / 2) * 2)
    s = ow / W
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{ow}x{oh}", "-r", f"{out_fps}", "-i", "-", "-c:v", "libx264",
                           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", args.out],
                          stdin=subprocess.PIPE)
    tracker = make_tracker(args.conf, out_fps)
    votes = defaultdict(lambda: np.zeros(len(names)))
    hits = defaultdict(int)
    first_seen, counted = {}, {}
    i = proc = 0
    t0 = time.time()
    end_frame = int(args.end * fps) if args.end else None
    start_frame = int(args.start * fps)
    while True:
        ok, frame = cap.read()
        if not ok or (end_frame and start_frame + i >= end_frame):
            break
        i += 1
        if (i - 1) % args.stride:
            continue
        b, sc, c = det(frame)
        tr = tracker.update(Dets(b, sc, c.astype(float)), frame)
        proc += 1
        small = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        now = defaultdict(int)
        if cls2 is not None and len(tr):
            # Etapa 2: sólo tracks grandes y no clasificados recientemente
            sel = [k for k, row in enumerate(tr)
                   if min(row[2] - row[0], row[3] - row[1]) >= args.min_side
                   and proc - last_cls.get(int(row[4]), -10 ** 9) >= args.cls_every]
            if sel:
                pr = cls2(frame, [tr[k][:4] for k in sel])
                for k, p in zip(sel, pr):
                    tid_k = int(tr[k][4])
                    sp_votes[tid_k] += p
                    last_cls[tid_k] = proc
        for row in tr:
            xyxy, tid, cf, cid = row[:4], int(row[4]), float(row[5]), int(row[6])
            votes[tid][cid] += cf
            hits[tid] += 1
            first_seen.setdefault(tid, start_frame + i)
            if cls2 is not None:
                v = sp_votes.get(tid)
                # Votación temporal: especie = más votada; si gana 'indeterminado' o nunca
                # fue lo bastante grande para clasificarse -> sin clasificar.
                cls = "sin_clasificar" if v is None or v.argmax() == 5 else SPECIES[int(v.argmax())]
            else:
                cls = names[int(np.argmax(votes[tid]))]
            if hits[tid] >= args.min_hits:
                counted[tid] = cls  # se actualiza: la especie final es la más votada
            now[cls] += 1
            x1, y1, x2, y2 = (xyxy * s).astype(int)
            col = COLORS.get(cls, (255, 255, 255))
            cv2.rectangle(small, (x1, y1), (x2, y2), col, 2 if hits[tid] >= args.min_hits else 1)
        total = defaultdict(int)
        for cls in counted.values():
            total[cls] += 1
        draw_hud(small, now, total, names, start_frame + i, proc / (time.time() - t0), ow / 1920)
        ff.stdin.write(small.tobytes())
        if proc % 50 == 0:
            print(f"frame {start_frame + i}: en vista {sum(now.values())}, únicos {len(counted)} "
                  f"({proc / (time.time() - t0):.1f} fps)", flush=True)
    ff.stdin.close()
    ff.wait()
    summary = {"video": args.video, "weights": args.weights, "conf": args.conf, "stride": args.stride,
               "min_hits": args.min_hits, "frames_processed": proc,
               "unique_trees": len(counted),
               "unique_by_class": {n: sum(v == n for v in counted.values()) for n in names},
               "tracks": [{"id": int(t), "class": c, "hits": hits[t], "first_frame": first_seen[t]}
                          for t, c in counted.items()],
               "proc_fps": proc / (time.time() - t0)}
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "tracks"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
