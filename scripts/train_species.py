"""Etapa 2: clasificador de especie sobre recortes de árboles (>= 40 px en el video).

Clases: pino, cipres_cedro, nativa, latifoliada, seco, indeterminado.
"indeterminado" = recortes donde la especie no se puede determinar visualmente
(masas de copas, árboles muy lejanos o borrosos); permite al sistema ABSTENERSE
en vez de inventar una especie.

Datos de entrenamiento: fotos DJI (todas) + recortes del video t < 50 s.
Validación: recortes del video 52 <= t < 64 s (mismo split temporal que el detector).

Balanceo (acordado con el equipo): WeightedRandomSampler con peso 1/sqrt(frecuencia)
+ augmentations distintas en cada muestreo (recorte aleatorio, reflejo horizontal,
rotación ±10°, brillo/contraste/saturación; sin reflejo vertical: vista oblicua).

    python scripts/train_species.py --arch convnext_tiny.fb_in22k --out runs/species_convnext_t
    python scripts/train_species.py --linear-probe --out runs/species_lp      # baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

NAMES = ["pino", "cipres_cedro", "nativa", "latifoliada", "seco", "indeterminado"]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from video_pipeline import amp_dtype  # noqa: E402


def load_split():
    dj = np.load(ROOT / "data/species/dji.npz")
    mj = [json.loads(x) for x in dj["meta"]]
    v = np.load(ROOT / "data/species/video.npz")
    mv = [json.loads(x) for x in v["meta"]]
    lab = {int(k): x for k, x in json.loads((ROOT / "data/species/video_labels.json").read_text()).items()}
    t = np.array([r["t"] for r in mv])
    f = lambda x: 5 if x == -2 else x  # noqa: E731
    tr_idx = [i for i in lab if t[i] < 50]
    va_idx = [i for i in lab if 52 <= t[i] < 64]
    Xtr = np.concatenate([dj["crops"], v["crops"][tr_idx]])
    ytr = np.concatenate([[r["cls"] for r in mj], [f(lab[i]) for i in tr_idx]]).astype(int)
    Ftr = np.concatenate([dj["feats"], v["feats"][tr_idx]])
    Xva, yva, Fva = v["crops"][va_idx], np.array([f(lab[i]) for i in va_idx]), v["feats"][va_idx]
    return Xtr, ytr, Ftr, Xva, yva, Fva


class Crops(Dataset):
    def __init__(self, X, y, tf):
        self.X, self.y, self.tf = X, y, tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.X[i])), int(self.y[i])


def report(y, p, out: Path, tag: str):
    rep = classification_report(y, p, labels=range(6), target_names=NAMES, digits=3, zero_division=0,
                                output_dict=True)
    sp = y != 5
    res = {"tag": tag, "acc": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
           "acc_identificables": float((p[sp] == y[sp]).mean()),
           "per_class": {k: rep[k] for k in NAMES}, "confusion": confusion_matrix(y, p, labels=range(6)).tolist()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("tag", "acc", "macro_f1", "acc_identificables")}, ensure_ascii=False))
    print(classification_report(y, p, labels=range(6), target_names=NAMES, digits=3, zero_division=0))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="convnext_tiny.fb_in22k")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--linear-probe", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--ext", type=Path, nargs="*", default=[],
                    help="cuadros externos anotados (annotate_frames.py) con species.yaml -> se suman a train")
    args = ap.parse_args()
    torch.manual_seed(0)
    Xtr, ytr, Ftr, Xva, yva, Fva = load_split()
    for root in args.ext:
        from species_data import crop as sp_crop
        from PIL import Image as _I
        gt = json.loads((root / "gt_boxes.json").read_text())
        sp = yaml.safe_load((root / "species.yaml").read_text())
        X, Y = [], []
        for name, g in gt.items():
            im = _I.open(root / "images" / f"{name}.jpg").convert("RGB")
            for b, c in zip(g["boxes"], sp.get(name, [])):
                X.append(np.asarray(sp_crop(im, b["xyxy"])))
                Y.append(int(c))
        Xtr = np.concatenate([Xtr, np.stack(X)])
        ytr = np.concatenate([ytr, Y]).astype(int)
        Ftr = np.concatenate([Ftr, np.zeros((len(X), Ftr.shape[1]), Ftr.dtype)])
        print(f"externo {root}: +{len(X)} recortes", dict(Counter(NAMES[c] for c in Y)))
    print("train:", dict(Counter(NAMES[c] for c in ytr)), "val:", dict(Counter(NAMES[c] for c in yva)))

    if args.linear_probe:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=1.0, max_iter=5000, class_weight=None if args.no_balance else "balanced")
        clf.fit(Ftr, ytr)
        report(yva, clf.predict(Fva), args.out, "linear_probe_dinov2")
        return

    kw = {"img_size": 224} if "dinov2" in args.arch else {}
    model = timm.create_model(args.arch, pretrained=True, num_classes=6, **kw).cuda()
    cfg = timm.data.resolve_data_config({}, model=model)
    norm = T.Normalize(cfg["mean"], cfg["std"])
    tf_tr = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip(),
                       T.RandomRotation(10), T.ColorJitter(0.25, 0.25, 0.2, 0.02), T.ToTensor(), norm])
    tf_va = T.Compose([T.Resize(224), T.ToTensor(), norm])
    cnt = Counter(ytr.tolist())
    w = np.array([1.0 / np.sqrt(cnt[c]) for c in ytr])
    sampler = None if args.no_balance else WeightedRandomSampler(torch.tensor(w), len(ytr), replacement=True)
    dl = DataLoader(Crops(Xtr, ytr, tf_tr), batch_size=args.bs, sampler=sampler, shuffle=sampler is None,
                    num_workers=min(6, os.cpu_count() or 2), drop_last=True)
    dv = DataLoader(Crops(Xva, yva, tf_va), batch_size=128, num_workers=min(4, os.cpu_count() or 2))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    amp = amp_dtype()  # bf16 en Ampere+; fp16 + GradScaler en T4
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    best, best_p = -1, None
    for ep in range(args.epochs):
        model.train()
        for x, y in dl:
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda", dtype=amp):
                loss = crit(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        P = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp):
            for x, _ in dv:
                P.append(model(x.cuda()).float().softmax(1).cpu())
        p = torch.cat(P).argmax(1).numpy()
        mf1 = f1_score(yva, p, average="macro")
        print(f"ep {ep + 1}: loss {loss.item():.3f}  val acc {(p == yva).mean():.3f}  macroF1 {mf1:.3f}", flush=True)
        if mf1 > best:
            best, best_p = mf1, p
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": args.arch, "state": model.state_dict(), "names": NAMES,
                        "mean": cfg["mean"], "std": cfg["std"]}, args.out / "best.pt")
    report(yva, best_p, args.out, args.arch + ("" if not args.no_balance else "_nobal"))


if __name__ == "__main__":
    main()
