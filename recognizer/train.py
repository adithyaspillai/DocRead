"""Train the text recognizer.
Example:
  python -m recognizer.train --out checkpoints/rec.pt --epochs 40 \
      --mnist 60000 --fonts fonts/ --font-samples 150000 \
      --lines data/names/labels.tsv --lines data/iam/labels.tsv
"""
import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from common.charset import N_CLASSES, decode
from common.imgproc import H, W
from recognizer.dataset import LabeledLines, MNISTStrings, SyntheticFonts, collate
from recognizer.model import CRNN


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, ds, dev, bs=128):
    model.eval()
    dist = chars = exact = n = 0
    for x, _, _, texts in DataLoader(ds, bs, collate_fn=collate, num_workers=0):
        pred = model(x.to(dev)).argmax(-1).cpu().tolist()
        for p, t in zip(pred, texts):
            s = decode(p)
            dist += lev(s, t); chars += len(t); exact += (s == t); n += 1
    return dist / max(1, chars), exact / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/rec.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--mnist", type=int, default=0, help="number of MNIST digit strings per epoch")
    ap.add_argument("--fonts", default=None)
    ap.add_argument("--font-samples", type=int, default=100000)
    ap.add_argument("--lines", action="append", default=[], help="labels.tsv (repeatable)")
    ap.add_argument("--workers", type=int, default=0, help="data-loading processes (Windows: keep 0-2)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train, vals = [], {}
    if a.mnist:
        train.append(MNISTStrings(train=True, n=a.mnist)); vals["mnist_digits"] = MNISTStrings(train=False, n=3000, augment=False)
    if a.fonts:
        train.append(SyntheticFonts(a.fonts, a.font_samples)); vals["font_synthetic"] = SyntheticFonts(a.fonts, 3000, augment=False)
    for i, tsv in enumerate(a.lines):
        train.append(LabeledLines(tsv, "train")); vals[f"lines_{i}"] = LabeledLines(tsv, "val")
    if not train:
        raise SystemExit("Give at least one data source (--mnist / --fonts / --lines)")

    dl = DataLoader(ConcatDataset(train), a.bs, shuffle=True, collate_fn=collate,
                    num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    model = CRNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best = 9.0

    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0
        for x, tg, lens, _ in dl:
            x = x.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = model(x)
            lp = logits.float().log_softmax(-1).permute(1, 0, 2)
            T = lp.size(0)
            loss = ctc(lp, tg, torch.full((x.size(0),), T, dtype=torch.long), lens)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        res = {k: evaluate(model, v, dev) for k, v in vals.items()}
        cer = sum(r[0] for r in res.values()) / len(res)
        print(f"ep {ep:3d} loss {tot/len(dl):.3f} | " +
              " | ".join(f"{k}: CER {r[0]*100:.2f}% exact {r[1]*100:.1f}%" for k, r in res.items()) +
              f" | {time.time()-t0:.0f}s", flush=True)
        if cer < best:
            best = cer
            torch.save({"state": model.state_dict(), "H": H, "W": W, "n_classes": N_CLASSES, "val": res}, a.out)
            print("  saved", a.out)


if __name__ == "__main__":
    main()
