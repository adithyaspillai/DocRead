"""Train the signature verifier on pairs.
  python -m signature.train --data data/CEDAR --out checkpoints/sig.pt --epochs 60
Split is BY SIGNER, so the reported accuracy is on people the model has never seen."""
import argparse
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common.imgproc import augment, normalize_sig, tight_crop
from signature.data import scan_signatures
from signature.model import SigNet

cv2.setNumThreads(0)


def load(paths):
    return [tight_crop(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), pad=4) for p in paths]


class Pairs(Dataset):
    def __init__(self, signers, n, train, seed=0):
        self.s = {k: {"genuine": load(v["genuine"]), "forged": load(v["forged"])} for k, v in signers.items()}
        self.keys, self.n, self.train = list(self.s), n, train
        self.fixed = None
        if not train:
            rng = random.Random(seed)
            self.fixed = [self._pair(rng) for _ in range(n)]

    def _pair(self, rng):
        k = rng.choice(self.keys); g = self.s[k]["genuine"]
        a = rng.choice(g)
        r = rng.random()
        if r < 0.5:
            return a, rng.choice([x for x in g if x is not a] or g), 1.0
        if r < 0.75 and self.s[k]["forged"]:
            return a, rng.choice(self.s[k]["forged"]), 0.0
        k2 = rng.choice([x for x in self.keys if x != k] or self.keys)
        return a, rng.choice(self.s[k2]["genuine"]), 0.0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.train:
            a, b, y = self._pair(random)
            rng = np.random.default_rng()
            a = augment(a, rng, rot=8, shear=0.15, lines=False)
            b = augment(b, rng, rot=8, shear=0.15, lines=False)
        else:
            a, b, y = self.fixed[i]
        return torch.from_numpy(normalize_sig(a)), torch.from_numpy(normalize_sig(b)), torch.tensor(y)


def eer_threshold(scores, labels):
    best = (9, 0.5, 0, 0)
    for t in np.linspace(0, 1, 201):
        far = np.mean(scores[labels == 0] >= t)     # forgeries accepted
        frr = np.mean(scores[labels == 1] < t)      # genuine rejected
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), t, far, frr)
    return best[1], best[2], best[3]


@torch.no_grad()
def evaluate(model, ds, dev):
    model.eval(); sc, lb = [], []
    for a, b, y in DataLoader(ds, 128, num_workers=0):
        sc.append(torch.sigmoid(model(a.to(dev), b.to(dev))).cpu()); lb.append(y)
    sc, lb = torch.cat(sc).numpy(), torch.cat(lb).numpy()
    t, far, frr = eer_threshold(sc, lb)
    acc = np.mean((sc >= t) == (lb == 1))
    return t, far, frr, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="checkpoints/sig.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=3000, help="training pairs per epoch")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    signers = scan_signatures(a.data)
    keys = sorted(signers); random.Random(1).shuffle(keys)
    cut = max(1, int(len(keys) * 0.2))
    val_s, tr_s = {k: signers[k] for k in keys[:cut]}, {k: signers[k] for k in keys[cut:]}
    print(f"{len(tr_s)} train signers, {len(val_s)} unseen val signers")
    tr, va = Pairs(tr_s, a.steps, True), Pairs(val_s, 1500, False)
    dl = DataLoader(tr, 64, shuffle=True, num_workers=a.workers, drop_last=True)

    model = SigNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * len(dl))
    bce, best = nn.BCEWithLogitsLoss(), 0
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for x1, x2, y in dl:
            loss = bce(model(x1.to(dev), x2.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        t, far, frr, acc = evaluate(model, va, dev)
        print(f"ep {ep:3d} loss {tot/len(dl):.3f} | val acc {acc*100:.1f}% FAR {far*100:.1f}% FRR {frr*100:.1f}% thr {t:.2f}", flush=True)
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "threshold": float(t), "far": float(far), "frr": float(frr)}, a.out)
            print("  saved", a.out)


if __name__ == "__main__":
    main()
