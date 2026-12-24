import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from common.charset import CHARS, encode
from common.imgproc import augment, normalize_line, tight_crop

cv2.setNumThreads(0)


def _item(gray, text, aug, rng):
    if aug:
        gray = augment(gray, rng)
    return torch.from_numpy(normalize_line(gray)), torch.tensor(encode(text), dtype=torch.long), text


class LabeledLines(Dataset):
    """labels.tsv with lines `relative/path.png<TAB>text` (see tools/prepare_*.py)."""

    def __init__(self, tsv, split="train", augment=True, max_len=30):
        self.root = Path(tsv).parent
        rows = []
        for line in open(tsv, encoding="utf-8"):
            p, _, t = line.rstrip("\n").partition("\t")
            if t and len(t) <= max_len and all(c in CHARS for c in t):
                rows.append((p, t))
        random.Random(0).shuffle(rows)
        cut = max(1, int(len(rows) * 0.03))
        self.rows = rows[cut:] if split == "train" else rows[:cut][:3000]
        self.aug = augment and split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, t = self.rows[i]
        g = cv2.imread(str(self.root / p), cv2.IMREAD_GRAYSCALE)
        if g is None or g.size == 0:
            return self[random.randrange(len(self))]
        return _item(g, t, self.aug, np.random.default_rng())


class MNISTStrings(Dataset):
    """Digit strings (1-10 digits, occasional . or ,) stitched from MNIST. Teaches
    account numbers / amounts. MNIST downloads itself."""

    def __init__(self, root="data/mnist", train=True, n=60000, augment=True):
        from torchvision.datasets import MNIST
        ds = MNIST(root, train=train, download=True)
        self.x, self.y, self.n, self.aug = ds.data.numpy(), ds.targets.numpy(), n, augment
        self.seed = 0 if train else 12345

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.aug else self.seed + i)
        k = int(rng.integers(1, 11))
        parts, text = [], ""
        for j in range(k):
            idx = int(rng.integers(0, len(self.x)))
            d = self.x[idx]
            cols = np.where(d.max(0) > 40)[0]
            parts.append(d[:, cols.min():cols.max() + 1])
            text += str(int(self.y[idx]))
            parts.append(np.zeros((28, int(rng.integers(1, 10))), np.uint8))
            if j < k - 1 and rng.random() < 0.12:
                ch = "." if rng.random() < 0.7 else ","
                dot = np.zeros((28, 8), np.uint8)
                cv2.circle(dot, (4, 24), 2, 255, -1)
                if ch == ",":
                    cv2.line(dot, (4, 24), (2, 28), 255, 1)
                parts.append(dot)
                text += ch
        img = 255 - np.hstack(parts)
        return _item(img, text, self.aug, rng)


FIRST = ["James", "Mary", "John", "Priya", "Arun", "Fatima", "Wei", "Maria", "David", "Anita", "Robert",
         "Sneha", "Michael", "Linda", "Rahul", "Elena", "Omar", "Sarah", "Kevin", "Deepa", "Thomas", "Aisha",
         "Daniel", "Meera", "Peter", "Grace", "Vikram", "Laura", "Samuel", "Nisha", "George", "Hannah"]
LAST = ["Smith", "Johnson", "Nair", "Kumar", "Garcia", "Chen", "Brown", "Thomas", "Patel", "Miller", "Joseph",
        "Varghese", "Davis", "Wilson", "Menon", "Taylor", "Anderson", "Iyer", "Martin", "Lopez", "Mathew",
        "Khan", "Clark", "Pillai", "Lewis", "Walker", "Reddy", "Young", "Hall", "Philip", "Scott", "Allen"]


def random_string(rng):
    r = rng.random()
    if r < 0.30:
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if r < 0.40:
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}".upper()
    if r < 0.60:
        return "".join(str(rng.integers(0, 10)) for _ in range(int(rng.integers(6, 15))))
    if r < 0.75:
        a = int(rng.integers(1, 10_000_000))
        return f"{a:,}.{int(rng.integers(0, 100)):02d}" if rng.random() < 0.6 else f"{a}.{int(rng.integers(0,100)):02d}"
    if r < 0.90:
        sep = rng.choice(["/", "-", "."])
        return f"{rng.integers(1,32):02d}{sep}{rng.integers(1,13):02d}{sep}{rng.integers(1990,2031)}"
    alnum = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    return "".join(rng.choice(list(alnum)) for _ in range(int(rng.integers(6, 12))))


class SyntheticFonts(Dataset):
    """Renders names/numbers/dates/amounts with handwriting-style .ttf fonts (put Google Fonts
    like Caveat, Kalam, Reenie Beanie, Nanum Pen in a folder). Infinite variety, zero labelling."""

    def __init__(self, fonts_dir, n=100000, augment=True):
        self.fonts = [str(p) for p in Path(fonts_dir).rglob("*") if p.suffix.lower() in (".ttf", ".otf")]
        if not self.fonts:
            raise SystemExit(f"No fonts found in {fonts_dir}")
        self.n, self.aug = n, augment
        self.seed = 0 if augment else 999

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        from PIL import Image, ImageDraw, ImageFont
        rng = np.random.default_rng(None if self.aug else self.seed + i)
        text = random_string(rng)
        font = ImageFont.truetype(self.fonts[int(rng.integers(len(self.fonts)))], int(rng.integers(40, 72)))
        im = Image.new("L", (1600, 200), int(rng.integers(205, 256)))
        ImageDraw.Draw(im).text((30, 20), text, fill=int(rng.integers(0, 90)), font=font)
        g = tight_crop(np.array(im), pad=int(rng.integers(3, 10)))
        return _item(g, text, self.aug, rng)


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    tg = torch.cat([b[1] for b in batch])
    lens = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return imgs, tg, lens, [b[2] for b in batch]
