"""Image helpers shared by training and inference (so both see identical inputs)."""
import cv2
import numpy as np

H, W = 48, 320            # text-line recognizer input
SH, SW = 96, 192          # signature input


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _stretch(r):
    """Float image, ink=1, paper=0."""
    bg = np.percentile(r, 97)
    ink = np.percentile(r, 1)
    if bg - ink < 25:
        return np.zeros_like(r, dtype=np.float32)
    return np.clip((bg - r) / (bg - ink), 0, 1).astype(np.float32)


def normalize_line(g, H=H, W=W):
    g = to_gray(g)
    h, w = g.shape
    nw = max(8, min(W, int(round(w * H / h))))
    r = cv2.resize(g, (nw, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    canvas = np.zeros((H, W), np.float32)
    canvas[:, :nw] = _stretch(r)
    return canvas[None]


def clean_ink(bw, min_area=15):
    """Remove specks from a binary (255=ink) mask."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    return keep


def ink_mask(g):
    g = cv2.GaussianBlur(to_gray(g), (3, 3), 0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return clean_ink(bw)


def tight_crop(g, pad=6, mask=None):
    g = to_gray(g)
    m = ink_mask(g) if mask is None else mask
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return g
    y0, y1 = max(0, ys.min() - pad), min(g.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(g.shape[1], xs.max() + pad + 1)
    return g[y0:y1, x0:x1]


def normalize_sig(g, H=SH, W=SW):
    g = tight_crop(to_gray(g), pad=4)
    h, w = g.shape
    s = min(H / h, W / w) * 0.95
    nh, nw = max(2, int(h * s)), max(2, int(w * s))
    r = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    canvas = np.zeros((H, W), np.float32)
    y, x = (H - nh) // 2, (W - nw) // 2
    canvas[y:y + nh, x:x + nw] = _stretch(r)
    return canvas[None]


def augment(g, rng, rot=3.0, shear=0.25, scale=(0.85, 1.15), lines=True):
    """Handwriting-style augmentation on a uint8 gray image (dark ink, light paper)."""
    g = to_gray(g)
    bg = int(np.percentile(g, 97))
    h0, w0 = g.shape
    pt, pb = rng.integers(0, max(2, h0 // 4), 2)
    pl, pr = rng.integers(0, max(2, h0 // 2), 2)
    g = cv2.copyMakeBorder(g, int(pt), int(pb), int(pl), int(pr), cv2.BORDER_CONSTANT, value=bg)
    h, w = g.shape
    cx, cy = w / 2, h / 2
    ang, sh, sx = rng.uniform(-rot, rot), rng.uniform(-shear, shear), rng.uniform(*scale)
    R = np.vstack([cv2.getRotationMatrix2D((cx, cy), ang, 1.0), [0, 0, 1]])
    S = np.array([[sx, sh, cx - sx * cx - sh * cy], [0, 1, 0], [0, 0, 1]])
    g = cv2.warpAffine(g, (R @ S)[:2], (w, h), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    r = rng.random()
    if r < 0.25:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))      # thicker strokes
    elif r < 0.45:
        g = cv2.dilate(g, np.ones((2, 2), np.uint8))     # thinner strokes
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        g = cv2.GaussianBlur(g, (k, k), 0)
    g = g.astype(np.float32)
    g = (g - bg) * rng.uniform(0.6, 1.05) + bg * rng.uniform(0.75, 1.0)
    g += rng.normal(0, rng.uniform(0, 10), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if lines and rng.random() < 0.25:                    # leftover form underline
        y = h - int(rng.integers(0, h // 5 + 1)) - 1
        cv2.line(g, (0, y), (w, y), int(rng.integers(100, 180)), int(rng.integers(1, 3)))
    return g
