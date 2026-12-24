"""Creates a printable demo form + its field template (print it, fill it by hand, photograph it).
  python -m tools.make_form --out templates            # blank form + template json
  python -m tools.make_form --out templates --sample samples --font path/to/handwriting.ttf   # fake filled samples for testing
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1240, 1754          # A4 @150dpi
SYS_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "Arial.ttf"]

FIELDS = [  # name, label, kind, y-of-underline
    ("full_name", "Full name", "name", 430),
    ("account_no", "Account number", "digits", 560),
    ("date", "Date (DD/MM/YYYY)", "date", 690),
    ("amount", "Amount", "amount", 820),
    ("reference", "Reference no.", "ref", 950),
]
SIG_BOX = [420, 1060, 1140, 1330]


def font(size, bold=False):
    for p in SYS_FONTS:
        try:
            return ImageFont.truetype(p.replace("Sans.ttf", "Sans-Bold.ttf") if bold else p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_blank():
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    # header band with a feature-rich pattern (helps the scanner/photo alignment lock on)
    d.rectangle([0, 0, W, 230], fill=(25, 40, 90))
    rng = np.random.default_rng(7)
    for _ in range(140):
        x, y, s = int(rng.integers(0, W)), int(rng.integers(0, 230)), int(rng.integers(8, 40))
        d.rectangle([x, y, x + s, y + s // 2], outline=(120, 150, 220), width=2)
    d.text((100, 85), "CUSTOMER DETAILS FORM", font=font(54, True), fill="white")
    d.text((100, 160), "Write clearly in the boxes. Use BLOCK letters for names.", font=font(26), fill=(210, 220, 245))
    for cx, cy in [(70, 280), (W - 70, 280), (70, H - 70), (W - 70, H - 70)]:  # corner markers
        d.rectangle([cx - 35, cy - 35, cx + 35, cy + 35], fill="black")
        d.rectangle([cx - 18, cy - 18, cx + 18, cy + 18], fill="white")
        d.rectangle([cx - 8, cy - 8, cx + 8, cy + 8], fill="black")
    tpl_fields = []
    for name, label, kind, y in FIELDS:
        d.text((100, y - 50), label, font=font(30), fill=(40, 40, 40))
        d.line([(420, y), (1140, y)], fill=(90, 90, 90), width=3)
        box = [425, y - 95, 1135, y - 8]
        tpl_fields.append({"name": name, "label": label, "kind": kind, "box": box})
    d.text((100, SIG_BOX[1] + 110), "Signature", font=font(30), fill=(40, 40, 40))
    d.rectangle(SIG_BOX, outline=(90, 90, 90), width=3)
    d.line([(SIG_BOX[0] + 30, SIG_BOX[3] - 60), (SIG_BOX[2] - 30, SIG_BOX[3] - 60)], fill=(170, 170, 170), width=2)
    d.text((100, H - 160), "Office use only - do not write below this line", font=font(22), fill=(130, 130, 130))
    tpl_fields.append({"name": "signature", "label": "Signature", "kind": "signature",
                       "box": [SIG_BOX[0] + 8, SIG_BOX[1] + 8, SIG_BOX[2] - 8, SIG_BOX[3] - 8], "sig_key": "account_no"})
    tpl = {"name": "customer_details_form", "reference": "form_blank.png", "size": [W, H], "fields": tpl_fields}
    return im, tpl


def synth_signature(seed, w=640, h=230):
    """Deterministic scribble signature for testing / the signature-db when you have no real ones."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 255, np.uint8)
    n = int(rng.integers(6, 10))
    xs = np.sort(rng.uniform(40, w - 40, n)); ys = rng.uniform(40, h - 40, n)
    pts = []
    for i in range(0, n - 2, 2):
        p0, p1, p2 = np.array([xs[i], ys[i]]), np.array([xs[i + 1], ys[i + 1]]), np.array([xs[i + 2], ys[i + 2]])
        for t in np.linspace(0, 1, 40):
            pts.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2)
    cv2.polylines(img, [np.int32(pts)], False, 20, 4, cv2.LINE_AA)
    cv2.line(img, (30, int(ys.mean()) + 40), (w - 60, int(ys.mean()) + 30), 20, 3, cv2.LINE_AA)
    return img


def fill_form(blank, tpl, values, font_path, sig_seed=0):
    im = blank.copy()
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font_path, 56)
    rng = np.random.default_rng(sig_seed)
    for fld in tpl["fields"]:
        if fld["kind"] == "signature":
            continue
        x0, y0, x1, y1 = fld["box"]
        d.text((x0 + 15 + int(rng.integers(0, 12)), y0 + 8 + int(rng.integers(0, 10))),
               values[fld["name"]], font=f, fill=(20, 20, 70))
    sx0, sy0, sx1, sy1 = tpl["fields"][-1]["box"]
    sig = synth_signature(sig_seed, sx1 - sx0 - 40, sy1 - sy0 - 40)
    arr = np.array(im)
    region = arr[sy0 + 20:sy0 + 20 + sig.shape[0], sx0 + 20:sx0 + 20 + sig.shape[1]]
    region[...] = np.minimum(region, np.stack([sig] * 3, -1))
    return Image.fromarray(arr)


def perspective_photo(img, seed=0, noise=6):
    """Simulate a phone photo: perspective tilt, rotation, shadow, noise (for testing alignment)."""
    rng = np.random.default_rng(seed)
    a = np.array(img); h, w = a.shape[:2]
    j = lambda m: rng.uniform(-m, m)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[60 + j(30), 50 + j(30)], [w - 40 + j(30), 40 + j(30)],
                      [w - 70 + j(30), h - 30 + j(30)], [40 + j(30), h - 60 + j(30)]])
    out = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(70, 70, 70))
    grad = np.linspace(0.8, 1.05, w)[None, :, None]
    out = np.clip(out * grad + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.GaussianBlur(out, (3, 3), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="templates")
    ap.add_argument("--sample", default=None)
    ap.add_argument("--font", default=SYS_FONTS[0])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    blank, tpl = build_blank()
    blank.save(out / "form_blank.png")
    (out / "customer_form.json").write_text(json.dumps(tpl, indent=2))
    print("wrote", out / "form_blank.png", "and", out / "customer_form.json")
    if a.sample:
        s = Path(a.sample); s.mkdir(parents=True, exist_ok=True)
        people = [("ANITA JOSEPH", "40281957316", "14/03/2026", "12,450.75", "INV-88213"),
                  ("Rahul Menon", "10293847561", "02/11/2026", "980.00", "REF4471A")]
        for i, p in enumerate(people):
            vals = dict(zip(["full_name", "account_no", "date", "amount", "reference"], p))
            f = fill_form(blank, tpl, vals, a.font, sig_seed=i + 1)
            perspective_photo(f, seed=i).save(s / f"scan_{i+1}.jpg", quality=88)
            (s / f"scan_{i+1}.truth.json").write_text(json.dumps(vals))
        print("wrote samples to", s)


if __name__ == "__main__":
    main()
