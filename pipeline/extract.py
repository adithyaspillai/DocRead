"""Template-based extraction: align scan/photo to the form -> crop every field -> CNN reads it."""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common.imgproc import clean_ink, tight_crop, to_gray

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass
class FieldResult:
    name: str
    kind: str
    box: list
    value: str = ""
    conf: float = 0.0
    crop: np.ndarray = None
    issue: str = ""          # "", "EMPTY", "LOW CONF", "FORMAT?"
    review: bool = False


@dataclass
class DocResult:
    file: str
    fields: list = field(default_factory=list)
    sig_score: float = None
    sig_verdict: str = ""
    aligned: np.ndarray = None
    align_inliers: int = 0

    @property
    def needs_review(self):
        return any(f.review for f in self.fields if f.kind != "signature") or self.sig_verdict in ("REVIEW", "MISMATCH", "NO REFERENCE")


def load_template(path):
    path = Path(path)
    t = json.loads(path.read_text())
    t["ref_img"] = cv2.imread(str(path.parent / t["reference"]))
    if t["ref_img"] is None:
        raise FileNotFoundError(path.parent / t["reference"])
    return t


def align(img, ref):
    """Perspective-align a scan/photo onto the reference form (ORB + RANSAC)."""
    rh, rw = ref.shape[:2]
    scale = rw / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    orb = cv2.ORB_create(5000)
    k1, d1 = orb.detectAndCompute(to_gray(ref), None)
    k2, d2 = orb.detectAndCompute(to_gray(img), None)
    if d1 is not None and d2 is not None:
        matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1), key=lambda m: m.distance)[:800]
        if len(matches) >= 20:
            src = np.float32([k2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst = np.float32([k1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            Hm, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            if Hm is not None and int(mask.sum()) >= 25:
                return cv2.warpPerspective(img, Hm, (rw, rh), borderValue=(255, 255, 255)), int(mask.sum())
    return cv2.resize(img, (rw, rh)), 0     # fallback: assume already a straight scan


def clean_field(gray):
    """Remove printed ruled lines + border artefacts, return (clean gray, ink mask)."""
    bg = int(np.percentile(gray, 90))
    bw = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, gray.shape[1] // 3), 1))
    lines = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, k), np.ones((5, 1), np.uint8))
    out = gray.copy()
    out[lines > 0] = bg
    bw[lines > 0] = 0
    m = 4
    out[:m, :] = bg; out[-m:, :] = bg; out[:, :m] = bg; out[:, -m:] = bg
    bw[:m, :] = 0; bw[-m:, :] = 0; bw[:, :m] = 0; bw[:, -m:] = 0
    return out, clean_ink(bw, 20)


def validate(kind, text, fld):
    """Cheap, rule-based sanity checks (no LLM). Returns (normalised text, ok)."""
    t = text.strip()
    if kind == "date":
        m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", t)
        if not m:
            return t, False
        d, mo, y = int(m[1]), int(m[2]), int(m[3])
        y += 2000 if y < 100 else 0
        try:
            datetime(y, mo, d)
        except ValueError:
            return t, False
        return f"{d:02d}/{mo:02d}/{y}", True
    if kind == "amount":
        s = t.replace(",", "")
        return t, bool(re.fullmatch(r"\d+(\.\d{1,2})?", s))
    if kind == "digits":
        lo, hi = fld.get("min_len", 1), fld.get("max_len", 40)
        return t, t.isdigit() and lo <= len(t) <= hi
    return t, len(t) > 0


class Pipeline:
    def __init__(self, template, recognizer, verifier=None, sig_db=None, conf_threshold=0.85):
        self.tpl, self.rec, self.ver = template, recognizer, verifier
        self.sig_db, self.thr = Path(sig_db) if sig_db else None, conf_threshold

    def _references(self, key):
        if not (self.sig_db and key):
            return []
        d = self.sig_db / key
        files = [p for p in sorted(d.glob("*")) if p.suffix.lower() in IMG_EXT] if d.is_dir() else []
        return [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]

    def process(self, path):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"cannot read {path}")
        aligned, inl = align(img, self.tpl["ref_img"])
        gray = to_gray(aligned)
        res = DocResult(file=Path(path).name, aligned=aligned, align_inliers=inl)
        values, sig_crop, sig_fld = {}, None, None
        for f in self.tpl["fields"]:
            x0, y0, x1, y1 = f["box"]
            fr = FieldResult(f["name"], f["kind"], f["box"])
            clean, ink = clean_field(gray[y0:y1, x0:x1])
            if np.count_nonzero(ink) < 40:
                fr.issue, fr.review, fr.crop = "EMPTY", f["kind"] != "signature", clean
            else:
                fr.crop = tight_crop(clean, pad=8, mask=ink)
                if f["kind"] == "signature":
                    sig_crop, sig_fld = fr.crop, f
                else:
                    text, fr.conf = self.rec.read(fr.crop, f["kind"])
                    fr.value, ok = validate(f["kind"], text, f)
                    if not ok:
                        fr.issue = "FORMAT?"
                    elif fr.conf < self.thr:
                        fr.issue = "LOW CONF"
                    fr.review = bool(fr.issue)
                    values[f["name"]] = fr.value
            res.fields.append(fr)
        if sig_fld is not None:
            if sig_crop is None:
                res.sig_verdict = "NO SIGNATURE"
            elif self.ver is None:
                res.sig_verdict = "NOT CHECKED"
            else:
                refs = self._references(values.get(sig_fld.get("sig_key", "")))
                if not refs:
                    res.sig_verdict = "NO REFERENCE"
                else:
                    res.sig_score = self.ver.score(sig_crop, refs)
                    res.sig_verdict = self.ver.verdict(res.sig_score)
        return res


def annotate(res, thr_ok=(0, 160, 0), thr_bad=(0, 0, 220)):
    img = res.aligned.copy()
    for f in res.fields:
        x0, y0, x1, y1 = f.box
        bad = f.review or (f.kind == "signature" and res.sig_verdict in ("MISMATCH", "REVIEW", "NO REFERENCE", "NO SIGNATURE"))
        col = thr_bad if bad else thr_ok
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 3)
        if f.kind == "signature":
            label = res.sig_verdict + (f" ({res.sig_score:.2f})" if res.sig_score is not None else "")
        else:
            label = f"{f.value or f.issue}  [{f.conf*100:.0f}%]" if f.conf else (f.issue or "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(img, (x0, y0 - th - 14), (x0 + tw + 10, y0), col, -1)
        cv2.putText(img, label, (x0 + 5, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img
