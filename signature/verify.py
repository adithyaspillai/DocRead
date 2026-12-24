import cv2
import numpy as np
import torch

from common.imgproc import normalize_sig
from signature.model import SigNet


class SignatureVerifier:
    def __init__(self, ckpt, device=None, review_band=0.10):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        d = torch.load(ckpt, map_location=self.dev)
        self.model = SigNet().to(self.dev)
        self.model.load_state_dict(d["state"]); self.model.eval()
        self.threshold, self.band = d["threshold"], review_band

    @torch.no_grad()
    def _emb(self, imgs):
        x = torch.from_numpy(np.stack([normalize_sig(i) for i in imgs])).to(self.dev)
        return self.model.embed(x)

    @torch.no_grad()
    def score(self, test_img, reference_imgs):
        """P(genuine) in 0..1 against all references on file (mean of the best 3)."""
        e = self._emb([test_img] + list(reference_imgs))
        logits = self.model.scale * (e[1:] @ e[0]) + self.model.bias
        p = torch.sigmoid(logits).cpu().numpy()
        return float(np.sort(p)[::-1][:3].mean())

    def verdict(self, score):
        if score >= self.threshold + self.band:
            return "MATCH"
        if score < self.threshold - self.band:
            return "MISMATCH"
        return "REVIEW"
