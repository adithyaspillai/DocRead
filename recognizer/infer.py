import cv2
import numpy as np
import torch

from common.charset import BLANK, CHARS, allowed_mask
from common.imgproc import normalize_line
from recognizer.model import CRNN


class Recognizer:
    def __init__(self, ckpt, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        d = torch.load(ckpt, map_location=self.dev)
        self.model = CRNN(d["n_classes"]).to(self.dev)
        self.model.load_state_dict(d["state"]); self.model.eval()
        self._masks = {}

    def _mask(self, kind):
        if kind not in self._masks:
            self._masks[kind] = torch.from_numpy(allowed_mask(kind)).to(self.dev)
        return self._masks[kind]

    @torch.no_grad()
    def read(self, gray, kind="text"):
        """-> (text, confidence 0..1). Decoding is restricted to the characters the field allows."""
        x = torch.from_numpy(normalize_line(gray))[None].to(self.dev)
        logits = self.model(x)[0].masked_fill(~self._mask(kind), -1e9)
        probs = logits.softmax(-1)
        p, idx = probs.max(-1)
        p, idx = p.cpu().numpy(), idx.cpu().numpy()
        chars, confs, prev, run = [], [], BLANK, []
        for i, pi in zip(idx, p):
            if i != prev:
                if prev != BLANK and run:
                    confs.append(max(run))
                run = []
                if i != BLANK:
                    chars.append(CHARS[i - 1])
            if i != BLANK:
                run.append(pi)
            prev = i
        if prev != BLANK and run:
            confs.append(max(run))
        if not chars:
            return "", 0.0
        return "".join(chars), float(np.exp(np.mean(np.log(np.clip(confs, 1e-6, 1)))))
