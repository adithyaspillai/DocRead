"""Finds genuine/forged signatures in the common public dataset layouts (torch-free)."""
import re
from pathlib import Path

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def scan_signatures(root):
    """-> {signer: {"genuine": [Path], "forged": [Path]}}
    Understands: CEDAR (original_1_3.png / forgeries_1_3.png), BHSig260 (folder/B-S-1-G-01.tif, ...-F-...),
    Kaggle layout (train/001/*.png + train/001_forg/*.png), and root/<signer>/{genuine,forged}/*."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        name, parent = p.stem.lower(), p.parent.name.lower()
        m = re.match(r"(original|forgeries)_(\d+)_\d+", name)
        if m:
            kind, signer = ("genuine" if m.group(1) == "original" else "forged"), m.group(2)
        elif parent.endswith("_forg"):
            kind, signer = "forged", parent[:-5]
        elif parent in ("genuine", "real", "forged", "forgery", "forgeries", "fake"):
            kind = "genuine" if parent in ("genuine", "real") else "forged"
            signer = p.parent.parent.name.lower()
        elif "-g-" in name or "-f-" in name:
            kind, signer = ("genuine" if "-g-" in name else "forged"), parent
        else:
            kind, signer = "genuine", parent
        out.setdefault(signer, {"genuine": [], "forged": []})[kind].append(p)
    return {k: v for k, v in out.items() if len(v["genuine"]) >= 2}
