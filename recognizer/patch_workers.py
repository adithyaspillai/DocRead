"""Run once from the docread folder:  python patch_workers.py
Adds a --workers option (default 0 = safest on Windows) to both training scripts."""
import re, pathlib

p = pathlib.Path("recognizer/train.py"); s = p.read_text()
if "--workers" not in s:
    s = s.replace('    a = ap.parse_args()',
                  '    ap.add_argument("--workers", type=int, default=0, help="data-loading processes (Windows: keep 0-2)")\n    a = ap.parse_args()', 1)
    s = s.replace("num_workers=4, drop_last=True, persistent_workers=True)",
                  "num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)")
    s = s.replace("collate_fn=collate, num_workers=2)", "collate_fn=collate, num_workers=0)")
    s = s.replace('torch.cuda.amp.GradScaler(enabled=dev == "cuda")', 'torch.amp.GradScaler("cuda", enabled=dev == "cuda")')
    p.write_text(s)

p = pathlib.Path("signature/train.py"); s = p.read_text()
if "--workers" not in s:
    s = s.replace('    a = ap.parse_args()',
                  '    ap.add_argument("--workers", type=int, default=0)\n    a = ap.parse_args()', 1)
    s = s.replace("shuffle=True, num_workers=4, drop_last=True)", "shuffle=True, num_workers=a.workers, drop_last=True)")
    s = s.replace("DataLoader(ds, 128, num_workers=2)", "DataLoader(ds, 128, num_workers=0)")
    p.write_text(s)
print("patched")