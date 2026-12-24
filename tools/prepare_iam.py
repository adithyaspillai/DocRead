"""IAM words -> labels.tsv.  Expects  <iam>/ascii/words.txt  and  <iam>/words/a01/a01-000u/*.png
usage: python -m tools.prepare_iam data/iam"""
import os, sys
root = sys.argv[1]
n = 0
with open(os.path.join(root, "ascii", "words.txt"), encoding="utf-8") as f, \
     open(os.path.join(root, "labels.tsv"), "w", encoding="utf-8") as o:
    for line in f:
        if line.startswith("#"):
            continue
        p = line.split()
        if p[1] != "ok":
            continue
        wid, text = p[0], " ".join(p[8:])
        a, b = wid.split("-")[0], "-".join(wid.split("-")[:2])
        path = f"words/{a}/{b}/{wid}.png"
        if os.path.exists(os.path.join(root, path)):
            o.write(f"{path}\t{text}\n"); n += 1
print("wrote", n, "rows")
