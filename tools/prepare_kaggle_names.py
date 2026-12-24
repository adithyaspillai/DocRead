"""Kaggle 'Handwriting Recognition' (landlord) -> labels.tsv.
usage: python -m tools.prepare_kaggle_names data/names/written_name_train_v2.csv data/names/train_v2/train
Writes data/names/labels.tsv (paths relative to the tsv)."""
import csv, os, sys
csv_path, img_dir = sys.argv[1], sys.argv[2]
out_dir = os.path.dirname(csv_path)
rel = os.path.relpath(img_dir, out_dir)
n = 0
with open(csv_path, encoding="utf-8") as f, open(os.path.join(out_dir, "labels.tsv"), "w", encoding="utf-8") as o:
    for row in csv.DictReader(f):
        t = (row.get("IDENTITY") or "").strip()
        if t and t != "UNREADABLE" and os.path.exists(os.path.join(img_dir, row["FILENAME"])):
            o.write(f"{rel}/{row['FILENAME']}\t{t}\n"); n += 1
print("wrote", n, "rows")
