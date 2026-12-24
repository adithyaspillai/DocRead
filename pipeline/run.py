"""  python -m pipeline.run --template templates/customer_form.json --input samples/ \
        --rec checkpoints/rec.pt --sig checkpoints/sig.pt --sig-db sigdb/ --out results.xlsx"""
import argparse
from pathlib import Path

import cv2

from pipeline.excel import write_excel
from pipeline.extract import IMG_EXT, Pipeline, annotate, load_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--input", required=True, help="image file or folder of scans/photos")
    ap.add_argument("--rec", required=True)
    ap.add_argument("--sig", default=None, help="signature model (optional)")
    ap.add_argument("--sig-db", default=None, help="folder: <key>/<reference signatures>")
    ap.add_argument("--out", default="results.xlsx")
    ap.add_argument("--annotated", default="annotated")
    ap.add_argument("--conf", type=float, default=0.85)
    a = ap.parse_args()

    from recognizer.infer import Recognizer
    rec = Recognizer(a.rec)
    ver = None
    if a.sig:
        from signature.verify import SignatureVerifier
        ver = SignatureVerifier(a.sig)
    tpl = load_template(a.template)
    pipe = Pipeline(tpl, rec, ver, a.sig_db, a.conf)

    p = Path(a.input)
    files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
    Path(a.annotated).mkdir(exist_ok=True)
    results = []
    for f in files:
        r = pipe.process(f)
        results.append(r)
        cv2.imwrite(str(Path(a.annotated) / (f.stem + "_read.jpg")), annotate(r))
        print(f"{f.name}: " + " | ".join(f"{x.name}={x.value or x.issue}" for x in r.fields if x.kind != "signature")
              + f" | signature {r.sig_verdict}" + (" | REVIEW" if r.needs_review else ""))
    write_excel(results, tpl, a.out, a.conf)
    print("saved", a.out)


if __name__ == "__main__":
    main()
