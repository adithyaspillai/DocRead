# docread: handwriting + signature extraction to Excel (no LLMs)

Everything is a small CNN trained from scratch. No pretrained weights, no LLM, no cloud API.

    scan / phone photo
      -> align to the form (ORB features + RANSAC homography)
      -> crop each field, strip printed lines
      -> text fields : CNN + BiLSTM + CTC recognizer, decoding limited to the characters the field allows
         signature   : Siamese CNN compared with the reference signatures on file
      -> rule checks (valid date, amount format, digit-only IDs) + confidence
      -> Excel: values, confidence, red = "human look here", cropped evidence images, summary formulas

## 1. Setup (use a GPU, e.g. free Colab T4)
    pip install -r requirements.txt

## 2. Datasets to download
| Purpose | Dataset | How |
|---|---|---|
| Digits, account numbers, amounts | MNIST (stitched into digit strings) | auto-downloads with `--mnist` |
| Handwritten names | Kaggle "Handwriting Recognition" (landlord), 330k name images | download, then `python -m tools.prepare_kaggle_names <csv> <img_dir>` |
| Handwritten words, mixed text | IAM Handwriting DB (free registration, fki.tic.iam.unibe.ch) | get `words.tgz` + `ascii/words.txt`, then `python -m tools.prepare_iam data/iam` |
| Dates, amounts, IDs in handwriting styles | Synthetic: put 20-50 handwriting .ttf files (Google Fonts: Caveat, Kalam, Reenie Beanie, Nanum Pen...) in `fonts/` | `--fonts fonts/` |
| Signatures | CEDAR (55 signers x 24 genuine + 24 skilled forgeries); also BHSig260 (Bengali/Hindi) | `signature.data` understands both, plus the Kaggle layout |

(Check each page for current download links and licences before use.)

## 3. Train
    python -m recognizer.train --out checkpoints/rec.pt --epochs 40 \
        --mnist 60000 --fonts fonts/ --font-samples 150000 \
        --lines data/names/labels.tsv --lines data/iam/labels.tsv

    python -m signature.train --data data/CEDAR --out checkpoints/sig.pt --epochs 60

Training prints CER (character error rate) and exact-match per data source. Signature validation is on
signers the model never saw, and the decision threshold is set at the equal-error point.

## 4. Make the demo form, fill it by hand, photograph it
    python -m tools.make_form --out templates      # print templates/form_blank.png

Add 3-5 genuine signatures of the demo signer to `sigdb/<account_no>/ref1.png ...`.

## 5. Run
    python -m pipeline.run --template templates/customer_form.json --input scans/ \
        --rec checkpoints/rec.pt --sig checkpoints/sig.pt --sig-db sigdb/ --out results.xlsx

Outputs `results.xlsx` and `annotated/*_read.jpg` (boxes + what the model read: good for the video).

## Getting accuracy up
- Evaluate on your own handwriting: write 100-200 filled forms, keep the truth in a TSV, fine-tune on half and test on half. Real in-domain samples beat any amount of generic data.
- Keep the field-type constraints (`kind` in the template): they remove most O/0, l/1 confusions.
- Set `--conf` to trade automation against safety; low-confidence fields go red for human review.
