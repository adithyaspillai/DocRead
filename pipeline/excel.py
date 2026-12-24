from io import BytesIO

import cv2
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L

F = "Arial"
HEAD = PatternFill("solid", fgColor="1F2A5A")
RED = PatternFill("solid", fgColor="F8CBAD")
GREEN = PatternFill("solid", fgColor="C6EFCE")
AMBER = PatternFill("solid", fgColor="FFEB9C")


def _png(img, max_h=60):
    h, w = img.shape[:2]
    s = max_h / h
    img = cv2.resize(img, (max(1, int(w * s)), max_h), interpolation=cv2.INTER_AREA)
    return XLImage(BytesIO(cv2.imencode(".png", img)[1].tobytes()))


def write_excel(results, template, path, conf_threshold):
    text_fields = [f for f in template["fields"] if f["kind"] != "signature"]
    has_sig = any(f["kind"] == "signature" for f in template["fields"])
    wb = Workbook()

    # ---- Extracted ----
    ws = wb.active; ws.title = "Extracted"
    heads = ["File"]
    for f in text_fields:
        heads += [f["label"], f"{f['label']} confidence"]
    if has_sig:
        heads += ["Signature score", "Signature verdict"]
    heads += ["Needs review"]
    ws.append(heads)
    for c in ws[1]:
        c.font, c.fill = Font(name=F, bold=True, color="FFFFFF"), HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for r, res in enumerate(results, start=2):
        by = {f.name: f for f in res.fields}
        row = [res.file]
        for f in text_fields:
            row += [by[f["name"]].value, by[f["name"]].conf if by[f["name"]].conf else None]
        if has_sig:
            row += [res.sig_score, res.sig_verdict]
        row += ["YES" if res.needs_review else "NO"]
        ws.append(row)
        for i, f in enumerate(text_fields):
            vc, cc = 2 + 2 * i, 3 + 2 * i
            ws.cell(r, cc).number_format = "0.0%"
            if by[f["name"]].review:
                ws.cell(r, vc).fill = ws.cell(r, cc).fill = RED
                if by[f["name"]].issue == "EMPTY":
                    ws.cell(r, vc).value = "(empty)"
        col = 2 + 2 * len(text_fields)
        if has_sig:
            ws.cell(r, col).number_format = "0.00"
            v = ws.cell(r, col + 1)
            v.fill = GREEN if res.sig_verdict == "MATCH" else (AMBER if res.sig_verdict in ("REVIEW", "NOT CHECKED") else RED)
            col += 2
        n = ws.cell(r, col)
        n.fill = RED if res.needs_review else GREEN
        n.font = Font(name=F, bold=True)
        for c in ws[r]:
            if not c.font.b:
                c.font = Font(name=F)
    for i in range(1, len(heads) + 1):
        ws.column_dimensions[L(i)].width = 26 if i == 1 else 18
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "B2"
    last = len(results) + 1
    review_col = L(len(heads))

    # ---- Evidence (crop the model actually read, next to its answer) ----
    ev = wb.create_sheet("Evidence")
    ev.append(["File"] + [f["label"] for f in template["fields"]])
    for c in ev[1]:
        c.font, c.fill = Font(name=F, bold=True, color="FFFFFF"), HEAD
    for r, res in enumerate(results, start=2):
        ev.cell(r, 1, res.file).font = Font(name=F)
        ev.row_dimensions[r].height = 50
        for i, f in enumerate(res.fields, start=2):
            if f.crop is not None and f.issue != "EMPTY":
                ev.add_image(_png(f.crop, 60), f"{L(i)}{r}")
    ev.column_dimensions["A"].width = 26
    for i in range(2, len(template["fields"]) + 2):
        ev.column_dimensions[L(i)].width = 38

    # ---- Summary (live formulas) ----
    sm = wb.create_sheet("Summary", 0)
    rows = [
        ("Documents processed", f"=COUNTA(Extracted!A2:A{last})", "0"),
        ("Flagged for human review", f'=COUNTIF(Extracted!{review_col}2:{review_col}{last},"YES")', "0"),
        ("Straight-through rate", "=IF(B3=0,0,1-B4/B3)", "0.0%"),
        ("Confidence threshold used", conf_threshold, "0%"),
    ]
    sm["A1"] = "Extraction summary"; sm["A1"].font = Font(name=F, bold=True, size=14)
    for i, (k, v, fmt) in enumerate(rows, start=3):
        sm.cell(i, 1, k).font = Font(name=F)
        c = sm.cell(i, 2, v); c.number_format = fmt; c.font = Font(name=F, bold=True)
    sm["A8"] = "Average confidence per field"; sm["A8"].font = Font(name=F, bold=True)
    for i, f in enumerate(text_fields):
        sm.cell(9 + i, 1, f["label"]).font = Font(name=F)
        c = sm.cell(9 + i, 2, f"=IFERROR(AVERAGE(Extracted!{L(3 + 2 * i)}2:{L(3 + 2 * i)}{last}),0)")
        c.number_format = "0.0%"; c.font = Font(name=F)
    if has_sig:
        r0 = 10 + len(text_fields)
        for j, v in enumerate(["MATCH", "REVIEW", "MISMATCH"]):
            sm.cell(r0 + j, 1, f"Signatures: {v}").font = Font(name=F)
            sc = L(3 + 2 * len(text_fields))
            sm.cell(r0 + j, 2, f'=COUNTIF(Extracted!{sc}2:{sc}{last},"{v}")').font = Font(name=F)
    sm["A" + str(12 + len(text_fields) + 3)] = "Red cells = below the confidence threshold or failed a format check: a human should look."
    sm["A" + str(12 + len(text_fields) + 3)].font = Font(name=F, italic=True)
    sm.column_dimensions["A"].width = 38; sm.column_dimensions["B"].width = 14
    wb.save(path)
