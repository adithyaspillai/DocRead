"""Character set + per-field-type constraints (used to restrict decoding)."""
import string
import numpy as np

LETTERS = string.ascii_letters
DIGITS = string.digits
CHARS = DIGITS + LETTERS + " .,-/'&@:#()$%"
BLANK = 0                      # CTC blank
N_CLASSES = len(CHARS) + 1
_idx = {c: i + 1 for i, c in enumerate(CHARS)}

# What each field type is allowed to contain. Constrained decoding removes whole
# classes of errors (e.g. "O" vs "0" in an account number) without any language model.
KINDS = {
    "text":   CHARS,
    "name":   LETTERS + " .'-",
    "digits": DIGITS,
    "amount": DIGITS + ".,",
    "date":   DIGITS + "/-.",
    "alnum":  DIGITS + LETTERS,
    "ref":    DIGITS + LETTERS + "-/",
}


def encode(text):
    return [_idx[c] for c in text if c in _idx]


def decode(ids):
    out, prev = [], 0
    for i in ids:
        if i != prev and i != BLANK:
            out.append(CHARS[i - 1])
        prev = i
    return "".join(out)


def allowed_mask(kind):
    m = np.zeros(N_CLASSES, dtype=bool)
    m[BLANK] = True
    for c in KINDS[kind]:
        m[_idx[c]] = True
    return m
