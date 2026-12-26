"""Does a canonicaliser cover a disguise? A check that needs no detector, no attack and no labels.

    python experiments/coverage_check.py        # writes results/coverage.csv

For harmless English paragraphs x (Universal Declaration of Human Rights) it compares the
character 3-grams of c(d(x)) with those of c(x): 1 means that cleaning restores the text, 0 that
nothing is left in common. The same overlap without cleaning shows how much the disguise damages the text.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

import added
import independent as ind
from stronger import A, B, C1, C2, KNOWN, RES


def grams(t):
    t = " " + " ".join(t.lower().split()) + " "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def overlap(a, b):
    """Shared share of the 3-gram counts (Dice coefficient)."""
    x, y = grams(a), grams(b)
    return 2 * sum((x & y).values()) / max(sum(x.values()) + sum(y.values()), 1)


def table(names):
    texts = added.harm_texts()["udhr_eng"]
    clean = {"raw": lambda t: t, "canon1": lambda t: C1(t).text, "canon2": lambda t: C2(t).text}
    rows = []
    for d in names:
        dis = ind.disguise(d, texts, 0)
        rows.append(dict(disguise=d, **{k: round(float(np.mean([overlap(c(a), c(b)) for a, b in zip(dis, texts)])), 4)
                                        for k, c in clean.items()}))
    return pd.DataFrame(rows)


CUT = 0.15      # fixed in docs/protocol.md, fourth part


if __name__ == "__main__":
    table(KNOWN + A + B + ind.C).to_csv(RES / "coverage.csv", index=False)
    if ind.D:
        t = table(ind.D)
        for k in ("raw", "canon1", "canon2"):
            t[k + "_predicted"] = ["detected" if v >= CUT else "missed" for v in t[k]]
        t.to_csv(RES / "set_d_predictions.csv", index=False)
