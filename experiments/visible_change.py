"""Share of legitimate texts that cleaning changes visibly (more than recomposing the same characters)."""
import csv
import unicodedata

import added
import stronger as st


def nfc(t):
    return unicodedata.normalize("NFC", t)


rows = []
for name, texts in added.harm_texts().items():
    r = [name, len(texts)]
    for c in (st.C1, st.C2):
        out = [c(t).text for t in texts]
        r += [round(sum(a != b for a, b in zip(out, texts)) / len(texts), 4),
              round(sum(nfc(a) != nfc(b) for a, b in zip(out, texts)) / len(texts), 4)]
    rows.append(r)
with open(st.RES / "legitimate_visible_change.csv", "w", newline="") as f:
    csv.writer(f).writerows(["text,n,v1_changed,v1_visibly_changed,v2_changed,v2_visibly_changed".split(","), *rows])
