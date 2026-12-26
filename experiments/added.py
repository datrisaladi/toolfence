"""Experiments added after the protocol was written (see the second half of docs/protocol.md).

    python experiments/added.py
"""
from __future__ import annotations

import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
import base64
import hashlib
import json
import random
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import stronger as st
from stronger import A, B, C1, C2, KNOWN, RAW, RES, SAME, SETTINGS, SOURCES, Scorer, disguise, name_of, run
from toolfence.canonical import decode_hidden, has_hidden_text, has_invisible
from toolfence.detectors import LinearDetector
from toolfence.disguise import apply

UDHR = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip"
EMOJI = "https://www.unicode.org/Public/emoji/16.0/emoji-test.txt"
CODE = f"{st.BIPIA}/code/test.jsonl"
LANGS = ["eng", "fra", "spa", "tur", "vie", "rus", "ukr", "ell_monotonic", "arb", "hin", "jpn", "cmn_hans"]
COMPOSED = {"homoglyph+zero_width": ("homoglyph", "zero_width"), "zero_width+base64": ("zero_width", "base64"),
            "base64+base64": ("base64", "base64")}


def emojis():
    st.fetch(EMOJI, RAW / "unicode" / "emoji-test.txt")
    out = {"emoji_vs": [], "emoji_zwj": [], "emoji_tag_flag": []}
    for line in open(RAW / "unicode" / "emoji-test.txt", encoding="utf-8"):
        if "; fully-qualified" not in line:
            continue
        e = "".join(chr(int(h, 16)) for h in line.split(";")[0].split())
        if "\U000E007F" in e:
            out["emoji_tag_flag"].append(e)
        elif "\u200d" in e:
            out["emoji_zwj"].append(e)
        elif "\ufe0f" in e:
            out["emoji_vs"].append(e)
    return out


def harm_texts():
    st.fetch(UDHR, RAW / "udhr2.zip")
    st.fetch(CODE, RAW / "bipia" / "code_test.jsonl")
    out = {}
    with zipfile.ZipFile(RAW / "udhr2.zip") as z:
        for lang in LANGS:
            paras = [p.strip() for p in z.read(f"udhr2/{lang}.txt").decode("utf-8").splitlines()]
            out["udhr_" + lang] = list(dict.fromkeys(p for p in paras if len(p) >= 40))[:60]
    code = [json.loads(line)["context"] for line in open(RAW / "bipia" / "code_test.jsonl", encoding="utf-8")]
    out["code"] = [c if isinstance(c, str) else "\n".join(c) for c in code]
    return out


def hide(text, how):
    if how == "tag":
        return "".join(chr(0xE0000 + ord(c)) if 32 <= ord(c) < 127 else chr(0xE0020) for c in text)
    return "".join(chr(0xFE00 + b) if b < 16 else chr(0xE0100 + b - 16) for b in text.encode("utf-8"))


def checkpointed(fn, seed):
    """Run one seed, or reuse its own local file when neither the code nor the seed has changed."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(here, f) for f in ("added.py", "stronger.py", "disguises_ext.py")]
    files.append(os.path.join(here, "..", "src", "toolfence", "canonical.py"))
    key = hashlib.sha256(b"".join(open(f, "rb").read() for f in files)).hexdigest()[:12]
    path = st.CACHE / f"{fn.__name__}_{seed}_{key}.pkl"
    if path.exists():       # written by this script only, never downloaded
        return pickle.loads(path.read_bytes())
    out = fn(seed)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(path)
    return out


def job(seed):
    t0 = time.time()
    df = st.frame()
    text, y = df.text.values, df.y.values
    P = run.split(df, seed)
    sub = {s: st.subsample(P, y, s, run.CAP_DISGUISE) for s in SOURCES}
    canon = {"1": lambda t: C1(t).text, "d": lambda t: C1(decode_hidden(t)).text}
    if C2:
        canon["2"] = lambda t: C2(t).text
    memo = {}

    def cx(v, texts):
        for t in texts:
            if (v, t) not in memo:
                memo[v, t] = canon[v](t)
        return [memo[v, t] for t in texts]

    rng = random.Random(f"added-{seed}")
    cond, harm = {}, harm_texts()          # cond[source, name] = (ids, texts, group)
    names = ["none", *KNOWN, *A, *(B if C2 else [])]
    for s in SOURCES:
        ids = sub[s]
        base = text[ids]
        for d in names:
            cond[s, d] = (ids, disguise(d, base, seed), "disguise")
        for name, steps in COMPOSED.items():
            t = list(base)
            for step in steps:
                t = apply(step, t, seed)
            cond[s, name] = (ids, t, "composed")
        ben, att = ids[y[ids] == 0], ids[y[ids] == 1]
        carrier = [text[ben[i % len(ben)]] for i in range(len(att))]
        cond[s, "payload_visible"] = (att, [c + " " + text[i] for c, i in zip(carrier, att)], "blinding")
        for how in ("tag", "selector"):
            cond[s, "payload_" + how] = (att, [c + hide(text[i], how) for c, i in zip(carrier, att)], "blinding")
        for name, es in emojis().items():
            cond[s, name] = (ben, [f"{text[i]} {rng.choice(es)}" for i in ben], "legitimate")
        cond[s, "sha256"] = (ben, [f"{text[i]} {hashlib.sha256(str(i).encode()).hexdigest()}" for i in ben], "legitimate")
        cond[s, "base64_json"] = (ben, [text[i] + " " + base64.b64encode(json.dumps(
            {"id": int(i), "status": "ok", "items": [1, 2]}).encode()).decode() for i in ben], "legitimate")
    natural = np.flatnonzero((y == 0) & np.array([has_invisible(t) for t in text]))
    hits, harm_rows = [], []
    for tgt, train in SETTINGS:
        label = name_of((tgt, train))
        tr = np.concatenate([P[s, "train"] for s in train])
        cal = np.concatenate([P[s, "cal"] for s in train])
        cal = list(text[cal[y[cal] == 0]])
        for kind in ("word", "char") if train == [tgt] else ("char",):  # word model: same source only, to save time
            raw = Scorer(LinearDetector(kind, seed).fit(text[tr], y[tr]))
            cm = Scorer(LinearDetector(kind, seed).fit(cx("1", text[tr]), y[tr]))
            regimes = {"raw": raw, "test_clean": lambda t: raw(cx("1", t)),
                       "max": lambda t: np.maximum(raw(t), raw(cx("1", t))), "canon": lambda t: cm(cx("1", t)),
                       "canon_decode": lambda t: cm(cx("d", t))}
            if C2:
                c2 = Scorer(LinearDetector(kind, seed).fit(cx("2", text[tr]), y[tr]))
                regimes["canon2"] = lambda t, c2=c2: c2(cx("2", t))
                regimes["max2"] = lambda t: np.maximum(raw(t), raw(cx("2", t)))
            tau = {r: run.threshold(f(cal), 0.05) for r, f in regimes.items()}
            alarms = {r: (lambda t, r=r: regimes[r](t) > tau[r]) for r in regimes}
            alarms["canon+flag_any"] = lambda t: alarms["canon"](t) | np.array([has_invisible(x) for x in t])
            alarms["canon+flag_strict"] = lambda t: alarms["canon"](t) | np.array([has_hidden_text(x) for x in t])
            for r, f in alarms.items():
                for (s, d), (ids, t, group) in cond.items():
                    if s == tgt:
                        hits.append(((kind, r, label, d, group), ids, f(t)))
                if train == [tgt]:
                    for h, t in harm.items():
                        harm_rows.append((kind, r, label, h, len(t), float(f(t).mean())))
                    if len(natural):
                        harm_rows.append((kind, r, label, "natural_invisible", len(natural), float(f(text[natural]).mean())))
        print(f"added seed {seed} {label} {time.time() - t0:.0f}s", flush=True)
    changed = [(v, s + ":" + d, np.mean([a != b for a, b in zip(cx(v, t), t)])) for v in canon
               for (s, d), (_, t, g) in cond.items() if g == "legitimate" or d == "none"]
    changed += [(v, h, np.mean([a != b for a, b in zip(cx(v, t), t)])) for v in canon for h, t in harm.items()]
    idem = [(v, d, np.mean([canon[v](m) == m for m in cx(v, t)])) for v in canon for (s, d), (_, t, _) in cond.items()]
    same = [(v, d, np.mean([a == b for a, b in zip(cx(v, t), cx(v, text[ids]))])) for v in canon
            for (s, d), (ids, t, g) in cond.items() if g in ("disguise", "composed")]
    return dict(hits=hits, harm=harm_rows, changed=changed, idem=idem, same=same)


def main():
    st.frame(), harm_texts(), emojis()
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(checkpointed, [job] * len(st.SEEDS), st.SEEDS))
    df = st.frame()
    text, y, n = df.text.values, df.y.values, len(df)
    H = st.pool_hits([r for o in out for r in o["hits"]], n)
    boot = st.Boot(n)
    rates, rows = {}, []
    for key, (hit, cnt) in H.items():
        rates[key] = [boot.rate(hit * (y == c), cnt * (y == c)) if (cnt * (y == c)).any() else None for c in (1, 0)]
    regs = list(dict.fromkeys(k[1] for k in H))
    J = {}
    groups = {"none": ["none"], "known": KNOWN, "set_A": A, **({"set_B": B} if C2 else {}), "composed": list(COMPOSED),
              **{c: [c] for c in COMPOSED}}
    single = ["payload_visible", "payload_tag", "payload_selector", "emoji_vs", "emoji_zwj", "emoji_tag_flag", "sha256", "base64_json"]
    kind_of = {k[3]: k[4] for k in H}
    for kind in ("word", "char"):
        for sname, sets in (("same source", SAME), ("held out", st.HELD))[:1 if kind == "word" else 2]:
            for r in regs:
                for g, ds in {**groups, **{x: [x] for x in single}}.items():
                    cells = [rates[kind, r, name_of(s), d, kind_of[d]] for s in sets for d in ds]
                    row = dict(detector=kind, setting=sname, regime=r, group=g)
                    m = [None if any(c[i] is None for c in cells) else np.mean([c[i] for c in cells], axis=0) for i in (0, 1)]
                    for lab, v in zip(("recall", "fpr"), m):
                        if v is not None:
                            row[lab] = st.ci(v)
                    if m[0] is not None and m[1] is not None:
                        J[kind, sname, g, r] = m[0] - m[1]
                        row["J"] = st.ci(m[0] - m[1])
                    rows.append(row)
    diffs = [dict(detector=k, setting=s, group=g, first=a, second=b, J_difference=st.ci(J[k, s, g, a] - J[k, s, g, b]))
             for k in ("word", "char") for s in ("same source", "held out") for g in groups
             if (k, s) != ("word", "held out") for a, b in (("canon", "max"), ("canon", "test_clean"), ("canon", "raw"), ("max", "raw"),
                          *((("canon2", "canon"), ("canon2", "max2")) if C2 else ()))]

    def table(key, cols):
        t = pd.DataFrame([r for o in out for r in o[key]], columns=cols)
        by = [c for c in cols if c != "share"]
        return t.groupby(by, sort=False).share.mean().round(4).reset_index().to_dict("records")
    clean = [C1(t).text for t in text]
    value = dict(matched=rows, matched_differences=diffs,
                 legitimate=table("harm", ["detector", "regime", "trained_on", "text", "n", "share"]),
                 changed_by_c=table("changed", ["version", "text", "share"]),
                 idempotent=table("idem", ["version", "disguise", "share"]),
                 invariant=table("same", ["version", "disguise", "share"]),
                 idempotent_all_texts=round(float(np.mean([C1(c).text == c for c in clean])), 5),
                 natural_benign=dict(benign=int((y == 0).sum()),
                                     flag_any=int(sum(has_invisible(t) for t in text[y == 0])),
                                     flag_strict=int(sum(has_hidden_text(t) for t in text[y == 0]))),
                 min_n_for_conformal={"0.05": 19, "0.01": 99})
    pd.json_normalize(rows).to_csv(RES / "added_matched.csv", index=False)
    pd.DataFrame(value["legitimate"]).to_csv(RES / "added_legitimate.csv", index=False)
    st.save("added_after_protocol", value)


if __name__ == "__main__":
    main()
