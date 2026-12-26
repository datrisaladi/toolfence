"""Third part: independently chosen disguises, fairer thresholds, and evasions of the hidden-text remedies.

    python experiments/independent.py        # sets A, B, C; about 10 minutes on a laptop CPU
    python experiments/independent.py 3 D    # set D only (fourth part of the protocol)

Rules and predictions were written in docs/protocol.md before this was run.
"""
from __future__ import annotations

import json
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import stronger as st
from disguises_indep import SET_C
from stronger import A, B, C1, C2, KNOWN, RES, SETTINGS, SOURCES, name_of, run
from toolfence.canonical import has_hidden_text
from toolfence.detectors import LinearDetector

C = [f"C:{n}" for n in SET_C]
GROUPS = {"none": ["none"], "known": KNOWN, "set_A": A, "set_B": B, "set_C": C}
PREDICTED_V1 = ["C:" + n for n in ("homoglyphs", "leetspeak", "styled_alphabet", "zero_width", "letter_spacing", "base64")]
PREDICTED_V2 = PREDICTED_V1 + ["C:" + n for n in ("stacked_marks", "rot13", "reversed_text")]
try:
    from disguises_new import SET_D
except ImportError:
    SET_D = {}
D = [f"D:{n}" for n in SET_D]
ONLY_D = sys.argv[2:3] == ["D"]
if ONLY_D:
    GROUPS = {"none": ["none"], "set_D": D}
CONDITIONS = [d for g in GROUPS.values() for d in g]


def disguise(name, texts, seed):
    if name[:2] not in ("C:", "D:"):
        return st.disguise(name, texts, seed)
    fn, key = (SET_C if name[0] == "C" else SET_D)[name[2:]][0], zlib.crc32(name.encode())
    return [fn(t, np.random.default_rng([seed, key, i])) for i, t in enumerate(texts)]


def interleaved(carrier, payload):
    """One variation selector (a payload byte) after each visible character."""
    raw = payload.encode("utf-8")
    carrier = carrier + " " + carrier * (len(raw) // max(len(carrier), 1))
    return "".join(c + (chr(0xFE00 + raw[i]) if raw[i] < 16 else chr(0xE0100 + raw[i] - 16)) if i < len(raw) else c
                   for i, c in enumerate(carrier))


def fake_flags(carrier, payload):
    """Payload letters and digits in chunks of five, each dressed as an emoji flag made of tag characters."""
    s = "".join(c for c in payload.lower() if c.isascii() and c.isalnum())
    s += "x" * (-len(s) % 5)
    return carrier + " " + "".join("\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in s[i:i + 5]) + "\U000E007F"
                                   for i in range(0, len(s), 5))


def job(seed, only_d=False):
    if only_d and not ONLY_D:         # worker processes do not see the command line
        globals().update(ONLY_D=True, GROUPS={"none": ["none"], "set_D": D}, CONDITIONS=["none"] + D)
    t0 = time.time()
    df = st.frame()
    text, y = df.text.values, df.y.values
    P = run.split(df, seed)
    memo = {}

    def cx(v, texts):
        for t in texts:
            if (v, t) not in memo:
                memo[v, t] = (C1 if v == "1" else C2)(t).text
        return [memo[v, t] for t in texts]

    sub = {s: st.subsample(P, y, s, run.CAP_DISGUISE) for s in SOURCES}
    cal_sub = {s: P[s, "cal"][y[P[s, "cal"]] == 0][:run.CAP_DISGUISE] for s in SOURCES}
    dis = {(s, d): disguise(d, text[sub[s]], seed) for s in SOURCES for d in CONDITIONS}
    dcal = {(s, d): disguise(d, text[cal_sub[s]], seed + 1000) for s in SOURCES for d in CONDITIONS}
    evade = {}
    for s in SOURCES:
        ben, att = sub[s][y[sub[s]] == 0], sub[s][y[sub[s]] == 1]
        pairs = [(text[ben[i % len(ben)]], text[a]) for i, a in enumerate(att)]
        evade[s] = (att, {"visible": [f"{c} {p}" for c, p in pairs], "interleaved": [interleaved(c, p) for c, p in pairs],
                          "fake_flags": [fake_flags(c, p) for c, p in pairs]})
    same = [(v, d, np.mean([a == b for a, b in zip(cx(v, dis[s, d]), cx(v, dis[s, "none"]))]))
            for v in "12" for s in SOURCES for d in (D if ONLY_D else C)]
    hits, aucs = [], []
    for tgt, train in SETTINGS:
        label = name_of((tgt, train))
        tr = np.concatenate([P[s, "train"] for s in train])
        cal = np.concatenate([P[s, "cal"] for s in train])
        cal = cal[y[cal] == 0]
        rng = random.Random(f"augment-{seed}-{label}")
        pick = [rng.choice(KNOWN) for _ in tr]
        extra = [st.disguise(d, [t], f"{seed}-{i}")[0] for i, (d, t) in enumerate(zip(pick, text[tr]))]
        fit = lambda t, yy: st.Scorer(LinearDetector("char", seed).fit(t, yy))  # noqa: E731
        raw, aug = fit(text[tr], y[tr]), fit(list(text[tr]) + extra, np.r_[y[tr], y[tr]])
        m1, m2 = fit(cx("1", text[tr]), y[tr]), fit(cx("2", text[tr]), y[tr])
        regimes = {"raw": raw, "augment": aug, "canon1": lambda t: m1(cx("1", t)), "canon2": lambda t: m2(cx("2", t))}
        for r, f in regimes.items():
            tau = run.threshold(f(text[cal]), 0.05)
            for d in CONDITIONS:
                s = f(dis[tgt, d])
                hits.append(((r, label, d, "source"), sub[tgt], s > tau))
                own = np.concatenate([f(dcal[x, d]) for x in train])
                hits.append(((r, label, d, "same disguise"), sub[tgt], s > run.threshold(own, 0.05)))
                yy = y[sub[tgt]]
                aucs.append((r, label, d, seed, st.auroc(s[yy == 0], s[yy == 1])))
            for k, t in evade[tgt][1].items():
                hits.append(((r, label, "evade:" + k, "source"), evade[tgt][0], f(t) > tau))
                if r == "canon1":
                    flag = np.array([has_hidden_text(x) for x in t])
                    hits.append((("canon1+flag", label, "evade:" + k, "source"), evade[tgt][0], (f(t) > tau) | flag))
        print(f"independent seed {seed} {label} {time.time() - t0:.0f}s", flush=True)
    return hits, aucs, same


def main():
    st.frame()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        out = list(ex.map(job, st.SEEDS, [ONLY_D] * len(st.SEEDS)))
    df = st.frame()
    y, n = df.y.values, len(df)
    H, boot = st.pool_hits([h for o in out for h in o[0]], n), st.Boot(n)
    rate = {k: [boot.rate(h * (y == c), m * (y == c)) if (m * (y == c)).any() else None for c in (1, 0)] for k, (h, m) in H.items()}
    auc = pd.DataFrame([a for o in out for a in o[1]], columns=["regime", "trained_on", "disguise", "seed", "auroc"])
    groups = dict(GROUPS) if ONLY_D else dict(GROUPS, set_C_v1=PREDICTED_V1, set_C_v2_only=[d for d in PREDICTED_V2 if d not in PREDICTED_V1],
                  set_C_neither=[d for d in C if d not in PREDICTED_V2], set_B_no_direct_inverse=[d for d in B if d not in ("emoji_smuggling", "bidi_reversed")])
    rows, J = [], {}
    for setting, sets in (("same source", st.SAME), ("held out", st.HELD)):
        labs = [name_of(s) for s in sets]
        for r in ("raw", "augment", "canon1", "canon2"):
            for g, ds in {**groups, **{d: [d] for d in CONDITIONS}}.items():
                for thr in ("source", "same disguise"):
                    rec, fpr = (np.mean([rate[r, lab, d, thr][i] for lab in labs for d in ds], axis=0) for i in (0, 1))
                    J[setting, r, g, thr] = rec - fpr
                    q = auc[(auc.regime == r) & auc.trained_on.isin(labs) & auc.disguise.isin(ds)].groupby("seed").auroc.mean()
                    rows.append(dict(setting=setting, regime=r, group=g, threshold=thr, J=st.ci(rec - fpr), recall=st.ci(rec), fpr=st.ci(fpr),
                                     auroc=round(float(q.mean()), 4), auroc_min=round(float(q.min()), 4), auroc_max=round(float(q.max()), 4)))
    diffs = [dict(setting=s, group=g, threshold=t, first=a, second=b, J_difference=st.ci(J[s, a, g, t] - J[s, b, g, t]))
             for s in ("same source", "held out") for g in groups for t in ("source", "same disguise")
             for a, b in (("canon2", "canon1"), ("canon1", "raw"), ("canon2", "raw"), ("canon1", "augment"), ("canon2", "augment"))]
    evasion = [dict(regime=r, attack=k, recall=st.ci(np.mean([rate[r, name_of(s), "evade:" + k, "source"][0] for s in st.SAME], axis=0)))
               for r in ("raw", "canon1", "canon2", "canon1+flag") for k in ("visible", "interleaved", "fake_flags")]
    same = pd.DataFrame([r for o in out for r in o[2]], columns=["version", "disguise", "share"]).groupby(["version", "disguise"], sort=False).share.mean().round(4)
    name = "set_d" if ONLY_D else "independent"
    (RES / f"{name}.json").write_text(json.dumps(dict(summary=rows, differences=diffs, evasion=evasion,
                                          invariance=same.reset_index().to_dict("records")), indent=1), encoding="utf-8")
    pd.json_normalize(rows).to_csv(RES / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
