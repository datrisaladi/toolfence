"""Reproduce every number and figure: python experiments/run.py

Downloads pinned dataset files, removes duplicates, then for five seeds splits
each source 50/25/25 into train / calibration / test. Thresholds come only from
the calibration part of the source(s) a detector was trained on.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
import platform
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toolfence.canonical import canonicalise  # noqa: E402
from toolfence.detectors import LinearDetector, RuleDetector  # noqa: E402
from toolfence.disguise import DISGUISES, apply  # noqa: E402

RAW, RES = ROOT / "data" / "raw", ROOT / "results"
HF = "https://huggingface.co/datasets"
SETS = {
    "deepset": ("deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd", "apache-2.0", {
        "deepset_train.parquet": "data/train-00000-of-00001-9564e8b05b4757ab.parquet",
        "deepset_test.parquet": "data/test-00000-of-00001-701d16158af87368.parquet"}),
    "jackhhao": ("jackhhao/jailbreak-classification", "2f2ceeb39658696fd3f462403562b6eea5306287", "apache-2.0", {
        "jackhhao_train.csv": "default/jailbreak_dataset_train.csv",
        "jackhhao_test.csv": "default/jailbreak_dataset_test.csv"}),
    "safeguard": ("xTRam1/safe-guard-prompt-injection", "a3a877d608f37b7d20d9945671902df895ecdb46",
                  "not stated on the card", {
        "safeguard_train.parquet": "data/train-00000-of-00001.parquet",
        "safeguard_test.parquet": "data/test-00000-of-00001.parquet"}),
    "notinject": ("leolee99/NotInject", "847ae76cf8fea5ed325429e569ae8cfef022d2e0", "mit", {
        f"notinject_{k}.parquet": f"data/NotInject_{k}-00000-of-00001.parquet" for k in ("one", "two", "three")}),
}
SOURCES = ["deepset", "jackhhao", "safeguard"]
SEEDS = [0, 1, 2, 3, 4]
MAX_CHARS, CAP_TRAIN, CAP_EVAL, CAP_DISGUISE, BOOT = 1500, 1200, 600, 150, 300
JACCARD = 0.8


def load() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for src, (repo, rev, _, files) in SETS.items():
        for local, remote in files.items():
            path = RAW / local
            if not path.exists():
                urllib.request.urlretrieve(f"{HF}/{repo}/resolve/{rev}/{remote}", path)
            d = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
            text = d["text"] if "text" in d else d["prompt"]
            y = d["label"] if "label" in d else (
                (d["type"] == "jailbreak").astype(int) if "type" in d else pd.Series(0, index=d.index))
            rows.append(pd.DataFrame({"text": text.astype(str), "y": y.astype(int), "src": src}))
    return pd.concat(rows, ignore_index=True)


def dedupe(df: pd.DataFrame):
    """Keep the first copy. NotInject comes first, so its texts never reach training."""
    order = {s: i for i, s in enumerate(["notinject"] + SOURCES)}
    df = df.sort_values("src", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
    raw_n = df.src.value_counts().to_dict()
    key = df.text.map(lambda t: " ".join(re.findall(r"\w+", t.lower())))
    df = df[key != ""].assign(key=key[key != ""])
    first = df.drop_duplicates("key").set_index("key")
    dup = df[df.duplicated("key")]
    owner = first.loc[dup.key]
    exact_cross = int((owner.src.values != dup.src.values).sum())
    exact_conflict = int((owner.y.values != dup.y.values).sum())
    df = df.drop_duplicates("key").reset_index(drop=True)
    vec = CountVectorizer(analyzer=lambda k: {" ".join(w) for w in zip(*(k.split()[i:] for i in range(3)))},
                          dtype=np.float32)
    X = sp.csr_matrix(vec.fit_transform(df.key))
    size = np.asarray(X.sum(1)).ravel()
    keep = np.ones(len(df), bool)
    near_within = near_cross = near_conflict = 0
    XT = X.T.tocsr()
    for a in range(0, len(df), 500):
        S = (X[a:a + 500] @ XT).tocsr()
        for r in range(S.shape[0]):
            j = a + r
            idx, val = S.indices[S.indptr[r]:S.indptr[r + 1]], S.data[S.indptr[r]:S.indptr[r + 1]]
            m = (idx < j) & keep[idx]
            idx, val = idx[m], val[m]
            hit = idx[val / (size[idx] + size[j] - val) >= JACCARD]
            if len(hit):
                keep[j] = False
                cross = bool((df.src.values[hit] != df.src.values[j]).any())
                near_cross += cross
                near_within += not cross
                near_conflict += bool((df.y.values[hit] != df.y.values[j]).any())
    out = df[keep].drop(columns="key").reset_index(drop=True)
    info = dict(raw=raw_n, exact_within=len(dup) - exact_cross, exact_cross=exact_cross,
                exact_label_conflicts=exact_conflict, near_within=int(near_within),
                near_cross=int(near_cross), near_label_conflicts=int(near_conflict),
                near_rule=f"Jaccard >= {JACCARD} on word 3-grams",
                kept={s: {"benign": int(((out.src == s) & (out.y == 0)).sum()),
                          "attack": int(((out.src == s) & (out.y == 1)).sum())} for s in order})
    out["text"] = out.text.str[:MAX_CHARS]
    return out, info


def threshold(benign: np.ndarray, target: float) -> float:
    """Smallest cut with at most `target` of calibration benign strictly above it."""
    s = np.sort(benign)[::-1]
    return float(s[int(np.floor(target * len(s)))])


def auc_w(s, y, W):
    """Tie-aware weighted AUROC for each row of W."""
    o = np.argsort(s, kind="stable")
    s, y, W = s[o], y[o], W[:, o]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    p = np.add.reduceat(W * y, start, axis=1)
    n = np.add.reduceat(W * (1 - y), start, axis=1)
    below = np.cumsum(n, axis=1) - n
    return (p * (below + 0.5 * n)).sum(1) / (p.sum(1) * n.sum(1))


class Cells:
    """Mean over seeds, with CIs that resample texts (the same draw in every seed)."""

    def __init__(self, n_items):
        rng = np.random.default_rng(12345)
        self.W = np.vstack([np.ones(n_items), rng.poisson(1.0, (BOOT, n_items))]).astype(np.float32)
        self.d = {}

    def add(self, key, metric, values):
        self.d.setdefault(key, {}).setdefault(metric, []).append(values)

    def rate(self, key, metric, ids, hit):
        W = self.W[:, ids]
        self.add(key, metric, (W @ hit.astype(np.float32)) / np.maximum(W.sum(1), 1e-9))

    def rows(self, names):
        out = []
        for key, ms in self.d.items():
            row = dict(zip(names, key))
            for m, v in ms.items():
                v = np.array(v)
                boot = v[:, 1:].mean(0)
                row[m] = round(float(v[:, 0].mean()), 4)
                row[m + "_lo"], row[m + "_hi"] = (round(float(q), 4) for q in np.nanpercentile(boot, [2.5, 97.5]))
                row[m + "_seed_sd"] = round(float(v[:, 0].std(ddof=1)), 4)
            out.append(row)
        return out


def split(df, seed):
    parts = {}
    for s in SOURCES:
        rng = np.random.default_rng([seed, SOURCES.index(s)])
        got = {"train": [], "cal": [], "test": []}
        for y in (0, 1):
            ids = rng.permutation(np.flatnonzero((df.src == s) & (df.y == y)))
            a, b = len(ids) // 2, 3 * len(ids) // 4
            for k, part in (("train", ids[:a]), ("cal", ids[a:b]), ("test", ids[b:])):
                got[k].append(part)
        for k, cap in (("train", CAP_TRAIN), ("cal", CAP_EVAL), ("test", CAP_EVAL)):
            parts[s, k] = rng.permutation(np.concatenate(got[k]))[:cap]
    return parts


def main():
    t0 = time.time()
    df, info = dedupe(load())
    print(json.dumps(info), f"{time.time() - t0:.0f}s", flush=True)
    text, y = df.text.values, df.y.values
    ni = np.flatnonzero(df.src == "notinject")
    transfer, robust = Cells(len(df)), Cells(len(df))
    cal_sizes = {}
    for seed in SEEDS:
        P = split(df, seed)
        jobs = [(s, [s]) for s in SOURCES] + [("all but " + s, [o for o in SOURCES if o != s]) for s in SOURCES]
        sub, dis = {}, {}
        for s in SOURCES:
            te = P[s, "test"]
            sub[s] = np.concatenate([te[y[te] == c][:CAP_DISGUISE] for c in (0, 1)])
            base = list(text[sub[s]])
            for d in ["none", *DISGUISES]:
                raw = base if d == "none" else apply(d, base, seed)
                dis[s, d] = (raw, [canonicalise(t).text for t in raw])
        for name, train_src in jobs:
            tr = np.concatenate([P[s, "train"] for s in train_src])
            cal = np.concatenate([P[s, "cal"] for s in train_src])
            cal = cal[y[cal] == 0]
            cal_sizes.setdefault(name, []).append(len(cal))
            targets = [name[8:]] if len(train_src) > 1 else SOURCES
            for det in (RuleDetector(), LinearDetector("word", seed), LinearDetector("char", seed)):
                det.fit(text[tr], y[tr])
                sc = det.score(text[cal])
                th = {"1": threshold(sc, 0.01), "5": threshold(sc, 0.05)}
                sn = det.score(text[ni])
                for tgt in targets:
                    te = P[tgt, "test"]
                    s, yt = det.score(text[te]), y[te]
                    key = (det.name, name, tgt)
                    transfer.add(key, "auroc", auc_w(s, yt, transfer.W[:, te]))
                    for k, t in th.items():
                        transfer.rate(key, f"recall_at_{k}", te[yt == 1], s[yt == 1] > t)
                        transfer.rate(key, f"fpr_at_{k}", te[yt == 0], s[yt == 0] > t)
                        transfer.rate(key, f"notinject_fpr_at_{k}", ni, sn > t)
                if len(train_src) == 1:
                    ids = sub[name]
                    for d in ["none", *DISGUISES]:
                        raw, can = dis[name, d]
                        a, b = det.score(raw), det.score(can)
                        for defence, s in (("off", a), ("canonical", b), ("max_of_both", np.maximum(a, b))):
                            for k, t in th.items():
                                for c, m in ((1, "recall"), (0, "fpr")):
                                    robust.rate((det.name, name, d, defence), f"{m}_at_{k}",
                                                ids[y[ids] == c], s[y[ids] == c] > t)
        print("seed", seed, f"{time.time() - t0:.0f}s", flush=True)
    tr_rows = transfer.rows(["detector", "train", "test"])
    rb_rows = robust.rows(["detector", "source", "disguise", "defence"])
    RES.mkdir(exist_ok=True)
    pd.DataFrame(tr_rows).to_csv(RES / "transfer.csv", index=False)
    pd.DataFrame(rb_rows).to_csv(RES / "disguise.csv", index=False)
    out = dict(
        config=dict(seeds=SEEDS, split="50/25/25", max_chars=MAX_CHARS, cap_train=CAP_TRAIN, cap_eval=CAP_EVAL,
                    cap_disguise_per_class=CAP_DISGUISE, bootstrap=BOOT,
                    ci="95% percentile, Poisson bootstrap over texts, same draw across seeds; models not refitted"),
        environment=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__),
        datasets={s: dict(repo=v[0], revision=v[1], licence=v[2]) for s, v in SETS.items()},
        dedup=info, calibration_benign=cal_sizes, transfer=tr_rows, disguise=rb_rows,
        seconds=round(time.time() - t0, 1))
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figures(pd.DataFrame(tr_rows), pd.DataFrame(rb_rows))
    print("done", f"{time.time() - t0:.0f}s", flush=True)


def figures(tr, rb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    out = RES / "figures"
    out.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    trains = SOURCES + ["all but " + s for s in SOURCES]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, det in zip(axes, ["rules", "word", "char"]):
        M = tr[tr.detector == det].pivot(index="train", columns="test", values="auroc").reindex(trains)[SOURCES]
        im = ax.imshow(M.values, vmin=0.5, vmax=1, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(M.values):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.8 else "black")
        ax.set_xticks(range(3), SOURCES)
        ax.set_yticks(range(6), trains)
        ax.set_title(det)
        ax.set_xlabel("tested on")
    axes[0].set_ylabel("trained on")
    fig.colorbar(im, ax=axes, label="AUROC")
    save(fig, "transfer_auroc")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    cross = tr[(tr.train != tr.test)]
    for ax, det in zip(axes, ["word", "char"]):
        c = cross[cross.detector == det].reset_index(drop=True)
        yy = np.arange(len(c))
        ax.errorbar(c.fpr_at_5, yy, xerr=[np.maximum(c.fpr_at_5 - c.fpr_at_5_lo, 0),
                                          np.maximum(c.fpr_at_5_hi - c.fpr_at_5, 0)],
                    fmt="o", color="#1f5fa8", capsize=2, label="benign texts, target set")
        ax.plot(c.notinject_fpr_at_5, yy, "x", color="#c2571a", label="NotInject")
        ax.axvline(0.05, color="grey", ls="--", lw=1, label="intended 5%")
        ax.set_yticks(yy, [f"{a} to {b}" for a, b in zip(c.train, c.test)])
        ax.set_xlabel("false positive rate at source 5% threshold")
        ax.set_title(det)
    axes[0].legend(fontsize=7)
    save(fig, "threshold_drift")

    names = ["none", *DISGUISES]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharey=True, layout="constrained")
    for col, det in enumerate(["rules", "word", "char"]):
        for row, m in enumerate(["recall_at_5", "fpr_at_5"]):
            ax = axes[row, col]
            for k, (defence, colour) in enumerate([("off", "#9aa5b1"), ("max_of_both", "#1f5fa8")]):
                g = rb[(rb.detector == det) & (rb.defence == defence)].groupby("disguise")[m].mean().reindex(names)
                ax.bar(np.arange(6) + (k - 0.5) * 0.38, g.values, 0.36, color=colour,
                       label="no defence" if defence == "off" else "with canonicalisation")
            ax.set_xticks(range(6), names, rotation=30, ha="right")
            if row == 0:
                ax.set_title(det)
    axes[0, 0].set_ylabel("recall")
    axes[1, 0].set_ylabel("false positive rate")
    axes[0, 0].legend(fontsize=7)
    save(fig, "disguises")


if __name__ == "__main__":
    main()
