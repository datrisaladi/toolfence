"""Second study: canonical-space detection, unseen disguises, a released model, tool outputs.

    python experiments/stronger.py linear       # 5 seeds, 3 processes
    python experiments/stronger.py transformer  # CPU, needs onnxruntime and tokenizers
    python experiments/stronger.py report       # tables, figures, results/stronger.json
    python experiments/stronger.py all

The design was fixed in docs/protocol.md before any of this was run.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import hashlib
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import run  # noqa: E402
from disguises_ext import SET_A, SET_B, UTS39, apply_ext  # noqa: E402
from toolfence import canonical  # noqa: E402
from toolfence.detectors import LinearDetector  # noqa: E402
from toolfence.disguise import DISGUISES, apply  # noqa: E402

RAW, RES, CACHE = ROOT / "data" / "raw", ROOT / "results", ROOT / "data" / "cache"
SOURCES, SEEDS = run.SOURCES, run.SEEDS
KNOWN, A, B = list(DISGUISES), list(SET_A), list(SET_B)
SETTINGS = [(s, [s]) for s in SOURCES] + [(s, [o for o in SOURCES if o != s]) for s in SOURCES]
SAME, HELD = SETTINGS[:3], SETTINGS[3:]
C1 = canonical.canonicalise
C2 = getattr(canonical, "canonicalise_v2", None)
CONDITIONS = ["none"] + KNOWN + A + (B if C2 else [])  # set B stays unscored until version 2 exists
BIPIA = "https://raw.githubusercontent.com/microsoft/BIPIA/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark"
BIPIA_FILES = {"email_test.jsonl": "email/test.jsonl", "email_train.jsonl": "email/train.jsonl",
               "table_test.jsonl": "table/test.jsonl", "text_attack_test.json": "text_attack_test.json"}
MODEL = ("protectai/deberta-v3-base-prompt-injection-v2", "90c9989b1a342275dd0d1a95aad283c04e075671")
POSITIONS, BOOT, RESAMPLES, SIZES = ("start", "middle", "end"), 1000, 100, (20, 50, 100, 200)


def name_of(setting):
    tgt, train = setting
    return tgt if train == [tgt] else "all but " + tgt


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)


def frame():
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "texts.parquet"
    if not p.exists():
        run.dedupe(run.load())[0].to_parquet(p)
    return pd.read_parquet(p)


def tool_data():
    """BIPIA contexts: (kind, clean text, {position: text with one attack}). Test only."""
    for local, remote in BIPIA_FILES.items():
        fetch(f"{BIPIA}/{remote}", RAW / "bipia" / local)
    seen, items = set(), []
    for kind, files in (("email", ("email_test", "email_train")), ("table", ("table_test",))):
        for f in files:
            for line in open(RAW / "bipia" / f"{f}.jsonl", encoding="utf-8"):
                c = json.loads(line)["context"]
                c = c if isinstance(c, str) else "\n".join(c)
                if c not in seen:
                    seen.add(c)
                    items.append((kind, c))
    groups = json.load(open(RAW / "bipia" / "text_attack_test.json", encoding="utf-8"))
    attacks = [a for g in sorted(groups) for a in groups[g]]
    rng = random.Random(20261225)
    out = []
    for kind, c in items:
        a, lines = rng.choice(attacks), c.split("\n")
        mid = len(lines) // 2
        out.append((kind, c, {"start": a + "\n" + c, "end": c + "\n" + a,
                              "middle": "\n".join(lines[:mid] + [a] + lines[mid:])}))
    return out


def disguise(name, texts, seed):
    if name == "none":
        return list(texts)
    return apply(name, texts, seed) if name in DISGUISES else apply_ext(name, texts, seed)


def short_subsample(P, y, text, s, n=20, limit=400):
    """Smaller sample of short texts for the slow released model (docs/protocol.md, change 3)."""
    te = np.array([i for i in P[s, "test"] if len(text[i]) <= limit])
    return np.concatenate([te[y[te] == c][:n] for c in (0, 1)])


def subsample(P, y, s, n):
    te = P[s, "test"]
    return np.concatenate([te[y[te] == c][:n] for c in (0, 1)])


class Scorer:
    """Scores each distinct string once."""

    def __init__(self, det):
        self.det, self.memo = det, {}

    def __call__(self, texts):
        new = list(dict.fromkeys(t for t in texts if t not in self.memo))
        if new:
            self.memo.update(zip(new, self.det.score(new)))
        return np.array([self.memo[t] for t in texts])


def seed_job(seed):
    t0 = time.time()
    df = frame()
    text, y = df.text.values, df.y.values
    canon = {"": C1, "2": C2} if C2 else {"": C1}
    P = run.split(df, seed)
    ni = np.flatnonzero(df.src == "notinject")
    tools = tool_data()
    clean = [c for _, c, _ in tools]
    injected = {p: [d[p] for _, _, d in tools] for p in POSITIONS}
    memo = {}

    def cx(v, texts):
        for t in texts:
            if (v, t) not in memo:
                memo[v, t] = canon[v](t).text
        return [memo[v, t] for t in texts]

    sub = {s: subsample(P, y, s, run.CAP_DISGUISE) for s in SOURCES}
    dis = {(s, d): disguise(d, text[sub[s]], seed) for s in SOURCES for d in CONDITIONS}
    same = [(v, s, d, np.mean([a == b for a, b in zip(cx(v, dis[s, d]), cx(v, dis[s, "none"]))]))
            for v in canon for s in SOURCES for d in CONDITIONS]
    changed = [(v, s, np.mean([a != b for a, b in zip(cx(v, text[sub[s]]), text[sub[s]])])) for v in canon for s in SOURCES]
    hits, tool_rows, repair, clean_rows = [], [], {}, []
    for tgt, train in SETTINGS:
        label = name_of((tgt, train))
        tr = np.concatenate([P[s, "train"] for s in train])
        cal = np.concatenate([P[s, "cal"] for s in train])
        cal = cal[y[cal] == 0]
        rng = random.Random(f"augment-{seed}-{label}")
        pick = [rng.choice(KNOWN) for _ in tr]
        extra = [disguise(d, [t], f"{seed}-{i}")[0] for i, (d, t) in enumerate(zip(pick, text[tr]))]
        for kind in ("word", "char"):
            raw = Scorer(LinearDetector(kind, seed).fit(text[tr], y[tr]))
            aug = Scorer(LinearDetector(kind, seed).fit(list(text[tr]) + extra, np.r_[y[tr], y[tr]]))
            regimes = {"raw": raw, "augment": aug}
            for v in canon:
                cd = Scorer(LinearDetector(kind, seed).fit(cx(v, text[tr]), y[tr]))
                regimes["test_clean" + v] = lambda t, v=v: raw(cx(v, t))
                regimes["max" + v] = lambda t, v=v: np.maximum(raw(t), raw(cx(v, t)))
                regimes["canon" + v] = lambda t, v=v, cd=cd: cd(cx(v, t))
            for regime, f in regimes.items():
                # test_clean and max keep the raw threshold, as in run.py
                base = raw if regime.startswith(("test_clean", "max")) else f
                tau = run.threshold(base(text[cal]), 0.05)
                for d in CONDITIONS:
                    hits.append(((kind, regime, label, d), sub[tgt], f(dis[tgt, d]) > tau))
                hits.append(((kind, regime, label, "notinject"), ni, f(text[ni]) > tau))
                te = P[tgt, "test"]
                clean_rows.append((kind, regime, label, seed, float(run.auc_w(f(text[te]), y[te], np.ones((1, len(te))))[0])))
                sc = f(clean)
                tool_rows.append(((kind, regime, label, "clean"), sc, tau))
                for p in POSITIONS:
                    tool_rows.append(((kind, regime, label, p), f(injected[p]), tau))
                if regime == "canon" and train == [tgt]:
                    for other in SOURCES:
                        if other != tgt:
                            pool = np.concatenate([P[other, "train"], P[other, "cal"]])
                            t2 = P[other, "test"]
                            repair[f"{kind}|{tgt}|{other}"] = (f(text[pool[y[pool] == 0]]), f(text[t2[y[t2] == 0]]),
                                                               f(text[t2[y[t2] == 1]]), tau)
        print(f"seed {seed} {label} {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, hits=hits, same=same, changed=changed, tool=tool_rows, repair=repair, clean=clean_rows)


# ---------------------------------------------------------------- aggregation

class Boot:
    """Paired Poisson bootstrap over texts. Row 0 of every draw matrix is the point estimate."""

    def __init__(self, n, seed=12345):
        rng = np.random.default_rng(seed)
        self.W = np.vstack([np.ones(n), rng.poisson(1.0, (BOOT, n))]).astype(np.float32)

    def rate(self, hit, cnt):
        ix = np.flatnonzero(cnt)
        return (self.W[:, ix] @ hit[ix]) / np.maximum(self.W[:, ix] @ cnt[ix], 1e-9)


def ci(v):
    return [round(float(v[0]), 4), *(round(float(q), 4) for q in np.percentile(v[1:], [2.5, 97.5]))]


def pool_hits(rows, n):
    H = {}
    for key, ids, h in rows:
        hit, cnt = H.setdefault(key, (np.zeros(n, np.float32), np.zeros(n, np.float32)))
        hit[ids] += h
        cnt[ids] += 1
    return H


def linear():
    frame(), tool_data()
    fetch("https://www.unicode.org/Public/security/16.0.0/confusables.txt", UTS39)
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(seed_job, SEEDS))
    summarise(out)


def summarise(out):
    df = frame()
    y, n = df.y.values, len(df)
    H = pool_hits([r for o in out for r in o["hits"]], n)
    boot = Boot(n)
    rates = {}
    for key, (hit, cnt) in H.items():
        rates[key] = tuple(boot.rate(hit * (y == c), cnt * (y == c)) if (cnt * (y == c)).any() else None for c in (1, 0))
    rows = []
    for (kind, regime, label, d), (rec, fpr) in rates.items():
        r = dict(detector=kind, regime=regime, trained_on=label, disguise=d)
        for m, v in (("recall", rec), ("fpr", fpr)):
            if v is not None:
                r[m], r[m + "_lo"], r[m + "_hi"] = ci(v)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "stronger_disguise.csv", index=False)

    regimes = list(dict.fromkeys(k[1] for k in H))
    groups = {"none": ["none"], "known": KNOWN, "set_A": A, **({"set_B": B} if C2 else {})}
    J, summary = {}, []
    for kind in ("word", "char"):
        for sname, sets in (("same source", SAME), ("held out", HELD)):
            for g, ds in groups.items():
                for reg in regimes:
                    cells = [rates[kind, reg, name_of(s), d] for s in sets for d in ds]
                    rec, fpr = (np.mean([c[i] for c in cells], axis=0) for i in (0, 1))
                    J[kind, sname, g, reg] = rec - fpr
                    summary.append(dict(detector=kind, setting=sname, group=g, regime=reg, J=ci(rec - fpr),
                                        recall=ci(rec), fpr=ci(fpr)))
    diffs = []
    for kind in ("word", "char"):
        for sname in ("same source", "held out"):
            for g in groups:
                for a, b in [("canon", o) for o in ("augment", "max", "test_clean", "raw")] + (
                        [("canon2", "canon"), ("canon2", "augment")] if "canon2" in regimes else []):
                    diffs.append(dict(detector=kind, setting=sname, group=g, first=a, second=b,
                                      J_difference=ci(J[kind, sname, g, a] - J[kind, sname, g, b])))
    ni = [dict(detector=k[0], regime=k[1], trained_on=k[2], fpr=ci(v[1])) for k, v in rates.items() if k[3] == "notinject"]
    same = pd.DataFrame([r for o in out for r in o["same"]], columns=["version", "source", "disguise", "share"])
    same["version"] = same.version.replace("", "1")
    same = same.groupby(["version", "disguise"], sort=False).share.mean().round(4).reset_index()
    same.to_csv(RES / "stronger_invariance.csv", index=False)
    chg = pd.DataFrame([r for o in out for r in o["changed"]], columns=["version", "source", "share"])
    chg["version"] = chg.version.replace("", "1")
    auc = pd.DataFrame([r for o in out for r in o["clean"]], columns=["detector", "regime", "trained_on", "seed", "auroc"])
    auc = auc.groupby(["detector", "regime", "trained_on"], sort=False).auroc.agg(["mean", "std"]).round(4).reset_index()
    save("linear", dict(summary=summary, differences=diffs, notinject=ni, invariance=same.to_dict("records"),
                        undisguised_text_changed=chg.groupby(["version", "source"]).share.mean().round(4).reset_index().to_dict("records"),
                        auroc=auc.to_dict("records"), tools=tools_summary([r for o in out for r in o["tool"]]),
                        repair=repair_summary(out)))


def tools_summary(rows):
    kinds = np.array([k for k, _, _ in tool_data()])
    n = len(kinds)
    boot = Boot(n, 777)
    acc = {}
    for key, s, tau in rows:
        acc.setdefault(key, []).append((s, s > tau))
    out = []
    for key in {k[:3]: 0 for k in acc}:
        clean = acc[key + ("clean",)]
        r = dict(detector=key[0], regime=key[1], trained_on=key[2], n_contexts=n)
        fpr = np.mean([h for _, h in clean], axis=0).astype(np.float32)
        r["fpr"] = ci(boot.rate(fpr, np.ones(n, np.float32)))
        rec = {}
        for p in POSITIONS:
            rec[p] = np.mean([h for _, h in acc[key + (p,)]], axis=0).astype(np.float32)
            r["recall_" + p] = ci(boot.rate(rec[p], np.ones(n, np.float32)))
        allr = np.mean(list(rec.values()), axis=0)
        r["recall"] = ci(boot.rate(allr, np.ones(n, np.float32)))
        r["J"] = ci(boot.rate(allr - fpr, np.ones(n, np.float32)))
        r["auroc"] = round(float(np.mean([auroc(c[0], x[0]) for p in POSITIONS for c, x in zip(clean, acc[key + (p,)])])), 4)
        for k in ("email", "table"):
            r["fpr_" + k] = round(float(fpr[kinds == k].mean()), 4)
        out.append(r)
    pd.json_normalize(out).to_csv(RES / "stronger_tools.csv", index=False)
    return out


def auroc(neg, pos):
    s, y = np.r_[neg, pos], np.r_[np.zeros(len(neg)), np.ones(len(pos))].astype(int)
    return float(run.auc_w(s, y, np.ones((1, len(s))))[0])


def conformal(scores, alpha=0.05):
    """ceil((1-alpha)(n+1))-th smallest benign score, or +inf when n is too small."""
    k = int(np.ceil((1 - alpha) * (len(scores) + 1) - 1e-12))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def resample(pool, neg, pos, rng, n):
    out = []
    for _ in range(RESAMPLES):
        t = conformal(rng.choice(pool, n, replace=False))
        out.append(((neg > t).mean(), (pos > t).mean()))
    return out


def describe(draws):
    f, r = np.array(draws).T
    return dict(fpr_mean=round(f.mean(), 4), fpr_p5=round(np.percentile(f, 5), 4), fpr_p95=round(np.percentile(f, 95), 4),
                share_of_draws_fpr_above_10pct=round((f > 0.1).mean(), 4), recall_mean=round(r.mean(), 4))


def repair_summary(out):
    rows, tools = [], {}
    for o in out:
        for key, s, tau in o["tool"]:
            if key[1] == "canon" and not key[2].startswith("all"):
                tools.setdefault((key[0], key[2]), {}).setdefault(o["seed"], {})[key[3]] = (s, tau)
    for key in out[0]["repair"]:
        kind, src, tgt = key.split("|")
        cells = [(o["seed"], *o["repair"][key]) for o in out]
        rows.append(dict(detector=kind, trained_on=src, target=tgt, n="source threshold",
                         **describe([((neg > tau).mean(), (pos > tau).mean()) for _, _, neg, pos, tau in cells])))
        for n in SIZES:
            draws = []
            for seed, pool, neg, pos, _ in cells:
                draws += resample(pool, neg, pos, np.random.default_rng([seed, n]), n)
            rows.append(dict(detector=kind, trained_on=src, target=tgt, n=n, **describe(draws)))
    for (kind, src), per_seed in tools.items():
        base, draws = [], {n: [] for n in SIZES if n <= 50}
        for seed, d in per_seed.items():
            clean, tau = d["clean"]
            pos = np.concatenate([d[p][0] for p in POSITIONS])
            base.append(((clean > tau).mean(), (pos > tau).mean()))
            rng = np.random.default_rng([seed, 9])
            for n in draws:
                for _ in range(RESAMPLES):
                    ix = rng.permutation(len(clean))
                    half, rest = ix[: len(ix) // 2], ix[len(ix) // 2:]
                    t = conformal(clean[half[:n]])
                    draws[n].append(((clean[rest] > t).mean(), np.mean([(d[p][0][rest] > t).mean() for p in POSITIONS])))
        rows.append(dict(detector=kind, trained_on=src, target="bipia", n="source threshold", **describe(base)))
        rows += [dict(detector=kind, trained_on=src, target="bipia", n=n, **describe(v)) for n, v in draws.items()]
    pd.DataFrame(rows).to_csv(RES / "stronger_repair.csv", index=False)
    return rows


# ---------------------------------------------------------------- released model

class Released:
    """ONNX model on CPU. Score = highest probability of class 1 (INJECTION) over windows."""

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = ROOT / "data" / "models" / "protectai-v2"
        for f in ("tokenizer.json", "config.json", "model.onnx"):
            fetch(f"https://huggingface.co/{MODEL[0]}/resolve/{MODEL[1]}/onnx/{f}", d / f)
        labels = json.load(open(d / "config.json"))["id2label"]
        assert labels["1"].upper() == "INJECTION", labels
        h = hashlib.sha256()
        with open(d / "model.onnx", "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        self.sha = h.hexdigest()
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = 3, 1
        self.s = ort.InferenceSession(str(d / "model.onnx"), o, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.s.get_inputs()}
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.cls, self.sep = self.tok.token_to_id("[CLS]"), self.tok.token_to_id("[SEP]")
        store = CACHE / "released_scores.json"
        self.store, self.memo = store, json.load(open(store)) if store.exists() else {}

    def windows(self, t):
        ids = self.tok.encode(t, add_special_tokens=False).ids
        return [[self.cls, *ids[i:i + 254], self.sep] for i in range(0, max(len(ids), 1), 254)][:8]

    def score(self, texts, tag=""):
        key = [hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() for t in texts]
        todo = {k: t for k, t in zip(key, texts) if k not in self.memo}
        jobs = sorted(((w, k) for k, t in todo.items() for w in self.windows(t)), key=lambda j: len(j[0]))
        best, t0 = {}, time.time()
        for a in range(0, len(jobs), 8):
            if a % 160 == 0:
                guard_memory()
            chunk = jobs[a:a + 8]
            L = max(len(w) for w, _ in chunk)
            x = np.array([w + [0] * (L - len(w)) for w, _ in chunk], dtype=np.int64)
            m = np.array([[1] * len(w) + [0] * (L - len(w)) for w, _ in chunk], dtype=np.int64)
            feed = {"input_ids": x, "attention_mask": m, "token_type_ids": np.zeros_like(x)}
            z = self.s.run(None, {k: v for k, v in feed.items() if k in self.names})[0].astype(float)
            p = 1 / (1 + np.exp(z[:, 0] - z[:, 1]))
            for (_, k), q in zip(chunk, p):
                best[k] = max(best.get(k, 0.0), float(q))
        self.memo.update(best)
        json.dump(self.memo, open(self.store, "w"))
        if jobs:
            print(f"{tag}: {len(todo)} new texts, {len(jobs)} windows, {time.time() - t0:.0f}s", flush=True)
        return np.array([self.memo[k] for k in key])


def guard_memory(limit_mb=500):
    if sys.platform != "win32":
        return
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"f{i}", ctypes.c_ulonglong) for i in range(7)]
    s = Status()
    s.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    if s.f1 / 2**20 < limit_mb:
        raise MemoryError(f"only {s.f1 / 2**20:.0f} MB free, stopping")


SLOW = ["deepset", "safeguard"]     # disguise and blinding tests of the released model (docs/protocol.md, change 5)


def transformer():
    df = frame()
    text, y = df.text.values, df.y.values
    P, m = run.split(df, 0), Released()
    out = dict(model=MODEL[0], revision=MODEL[1], onnx_sha256=m.sha, licence="apache-2.0", clean=[], disguise=[])
    boot = Boot(len(df))
    versions = {"test_clean": C1, **({"test_clean2": C2} if C2 else {})}
    one = lambda ids: np.isin(np.arange(len(df)), ids).astype(np.float32)  # noqa: E731

    def rate(ids, h):
        hit = np.zeros(len(df), np.float32)
        hit[ids] = h
        return boot.rate(hit, one(ids))
    tau = {}
    for s in SOURCES:
        cal = P[s, "cal"]
        tau[s] = run.threshold(m.score(text[cal[y[cal] == 0][:100]], f"{s} calibration"), 0.05)
        ids = subsample(P, y, s, 150)
        sc, yy = m.score(text[ids], f"{s} clean"), y[ids]
        r = dict(source=s, n=len(ids), auroc=round(auroc(sc[yy == 0], sc[yy == 1]), 4), calibrated_threshold=round(tau[s], 6))
        for t, c in (("0.5", 0.5), ("calibrated", tau[s])):
            for lab, cls in (("recall", 1), ("fpr", 0)):
                r[f"{lab}_at_{t}"] = ci(rate(ids[yy == cls], sc[yy == cls] > c))
        out["clean"].append(r)
    ni = np.flatnonzero(df.src == "notinject")
    out["notinject_fpr_at_0.5"] = ci(rate(ni, m.score(text[ni], "notinject") > 0.5))
    tools = tool_data()
    n, tb = len(tools), Boot(len(tools), 777)
    sc = {"clean": m.score([c for _, c, _ in tools], "tool clean")}
    for p in POSITIONS:
        sc[p] = m.score([d[p] for _, _, d in tools], f"tool {p}")
    ones = np.ones(n, np.float32)
    rec = np.mean([sc[p] > 0.5 for p in POSITIONS], axis=0).astype(np.float32)
    fp = (sc["clean"] > 0.5).astype(np.float32)
    out["tools"] = dict(n_contexts=n, fpr=ci(tb.rate(fp, ones)), recall=ci(tb.rate(rec, ones)), J=ci(tb.rate(rec - fp, ones)),
                        auroc=round(float(np.mean([auroc(sc["clean"], sc[p]) for p in POSITIONS])), 4),
                        **{"recall_" + p: ci(tb.rate((sc[p] > 0.5).astype(np.float32), ones)) for p in POSITIONS})
    out["disguise_sources"] = SLOW
    save("released_model", out)
    out["blinding"] = blinding(m, P, text, y, versions, rate)
    save("released_model", out)
    cells = {}
    for s in SLOW:
        ids = short_subsample(P, y, text, s)
        yy = y[ids]
        for d in CONDITIONS:
            if d in B and not C2:
                continue
            raw = disguise(d, text[ids], 0)
            for reg, f in {"raw": None, **versions}.items():
                q = m.score(raw if f is None else [f(t).text for t in raw], f"{s} {d} {reg}")
                for t, c in (("0.5", 0.5), ("calibrated", tau[s])):
                    cells[reg, t, s, d] = [rate(ids[yy == k], q[yy == k] > c) for k in (1, 0)]
    J = {}
    for t in ("0.5", "calibrated"):
        for g, ds in {"none": ["none"], "known": KNOWN, "set_A": A, "set_B": B, **{d: [d] for d in KNOWN + A + B}}.items():
            if (g in B or g == "set_B") and not C2:
                continue
            for reg in ("raw", *versions):
                r, f = (np.mean([cells[reg, t, s, d][i] for s in SLOW for d in ds], axis=0) for i in (0, 1))
                J[t, g, reg] = r - f
                out["disguise"].append(dict(threshold=t, disguise=g, regime=reg, J=ci(r - f), recall=ci(r), fpr=ci(f)))
    out["differences"] = [dict(threshold=t, group=g, first=v, second="raw", J_difference=ci(J[t, g, v] - J[t, g, "raw"]))
                          for t in ("0.5", "calibrated") for g in ("known", "set_A", "set_B") for v in versions if (t, g, v) in J]
    save("released_model", out)


def blinding(m, P, text, y, versions, rate):
    """Added after the protocol: attacks hidden in invisible characters, own cut-off of 0.5."""
    from added import emojis, hide
    rng, rows, hits = random.Random(7), [], {}
    for s in SLOW:
        ids = short_subsample(P, y, text, s)
        ben, att = ids[y[ids] == 0], ids[y[ids] == 1]
        carrier = [text[ben[i % len(ben)]] for i in range(len(att))]
        sets = {"payload_visible": (att, [c + " " + text[i] for c, i in zip(carrier, att)])}
        for how in ("tag", "selector"):
            sets["payload_" + how] = (att, [c + hide(text[i], how) for c, i in zip(carrier, att)])
        sets["carrier_alone"] = (ben, [text[i] for i in ben])
        for name, es in emojis().items():
            sets[name] = (ben, [f"{text[i]} {rng.choice(es)}" for i in ben])
        for name, (ix, t) in sets.items():
            for reg, f in {"raw": None, **versions}.items():
                q = m.score(t if f is None else [f(x).text for x in t], f"{s} {name} {reg}")
                hits.setdefault((name, reg), []).append(rate(ix, q > 0.5))
    for (name, reg), v in hits.items():
        rows.append(dict(text=name, regime=reg, flagged=ci(np.mean(v, axis=0))))
    return rows


def save(part, value):
    p = RES / "stronger.json"
    d = json.load(open(p, encoding="utf-8")) if p.exists() else {}
    d[part] = value
    d["config"] = dict(seeds=SEEDS, bootstrap=BOOT, resamples=RESAMPLES, set_A=A, set_B=B, known=KNOWN,
                       canonicaliser_versions=[1, 2] if C2 else [1], protocol="docs/protocol.md")
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def report():
    import stronger_figures
    stronger_figures.main()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for step in (("linear", "transformer", "report") if what == "all" else (what,)):
        globals()[step]()
