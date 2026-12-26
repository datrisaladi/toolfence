"""Figures for the second study, drawn only from results/stronger.json and its CSVs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
COLOURS = {"raw": "#9aa5b1", "test_clean": "#d59f0f", "max": "#c2571a", "augment": "#7a4fa3", "canon": "#1f5fa8",
           "canon2": "#1d8a6b"}
LABELS = {"raw": "no defence", "test_clean": "clean at test time only", "max": "max of raw and cleaned",
          "augment": "augmentation", "canon": "canonical space", "canon2": "canonical space, version 2"}


def out(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(RES / "figures" / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    d = json.load(open(RES / "stronger.json", encoding="utf-8"))
    S = pd.DataFrame(d["linear"]["summary"])
    regs = [r for r in COLOURS if r in set(S.regime)]
    groups = [g for g in ("none", "known", "set_A", "set_B") if g in set(S.group)]
    names = {"none": "undisguised", "known": "known\ndisguises", "set_A": "set A", "set_B": "set B\n(held back)"}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, setting in zip(axes, ("same source", "held out")):
        for i, r in enumerate(regs):
            c = S[(S.detector == "char") & (S.setting == setting) & (S.regime == r)].set_index("group").loc[groups]
            v = np.array(c.J.tolist())
            x = np.arange(len(groups)) + (i - (len(regs) - 1) / 2) * 0.8 / len(regs)
            ax.bar(x, v[:, 0], 0.76 / len(regs), color=COLOURS[r], label=LABELS[r])
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="black", lw=0.8)
        ax.set_xticks(range(len(groups)), [names[g] for g in groups])
        ax.set_title(f"char model, {setting}")
    axes[0].set_ylabel("recall minus false positive rate")
    axes[1].legend(fontsize=7, frameon=False)
    out(fig, "stronger_regimes")

    I = pd.DataFrame(d["linear"]["invariance"])
    vs = sorted(I.version.unique())
    order = [x for x in ["none"] + d["config"]["known"] + d["config"]["set_A"] + d["config"]["set_B"] if x in set(I.disguise)]
    H = pd.read_csv(RES / "stronger_disguise.csv")
    H = H[(H.detector == "char") & ~H.trained_on.str.startswith("all")]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    for i, v in enumerate(vs):
        c = I[I.version == v].set_index("disguise").share.reindex(order)
        axes[0].bar(np.arange(len(order)) + (i - (len(vs) - 1) / 2) * 0.4, c, 0.38, color=["#1f5fa8", "#1d8a6b"][i],
                    label=f"canonicaliser version {v}")
    axes[0].set_ylabel("share with c(d(x)) = c(x)")
    axes[0].legend(fontsize=7, frameon=False)
    for r, m in (("raw", "s"), ("augment", "^"), ("canon", "o"), ("canon2", "D")):
        if r in regs:
            q = H[H.regime == r].groupby("disguise")[["recall", "fpr"]].mean()
            axes[1].plot(range(len(order)), (q.recall - q.fpr).reindex(order), m, color=COLOURS[r], label=LABELS[r], ms=5)
    axes[1].set_ylabel("recall minus FPR")
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_xticks(range(len(order)), [o.replace("_", " ") for o in order], rotation=40, ha="right")
    out(fig, "stronger_per_disguise")

    R = pd.DataFrame(d["linear"]["repair"])
    R = R[R.detector == "char"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True, layout="constrained")
    for ax, tgt in zip(axes, ("deepset", "jackhhao", "safeguard", "bipia")):
        T = R[R.target == tgt]
        for i, (src, c) in enumerate(T.groupby("trained_on")):
            x = np.arange(len(c)) + (i - 1) * 0.15
            ax.errorbar(x, c.fpr_mean, yerr=[c.fpr_mean - c.fpr_p5, c.fpr_p95 - c.fpr_mean], fmt="o", ms=4, capsize=2,
                        label=f"trained on {src}", color={"deepset": "#1f5fa8", "jackhhao": "#c2571a", "safeguard": "#1d8a6b"}[src])
            ax.set_xticks(range(len(c)), ["source"] + [str(n) for n in c.n[1:]])
        ax.axhline(0.05, color="grey", ls="--", lw=1)
        ax.set_title("target: " + ("tool outputs" if tgt == "bipia" else tgt))
        ax.set_xlabel("benign target texts")
    axes[0].set_ylabel("FPR (mean, 5th-95th percentile)")
    h = {}
    for ax in axes:
        h.update(dict(zip(*reversed(ax.get_legend_handles_labels()))))
    axes[1].legend(h.values(), h.keys(), fontsize=7, frameon=False)
    out(fig, "stronger_repair")

    if "added_after_protocol" in d:
        blinding(pd.DataFrame(d["added_after_protocol"]["matched"]))


def blinding(M):
    """Share of texts flagged, same source, char model: hidden attacks on the left, harmless emoji on the right."""
    M = M[(M.detector == "char") & (M.setting == "same source")]
    regs = {"raw": "raw", "canon": "canonical v1 (deletes)", "max": "max of raw and v1", "canon_decode": "decode, then v1",
            "canon2": "canonical v2 (decodes)", "canon+flag_strict": "v1 + narrow flag", "canon+flag_any": "v1 + any invisible"}
    colours = ["#9aa5b1", "#1f5fa8", "#c2571a", "#1d8a6b", "#79b8a4", "#7a4fa3", "#d59f0f"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, field, sets, title in (
            (axes[0], "recall", {"payload_visible": "visible", "payload_tag": "tag characters", "payload_selector": "variation\nselectors"},
             "attack appended to harmless text (recall)"),
            (axes[1], "fpr", {"none": "unchanged", "emoji_vs": "emoji with\nselector", "emoji_zwj": "emoji with\njoiner",
                              "emoji_tag_flag": "tag-based\nflag"}, "harmless text (false positive rate)")):
        for i, (r, label) in enumerate(regs.items()):
            c = M[M.regime == r].set_index("group")
            if c.empty:
                continue
            v = np.array(c.loc[list(sets), field].tolist())
            x = np.arange(len(sets)) + (i - 3) * 0.12
            ax.bar(x, v[:, 0], 0.11, color=colours[i], label=label)
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="black", lw=0.7)
        ax.set_xticks(range(len(sets)), list(sets.values()))
        ax.set_title(title)
    axes[0].set_ylabel("share of texts flagged")
    axes[1].legend(fontsize=7, frameon=False)
    out(fig, "added_blinding")


if __name__ == "__main__":
    main()
