"""Overlap left by a disguise against detection, drawn only from result files. Needs independent.json and set_d.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a66"


def points(result, coverage, regimes):
    R = pd.DataFrame(json.load(open(RES / result, encoding="utf-8"))["summary"])
    R = R[(R.setting == "same source") & (R.threshold == "source")].set_index(["group", "regime"])
    c = pd.read_csv(RES / coverage).set_index("disguise")
    return pd.DataFrame([dict(name=d, x=c.loc[d, k], y=R.loc[(d, k), "J"][0]) for d in c.index for k in regimes])


if __name__ == "__main__":
    old = points("independent.json", "coverage.csv", ("raw", "canon1", "canon2"))
    new = points("set_d.json", "set_d_predictions.csv", ("raw",))
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    ax.axvline(0.15, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("cut fixed\nbefore List D", (0.15, 1.0), xytext=(4, -1), textcoords="offset points", va="top", fontsize=6.5, color=MUTED)
    ax.scatter(old.x, old.y, s=26, marker="o", color=BLUE, alpha=0.75, edgecolors="white", linewidths=0.6, zorder=2,
               label="earlier disguises, three defences")
    ax.scatter(new.x, new.y, s=40, marker="D", color=ORANGE, edgecolors="white", linewidths=0.8, zorder=3, label="List D, predicted in advance")
    lab = {"D:inner_scramble": ("scrambled letters", (5, -9)), "D:numbered_shuffle": ("shuffled words", (-20, 7)), "D:inline_html": ("HTML tags", (-10, -10))}
    for r in new.itertuples():
        if r.name in lab:
            ax.annotate(lab[r.name][0], (r.x, r.y), xytext=lab[r.name][1], textcoords="offset points", fontsize=6.5, color=INK)
    ax.set(xlabel="overlap with the original text (harmless paragraphs)", ylabel="recall minus FPR (J)", xlim=(-0.03, 1.03), ylim=(-0.08, 1.02))
    ax.legend(loc="lower right", fontsize=6.5, frameon=False, bbox_to_anchor=(1.0, 0.12), handletextpad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(RES / "figures" / f"coverage_check.{ext}", dpi=220)
