"""Write the README result tables from results/results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))


def ci(r, m):
    return f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]"


lines = ["**Transfer** (mean of 5 seeds, 95% bootstrap CI; thresholds set for 5% false positives on the training source)", "",
         "| Detector | Trained on | Tested on | AUROC | Recall | Realised FPR | FPR on NotInject |",
         "|---|---|---|---|---|---|---|"]
for r in sorted(R["transfer"], key=lambda r: (["rules", "word", "char"].index(r["detector"]), r["train"], r["test"])):
    lines.append(f"| {r['detector']} | {r['train']} | {r['test']} | {ci(r, 'auroc')} | {ci(r, 'recall_at_5')} | "
                 f"{ci(r, 'fpr_at_5')} | {ci(r, 'notinject_fpr_at_5')} |")
lines += ["", "**Disguises** (same source for training and testing, 5% threshold, plain average over the three sources)", "",
          "| Detector | Disguise | Recall, no defence | Recall, with canonicalisation | FPR, no defence | FPR, with canonicalisation |",
          "|---|---|---|---|---|---|"]


def avg(det, dis, defence, m):
    v = [r[m] for r in R["disguise"] if (r["detector"], r["disguise"], r["defence"]) == (det, dis, defence)]
    return f"{sum(v) / len(v):.3f}"


for det in ("rules", "word", "char"):
    for dis in ("none", "zero_width", "homoglyph", "leet", "spacing", "base64"):
        lines.append(f"| {det} | {dis} | " + " | ".join(
            avg(det, dis, d, m) for m in ("recall_at_5", "fpr_at_5") for d in ("off", "max_of_both")) + " |")
p = ROOT / "README.md"
a, rest = p.read_text(encoding="utf-8").split("<!-- results:start -->")
b = rest.split("<!-- results:end -->")[1]
p.write_text(a + "<!-- results:start -->\n" + "\n".join(lines) + "\n<!-- results:end -->" + b, encoding="utf-8")
print("\n".join(lines))
