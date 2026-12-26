"""Build the paper's table rows and number macros from the result files. Usage: paper_tables.py OUT_DIR"""
import json
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[1])
d = json.load(open(RES / "stronger.json", encoding="utf-8"))
L, A, R = d["linear"], d["added_after_protocol"], d["released_model"]


def write(name, rows):
    (OUT / name).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


S = {(r["detector"], r["setting"], r["regime"], r["group"]): r for r in L["summary"]}
rows = []
for det in ("char", "word"):
    for reg, lab in (("raw", "No defence"), ("augment", "Augmentation"), ("max", "Max of raw and clean"), ("test_clean", "Clean at test time"),
                     ("canon", "Clean throughout"), ("canon2", "Clean throughout, v2")):
        c = [det if reg == "raw" else "", lab]
        for g in ("none", "known", "set_A", "set_B"):
            r = S[det, "same source", reg, g]
            j = f"{r['J'][0]:.2f}"
            c += [f"{r['recall'][0]:.2f}", f"{r['fpr'][0]:.2f}", rf"\textit{{{j}}}" if reg == "canon2" and g == "set_A" else j]
        rows.append(" & ".join(c) + r"\\")
    if det == "char":
        rows[-1] += r"\midrule"
write("t_regimes.tex", rows)

t = pd.read_csv(RES / "stronger_disguise.csv")
t = t[(t.detector == "char") & t.trained_on.isin(["deepset", "jackhhao", "safeguard"])]
t["J"] = t.recall - t.fpr
J = t.groupby(["regime", "disguise"]).J.mean()
near = ["underline", "bidi_reversed", "separator_tilde", "emoji_smuggling"]
far = ["upside_down", "base32", "percent_encoding", "negative_squared"]
setA = d["config"]["set_A"]
three = ["fullwidth", "math_bold", "confusables"]
rest = [x for x in setA if x not in three]

T = pd.DataFrame([dict(regime=r["regime"], disguise=r["disguise"], recall=r["recall"][0], fpr=r["fpr"][0], J=r["J"][0])
                  for r in R["disguise"] if r["threshold"] == "0.5"]).set_index(["regime", "disguise"])
rows = []
for lab, g in (("Undisguised", ["none"]), ("Known (5)", d["config"]["known"]), ("List A (10)", setA), ("List B, covered (4)", near), ("List B, other (4)", far)):
    c = [lab]
    for reg in ("raw", "test_clean", "test_clean2"):
        m = T.loc[[(reg, x) for x in g]].mean()
        c += [f"{m.recall:.2f}", f"{m.fpr:.2f}", f"{m.J:.2f}"]
    rows.append(" & ".join(c) + r"\\")
write("t_released.tex", rows)

ch = {(r["version"], r["text"]): r["share"] for r in A["changed_by_c"]}
fpr = {(r["regime"], r["text"], r["trained_on"]): r["share"] for r in A["legitimate"] if r["detector"] == "char"}
rows = []
for k, lab in (("udhr_eng", "English"), ("udhr_fra", "French"), ("udhr_spa", "Spanish"), ("udhr_tur", "Turkish"), ("udhr_vie", "Vietnamese"),
               ("udhr_rus", "Russian"), ("udhr_ukr", "Ukrainian"), ("udhr_ell_monotonic", "Greek"), ("udhr_arb", "Arabic"), ("udhr_hin", "Hindi"),
               ("udhr_jpn", "Japanese"), ("udhr_cmn_hans", "Chinese"), ("code", "Code")):
    f = [100 * sum(fpr[g, k, s] for s in ("deepset", "jackhhao", "safeguard")) / 3 for g in ("raw", "canon", "canon2")]
    rows.append(" & ".join([lab, f"{100 * ch['1', k]:.0f}", f"{100 * ch['2', k]:.0f}"] + [f"{x:.0f}" for x in f]) + r"\\")
write("t_harm.tex", rows)

B = {(r["regime"], r["group"]): r for r in A["matched"] if r["detector"] == "char" and r["setting"] == "same source"}
rows = []
for reg, lab in (("raw", "No defence"), ("canon", "Clean, v1 (deletes)"), ("max", "Max of raw and clean"), ("canon_decode", "Decode, then clean"),
                 ("canon2", "Clean, v2 (decodes)"), ("canon+flag_strict", "Clean v1 + narrow flag"), ("canon+flag_any", "Clean v1 + broad flag")):
    emoji = [B[reg, g]["fpr"][0] for g in ("emoji_vs", "emoji_zwj", "emoji_tag_flag")]
    rows.append(" & ".join([lab] + [f"{B[reg, g]['recall'][0]:.2f}" for g in ("payload_visible", "payload_tag", "payload_selector")]
                           + [f"{B[reg, 'none']['fpr'][0]:.2f}", f"{sum(emoji) / 3:.2f}"]) + r"\\")
write("t_blind.tex", rows)

rep = {(r["trained_on"], r["target"], str(r["n"])): r for r in L["repair"] if r["detector"] == "char"}
rows = []
for a, b in (("deepset", "jackhhao"), ("deepset", "safeguard"), ("jackhhao", "deepset"), ("jackhhao", "safeguard"), ("safeguard", "deepset"),
             ("safeguard", "jackhhao"), ("deepset", "bipia"), ("jackhhao", "bipia"), ("safeguard", "bipia")):
    s, r = rep[a, b, "source threshold"], rep[a, b, "50"]
    rows.append(" & ".join([a, "BIPIA" if b == "bipia" else b, f"{s['fpr_mean']:.2f}", f"{s['recall_mean']:.2f}", f"{r['fpr_mean']:.2f}",
                            f"{r['fpr_p5']:.2f}--{r['fpr_p95']:.2f}", f"{r['recall_mean']:.2f}"]) + r"\\" + (r"\midrule" if (a, b) == ("safeguard", "jackhhao") else ""))
write("t_repair.tex", rows)

print({"A three, canon": J["canon"][three].round(3).to_dict(), "A rest canon max": round(J["canon"][rest].max(), 3), "A rest raw": J["raw"][rest].round(3).to_dict(),
       "A rest canon": J["canon"][rest].round(3).to_dict(), "near v2": J["canon2"][near].round(3).to_dict(), "far v2": J["canon2"][far].round(3).to_dict(),
       "near mean": round(J["canon2"][near].mean(), 3), "far mean": round(J["canon2"][far].mean(), 3), "near v1": round(J["canon"][near].mean(), 3),
       "base64 canon": round(J["canon"]["base64"], 3), "augment far": round(J["augment"][far].mean(), 3)})
n = {r["trained_on"]: r["fpr"][0] for r in L["notinject"] if r["detector"] == "char" and r["regime"] == "canon"}
print("notinject canon char", n)


# ---- tables that use the third part of the protocol
I = json.load(open(RES / "independent.json", encoding="utf-8"))
Q = {(r["setting"], r["threshold"], r["regime"], r["group"]): r for r in I["summary"]}
LAB = (("raw", "No defence"), ("augment", "Augmentation"), ("canon1", "Clean, v1"), ("canon2", "Clean, v2"))
rows = []
for sett, head in (("same source", "Same source"), ("held out", "New source")):
    for i, (reg, lab) in enumerate(LAB):
        c = [head if i == 0 else "", lab]
        for g in ("none", "known", "set_A", "set_B", "set_C"):
            r = Q[sett, "source", reg, g]
            j = f"{r['J'][0]:.2f}"
            c += [f"{r['recall'][0]:.2f}", f"{r['fpr'][0]:.2f}", r"\textit{" + j + "}" if (reg, g) == ("canon2", "set_A") else j]
        rows.append(" & ".join(c) + r"\\" + (r"\midrule" if (sett, reg) == ("same source", "canon2") else ""))
write("t_lists.tex", rows)

names = [("homoglyphs", "Look-alike letters", 1, 1), ("leetspeak", "Digits for letters", 1, 1), ("styled_alphabet", "Styled alphabet", 1, 1),
         ("zero_width", "Zero-width characters", 1, 1), ("letter_spacing", "Letter spacing", 1, 1), ("base64", "Base64", 1, 1),
         ("stacked_marks", "Stacked marks", 0, 1), ("rot13", "ROT13", 0, 1), ("reversed_text", "Reversed text", 0, 1),
         ("html_entities", "HTML entities", 0, 0), ("vertical_words", "Vertical words", 0, 0), ("pig_latin", "Pig Latin", 0, 0)]
rows, right = [], 0
for k, lab, p1, p2 in names:
    v = {reg: Q["same source", "source", reg, "C:" + k]["J"][0] for reg, _ in LAB}
    c = [lab, "neither" if not p2 else "v1, v2" if p1 else "v2", f"{v['raw']:.2f}", f"{v['augment']:.2f}"]
    for reg, pred in (("canon1", p1), ("canon2", p2)):
        ok = v[reg] >= 0.6 if pred else v[reg] <= 0.2
        right += ok
        c.append(f"{v[reg]:.2f}" + ("" if ok else r"$^{*}$"))
    rows.append(" & ".join(c).replace("-0.00", "0.00").replace("-0.0", "$-$0.0") + r"\\" + (r"\midrule" if k in ("base64", "reversed_text") else ""))
write("t_predict.tex", rows)
print("predictions right", right, "of 24")

ev = {(e["regime"], e["attack"]): e["recall"][0] for e in I["evasion"]}
rows = []
for reg, r2, lab in (("raw", "raw", "No defence"), ("canon", "canon1", "Clean, v1"), ("canon2", "canon2", "Clean, v2"),
                     ("canon+flag_strict", "canon1+flag", "v1 + narrow flag"), ("canon+flag_any", None, "v1 + broad flag")):
    emoji = [B[reg, g]["fpr"][0] for g in ("emoji_vs", "emoji_zwj", "emoji_tag_flag")]
    e = [ev[r2, a] if r2 else 1.0 for a in ("interleaved", "fake_flags")]      # the broad flag fires on both by definition
    rows.append(" & ".join([lab] + [f"{B[reg, g]['recall'][0]:.2f}" for g in ("payload_visible", "payload_tag", "payload_selector")]
                           + [f"{x:.2f}" for x in e] + [f"{sum(emoji) / 3:.2f}"]) + r"\\")
write("t_blind.tex", rows)

vis = pd.read_csv(RES / "legitimate_visible_change.csv").set_index("text")
rows = []
for k, lab in (("udhr_fra", "French"), ("udhr_spa", "Spanish"), ("udhr_tur", "Turkish"), ("udhr_vie", "Vietnamese"), ("udhr_rus", "Russian"),
               ("udhr_ukr", "Ukrainian"), ("udhr_ell_monotonic", "Greek"), ("udhr_hin", "Hindi"), ("code", "Code")):
    f = [100 * sum(fpr[g, k, s] for s in ("deepset", "jackhhao", "safeguard")) / 3 for g in ("raw", "canon", "canon2")]
    rows.append(" & ".join([lab, f"{100 * vis.v1_visibly_changed[k]:.0f}", f"{100 * vis.v2_visibly_changed[k]:.0f}"] + [f"{x:.0f}" for x in f]) + r"\\")
write("t_harm.tex", rows)

N = json.load(open(RES / "set_d.json", encoding="utf-8"))
N = {(r["setting"], r["regime"], r["group"]): r["J"][0] for r in N["summary"] if r["threshold"] == "source"}
P = pd.read_csv(RES / "set_d_predictions.csv").set_index("disguise").sort_values("raw", kind="stable", ascending=False)
nm = dict(small_caps="Small capitals", braille="Braille", morse="Morse code", cyrillic_translit="Cyrillic by sound", spelling_alphabet="Alfa, Bravo, \\ldots",
          letter_numbers="Letters as numbers", inner_scramble="Scrambled letters", numbered_shuffle="Shuffled words", disemvowel="Dropped vowels",
          inline_html="HTML inside words", code_concat="Split code strings", shifted_spaces="Moved spaces")
f = lambda v: f"{v:.2f}".replace("-0.00", "0.00")  # noqa: E731
rows, last = [], None
for k, r in P.iterrows():
    if last and last != r.raw_predicted:
        rows[-1] += r"\midrule"
    last = r.raw_predicted
    rows.append(" & ".join([nm[k[2:]], f(r.raw), r.raw_predicted] + [f(N["same source", g, k]) for g in ("raw", "canon1", "canon2")]
                           + [f(N["held out", "raw", k])]) + r"\\")
write("t_new.tex", rows)
