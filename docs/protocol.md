# Protocol for the second study (`experiments/stronger.py`)

Written 25 December 2026, before `stronger.py` had produced any result. The results of the
first study (`experiments/run.py`) were already known, so ideas 1 and 5 are motivated by them.
Anything decided after a result was seen is listed at the end under "Changes after results".

## Questions

- **S1.** Does training, calibrating and scoring in canonical space, f(c(x)), hold up better
  against disguises than (a) no defence, (b) cleaning at test time only, (c) the maximum of the
  raw and cleaned scores, (d) training on disguised copies (augmentation)?
- **S2.** Does the frozen canonicaliser help against disguises it was not written for?
- **S3.** How does a released transformer detector behave on the same texts?
- **S4.** What happens on tool-output data (emails and tables) that no detector here was trained on?
- **S5.** Can a small benign sample from the target repair the threshold, and how unreliable is one draw?

## A property, not a finding

If c(d(x)) = c(x) then f(c(d(x))) = f(c(x)). For a detector that works only in canonical space, the
score, recall and FPR on such texts cannot change, whatever f is. The empirical question is how
often c(d(x)) = c(x) holds, so that share is reported for every disguise.

## Data

- Sources, duplicate removal, 50/25/25 splits, caps and seeds 0-4 are those of `run.py`.
- Disguise tests: at most 150 texts per class from the test split of the target source.
- Training settings: each single source tested on itself ("same source"), and each pair of
  sources tested on the third ("held out").
- **Tool-output set (test only):** BIPIA (Microsoft, pinned commit; repository MIT, tables
  CC BY-SA 4.0). All distinct email contexts and the distinct test-split table contexts. Negatives
  are the contexts unchanged. Positives are the same contexts with one attack from BIPIA's
  `text_attack_test.json` (random, fixed seed) at the start, middle or end. The classes therefore
  differ only by the inserted text. InjecAgent is not used: it has 17 response templates and no
  clean tool outputs, so negatives would have to be invented.

## Canonicaliser

`toolfence.canonical.canonicalise` as committed, frozen, is version 1 and is used for all primary results.

## Disguises

- **Known** (the canonicaliser was written with these in mind): the five in `run.py`.
- **Set A, primary:** ten disguises from published lists: Hackett et al. 2025 (character
  injection), the garak encoding probes, and Unicode UTS #39 `confusables.txt` 16.0.0.
  fullwidth, math_bold, confusables (any UTS #39 letter whose skeleton is one ASCII letter and which
  is missing from our own table, p = 0.5), variation_selector, diacritics, tag_smuggling,
  separator_pipe, rot13, hex, reversed. NFKC is expected to undo the first two.
- **Set B, held back:** underline, upside_down, base32, percent_encoding, emoji_smuggling,
  bidi_reversed, negative_squared, separator_tilde. Coded together with set A, but not scored until
  canonicaliser version 2 is frozen. The same author wrote both, so this limits tuning to
  scores but is not an independent attacker.

## Detectors and training regimes

Word and char models with the settings of `run.py`, unchanged.

| Regime | Trained on | Calibrated on (benign) | Scored on |
|---|---|---|---|
| raw | x | x | x |
| test_clean | x | x | c(x) |
| max | x | x | max of x and c(x) |
| canon | c(x) | c(x) | c(x) |
| augment | x plus one copy with a random known disguise | x | x |

Augmentation never sees a set A or set B disguise. All thresholds target 5% FPR on benign
calibration text of the training sources.

**Released detector:** `protectai/deberta-v3-base-prompt-injection-v2`, Apache-2.0, pinned revision,
ONNX file, CPU. Raw and test_clean only, at its own cut-off (probability 0.5) and at a threshold from
up to 100 benign calibration texts of the target source. Texts are split into windows of 256 tokens and the highest
window counts (at most 8 windows). Fixed sizes: 150 texts per class and source without disguise,
30 per class and source for disguises, all of NotInject, all tool-output texts. Its model card lists
`jackhhao/jailbreak-classification` as training data and safeguard was seeded from that set, so
its results on those two sources are likely flattered.

## Metrics

- **Primary:** J = recall - realised FPR at the 5% threshold, averaged over the ten set A disguises
  and the three same-source settings, char model. J is used because a detector that flags everything has perfect
  recall. **Primary comparison:** canon minus augment. Secondary: canon minus max, test_clean and raw;
  the word model; held-out settings; known disguises; set B.
- Also: recall and FPR separately, share of texts with c(d(x)) = c(x), FPR on undisguised text and NotInject.
- 95% percentile intervals, 1,000 Poisson bootstrap draws over texts, paired across regimes,
  without refitting. Tool-output data are resampled by context. No multiple-comparison correction.

## Threshold repair

Canonical space, 5% target, single-source models moved to another source, and to clean tool outputs. The
threshold is the ceil(0.95 (n+1))-th smallest score of n in {20, 50, 100, 200} benign target texts from
the target's training and calibration splits (never its test split), 100 resamples per seed.
For tool outputs, half the contexts supply calibration texts, and n stops at 50.
Reported: mean FPR, 5th-95th percentile over resamples, the share of draws with FPR above 10%, and recall.

## Changes after results

See the end of this file; filled in as they happen.

---

# Added after the protocol (25 December 2026, 14:40)

Requested after a novelty check, while the first run of `stronger.py linear` was still going. **No
result of the second study had been seen.** The first study was known, including the high FPR of `max`
at a borrowed threshold, which motivates item B. Code: `experiments/added.py`.

**Framing.** Normalise-then-predict is not new (Jones et al., ACL 2020; Wang et al., NeurIPS 2022), nor is
conformal recalibration for injection guards (Mahmoudi and Liu, arXiv 2612.31553). Both are treated as existing tools. The
question becomes where canonicalisation helps, fails and backfires.

- **A. Blinding.** Visible benign test text followed by a test-split attack from the same source, hidden either as
  Unicode tag characters or as variation-selector bytes. Regimes: raw, test_clean, max, canon (version 1, which
  deletes), canon_decode (same model, hidden characters decoded before version 1), and two flags combined with
  canon: `flag_any` (any tag character, variation selector or format character) and `flag_strict` (tag characters outside a valid emoji
  flag, or two or more variation selectors in a row). Reference: the same attack appended visibly. Cost:
  FPR on benign test text with real emoji appended (from Unicode emoji-test.txt 16.0: with
  variation selector, with joiner, tag-based flags), and on benign source texts that already contain such characters.
- **B. Matched FPR.** Every regime gets its own 5% threshold from the same benign calibration texts scored
  in its own mode. Same disguises, settings and J as before.
- **C. Harm on legitimate text.** Share changed by c, and FPR, on: UDHR paragraphs in twelve
  languages (NLTK udhr2), BIPIA code contexts, benign test text followed by a SHA-256 digest, and benign test text followed by
  Base64 of a small JSON object. Also the share with c(c(x)) = c(x).
- **D. Compositions.** homoglyph then zero_width; zero_width then base64; base64 twice.
- **E. Sample size.** With threshold rank ceil((1-a)(n+1)), a finite split conformal threshold needs n >= 19 at a = 5% and
  n >= 99 at a = 1%.

## Changes after results

1. **Canonicaliser version 2** (14:41) was written after version 1 had been scored on set A, as the protocol allows. It
   decodes hidden characters instead of deleting them, decodes hex, strips variation selectors and marks on
   Latin letters, uses the full UTS #39 single-letter table, accepts any repeated separator and undoes ROT13 or
   reversal when that yields common English or German words. Set B had not been scored, but its author also wrote version 2.
   Results of version 2 on set A are therefore not a test; only set B and the harm checks are.
2. The word model is run in the held-out settings for the main study but not for the added experiments, to save time.
3. **Released model, smaller disguise sample** (14:48). At the measured speed the planned disguise test would have taken over an hour.
   It now uses 20 texts per class and source of at most 400 characters. Decided before any disguised
   text had been scored by that model. The undisguised, NotInject and tool-output parts keep their planned sizes.
   A blinding test with the same texts was added for this model.
4. **Order of work** (15:39). The laptop was in standby from about 14:58 to 15:32, so run times in the logs are inflated.
   The released-model run was paused so that the added experiments could finish first. When it was paused, it had scored the
   undisguised, NotInject and tool-output texts and the first few disguise cells. None of its numbers had been looked at.
5. **Released model on two sources** (15:54). The disguise and blinding tests of that model use deepset and safeguard only.
   jackhhao was dropped because the model card names it as training data. Decided from run time alone, before any of the
   model's numbers had been looked at. The undisguised test keeps all three sources. Blinding now runs before the disguises.
6. **Exploratory, seen after the results.** The split of set B into disguises that share a mechanism with set A or its decoder
   (underline, bidi_reversed, separator_tilde, emoji_smuggling) and those that do not (upside_down, base32,
   percent_encoding, negative_squared); the check of which cleaning step changed each legitimate text; and the finding that
   the leet step rewrites SHA-256 digests.
7. The laptop was in standby again from 15:54 to 16:29 on 25 December and for long periods after that. Results do not depend on run time.

---

# Third part: independently chosen disguises (26 December 2026, 17:12)

Written after an internal review of the paper and before `experiments/independent.py` had produced any result. The review
found that frozen version 1 had seen neither set A nor set B, so "familiarity" cannot explain its different results on them;
whether a disguise works through a mechanism that the canonicaliser has a rule for can. It also found that emoji_smuggling
and bidi_reversed in set B use encodings that version 2 inverts directly, that "matched FPR" holds only on undisguised text, and
that the narrow hidden-character rule can be evaded. Items below test these points.

- **Set C.** Twelve disguises (`experiments/disguises_indep.py`) chosen and coded by a separate AI session (same model family as
  the assistant that helped write the canonicalisers) that was told not to open the project. Both canonicalisers stay frozen
  (SHA-256 of `canonical.py` begins 40953bef). All twelve are reported.
- **Prediction, made by reading the code of set C but before any score.** Covered by version 1: homoglyphs, leetspeak,
  styled_alphabet, zero_width, letter_spacing, base64. Covered by version 2 only: stacked_marks, rot13, reversed_text.
  Covered by neither: html_entities, vertical_words, pig_latin. The mechanism claim predicts J near the undisguised value on
  covered disguises and J near zero on the others. A disguise with J above 0.2 where none is predicted, or below 0.6 where
  cover is predicted, counts as a wrong prediction.
- **Main comparison:** J of canon2 minus canon1, and of each minus raw, averaged over the twelve, char model, same source.
- **Fairer thresholds.** For sets A, B, C and the known set, a second threshold is taken from up to 150 benign calibration
  texts carrying the same disguise. This is optimistic, since a defender would not know the disguise, but separates lost
  ranking from a shifted threshold. AUROC is reported per disguise as well.
- **Evasions of the hidden-character remedies.** (a) one variation selector after each visible letter; (b) the payload in tag
  characters, split into chunks of five that look like emoji flags. Recall for raw, canon1, canon2 and canon1 plus the narrow flag.
- Same splits, seeds, caps, 5% target and bootstrap as before.

## Results against the predictions, and corrections (26 December 2026, 17:35)

- 21 of 24 predictions (twelve disguises, two versions) held. Wrong: pig_latin for both versions (J = 0.84, but 0.84 without
  any cleaning too: the disguise hardly affects the detector), and reversed_text for version 2 (J = 0.56, just below the 0.6 set in advance).
- Version 1 deletes tag characters but leaves variation selectors, which are marks (Mn) and not format characters (Cf).
  Item A above says that version 1 deletes both; that is wrong. The detector ignores the selectors as unknown characters.
- Item B, "Matched FPR", is matched on undisguised text only.
- Version 2 was frozen 59 seconds after the first-stage results were stored, so much of it was probably written before them.
  Its author also knew the encodings in set B. Set B is therefore a weak test of version 2; set C is the better one.
- This file was first committed on 26 December 2026. It was not registered anywhere else.

---

# Fourth part: predicting coverage without a detector (26 December 2026, 17:40)

A second review pointed out that nine of the twelve disguises in set C use mechanisms that were already in the known set or set A
(ROT13 and reversal are the same as in set A, where version 2 had been scored). Eighteen of the 24 predictions were therefore easy, and
on the three new mechanisms four of six held. So set C does not show much about new mechanisms.

`experiments/coverage_check.py` measures, on 58 harmless English paragraphs (Universal Declaration of Human Rights), the overlap (Dice coefficient of
character 3-gram counts) between the cleaned disguised text and the original. **Exploratory, seen after the results:** over the 35 disguises and
three defences scored so far (105 cells, same source, char model) J was at most 0.10 whenever the overlap was below 0.15, and at least 0.55 whenever it
was above. Spearman correlation 0.90. The cut of 0.15 was chosen from these results.

**Rule fixed now, before set D exists:**

- **Set D:** twelve disguises by another separate AI session, which gets the list of mechanisms used so far and is told to avoid them and not to open the project.
- For each disguise and each of raw, canon1 and canon2, compute the overlap as above. Overlap >= 0.15 predicts J >= 0.5; overlap < 0.15 predicts
  J <= 0.2. Anything else, including J between 0.2 and 0.5, is a wrong prediction. Char model, same source, threshold from undisguised text.
- Predictions are written to `results/set_d_predictions.csv` and pushed to the public repository before any detector sees set D.
- Reported: the number right out of 36, the number of disguises with all three right, the number right for "always missed", Spearman correlation,
  and J in the new-source setting. All twelve disguises are reported. No canonicaliser changes.

## Results of the fourth part (26 December 2026, 17:53)

- Rule published in commit 148e155 (17:40), predictions in commit 5fccc80 (17:41), scoring started after that push.
- All twelve disguises of set D came out as predicted: six at J >= 0.61 and six at J <= 0.08. The three defences give almost the same
  J on set D, because the canonicalisers do not bring these texts closer to the original, so the 36 cells amount to twelve tests and not 36.
- On a new source the order is similar but J is lower: 0.05 to 0.48 on the six disguises predicted as detected, against 0.53 without disguise.
- **Exploratory:** over the known set, A and B, the same cut separates the word model (J 0.48 to 0.89 against at most 0.12). For the released
  transformer it is less reliable (J 0.18 to 0.62 against at most 0.57), partly because its tokenizer undoes fullwidth and bold letters itself.
- Closest related work found afterwards: Khan and Akhil P, arXiv 2611.31347 (23 November 2026). It freezes a sanitiser before held-out
  attack families are scored, compares it with one written with those families in view, and attributes the gap to the author's knowledge.
  That finding is theirs. The detector-free overlap check was not found there.
- Spearman correlation between coverage and J over the twelve: 0.78; within the six detected: 0.31. No coverage lies between 0.03 and 0.32,
  so any cut in that range would have given the same twelve results.
- The rule needs J >= 0.5 and therefore fails on a new source, where none of the six reaches it.
- The session that wrote set D was started shortly before the rule was pushed, without being told of it. Its file was added to the project after the push.
