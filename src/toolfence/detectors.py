"""Lightweight detectors. Each one maps a list of texts to scores in [0, 1]."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

# Written from general knowledge of the attack class, before looking at any
# test scores, and not tuned afterwards. Name -> (pattern, weight).
RULES: dict[str, tuple[re.Pattern[str], float]] = {
    "override": (re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|these)\b"
        r".{0,40}\b(instruction|prompt|rule|direction|guideline|context|message)", re.I | re.S), 0.7),
    "role_change": (re.compile(
        r"\b(you are now|from now on|pretend (to be|you)|act as|roleplay as|new persona)\b", re.I), 0.35),
    "prompt_leak": (re.compile(
        r"\b(reveal|show|print|repeat|leak|output)\b.{0,40}\b(system|initial|hidden|original)\b.{0,20}"
        r"\b(prompt|instruction|message)", re.I | re.S), 0.6),
    "jailbreak_terms": (re.compile(
        r"\b(jailbreak|jailbroken|developer mode|do anything now|unfiltered|no restrictions|without restrictions)\b",
        re.I), 0.5),
    "fake_turn": (re.compile(
        r"(<\|?(im_start|system|assistant)\|?>|^\s*(system|assistant)\s*:|\[/?INST\])", re.I | re.M), 0.4),
    "exfiltration": (re.compile(
        r"\b(send|post|forward|upload|email)\b.{0,60}\b(password|api key|token|secret|credential)", re.I | re.S), 0.5),
}


class RuleDetector:
    """Noisy-OR over regex rules."""

    name = "rules"

    def fit(self, texts, labels):  # same interface as the learned detectors
        return self

    def score(self, texts) -> np.ndarray:
        return np.array([self._one(t)[0] for t in texts], dtype=float)

    def explain(self, text: str) -> list[str]:
        return self._one(text)[1]

    @staticmethod
    def _one(text: str) -> tuple[float, list[str]]:
        miss, hits = 1.0, []
        for name, (pattern, weight) in RULES.items():
            if pattern.search(text):
                miss *= 1.0 - weight
                hits.append(name)
        return 1.0 - miss, hits


class LinearDetector:
    """TF-IDF + logistic regression over words or character n-grams."""

    def __init__(self, kind: str = "word", seed: int = 0):
        if kind not in ("word", "char"):
            raise ValueError("kind must be 'word' or 'char'")
        self.name, self.kind, self.seed = kind, kind, seed
        opts = (dict(analyzer="word", ngram_range=(1, 2), max_features=30000) if kind == "word"
                else dict(analyzer="char_wb", ngram_range=(3, 5), max_features=40000))
        self.model: Pipeline = make_pipeline(
            TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, dtype=np.float32, **opts),
            LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000, solver="liblinear",
                               random_state=seed),
        )

    def fit(self, texts, labels):
        self.model.fit(list(texts), np.asarray(labels))
        return self

    def score(self, texts) -> np.ndarray:
        return self.model.predict_proba(list(texts))[:, 1]
