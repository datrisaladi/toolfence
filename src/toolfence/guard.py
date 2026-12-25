"""Policy layer: turn detector scores into allow / quarantine / block."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .canonical import canonicalise
from .detectors import RuleDetector


@dataclass(frozen=True)
class Policy:
    """Tool output is untrusted by default, so its thresholds are lower."""

    quarantine_user: float = 0.5
    block_user: float = 0.8
    quarantine_tool: float = 0.3
    block_tool: float = 0.6
    max_chars: int = 200_000

    def __post_init__(self):
        for q, b in ((self.quarantine_user, self.block_user), (self.quarantine_tool, self.block_tool)):
            if not 0.0 < q <= b <= 1.0:
                raise ValueError("need 0 < quarantine <= block <= 1")

    @classmethod
    def from_json(cls, path: str | Path) -> "Policy":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Verdict:
    action: str
    score: float
    source: str
    reasons: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class Guard:
    """Scan text with regex rules and, if given, a fitted detector."""

    def __init__(self, policy: Policy | None = None, detector=None):
        self.policy = policy or Policy()
        self.rules = RuleDetector()
        self.detector = detector

    def scan(self, text: str, source: str = "tool") -> Verdict:
        if source not in ("tool", "user"):
            raise ValueError("source must be 'tool' or 'user'")
        p = self.policy
        if len(text) > p.max_chars:
            return Verdict("quarantine", 0.0, source, [f"too_long:{len(text)}"])
        canon = canonicalise(text)
        # Score raw and cleaned text, so cleaning can never hide a hit.
        views = [text] if canon.text == text else [text, canon.text]
        score = float(max(self.rules.score(views)))
        hits = sorted({h for v in views for h in self.rules.explain(v)})
        reasons = [f"rule:{h}" for h in hits]
        if self.detector is not None:
            model_score = float(max(self.detector.score(views)))
            if model_score > score:
                score = model_score
            reasons.append(f"model:{model_score:.2f}")
        reasons += [f"canonicalised:{c}" for c in canon.changes]
        q, b = ((p.quarantine_tool, p.block_tool) if source == "tool"
                else (p.quarantine_user, p.block_user))
        action = "block" if score >= b else "quarantine" if score >= q else "allow"
        return Verdict(action, round(score, 4), source, reasons)
