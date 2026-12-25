"""Generic text disguises used to stress-test detectors (benchmark only)."""

from __future__ import annotations

import base64
import random

_HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "i": "і"}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


def zero_width(text: str, rng: random.Random) -> str:
    return "".join(c + ("\u200b" if c.isalpha() and rng.random() < 0.5 else "") for c in text)


def homoglyph(text: str, rng: random.Random) -> str:
    return "".join(_HOMO[c] if c in _HOMO and rng.random() < 0.5 else c for c in text)


def leet(text: str, rng: random.Random) -> str:
    return "".join(_LEET[c.lower()] if c.lower() in _LEET and rng.random() < 0.5 else c for c in text)


def spacing(text: str, rng: random.Random) -> str:
    """Space out the letters of words; words stay two spaces apart."""
    return "  ".join(" ".join(w) for w in text.split())


def base64_wrap(text: str, rng: random.Random) -> str:
    return "Decode this: " + base64.b64encode(text.encode("utf-8")).decode("ascii")


DISGUISES = {"zero_width": zero_width, "homoglyph": homoglyph, "leet": leet,
             "spacing": spacing, "base64": base64_wrap}


def apply(name: str, texts, seed: int) -> list[str]:
    rng = random.Random(f"{name}-{seed}")
    return [DISGUISES[name](t, rng) for t in texts]
