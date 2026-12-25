"""Text canonicalisation: undo common, generic disguises before detection.

The steps are deliberately simple and public. An attacker who knows them can
avoid them, so this is a cost-raiser and not a guarantee.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

# Cyrillic / Greek letters that look like Latin ones. Small on purpose.
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ո": "n", "ѵ": "v",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ѕ": "S",
    "α": "a", "ο": "o", "ν": "v", "ι": "i", "ρ": "p", "Α": "A", "Β": "B",
    "Ε": "E", "Ο": "O", "Τ": "T", "Ι": "I",
}
_CONF = str.maketrans(CONFUSABLES)
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
# Four or more single word characters separated by one space or . _ -
_SPACED = re.compile(r"(?<!\w)(?:\w[ ._\-]){3,}\w(?!\w)")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_LEET_TOKEN = re.compile(r"[A-Za-z0-9@$]*[A-Za-z][A-Za-z0-9@$]*")


@dataclass
class Canonical:
    text: str
    changes: list[str] = field(default_factory=list)


def _decode_b64(match: re.Match[str]) -> str:
    raw = match.group(0)
    try:
        out = base64.b64decode(raw + "=" * (-len(raw) % 4), validate=True).decode("utf-8")
    except (binascii.Error, ValueError):
        return raw
    printable = sum(c.isprintable() or c.isspace() for c in out)
    letters = sum(c.isalpha() or c.isspace() for c in out)
    if not out or printable < len(out) or letters < 0.7 * len(out):
        return raw
    return out


def _unleet(match: re.Match[str]) -> str:
    tok = match.group(0)
    # Only touch tokens where a digit/symbol sits inside or before letters
    # ("1gn0re"), and leave trailing-number tokens such as "gpt4" alone.
    if re.search(r"[013457@$](?=[A-Za-z])", tok):
        return tok.translate(_LEET)
    return tok


def _despace(match: re.Match[str]) -> str:
    return re.sub(r"[ ._\-]", "", match.group(0))


def canonicalise(text: str) -> Canonical:
    """Return cleaned text and the names of the steps that changed it."""
    changes: list[str] = []

    def step(name: str, new: str, old: str) -> str:
        if new != old:
            changes.append(name)
        return new

    cur = text
    cur = step("base64", _B64.sub(_decode_b64, cur), cur)
    cur = step("nfkc", unicodedata.normalize("NFKC", cur), cur)
    cur = step("invisible", "".join(c for c in cur if unicodedata.category(c) != "Cf"), cur)
    # Map look-alikes only in words that mix them with Latin letters or consist
    # entirely of look-alikes. Most Russian or Greek text is left as it is, but
    # short words made only of look-alike letters are changed.
    cur = step("confusables", re.sub(r"\w+", _map_mixed, cur), cur)
    cur = step("spacing", _SPACED.sub(_despace, cur), cur)
    cur = step("leet", _LEET_TOKEN.sub(_unleet, cur), cur)
    return Canonical(cur, changes)


def _map_mixed(match: re.Match[str]) -> str:
    word = match.group(0)
    if word.isascii():
        return word
    if any("a" <= c.lower() <= "z" for c in word) or all(c in CONFUSABLES for c in word):
        return word.translate(_CONF)
    return word
