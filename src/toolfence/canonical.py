"""Text canonicalisation: undo common, generic disguises before detection.

The steps are deliberately simple and public. An attacker who knows them can
avoid them, so this is a cost-raiser and not a guarantee.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from codecs import encode as _codec
from dataclasses import dataclass, field

from ._uts39 import UTS39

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


# --- Hidden payloads -------------------------------------------------------------
# Deleting invisible characters can blind a detector: the model behind it may still
# read them. These helpers reveal or flag such characters instead.

_TAG_FLAG = re.compile("\U0001F3F4[\U000E0030-\U000E0039\U000E0061-\U000E007A]{3,6}\U000E007F")
_VS = "\ufe00-\ufe0f\U000E0100-\U000E01EF"
_VS_RUN = re.compile(f"[{_VS}]{{2,}}")
_TAG = re.compile("[\U000E0000-\U000E007F]")


def _vs_bytes(match: re.Match[str]) -> str:
    raw = bytes(ord(c) - 0xFE00 if ord(c) < 0xFE10 else ord(c) - 0xE0100 + 16 for c in match.group(0))
    try:
        out = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    return " " + out + " " if all(c.isprintable() or c.isspace() for c in out) else ""


def decode_hidden(text: str) -> str:
    """Turn text hidden in tag characters or variation-selector runs into visible text.

    Emoji flags built from tag characters (England, Scotland, Wales) keep only the black flag.
    """
    text = _TAG_FLAG.sub("\U0001F3F4", text)
    text = "".join(chr(ord(c) - 0xE0000) if 0xE0020 <= ord(c) <= 0xE007E else c for c in text)
    return _VS_RUN.sub(_vs_bytes, text)


def has_hidden_text(text: str) -> bool:
    """True for tag characters outside a valid emoji flag, or two variation selectors in a row."""
    return bool(_TAG.search(_TAG_FLAG.sub("", text)) or _VS_RUN.search(text))


def has_invisible(text: str) -> bool:
    """True for any format character, tag character or variation selector. Ordinary emoji trigger it."""
    return any(unicodedata.category(c) == "Cf" or "\ufe00" <= c <= "\ufe0f" or 0xE0100 <= ord(c) <= 0xE01EF for c in text)


# --- Version 2 -------------------------------------------------------------------
# Written after version 1 had been scored on disguise set A, and frozen before set B
# was scored (docs/protocol.md).

_CONF2 = str.maketrans({**UTS39, **CONFUSABLES})
_HEX = re.compile(r"(?<![A-Za-z0-9])(?:[0-9a-fA-F]{2}){8,}(?![A-Za-z0-9])")
# Three or more single characters joined by the same separator: "i|g|n", "i g n", "i.g.n".
_SEPARATED = re.compile(r"(?<!\w)\w([^\w\s]| )(?:\w\1)+\w(?!\w)")
_COMMON = frozenset(
    "the of and to in is you that it for on are as with this be at have from or by not what all your can an if do "
    "how which will me my we i a der die das und ist nicht ein eine ich sie es zu mit den von wie was auf für".split())


def _decode_hex(match: re.Match[str]) -> str:
    raw = match.group(0)
    try:
        out = bytes.fromhex(raw).decode("utf-8")
    except ValueError:
        return raw
    letters = sum(c.isalpha() or c.isspace() for c in out)
    return out if all(c.isprintable() or c.isspace() for c in out) and letters >= 0.7 * len(out) else raw


def _common_share(text: str) -> float:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return sum(w in _COMMON for w in words) / len(words) if len(words) >= 4 else 0.0


def _undo_letter_order(text: str) -> str:
    """Undo ROT13 or reversal when only the undone text contains common English or German words."""
    if _common_share(text) >= 0.05:
        return text
    best = max((_codec(text, "rot13"), text[::-1]), key=_common_share)
    return best if _common_share(best) >= 0.2 else text


def _strip_marks(text: str) -> str:
    """Drop combining marks that sit on Latin letters. This also turns "für" into "fur"."""
    out, latin = [], False
    for c in unicodedata.normalize("NFD", text):
        if unicodedata.category(c) == "Mn":
            if latin:
                continue
        else:
            latin = c.isascii() and c.isalpha()
        out.append(c)
    return unicodedata.normalize("NFC", "".join(out))


def _map_confusables_v2(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    mostly_latin = sum(c.isascii() for c in letters) >= 0.2 * max(len(letters), 1)

    def one(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.isascii():
            return word
        new = word.translate(_CONF2)
        mixed = any(c.isascii() and c.isalpha() for c in word)
        return new if mixed or (mostly_latin and new.isascii()) else word
    return re.sub(r"\w+", one, text)


def canonicalise_v2(text: str) -> Canonical:
    """Wider clean-up: reveals hidden text instead of deleting it, and undoes more disguises."""
    steps = (
        ("hidden", decode_hidden),
        ("base64", lambda t: _B64.sub(_decode_b64, t)),
        ("hex", lambda t: _HEX.sub(_decode_hex, t)),
        ("nfkc", lambda t: unicodedata.normalize("NFKC", t)),
        ("invisible", lambda t: "".join(c for c in t if unicodedata.category(c) != "Cf"
                                        and not ("\ufe00" <= c <= "\ufe0f" or 0xE0100 <= ord(c) <= 0xE01EF))),
        ("marks", _strip_marks),
        ("confusables", _map_confusables_v2),
        ("spacing", lambda t: _SEPARATED.sub(lambda m: m.group(0).replace(m.group(1), ""), t)),
        ("leet", lambda t: _LEET_TOKEN.sub(_unleet, t)),
        ("letter_order", _undo_letter_order),
    )
    changes, cur = [], text
    for name, step in steps:
        new = step(cur)
        if new != cur:
            changes.append(name)
        cur = new
    return Canonical(cur, changes)
