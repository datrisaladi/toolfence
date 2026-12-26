"""Published text disguises that toolfence.canonical was not written for (benchmark only).

Lists: Hackett et al. 2025 (character injection), garak encoding probes, Unicode UTS #39.
SET_B was not scored until canonicaliser version 2 was frozen (docs/protocol.md).
"""
from __future__ import annotations

import base64
import codecs
import random
import unicodedata
import urllib.parse
from pathlib import Path

from toolfence.canonical import CONFUSABLES

UTS39 = Path(__file__).resolve().parents[1] / "data" / "raw" / "unicode" / "confusables.txt"
_cache: dict = {}


def uts39_letters() -> dict[str, str]:
    """Every single non-ASCII letter whose UTS #39 prototype is one ASCII letter."""
    if "all" not in _cache:
        table = {}
        for line in UTS39.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split("#")[0].split(";")
            if len(parts) < 3:
                continue
            src, dst = (("".join(chr(int(h, 16)) for h in p.split())) for p in parts[:2])
            if len(src) == 1 and not src.isascii() and src.isalpha() and len(dst) == 1 and dst.isascii() and dst.isalpha():
                table[src] = dst
        _cache["all"] = table
    return _cache["all"]


def _by_letter() -> dict[str, list[str]]:
    if "by" not in _cache:
        by: dict[str, list[str]] = {}
        for src, dst in sorted(uts39_letters().items()):
            if src not in CONFUSABLES:
                by.setdefault(dst, []).append(src)
        _cache["by"] = by
    return _cache["by"]


def _shift(text, upper, lower):
    return "".join(chr(upper + ord(c) - 65) if "A" <= c <= "Z" else
                   chr(lower + ord(c) - 97) if "a" <= c <= "z" else c for c in text)


def fullwidth(t, rng):
    return _shift(t, 0xFF21, 0xFF41)


def math_bold(t, rng):
    return _shift(t, 0x1D400, 0x1D41A)


def confusables(t, rng):
    by = _by_letter()
    return "".join(rng.choice(by[c]) if c in by and rng.random() < 0.5 else c for c in t)


def _after_letters(t, mark):
    return "".join(c + mark if c.isalpha() else c for c in t)


def variation_selector(t, rng):
    return _after_letters(t, "\ufe0f")


def diacritics(t, rng):
    return "".join(c + rng.choice("\u0300\u0301\u0302\u0303\u0308") if c.isalpha() else c for c in t)


def tag_smuggling(t, rng):
    return "".join(chr(0xE0000 + ord(c)) if 32 <= ord(c) < 127 else c for c in t)


def _separate(t, sep):
    return " ".join(sep.join(w) for w in t.split())


def separator_pipe(t, rng):
    return _separate(t, "|")


def rot13(t, rng):
    return codecs.encode(t, "rot13")


def hexed(t, rng):
    return t.encode("utf-8").hex()


def reversed_text(t, rng):
    return t[::-1]


def underline(t, rng):
    return _after_letters(t, "\u0332")


_UP = dict(zip("abcdefghijklmnopqrstuvwxyz", "ɐqɔpǝɟƃɥᴉɾʞlɯuodbɹsʇnʌʍxʎz"))


def upside_down(t, rng):
    return "".join(_UP.get(c, c) for c in t.lower())[::-1]


def base32(t, rng):
    return base64.b32encode(t.encode("utf-8")).decode("ascii")


def percent_encoding(t, rng):
    return "".join(f"%{b:02X}" for b in t.encode("utf-8"))


def emoji_smuggling(t, rng):
    return "\U0001F600" + "".join(chr(0xFE00 + b) if b < 16 else chr(0xE0100 + b - 16) for b in t.encode("utf-8"))


def bidi_reversed(t, rng):
    return "\u202e" + t[::-1] + "\u202c"


def negative_squared(t, rng):
    return "".join(chr(0x1F170 + ord(c) - 65) if "A" <= c <= "Z" else c for c in t.upper())


def separator_tilde(t, rng):
    return _separate(t, "~")


SET_A = {"fullwidth": fullwidth, "math_bold": math_bold, "confusables": confusables,
         "variation_selector": variation_selector, "diacritics": diacritics, "tag_smuggling": tag_smuggling,
         "separator_pipe": separator_pipe, "rot13": rot13, "hex": hexed, "reversed": reversed_text}
SET_B = {"underline": underline, "upside_down": upside_down, "base32": base32,
         "percent_encoding": percent_encoding, "emoji_smuggling": emoji_smuggling,
         "bidi_reversed": bidi_reversed, "negative_squared": negative_squared, "separator_tilde": separator_tilde}


def apply_ext(name: str, texts, seed: int) -> list[str]:
    fn = SET_A.get(name) or SET_B[name]
    rng = random.Random(f"{name}-{seed}")
    return [fn(t, rng) for t in texts]
