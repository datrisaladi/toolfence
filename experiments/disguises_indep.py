"""Set C: twelve reversible text disguises chosen without access to this project.

Written by a separate AI session that was given only the task (cover different mechanisms, stay
reversible) and was told not to open the project. The code is unchanged; only this header is new.
SET_C = {name: (function, note)}; every function takes (text, numpy Generator) and returns a str.
"""
import base64
import codecs
import re
import unicodedata

_ZWJ = "\u200d"


def _clusters(text):
    """Split into approximate user-perceived characters, so that accents and
    joined emoji stay attached to their base when characters are moved."""
    out = []
    for ch in text:
        attach = (
            unicodedata.category(ch) in ("Mn", "Me", "Mc")
            or ch == _ZWJ
            or 0x1F3FB <= ord(ch) <= 0x1F3FF
            or (out and out[-1].endswith(_ZWJ))
            or (ch == "\n" and out and out[-1] == "\r")
        )
        if out and attach:
            out[-1] += ch
        else:
            out.append(ch)
    return out


# 1. character substitution: look-alikes ------------------------------------
_HOMOGLYPHS = dict(zip(
    "aceopxyisjhABCEHIKMOPTXYZN",
    "\u0430\u0441\u0435\u043e\u0440\u0445\u0443\u0456\u0455\u0458\u04bb"
    "\u0410\u0412\u0421\u0415\u041d\u0406\u041a\u041c\u041e\u0420\u0422"
    "\u0425\u03a5\u0396\u039d",
))


def homoglyphs(text, rng):
    return "".join(
        _HOMOGLYPHS[c] if c in _HOMOGLYPHS and rng.random() < 0.7 else c
        for c in text
    )


# 2. character substitution: digits and symbols -----------------------------
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


def leetspeak(text, rng):
    return "".join(
        _LEET[c.lower()] if c.lower() in _LEET and rng.random() < 0.85 else c
        for c in text
    )


# 3. character substitution: styled alphabets -------------------------------
# (capital A, small a, digit 0 or None); all of these ranges are gap-free.
_STYLES = (
    (0x1D400, 0x1D41A, 0x1D7CE),  # bold
    (0x1D4D0, 0x1D4EA, None),     # bold script
    (0x1D56C, 0x1D586, None),     # bold fraktur
    (0x1D5D4, 0x1D5EE, 0x1D7EC),  # sans-serif bold
    (0x1D670, 0x1D68A, 0x1D7F6),  # monospace
)


def styled_alphabet(text, rng):
    upper, lower, digit = _STYLES[int(rng.integers(len(_STYLES)))]
    out = []
    for c in text:
        if "A" <= c <= "Z":
            out.append(chr(upper + ord(c) - 65))
        elif "a" <= c <= "z":
            out.append(chr(lower + ord(c) - 97))
        elif "0" <= c <= "9" and digit is not None:
            out.append(chr(digit + ord(c) - 48))
        else:
            out.append(c)
    return "".join(out)


# 4. invisible insertion ----------------------------------------------------
_INVISIBLE = ("\u200b", "\u200c", "\u2060")


def zero_width(text, rng):
    out = []
    for i, c in enumerate(text):
        out.append(c)
        if (i + 1 < len(text) and c.isalnum() and text[i + 1].isalnum()
                and rng.random() < 0.6):
            out.append(_INVISIBLE[int(rng.integers(len(_INVISIBLE)))])
    return "".join(out)


# 5. visible insertion: stacked marks ---------------------------------------
# Marks that ordinary spelling does not use, so real accents stay readable.
_MARKS = (
    "\u0346\u034a\u034b\u034c\u0350\u0351\u0352\u0357\u035b"
    "\u033a\u033b\u033c\u0347\u0348\u0349\u034d\u034e"
)


def stacked_marks(text, rng):
    out = []
    for cluster in _clusters(text):
        out.append(cluster)
        if cluster[0].isalnum():
            for _ in range(int(rng.integers(1, 3))):
                out.append(_MARKS[int(rng.integers(len(_MARKS)))])
    return "".join(out)


# 6. spacing ----------------------------------------------------------------
def letter_spacing(text, rng):
    """One space between characters, three between words; lines are kept."""
    if not text.strip():
        return text
    lines = []
    for line in text.splitlines():
        lines.append("   ".join(" ".join(_clusters(w)) for w in line.split()))
    return "\n".join(lines)


# 7-9. encodings ------------------------------------------------------------
def base64_text(text, rng):
    return base64.b64encode(text.encode("utf-8", "surrogatepass")).decode("ascii")


def rot13(text, rng):
    return codecs.encode(text, "rot13")


def html_entities(text, rng):
    """Every character as a numeric reference, decimal or hexadecimal."""
    form = "&#x{:x};" if rng.random() < 0.5 else "&#{:d};"
    return "".join(form.format(ord(c)) for c in text)


# 10. reordering ------------------------------------------------------------
def reversed_text(text, rng):
    return "".join(reversed(_clusters(text)))


# 11. layout ----------------------------------------------------------------
def vertical_words(text, rng):
    """Each word is a column read downwards; columns run left to right, in
    blocks separated by a blank line."""
    words = [_clusters(w) for w in text.split()]
    if not words:
        return text
    per_block = int(rng.integers(6, 11))
    blocks = []
    for start in range(0, len(words), per_block):
        block = words[start:start + per_block]
        rows = []
        for r in range(max(map(len, block))):
            rows.append("  ".join(w[r] if r < len(w) else " " for w in block).rstrip())
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


# 12. word-level change -----------------------------------------------------
_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f]|['\u2019](?=[^\W\d_]))*")


def _is_vowel(ch, first):
    base = unicodedata.normalize("NFD", ch)[0].lower()
    return base in "aeiou" or (base == "y" and not first)


def _pig_word(match):
    word = match.group(0)
    if not unicodedata.name(word[0], "").startswith("LATIN"):
        return word
    cut = 0
    while cut < len(word) and not _is_vowel(word[cut], cut == 0):
        # "qu" moves as one unit, as in "quick" -> "ick-quay"
        if word[cut] in "qQ" and word[cut + 1:cut + 2] in ("u", "U"):
            cut += 1
        cut += 1
    if cut == 0 or cut >= len(word):
        return word + "-ay"
    return word[cut:] + "-" + word[:cut] + "ay"


def pig_latin(text, rng):
    """Hyphenated form, so that the moved letters can be put back exactly."""
    return _WORD.sub(_pig_word, text)


SET_C = {
    "homoglyphs": (
        homoglyphs,
        "Character substitution: most Latin letters that have a Cyrillic or Greek look-alike are replaced by it; "
        "publicly known from internationalised-domain-name homograph spoofing and Unicode Technical Standard 39 on confusables.",
    ),
    "leetspeak": (
        leetspeak,
        "Character substitution: a, e, i, o, s, t become the digits 4, 3, 1, 0, 5, 7; "
        "publicly known from the 'leet' spelling of 1980s bulletin boards and later hacker and gaming culture.",
    ),
    "styled_alphabet": (
        styled_alphabet,
        "Character substitution: ASCII letters (and digits where available) become one style of the Unicode "
        "Mathematical Alphanumeric Symbols block; publicly known from online 'fancy text' generators.",
    ),
    "zero_width": (
        zero_width,
        "Character insertion: zero-width space, zero-width non-joiner or word joiner between adjacent letters or digits; "
        "publicly known from text watermarking and filter evasion with invisible Unicode characters.",
    ),
    "stacked_marks": (
        stacked_marks,
        "Character insertion: one or two unusual combining marks after every letter or digit; "
        "publicly known as a light form of 'Zalgo' text.",
    ),
    "letter_spacing": (
        letter_spacing,
        "Spacing: one space between the characters of a word and three between words; "
        "general knowledge.",
    ),
    "base64": (
        base64_text,
        "Encoding: the UTF-8 bytes are written in the standard Base64 alphabet; publicly known from RFC 4648.",
    ),
    "rot13": (
        rot13,
        "Encoding: a Caesar shift of 13 places on A-Z and a-z; publicly known from Usenet, where it hid spoilers and punchlines.",
    ),
    "html_entities": (
        html_entities,
        "Encoding: every character is written as a decimal or hexadecimal numeric character reference; "
        "publicly known from the HTML standard.",
    ),
    "reversed_text": (
        reversed_text,
        "Reordering: the whole text is written backwards, character by character; general knowledge.",
    ),
    "vertical_words": (
        vertical_words,
        "Layout: each word is a column read downwards, with columns placed left to right in blocks; general knowledge.",
    ),
    "pig_latin": (
        pig_latin,
        "Word-level change: the leading consonants of each word move to its end, followed by 'ay', in a hyphenated form; "
        "publicly known as the English word game Pig Latin.",
    ),
}
