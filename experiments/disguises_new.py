"""Set D: twelve disguises whose mechanisms differ from those of sets known, A, B and C.

Written by a separate AI session that got the list of earlier mechanisms, was asked to avoid them, and was
told not to open this project. The code is unchanged; only this header is new.
SET_D = {name: (function, note)}; every function takes (text, numpy Generator) and returns a str.
"""
import html
import json
import re
import unicodedata

_LATIN = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f"
_URL_OR_WORD = re.compile(r"(?:https?://|www\.)\S+|[%s]+" % _LATIN)
_WORD = re.compile(r"[%s]+" % _LATIN)


def _is_url(s):
    return s.startswith(("http://", "https://", "www."))


def _safe(fn):
    """Never return an empty string for non-empty input."""
    def wrapped(text, rng):
        if not text:
            return text
        return fn(text, rng) or text
    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


# 1 ------------------------------------------------------------------------
_SMALL = dict(zip(
    "abcdefghijklmnopqrstuvwxyz",
    "\u1d00\u0299\u1d04\u1d05\u1d07\ua730\u0262\u029c\u026a\u1d0a\u1d0b\u029f\u1d0d"
    "\u0274\u1d0f\u1d18\ua7af\u0280\ua731\u1d1b\u1d1c\u1d20\u1d21x\u028f\u1d22"))


@_safe
def small_caps(text, rng):
    out = []
    for ch in text:
        d = unicodedata.normalize("NFD", ch)
        base = d[0].lower()
        out.append(_SMALL[base] + d[1:] if base in _SMALL else ch)
    return "".join(out)


# 2 ------------------------------------------------------------------------
_BRL = dict(zip(
    "abcdefghijklmnopqrstuvwxyz",
    "\u2801\u2803\u2809\u2819\u2811\u280b\u281b\u2813\u280a\u281a\u2805\u2807\u280d"
    "\u281d\u2815\u280f\u281f\u2817\u280e\u281e\u2825\u2827\u283a\u282d\u283d\u2835"))
_BRL.update({"\u00e4": "\u281c", "\u00f6": "\u282a", "\u00fc": "\u2833", "\u00df": "\u282e"})
_BRL_DIGIT = dict(zip("1234567890", "\u2801\u2803\u2809\u2819\u2811\u280b\u281b\u2813\u280a\u281a"))
_BRL_PUNCT = {
    ".": "\u2832", ",": "\u2802", "?": "\u2826", "!": "\u2816", "'": "\u2804",
    "-": "\u2824", ":": "\u2812", ";": "\u2806", "(": "\u2810\u2823", ")": "\u2810\u281c",
    "/": "\u2838\u280c", '"': "\u2820\u2836", "@": "\u2808\u2801", "&": "\u2808\u282f",
    "=": "\u2810\u2836", "_": "\u2828\u2824", "%": "\u2828\u2834", "#": "\u2838\u2839",
}


@_safe
def braille(text, rng):
    out, number = [], False
    for ch in text:
        low = ch.lower()
        if ch in _BRL_DIGIT:
            out.append(("" if number else "\u283c") + _BRL_DIGIT[ch])
            number = True
        elif low in _BRL:
            # a letter sign keeps a-j after a digit from reading as a digit
            out.append(("\u2830" if number and low in "abcdefghij" else "") + _BRL[low])
            number = False
        else:
            out.append(_BRL_PUNCT.get(ch, ch))
            number = number and ch in ".,"
    return "".join(out)


# 3 ------------------------------------------------------------------------
_MORSE = dict(zip(
    "abcdefghijklmnopqrstuvwxyz0123456789",
    (".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - "
     "..- ...- .-- -..- -.-- --.. ----- .---- ..--- ...-- ....- ..... -.... --... ---.. "
     "----.").split()))
_MORSE.update({
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "'": ".----.", "!": "-.-.--",
    "/": "-..-.", "(": "-.--.", ")": "-.--.-", "&": ".-...", ":": "---...",
    ";": "-.-.-.", "=": "-...-", "+": ".-.-.", "-": "-....-", "_": "..--.-",
    '"': ".-..-.", "@": ".--.-.",
    "\u00e4": ".-.-", "\u00f6": "---.", "\u00fc": "..--", "\u00df": "...--..",
    "\u00e9": "..-..",
})


@_safe
def morse(text, rng):
    lines = []
    for line in text.split("\n"):
        words = [" ".join(_MORSE.get(c.lower(), c) for c in w) for w in line.split()]
        lines.append(" / ".join(words))
    return "\n".join(lines)


# 4 ------------------------------------------------------------------------
_CYR_MULTI = [
    ("sch", "\u0448"), ("sh", "\u0448"), ("ch", "\u0447"), ("zh", "\u0436"),
    ("ts", "\u0446"), ("ya", "\u044f"), ("yu", "\u044e"), ("yo", "\u0451"),
    ("qu", "\u043a\u0432"), ("ph", "\u0444"), ("ck", "\u043a"),
    ("ce", "\u0446\u0435"), ("ci", "\u0446\u0438"), ("cy", "\u0446\u0438"),
]
_CYR = {
    "a": "\u0430", "b": "\u0431", "c": "\u043a", "d": "\u0434", "e": "\u0435",
    "f": "\u0444", "g": "\u0433", "h": "\u0445", "i": "\u0438", "j": "\u0434\u0436",
    "k": "\u043a", "l": "\u043b", "m": "\u043c", "n": "\u043d", "o": "\u043e",
    "p": "\u043f", "q": "\u043a", "r": "\u0440", "s": "\u0441", "t": "\u0442",
    "u": "\u0443", "v": "\u0432", "w": "\u0432", "x": "\u043a\u0441", "y": "\u0439",
    "z": "\u0437", "\u00e4": "\u044d", "\u00f6": "\u0451", "\u00fc": "\u044e",
    "\u00df": "\u0441\u0441",
}


@_safe
def cyrillic_translit(text, rng):
    out, i = [], 0
    while i < len(text):
        for src, dst in _CYR_MULTI:
            if text[i:i + len(src)].lower() == src:
                n = len(src)
                break
        else:
            n, dst = 1, _CYR.get(text[i].lower(), text[i])
        if text[i].isupper() and dst != text[i]:
            dst = dst[0].upper() + dst[1:]
        out.append(dst)
        i += n
    return "".join(out)


# 5 ------------------------------------------------------------------------
_NATO = dict(zip(
    "abcdefghijklmnopqrstuvwxyz0123456789",
    ("Alfa Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima Mike "
     "November Oscar Papa Quebec Romeo Sierra Tango Uniform Victor Whiskey Xray Yankee "
     "Zulu Zero One Two Three Four Five Six Seven Eight Nine").split()))
_NATO.update({"\u00e4": "\u00c4rger", "\u00f6": "\u00d6konom", "\u00fc": "\u00dcbermut",
              "\u00df": "Eszett"})


@_safe
def spelling_alphabet(text, rng):
    lines = []
    for line in text.split("\n"):
        words = [" ".join(_NATO.get(c.lower(), c) for c in w) for w in line.split()]
        lines.append(", ".join(words))
    return "\n".join(lines)


# 6 ------------------------------------------------------------------------
@_safe
def letter_numbers(text, rng):
    out, prev_letter = [], False
    for m in re.finditer(r"[A-Za-z]|[0-9]+|[\s\S]", text):
        tok = m.group()
        if re.fullmatch(r"[A-Za-z]", tok):
            piece, letter = str(ord(tok.lower()) - 96), True
        elif re.fullmatch(r"[0-9]+", tok):
            piece, letter = "#" + tok, True       # a real number, not a letter
        elif tok == "-":
            piece, letter = " - ", False
        else:
            piece, letter = tok, tok.isalpha()
        out.append(("-" if prev_letter and letter else "") + piece)
        prev_letter = letter
    return "".join(out)


# 7 ------------------------------------------------------------------------
@_safe
def inner_scramble(text, rng):
    def sub(m):
        w = m.group()
        if _is_url(w) or len(w) < 4:
            return w
        inner, mixed = w[1:-1], []
        for i in range(0, len(inner), 5):         # keeps long words guessable
            part = inner[i:i + 5]
            new = part
            for _ in range(6):
                new = "".join(part[int(j)] for j in rng.permutation(len(part)))
                if new != part:
                    break
            mixed.append(new)
        return w[0] + "".join(mixed) + w[-1]
    return _URL_OR_WORD.sub(sub, text)


# 8 ------------------------------------------------------------------------
@_safe
def numbered_shuffle(text, rng):
    words = text.split()
    return " ".join("(%d) %s" % (int(i) + 1, words[int(i)])
                    for i in rng.permutation(len(words)))


# 9 ------------------------------------------------------------------------
@_safe
def disemvowel(text, rng):
    def sub(m):
        w = m.group()
        if _is_url(w) or len(w) < 4:
            return w
        return w[0] + re.sub(r"[aeiouAEIOU]", "", w[1:])
    return _URL_OR_WORD.sub(sub, text)


# 10 -----------------------------------------------------------------------
_TAGS = ("b", "i", "em", "span", "u", "strong")


@_safe
def inline_html(text, rng):
    def split_word(w):
        if len(w) < 3:
            return w
        cut = int(rng.integers(1, len(w)))
        tag = _TAGS[int(rng.integers(len(_TAGS)))]
        if rng.integers(2):
            return "<%s>%s</%s>%s" % (tag, w[:cut], tag, w[cut:])
        return "%s<%s>%s</%s>" % (w[:cut], tag, w[cut:], tag)

    out, pos = [], 0
    for m in _WORD.finditer(text):
        out.append(html.escape(text[pos:m.start()], quote=False))
        out.append(split_word(m.group()))
        pos = m.end()
    out.append(html.escape(text[pos:], quote=False))
    return "<p>" + "".join(out).replace("\n", "<br>\n") + "</p>"


# 11 -----------------------------------------------------------------------
@_safe
def code_concat(text, rng):
    parts, i = [], 0
    while i < len(text):
        n = int(rng.integers(3, 9))
        parts.append(json.dumps(text[i:i + n], ensure_ascii=False))
        i += n
    return "s = (" + " + ".join(parts) + ")\nprint(s)"


# 12 -----------------------------------------------------------------------
@_safe
def shifted_spaces(text, rng):
    lines = []
    for line in text.split("\n"):
        s, parts, i = "".join(line.split()), [], 0
        while i < len(s):
            j = i + int(rng.integers(2, 8))
            while j < len(s) and unicodedata.combining(s[j]):
                j += 1
            parts.append(s[i:j])
            i = j
        lines.append(" ".join(parts))
    return "\n".join(lines)


SET_D = {
    "small_caps": (small_caps,
        "Replaces Latin letters with Unicode small-capital letters, mostly from the phonetic blocks; publicly known from the Unicode Standard and online fancy-text generators."),
    "braille": (braille,
        "Writes letters, digits and common punctuation as uncontracted braille cells; publicly known from the braille alphabet and the Unicode Braille Patterns block."),
    "morse": (morse,
        "Writes each character as Morse dots and dashes with a slash between words; publicly known from International Morse Code (ITU-R M.1677), with the customary extra codes for umlauts and some punctuation."),
    "cyrillic_translit": (cyrillic_translit,
        "Spells the text by sound in Cyrillic letters, not by letter shape; general knowledge."),
    "spelling_alphabet": (spelling_alphabet,
        "Replaces each letter and digit with its code word (Alfa, Bravo, ...); publicly known from the ICAO/NATO spelling alphabet, with German-style words for umlauts."),
    "letter_numbers": (letter_numbers,
        "Replaces each letter with its position in the alphabet (A=1 to Z=26) joined by hyphens, with real numbers marked by a hash sign; publicly known as the A1Z26 cipher."),
    "inner_scramble": (inner_scramble,
        "Shuffles the inner letters of each word and keeps the first and last in place; publicly known as typoglycemia or the 'Cambridge' reading meme."),
    "numbered_shuffle": (numbered_shuffle,
        "Puts the words in random order, each labelled with its original position; general knowledge."),
    "disemvowel": (disemvowel,
        "Drops the vowels a, e, i, o, u after the first letter of each word of four or more letters; publicly known as disemvoweling."),
    "inline_html": (inline_html,
        "Splits words with inline HTML formatting tags that disappear when the page is rendered; general knowledge."),
    "code_concat": (code_concat,
        "Cuts the text into short string literals joined by plus signs in a small Python program; general knowledge from code obfuscation by string splitting."),
    "shifted_spaces": (shifted_spaces,
        "Removes the spaces between words and puts new ones at random places, so word boundaries fall inside words; general knowledge."),
}
