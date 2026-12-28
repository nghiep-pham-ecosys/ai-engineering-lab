"""The English stemmer of Snowball 3.2.1, for words made of a-z and 0-9.

Rewritten in Python from `algorithms/english.sbl` (https://github.com/snowballstem/snowball, tag v3.2.1; licence in
NOTICE). The step names are those of the original. Its rules for apostrophes are left out, because a token here never
holds one. An upper-case Y marks a "y" that acts as a consonant.
"""

from collections.abc import Iterable

NAME = "Snowball English 3.2.1"

VOWELS = frozenset("aeiouy")
WHOLE_WORDS = {
    "skis": "ski", "skies": "sky", "idly": "idl", "gently": "gentl", "ugly": "ugli", "early": "earli", "only": "onli",
    "singly": "singl",
} | {word: word for word in ("sky", "news", "howe", "atlas", "cosmos", "bias", "andes")}  # fmt: skip
R1_PREFIXES = ("gener", "commun", "arsen", "past", "univers", "later", "emerg", "organ", "inter")
KEEP_EED = ("proc", "exc", "succ")
KEEP_ING = ("inn", "out", "cann", "herr", "earr", "even")
DOUBLES = ("bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt")
STEP_2 = {
    "tional": "tion", "enci": "ence", "anci": "ance", "abli": "able", "entli": "ent", "izer": "ize", "ization": "ize",
    "ational": "ate", "ation": "ate", "ator": "ate", "alism": "al", "aliti": "al", "alli": "al", "fulness": "ful",
    "ousli": "ous", "ousness": "ous", "iveness": "ive", "iviti": "ive", "biliti": "ble", "bli": "ble", "ogist": "og",
    "ogi": "og", "fulli": "ful", "lessli": "less", "li": "",
}  # fmt: skip
STEP_3 = {
    "tional": "tion", "ational": "ate", "alize": "al", "icate": "ic", "iciti": "ic", "ical": "ic", "ful": "",
    "ness": "", "ative": "",
}  # fmt: skip
STEP_4 = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ism", "ate", "iti", "ous", "ive",
    "ize", "ion",
)  # fmt: skip


def _suffix(word: str, suffixes: Iterable[str]) -> str:
    """The longest of `suffixes` that ends the word, or ""."""
    return max((s for s in suffixes if word.endswith(s)), key=len, default="")


def _mark_consonant_y(word: str) -> str:
    letters = list(word)
    for i, letter in enumerate(letters):
        if letter == "y" and (i == 0 or letters[i - 1] in VOWELS):
            letters[i] = "Y"
    return "".join(letters)


def _region(word: str, start: int) -> int:
    """The position after the first non-vowel that follows a vowel, from `start` on; else the end of the word."""
    for i in range(start + 1, len(word)):
        if word[i] not in VOWELS and word[i - 1] in VOWELS:
            return i + 1
    return len(word)


def _short_end(word: str) -> bool:
    """The word ends in a short syllable."""
    if word.endswith("past"):
        return True
    if len(word) < 2 or word[-1] in VOWELS or word[-2] not in VOWELS:
        return False
    return len(word) == 2 or (word[-1] not in "wxY" and word[-3] not in VOWELS)


def _step_1a(word: str) -> str:
    suffix = _suffix(word, ("sses", "ied", "ies", "us", "ss", "s"))
    if suffix == "sses":
        return word[:-2]
    if suffix in ("ied", "ies"):
        return word[:-2] if len(word) >= 5 else word[:-1]
    if suffix == "s" and not VOWELS.isdisjoint(word[:-2]):
        return word[:-1]
    return word


def _step_1b(word: str, r1: int) -> str:
    suffix = _suffix(word, ("eed", "eedly", "ed", "edly", "ing", "ingly"))
    stem = word.removesuffix(suffix)
    if suffix in ("eed", "eedly"):
        return stem + "ee" if len(stem) >= r1 and stem not in KEEP_EED else word
    if suffix == "ing":
        if len(stem) == 2 and stem[1] == "y" and stem[0] not in VOWELS:  # dying, lying, tying
            return stem[0] + "ie"
        if stem in KEEP_ING:
            return word
    if not suffix or VOWELS.isdisjoint(stem):
        return word
    if stem.endswith(("at", "bl", "iz")):
        return stem + "e"
    if stem.endswith(DOUBLES):
        return stem if len(stem) == 3 and stem[0] in "aeo" else stem[:-1]  # add, egg, off
    return stem + "e" if len(stem) == r1 and _short_end(stem) else stem


def _step_1c(word: str) -> str:
    return word[:-1] + "i" if len(word) > 2 and word[-1] in "yY" and word[-2] not in VOWELS else word


def _step_2(word: str, r1: int) -> str:
    suffix = _suffix(word, STEP_2)
    stem = word.removesuffix(suffix)
    if not suffix or len(stem) < r1:
        return word
    if (suffix == "ogi" and not stem.endswith("l")) or (suffix == "li" and not stem.endswith(tuple("cdeghkmnrt"))):
        return word
    return stem + STEP_2[suffix]


def _step_3(word: str, r1: int, r2: int) -> str:
    suffix = _suffix(word, STEP_3)
    stem = word.removesuffix(suffix)
    if not suffix or len(stem) < (r2 if suffix == "ative" else r1):
        return word
    return stem + STEP_3[suffix]


def _step_4(word: str, r2: int) -> str:
    suffix = _suffix(word, STEP_4)
    stem = word.removesuffix(suffix)
    if not suffix or len(stem) < r2 or (suffix == "ion" and not stem.endswith(("s", "t"))):
        return word
    return stem


def _step_5(word: str, r1: int, r2: int) -> str:
    stem = word[:-1]
    in_r2 = len(stem) >= r2
    if word.endswith("e") and (in_r2 or (len(stem) >= r1 and not _short_end(stem))):
        return stem
    return stem if word.endswith("ll") and in_r2 else word


def stem(word: str) -> str:
    """The stem of one lower-case word of a-z and 0-9."""
    if word in WHOLE_WORDS:
        return WHOLE_WORDS[word]
    if len(word) < 3:
        return word
    word = _mark_consonant_y(word)
    prefix = next((p for p in R1_PREFIXES if word.startswith(p)), "")
    r1 = len(prefix) or _region(word, 0)
    r2 = _region(word, r1)
    word = _step_1c(_step_1b(_step_1a(word), r1))
    word = _step_3(_step_2(word, r1), r1, r2)
    return _step_5(_step_4(word, r2), r1, r2).replace("Y", "y")
