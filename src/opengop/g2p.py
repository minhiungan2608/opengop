"""GPL-free English Grapheme-to-Phoneme (G2P) engine backed by BSD-2-Clause CMUdict.

Features:
- Bundled upstream cmusphinx/cmudict (126,052 words, 135,164 multi-pronunciations)
  compressed to <1 MB — zero espeak-ng, zero PyPI cmudict (GPLv3), zero runtime downloads.
- Preserves multi-pronunciation variants so CTC alignment picks the speaker's valid variant.
- Morphological OOV decomposition (-s/-es, -ed, -ing, -er/-est, -ly, -ness, -ment, 's)
  with true English phonological voicing assimilation.
- Deterministic English letter-to-sound (LTS) fallback for completely novel OOV words.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from opengop.phonemes import (
    SIBILANTS,
    VOICELESS_CONSONANTS,
    VOWELS,
    normalize_phone,
    phone_to_id,
    phones_to_ipa_word,
    strip_stress,
)

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+")

_DIGIT_WORDS: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred", "1000": "thousand",
}

# Common high-frequency weak/strong function-word variants ensuring fair L2 grading
_EXTRA_VARIANTS: dict[str, list[list[str]]] = {
    "a": [["AH0"], ["EY1"]],
    "the": [["DH", "AH0"], ["DH", "IY0"]],
    "to": [["T", "UW1"], ["T", "AH0"]],
    "of": [["AH1", "V"], ["AH0", "V"]],
    "and": [["AE1", "N", "D"], ["AH0", "N", "D"], ["AE0", "N"]],
    "for": [["F", "AO1", "R"], ["F", "ER0"]],
    "can": [["K", "AE1", "N"], ["K", "AH0", "N"]],
}


@dataclass(frozen=True)
class WordPronunciation:
    """Canonical phonetic representation of a single target word."""

    text: str
    normalized: str
    variants: tuple[tuple[str, ...], ...]  # Each variant is a tuple of stressed ARPAbet phones
    source: str = "cmudict"                # "cmudict" | "morph" | "lts"
    chosen_index: int = 0

    @property
    def phones(self) -> tuple[str, ...]:
        return self.variants[self.chosen_index]

    @property
    def base_phones(self) -> list[str]:
        return [normalize_phone(p) for p in self.phones]

    @property
    def phone_ids(self) -> list[int]:
        return [phone_to_id(p) for p in self.phones]

    @property
    def stress_pattern(self) -> list[int]:
        return [strip_stress(p)[1] for p in self.phones]

    @property
    def ipa(self) -> str:
        return phones_to_ipa_word(list(self.phones))

    @property
    def num_syllables(self) -> int:
        return sum(1 for p in self.phones if strip_stress(p)[0] in VOWELS)

    def with_variant(self, idx: int) -> WordPronunciation:
        idx = max(0, min(idx, len(self.variants) - 1))
        return WordPronunciation(
            text=self.text,
            normalized=self.normalized,
            variants=self.variants,
            source=self.source,
            chosen_index=idx,
        )


@dataclass
class UtterancePhones:
    """Word- and phoneme-level target sequence for a full utterance."""

    text: str
    words: list[WordPronunciation] = field(default_factory=list)

    @property
    def flat_phones(self) -> list[str]:
        return [p for w in self.words for p in w.phones]

    @property
    def flat_base_phones(self) -> list[str]:
        return [p for w in self.words for p in w.base_phones]

    @property
    def flat_phone_ids(self) -> list[int]:
        return [pid for w in self.words for pid in w.phone_ids]

    @property
    def word_spans(self) -> list[tuple[int, int]]:
        """Return (start_phone_idx, end_phone_idx) half-open span for each word."""
        spans: list[tuple[int, int]] = []
        cursor = 0
        for w in self.words:
            n = len(w.phones)
            spans.append((cursor, cursor + n))
            cursor += n
        return spans


@lru_cache(maxsize=1)
def load_cmudict() -> dict[str, list[list[str]]]:
    """Load the bundled BSD-2-Clause CMUdict JSON.gz into memory once."""
    data_ref = resources.files("opengop.data").joinpath("cmudict.json.gz")
    with resources.as_file(data_ref) as path, gzip.open(path, "rt", encoding="utf-8") as f:
        raw: dict[str, list[str]] = json.load(f)
    parsed: dict[str, list[list[str]]] = {
        k: [v.split() for v in vs] for k, vs in raw.items()
    }
    for word, extra in _EXTRA_VARIANTS.items():
        existing = parsed.setdefault(word, [])
        for var in extra:
            if var not in existing:
                existing.append(var)
    return parsed


def _append_plural_s(stem_phones: Sequence[str]) -> list[str]:
    """Apply English plural / 3rd-person singular / possessive -(e)s voicing rule."""
    out = list(stem_phones)
    if not out:
        return ["S"]
    last = normalize_phone(out[-1])
    if last in SIBILANTS:
        out.extend(["IH0", "Z"])
    elif last in VOICELESS_CONSONANTS:
        out.append("S")
    else:
        out.append("Z")
    return out


def _append_past_ed(stem_phones: Sequence[str]) -> list[str]:
    """Apply English regular past tense -ed voicing rule (/ɪd/, /t/, /d/)."""
    out = list(stem_phones)
    if not out:
        return ["D"]
    last = normalize_phone(out[-1])
    if last in ("T", "D"):
        out.extend(["IH0", "D"])
    elif last in VOICELESS_CONSONANTS:
        out.append("T")
    else:
        out.append("D")
    return out


def _lookup_morphological(word: str, lexicon: dict[str, list[list[str]]]) -> list[list[str]] | None:
    """Resolve OOV inflected/compound words via stem lookup + English phonology."""
    # Possessives (e.g. "teacher's", "students'")
    if word.endswith("'s") and len(word) > 2:
        stem = word[:-2]
        if stem in lexicon:
            return [_append_plural_s(v) for v in lexicon[stem]]
    if word.endswith("'") and len(word) > 1:
        stem = word[:-1]
        if stem in lexicon:
            return lexicon[stem]

    # Hyphenated compounds (e.g. "open-minded", "well-known")
    if "-" in word:
        parts = [p for p in word.split("-") if p]
        if len(parts) >= 2:
            sub_prons = []
            for p in parts:
                if p in lexicon:
                    sub_prons.append(lexicon[p][0])
                else:
                    m = _lookup_morphological(p, lexicon)
                    sub_prons.append(m[0] if m else _lts_fallback(p))
            merged = [ph for sp in sub_prons for ph in sp]
            if merged:
                return [merged]

    # Regular plural / 3rd-person -ies / -es / -s
    if word.endswith("ies") and len(word) > 4:
        stem = word[:-3] + "y"
        if stem in lexicon:
            return [_append_plural_s(v) for v in lexicon[stem]]
    if word.endswith("es") and len(word) > 3:
        for stem in (word[:-2], word[:-1]):
            if stem in lexicon:
                return [_append_plural_s(v) for v in lexicon[stem]]
    if word.endswith("s") and len(word) > 2:
        stem = word[:-1]
        if stem in lexicon:
            return [_append_plural_s(v) for v in lexicon[stem]]

    # Regular past -ied / -ed
    if word.endswith("ied") and len(word) > 4:
        stem = word[:-3] + "y"
        if stem in lexicon:
            return [_append_past_ed(v) for v in lexicon[stem]]
    if word.endswith("ed") and len(word) > 3:
        candidates = [word[:-2], word[:-1]]
        if len(word) > 4 and word[-3] == word[-4]:
            candidates.append(word[:-3])  # doubled consonant: "stopped" -> "stop"
        for stem in candidates:
            if stem in lexicon:
                return [_append_past_ed(v) for v in lexicon[stem]]

    # Progressive -ing
    if word.endswith("ing") and len(word) > 4:
        candidates = [word[:-3], word[:-3] + "e"]
        if len(word) > 5 and word[-4] == word[-5]:
            candidates.append(word[:-4])
        for stem in candidates:
            if stem in lexicon:
                return [list(v) + ["IH0", "NG"] for v in lexicon[stem]]

    # Common derivational suffixes
    suffix_rules = [
        ("ly", ["L", "IY0"]),
        ("ness", ["N", "AH0", "S"]),
        ("ment", ["M", "AH0", "N", "T"]),
        ("ful", ["F", "AH0", "L"]),
        ("less", ["L", "AH0", "S"]),
        ("able", ["AH0", "B", "AH0", "L"]),
        ("er", ["ER0"]),
        ("est", ["AH0", "S", "T"]),
    ]
    for suf, suf_phones in suffix_rules:
        if word.endswith(suf) and len(word) > len(suf) + 2:
            stem = word[: -len(suf)]
            for cand in (stem, stem + "e", stem[:-1] + "y" if stem.endswith("i") else ""):
                if cand and cand in lexicon:
                    return [list(v) + suf_phones for v in lexicon[cand]]

    return None


def _lts_fallback(word: str) -> list[str]:
    """Lightweight deterministic English letter-to-sound fallback for unseen OOV words."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ["AH0"]

    # Ordered longest-match English orthographic digraph/trigraph rules
    rules: list[tuple[str, list[str]]] = [
        ("tion", ["SH", "AH0", "N"]),
        ("sion", ["ZH", "AH0", "N"]),
        ("ough", ["AO1"]),
        ("igh", ["AY1"]),
        ("tch", ["CH"]),
        ("dge", ["JH"]),
        ("ch", ["CH"]),
        ("sh", ["SH"]),
        ("th", ["TH"]),
        ("ph", ["F"]),
        ("wh", ["W"]),
        ("ng", ["NG"]),
        ("ck", ["K"]),
        ("qu", ["K", "W"]),
        ("ee", ["IY1"]),
        ("ea", ["IY1"]),
        ("oo", ["UW1"]),
        ("ou", ["AW1"]),
        ("ow", ["OW1"]),
        ("oi", ["OY1"]),
        ("oy", ["OY1"]),
        ("ai", ["EY1"]),
        ("ay", ["EY1"]),
        ("au", ["AO1"]),
        ("aw", ["AO1"]),
        ("ie", ["IY1"]),
        ("er", ["ER0"]),
        ("ir", ["ER1"]),
        ("ur", ["ER1"]),
        ("ar", ["AA1", "R"]),
        ("or", ["AO1", "R"]),
    ]
    singles: dict[str, list[str]] = {
        "a": ["AE1"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH1"],
        "f": ["F"], "g": ["G"], "h": ["HH"], "i": ["IH1"], "j": ["JH"],
        "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "o": ["AA1"],
        "p": ["P"], "q": ["K"], "r": ["R"], "s": ["S"], "t": ["T"],
        "u": ["AH1"], "v": ["V"], "w": ["W"], "x": ["K", "S"],
        "y": ["IY0"], "z": ["Z"],
    }

    phones: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # Silent final 'e' when preceded by consonant and word has another vowel
        if i == n - 1 and w[i] == "e" and any(strip_stress(p)[0] in VOWELS for p in phones):
            break
        # Soft c/g before e/i/y
        if w[i] == "c" and i + 1 < n and w[i + 1] in "eiy":
            phones.append("S")
            i += 1
            continue
        matched = False
        for pat, phs in rules:
            if w.startswith(pat, i):
                phones.extend(phs)
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        # Collapse double consonants (e.g. "tt", "ll")
        if i + 1 < n and w[i] == w[i + 1] and w[i] not in "aeiou":
            phones.extend(singles.get(w[i], []))
            i += 2
            continue
        if w[i] == "y" and i == 0:
            phones.append("Y")
        else:
            phones.extend(singles.get(w[i], []))
        i += 1

    # Ensure exactly one primary stress if any vowels exist
    if not phones:
        return ["AH0"]
    primary_seen = False
    fixed: list[str] = []
    for p in phones:
        base, _st = strip_stress(p)
        if base in VOWELS:
            if not primary_seen:
                fixed.append(f"{base}1")
                primary_seen = True
            else:
                fixed.append(f"{base}0")
        else:
            fixed.append(base)
    return fixed


def _expand_number_token(token: str) -> list[str]:
    """Expand simple numeric tokens into English words."""
    if token in _DIGIT_WORDS:
        return [_DIGIT_WORDS[token]]
    if len(token) == 2 and token.isdigit():
        tens = token[0] + "0"
        ones = token[1]
        out = []
        if tens in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[tens])
        if ones != "0" and ones in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[ones])
        if out:
            return out
    return [_DIGIT_WORDS[ch] for ch in token if ch in _DIGIT_WORDS]


class EnglishG2P:
    """Fast offline English G2P backed by bundled BSD-2-Clause CMUdict."""

    def __init__(self, extra_lexicon: dict[str, list[list[str]]] | None = None):
        self.lexicon = load_cmudict()
        if extra_lexicon:
            merged = dict(self.lexicon)
            for k, v in extra_lexicon.items():
                merged[k.lower()] = v
            self.lexicon = merged

    def lookup_word(self, word: str) -> WordPronunciation:
        """Look up a single word and return all valid ARPAbet variants."""
        norm = word.replace("’", "'").strip().lower()
        if norm in self.lexicon:
            variants = tuple(tuple(v) for v in self.lexicon[norm])
            return WordPronunciation(text=word, normalized=norm, variants=variants, source="cmudict")

        morph = _lookup_morphological(norm, self.lexicon)
        if morph:
            variants = tuple(tuple(v) for v in morph)
            return WordPronunciation(text=word, normalized=norm, variants=variants, source="morph")

        lts = _lts_fallback(norm)
        return WordPronunciation(
            text=word,
            normalized=norm,
            variants=(tuple(lts),),
            source="lts",
        )

    def phonemize(self, text: str) -> UtterancePhones:
        """Tokenize and phonemize an English sentence into WordPronunciation items."""
        raw_tokens = _TOKEN_RE.findall(text)
        words: list[WordPronunciation] = []
        for tok in raw_tokens:
            if tok.isdigit():
                for w in _expand_number_token(tok):
                    words.append(self.lookup_word(w))
            else:
                words.append(self.lookup_word(tok))
        return UtterancePhones(text=text, words=words)
