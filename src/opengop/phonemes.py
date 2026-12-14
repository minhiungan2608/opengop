"""Canonical ARPAbet-39 phoneme vocabulary, IPA mapping, and phonological classes.

The 39 stress-stripped ARPAbet phonemes match both speechocean762, L2-ARCTIC,
and CMUdict 100%, enabling seamless Kaldi-free CTC alignment and multi-corpus
evaluation.
"""

from __future__ import annotations

BLANK_TOKEN = "<blk>"
SIL_TOKEN = "<sil>"
UNK_TOKEN = "<unk>"

# Exact 39 stress-stripped ARPAbet phonemes (sorted alphabetically for determinism)
ARPABET_39: tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
)

# 42-token CTC vocabulary: 0=<blk>, 1=<sil>, 2=<unk>, 3..41=ARPAbet-39
CTC_VOCAB: tuple[str, ...] = (BLANK_TOKEN, SIL_TOKEN, UNK_TOKEN) + ARPABET_39
PHONE_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(CTC_VOCAB)}
ID_TO_PHONE: dict[int, str] = {idx: tok for idx, tok in enumerate(CTC_VOCAB)}

BLANK_ID: int = PHONE_TO_ID[BLANK_TOKEN]  # 0
SIL_ID: int = PHONE_TO_ID[SIL_TOKEN]      # 1
UNK_ID: int = PHONE_TO_ID[UNK_TOKEN]      # 2
FIRST_PHONE_ID: int = 3
VOCAB_SIZE: int = len(CTC_VOCAB)          # 42

VOWELS: frozenset[str] = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW",
})

CONSONANTS: frozenset[str] = frozenset(p for p in ARPABET_39 if p not in VOWELS)

VOICELESS_STOPS: frozenset[str] = frozenset({"P", "T", "K"})
VOICED_STOPS: frozenset[str] = frozenset({"B", "D", "G"})
SIBILANTS: frozenset[str] = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})
VOICELESS_CONSONANTS: frozenset[str] = frozenset({"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"})
FINAL_DROP_PRONE: frozenset[str] = frozenset({
    "T", "D", "S", "Z", "K", "G", "P", "B", "L", "V", "F", "CH", "JH", "SH", "TH", "N", "M", "NG",
})

# Standard General American IPA rendering for learner-friendly display
ARPABET_TO_IPA: dict[str, str] = {
    "AA": "ɑː",
    "AE": "æ",
    "AH": "ʌ",   # unstressed AH0 rendered as ə via arpa_to_ipa()
    "AO": "ɔː",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɜːr", # unstressed ER0 rendered as ɚ via arpa_to_ipa()
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "iː",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "uː",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}


def strip_stress(phone: str) -> tuple[str, int]:
    """Split a stressed ARPAbet symbol (e.g. 'IY1') into ('IY', 1).

    Returns stress = -1 for consonants or unstressed-unmarked phones.
    """
    p = phone.strip().upper()
    if p and p[-1] in ("0", "1", "2"):
        return p[:-1], int(p[-1])
    return p, -1


def normalize_phone(phone: str) -> str:
    """Normalize an ARPAbet phone token to its canonical 39-phone base symbol."""
    base, _ = strip_stress(phone)
    # Handle rare dialectal/corpus variants cleanly
    alias_map = {
        "AX": "AH",
        "AXR": "ER",
        "IX": "IH",
        "UX": "UW",
        "EL": "L",
        "EM": "M",
        "EN": "N",
        "DX": "D",
        "NX": "N",
        "Q": "T",
        "WH": "W",
        "H": "HH",
    }
    base = alias_map.get(base, base)
    return base if base in PHONE_TO_ID else UNK_TOKEN


def phone_to_id(phone: str) -> int:
    """Map any ARPAbet phone (with or without stress) to its CTC vocab ID."""
    return PHONE_TO_ID.get(normalize_phone(phone), UNK_ID)


def arpa_to_ipa(phone: str) -> str:
    """Convert a single ARPAbet symbol (with optional stress digit) to IPA."""
    base, stress = strip_stress(phone)
    if base == "AH" and stress == 0:
        return "ə"
    if base == "ER" and stress == 0:
        return "ɚ"
    return ARPABET_TO_IPA.get(base, base.lower())


def phones_to_ipa_word(phones: list[str]) -> str:
    """Render a word's ARPAbet sequence as clean IPA with stress markers (ˈ / ˌ)."""
    if not phones:
        return ""
    # Place stress mark before the onset consonant cluster preceding the stressed vowel,
    # or right before the vowel if it is the first syllable onset.
    vowel_indices = [i for i, p in enumerate(phones) if strip_stress(p)[0] in VOWELS]
    multi_syllable = len(vowel_indices) > 1

    stress_marks: dict[int, str] = {}
    if multi_syllable:
        for v_pos_idx, vi in enumerate(vowel_indices):
            _, st = strip_stress(phones[vi])
            if st not in (1, 2):
                continue
            mark = "ˈ" if st == 1 else "ˌ"
            if v_pos_idx == 0:
                insert_at = 0
            else:
                prev_v = vowel_indices[v_pos_idx - 1]
                # Standard English maximal onset heuristic: keep up to 1-2 consonants before stressed vowel
                gap = vi - prev_v - 1
                insert_at = vi if gap == 0 else (vi - 1)
            stress_marks[insert_at] = mark

    out: list[str] = []
    for i, p in enumerate(phones):
        if i in stress_marks:
            out.append(stress_marks[i])
        out.append(arpa_to_ipa(p))
    return "".join(out)
