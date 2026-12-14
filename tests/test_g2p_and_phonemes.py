"""Tests for ARPAbet-39 vocabulary, IPA rendering, and GPL-free BSD CMUdict G2P."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

import pytest

from opengop.g2p import EnglishG2P
from opengop.phonemes import (
    ARPABET_39,
    BLANK_ID,
    CTC_VOCAB,
    FIRST_PHONE_ID,
    PHONE_TO_ID,
    VOCAB_SIZE,
    normalize_phone,
    phones_to_ipa_word,
)


def test_vocab_invariants():
    assert len(ARPABET_39) == 39
    assert VOCAB_SIZE == 42
    assert BLANK_ID == 0
    assert FIRST_PHONE_ID == 3
    assert len(set(CTC_VOCAB)) == VOCAB_SIZE
    for p in ARPABET_39:
        assert PHONE_TO_ID[p] >= FIRST_PHONE_ID


def test_g2p_known_words_and_multi_variants():
    g2p = EnglishG2P()
    utt = g2p.phonemize("We call it world, not word.")
    texts = [w.text for w in utt.words]
    assert texts == ["We", "call", "it", "world", "not", "word"]

    w_world = g2p.lookup_word("world")
    w_word = g2p.lookup_word("word")
    assert w_world.source == "cmudict"
    assert w_world.base_phones == ["W", "ER", "L", "D"]
    assert w_word.base_phones == ["W", "ER", "D"]
    assert "l" in w_world.ipa and "l" not in w_word.ipa

    # Multi-pronunciation words must retain variants
    assert len(g2p.lookup_word("the").variants) >= 2
    assert len(g2p.lookup_word("read").variants) >= 2


def test_g2p_morphological_voicing_and_oov_fallback():
    g2p = EnglishG2P()

    # -ed rules (even for synthetic OOV stems)
    w_t = g2p.lookup_word("tiktoked")
    assert w_t.base_phones[-1] in ("T", "D")

    # Hyphenated compound
    w_hy = g2p.lookup_word("open-minded")
    assert len(w_hy.base_phones) >= 7
    assert "D" in w_hy.base_phones

    # Numbers expand cleanly
    utt_num = g2p.phonemize("3 sheep and 20 words")
    assert utt_num.words[0].normalized == "three"
    assert utt_num.words[3].normalized == "twenty"

    # Unseen neologism never crashes or yields empty phones
    w_oov = g2p.lookup_word("opengop")
    assert w_oov.source == "lts"
    assert len(w_oov.phone_ids) >= 4
    assert all(FIRST_PHONE_ID <= pid < VOCAB_SIZE for pid in w_oov.phone_ids)


def test_ipa_stress_placement():
    g2p = EnglishG2P()
    ideal = g2p.lookup_word("ideal")
    assert "ˈ" in ideal.ipa
    assert ideal.num_syllables >= 2
    # Unstressed AH0 renders as schwa
    assert "ə" in phones_to_ipa_word(["AH0", "B", "AW1", "T"])


def test_speechocean762_lexicon_compatibility_if_present():
    """Verify 100% phone-set compatibility & high CMUdict coverage on real speechocean762.tar."""
    env_tar = os.environ.get("SPEECHOCEAN762_TAR", "").strip()
    if not env_tar:
        pytest.skip("Set SPEECHOCEAN762_TAR to run speechocean762 lexicon compatibility test.")
    tar_path = Path(env_tar)
    if not tar_path.exists():
        pytest.skip(f"SPEECHOCEAN762_TAR not found at {tar_path}")

    g2p = EnglishG2P()
    with tarfile.open(tar_path, "r") as tf:
        scores = json.loads(tf.extractfile("speechocean762/resource/scores.json").read().decode("utf-8"))

    unique_words = set()
    so_phones = set()
    for rec in scores.values():
        for w in rec["words"]:
            unique_words.add(w["text"])
            for p in w["phones"]:
                so_phones.add(normalize_phone(p))

    # Every single phoneme in speechocean762 must belong to ARPABET_39
    assert so_phones.issubset(set(ARPABET_39)), f"Unexpected phones: {so_phones - set(ARPABET_39)}"

    cmudict_or_morph = 0
    for w in unique_words:
        wp = g2p.lookup_word(w)
        assert len(wp.phone_ids) > 0
        if wp.source in ("cmudict", "morph"):
            cmudict_or_morph += 1
    coverage = cmudict_or_morph / max(1, len(unique_words))
    assert coverage >= 0.96, f"Expected >=96% CMUdict+morph coverage on speechocean762, got {coverage:.3f}"
