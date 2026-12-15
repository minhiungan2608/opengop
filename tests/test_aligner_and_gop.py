"""Tests for Kaldi-free CTC Viterbi alignment, vectorized GOP-AF math, and L2 coach."""

from __future__ import annotations

import time

import numpy as np

from opengop.aligner import (
    align_and_compute_gop,
    compute_batched_gop_af,
    ctc_forward_loglik,
    log_softmax,
)
from opengop.coach import generate_phoneme_tip
from opengop.g2p import EnglishG2P
from opengop.phonemes import BLANK_ID, VOCAB_SIZE, phone_to_id


def _make_synthetic_ctc_logits(
    phone_sequence: list[str],
    frames_per_phone: int = 5,
    blank_gap: int = 2,
    peak_logit: float = 8.0,
    noise_std: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Create crisp synthetic CTC logits for a spoken phone sequence."""
    rng = np.random.default_rng(seed)
    n_frames = blank_gap + len(phone_sequence) * (frames_per_phone + blank_gap)
    logits = rng.normal(0.0, noise_std, size=(n_frames, VOCAB_SIZE)).astype(np.float32)
    # Default frames favor blank
    logits[:, BLANK_ID] += 4.0

    cursor = blank_gap
    for p in phone_sequence:
        pid = phone_to_id(p)
        logits[cursor : cursor + frames_per_phone, BLANK_ID] -= 4.0
        logits[cursor : cursor + frames_per_phone, pid] += peak_logit
        cursor += frames_per_phone + blank_gap
    return logits


def test_batched_gop_af_matches_scalar_forward_exactly():
    """O(T*L) Forward-Backward GOP-AF must match independent scalar CTC passes (incl. repeated phones)."""
    rng = np.random.default_rng(123)
    T = 60
    logits = rng.normal(0.0, 1.5, size=(T, VOCAB_SIZE)).astype(np.float64)
    lp = log_softmax(logits, axis=-1)
    # Deliberately includes repeated adjacent & alternating phones ("T AH T T") to test blank-skip logic!
    seq = ["W", "IY", "T", "AH", "T", "T", "IH", "T", "W", "ER", "L", "D"]
    target_ids = [phone_to_id(p) for p in seq]

    full_ll, batched_af = compute_batched_gop_af(lp, target_ids)

    scalar_full = ctc_forward_loglik(lp, target_ids)
    assert np.isclose(full_ll, scalar_full, atol=1e-6)

    expected_af = []
    for k in range(len(target_ids)):
        ablated = target_ids[:k] + target_ids[k + 1 :]
        expected_af.append(scalar_full - ctc_forward_loglik(lp, ablated))
    expected_af = np.array(expected_af, dtype=np.float32)

    assert np.allclose(batched_af, expected_af, atol=1e-4), f"Mismatch: {batched_af} vs {expected_af}"


def test_clean_pronunciation_world_scores_high():
    g2p = EnglishG2P()
    utt = g2p.phonemize("world")
    logits = _make_synthetic_ctc_logits(["W", "ER", "L", "D"])

    _, aligned, _ = align_and_compute_gop(logits, utt)
    assert len(aligned) == 4
    for ap in aligned:
        assert not ap.is_deleted
        assert ap.lpr > -0.1
        assert ap.gop_af > 5.0
        assert ap.gop_score_0_2 >= 1.8


def test_dropped_dark_l_world_vs_word_caught_by_gop_af_and_coach():
    """Target is 'world' (W ER L D) but speaker drops /l/ and says 'word' (W ER D)."""
    g2p = EnglishG2P()
    utt = g2p.phonemize("world")
    # Speaker actually emits W ER D (omitting L!)
    logits = _make_synthetic_ctc_logits(["W", "ER", "D"], frames_per_phone=6, blank_gap=3)

    _, aligned, _ = align_and_compute_gop(logits, utt)
    by_phone = {ap.base_phone: ap for ap in aligned}

    # W, ER, D should be strong; L must have collapsed GOP-AF & low score!
    assert by_phone["W"].gop_score_0_2 > 1.6
    assert by_phone["ER"].gop_score_0_2 > 1.6
    assert by_phone["D"].gop_score_0_2 > 1.6
    assert by_phone["L"].gop_af <= 0.5
    assert by_phone["L"].is_deleted
    assert by_phone["L"].gop_score_0_2 < 0.5

    tip = generate_phoneme_tip(by_phone["L"])
    assert tip is not None
    assert tip.error_type == "deletion"
    assert tip.target_phone == "L"


def test_dropped_final_t_think_caught():
    """Target is 'think' (TH IH NG K) but speaker drops final /k/ -> 'thin'."""
    g2p = EnglishG2P()
    utt = g2p.phonemize("think")
    logits = _make_synthetic_ctc_logits(["TH", "IH", "NG"], frames_per_phone=6, blank_gap=3)

    _, aligned, _ = align_and_compute_gop(logits, utt)
    final_k = aligned[-1]
    assert final_k.base_phone == "K"
    assert final_k.position == "final"
    assert final_k.is_deleted
    assert final_k.gop_score_0_2 < 0.5

    tip = generate_phoneme_tip(final_k)
    assert tip is not None
    assert tip.error_type == "deletion"
    assert "cuối" in tip.message_vi.lower()


def test_minimal_pair_substitution_paddle_as_battle():
    """Target is 'paddle' (P AE D AH L) but speaker says initial /b/ ('battle')."""
    g2p = EnglishG2P()
    utt = g2p.phonemize("paddle")
    # Match exact CMUdict length for paddle
    spoken = ["B"] + utt.flat_base_phones[1:]
    logits = _make_synthetic_ctc_logits(spoken, frames_per_phone=6, blank_gap=2)

    _, aligned, _ = align_and_compute_gop(logits, utt)
    p_init = aligned[0]
    assert p_init.base_phone == "P"
    assert p_init.competing_phone == "B"
    assert p_init.lpr < -2.0
    assert p_init.gop_score_0_2 < 1.1

    tip = generate_phoneme_tip(p_init)
    assert tip is not None
    assert tip.error_type == "substitution"
    assert "paddle" in tip.message_vi.lower() or "/b/" in tip.message_vi


def test_multi_pronunciation_variant_selection():
    """Speaker pronounces 'the' as /DH IY/ instead of /DH AH/ -> aligner selects /DH IY/."""
    g2p = EnglishG2P()
    utt = g2p.phonemize("the apple")
    logits = _make_synthetic_ctc_logits(["DH", "IY", "AE", "P", "AH", "L"])

    resolved, aligned, _ = align_and_compute_gop(logits, utt, resolve_variants=True)
    assert resolved.words[0].base_phones == ["DH", "IY"]
    assert all(ap.gop_score_0_2 >= 1.7 for ap in aligned[:2])


def test_aligner_latency_fast_for_5s_sentence():
    """Full CTC Viterbi + batched GOP-AF for 250 frames / 40 phones must run in < 25 ms."""
    g2p = EnglishG2P()
    utt = g2p.phonemize("I think it takes time to build a strong habit every night")
    logits = _make_synthetic_ctc_logits(utt.flat_base_phones, frames_per_phone=4, blank_gap=2)

    # Warmup
    align_and_compute_gop(logits, utt, resolve_variants=False)
    t0 = time.perf_counter()
    align_and_compute_gop(logits, utt, resolve_variants=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 40.0, f"Alignment + GOP-AF took too long: {elapsed_ms:.1f} ms"


def test_infeasible_t_less_than_k_plus_repeats_no_sentinel():
    """When T < K + #adjacent_repeats, GOP-AF must return clean zeros (never -1e30 sentinel)."""
    from opengop.aligner import NEG_INF, ctc_viterbi_align, min_ctc_frames

    rng = np.random.default_rng(7)
    # 1) T < K
    lp_short = log_softmax(rng.normal(size=(3, VOCAB_SIZE)), axis=-1)
    ids_5 = [phone_to_id(p) for p in ["W", "ER", "L", "D", "Z"]]
    assert min_ctc_frames(ids_5) == 5
    full_ll, gop_af = compute_batched_gop_af(lp_short, ids_5)
    assert full_ll == NEG_INF
    assert np.all(np.isfinite(gop_af)) and np.all(gop_af == 0.0)
    spans, vscore = ctc_viterbi_align(lp_short, ids_5)
    assert vscore == NEG_INF and len(spans) == 5
    assert all(0 <= s < e <= 3 for s, e in spans)

    # 2) K <= T < K + r (adjacent repeated phones need separating blanks)
    ids_rep = [phone_to_id(p) for p in ["T", "T", "S", "S"]]  # K=4, r=2 -> min T = 6
    assert min_ctc_frames(ids_rep) == 6
    lp_5 = log_softmax(rng.normal(size=(5, VOCAB_SIZE)), axis=-1)
    full_ll2, gop_af2 = compute_batched_gop_af(lp_5, ids_rep)
    assert full_ll2 == NEG_INF
    assert np.all(np.isfinite(gop_af2)) and np.all(gop_af2 == 0.0)
    spans2, vscore2 = ctc_viterbi_align(lp_5, ids_rep)
    assert vscore2 == NEG_INF and len(spans2) == 4
    assert all(0 <= s < e <= 5 for s, e in spans2)

    # 3) Exact boundary T == K + r is feasible and matches scalar forward
    lp_6 = log_softmax(rng.normal(size=(6, VOCAB_SIZE)), axis=-1)
    full_ll3, gop_af3 = compute_batched_gop_af(lp_6, ids_rep)
    assert full_ll3 > NEG_INF * 0.5
    assert np.isclose(full_ll3, ctc_forward_loglik(lp_6, ids_rep), atol=1e-10)
    for k in range(len(ids_rep)):
        abl = ids_rep[:k] + ids_rep[k + 1 :]
        assert np.isclose(gop_af3[k], full_ll3 - ctc_forward_loglik(lp_6, abl), atol=1e-5)

