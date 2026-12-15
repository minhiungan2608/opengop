"""Kaldi-free CTC Viterbi Forced Alignment and Segmentation-Free GOP (GOP-AF).

Implements modern end-to-end CTC pronunciation scoring in pure NumPy (< 5 ms/sentence):
1. Viterbi CTC Forced Alignment -> exact 20 ms frame spans [start, end) per phoneme & word.
2. Multi-pronunciation variant selection -> selects each word's valid CMUdict variant with
   highest CTC likelihood so speakers are never penalized for valid US/UK or weak/strong forms.
3. Exact vectorized CTC Forward Log-Likelihood & Deletion GOP (GOP-AF)
   inspired by Cao et al. (Interspeech 2024 / IEEE TASLP 2026):
       GOP-AF_del(k) = log P_CTC(Y | X) - log P_CTC(Y \\ {k} | X)
   Surgically detects dropped final consonants (/t, d, s, z, k, l/) and omitted syllables.
4. Classic frame-level CTC-GOP features (LPR, LPM, competing phone q*, blank ratio,
   39-dim phone posterior vector) suitable both for immediate zero-shot scoring and as
   input features to the Mini-GOPT multi-granularity Transformer head.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from opengop.audio import HUBERT_FRAME_MS
from opengop.g2p import UtterancePhones, WordPronunciation
from opengop.phonemes import (
    ARPABET_39,
    BLANK_ID,
    FIRST_PHONE_ID,
    SIL_ID,
    VOCAB_SIZE,
    arpa_to_ipa,
    normalize_phone,
    phone_to_id,
    strip_stress,
)

NEG_INF = -1e30


@dataclass
class AlignedPhoneme:
    """Aligned phoneme span and rich CTC-GOP diagnostic vector."""

    index: int
    word_index: int
    word_text: str
    position: str                # "initial" | "medial" | "final" | "single"
    canonical_phone: str         # stressed ARPAbet, e.g. "IY1" or "T"
    base_phone: str              # stress-stripped ARPAbet, e.g. "IY" or "T"
    ipa: str                     # e.g. "iː" or "t"
    stress: int                  # -1 (consonant), 0, 1, 2
    phone_id: int                # CTC vocab id (3..41)
    start_frame: int
    end_frame: int               # exclusive
    start_ms: float
    end_ms: float
    # Core CTC-GOP features
    lpr: float                   # log P(p_k) - max_q log P(q)  (<= 0; 0 is best)
    lpm: float                   # log P(p_k) - max_{q!=p_k} log P(q)
    gop_af: float                # log P_CTC(Y|X) - log P_CTC(Y\k|X) (>0 pronounced, <=0 deleted)
    canonical_prob: float        # peak/active prob of canonical phone in [0, 1]
    blank_ratio: float           # fraction of blank-dominated frames in span
    competing_phone: str         # strongest non-canonical ARPAbet phone (or "<del>")
    competing_prob: float        # probability of competing_phone
    is_deleted: bool             # True if strong deletion signal
    posterior_39: np.ndarray = field(repr=False)  # shape (39,) mean log-posterior over ARPABET_39
    gop_score_0_2: float = 2.0   # calibrated zero-shot score in [0, 2]

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax in float64/float32."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _logaddexp2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logaddexp(a, b)


def _logaddexp3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.logaddexp(np.logaddexp(a, b), c)


def ctc_forward_loglik(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    blank_id: int = BLANK_ID,
) -> float:
    """Compute exact CTC log-likelihood log P_CTC(target_ids | X) in pure NumPy.

    Args:
        log_probs: (T, V) log-probabilities (after log_softmax).
        target_ids: sequence of K non-blank label IDs.
        blank_id: CTC blank token ID (default 0).
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    K = len(target_ids)
    if T == 0:
        return NEG_INF
    if K == 0:
        return float(np.sum(lp[:, blank_id]))

    L = 2 * K + 1
    S = np.full(L, blank_id, dtype=np.int64)
    S[1::2] = np.asarray(target_ids, dtype=np.int64)

    # Skip-blank mask: allowed from s-2 -> s when S[s] != blank and S[s] != S[s-2]
    can_skip = np.zeros(L, dtype=bool)
    if L >= 4:
        can_skip[3::2] = S[3::2] != S[1:-2:2]

    alpha = np.full(L, NEG_INF, dtype=np.float64)
    alpha[0] = lp[0, S[0]]
    if L > 1:
        alpha[1] = lp[0, S[1]]

    for t in range(1, T):
        emit = lp[t, S]
        prev_stay = alpha
        prev_step = np.empty(L, dtype=np.float64)
        prev_step[0] = NEG_INF
        prev_step[1:] = alpha[:-1]

        merged = _logaddexp2(prev_stay, prev_step)
        if np.any(can_skip):
            prev_skip = np.full(L, NEG_INF, dtype=np.float64)
            prev_skip[2:] = alpha[:-2]
            merged = np.where(can_skip, _logaddexp2(merged, prev_skip), merged)
        alpha = merged + emit

    if L == 1:
        return float(alpha[0])
    return float(np.logaddexp(alpha[L - 1], alpha[L - 2]))


def min_ctc_frames(target_ids: Sequence[int]) -> int:
    """Minimum number of acoustic frames T >= K + r required for a valid CTC path.

    Here K = len(target_ids) and r is the number of adjacent repeated target labels
    (target_ids[i] == target_ids[i + 1]), each of which requires at least one separating
    CTC blank frame.
    """
    K = len(target_ids)
    if K == 0:
        return 0
    repeats = sum(1 for i in range(K - 1) if target_ids[i] == target_ids[i + 1])
    return K + repeats


def _logsumexp_1d(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if m <= NEG_INF * 0.5:
        return NEG_INF
    return m + float(np.log(np.sum(np.exp(arr - m))))


def compute_batched_gop_af(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    blank_id: int = BLANK_ID,
) -> tuple[float, np.ndarray]:
    """Compute exact CTC log-likelihood and Deletion GOP (GOP-AF) in O(T * L) time.

    Uses an exact Prefix-Suffix Forward-Backward factorization over the monotonic CTC DAG:
        GOP-AF[k] = log P_CTC(Y | X) - log P_CTC(Y \\ {k} | X)

    Feasibility condition: requires T >= K + r (see `min_ctc_frames`), where r is the
    number of adjacent repeated phonemes. When T < K + r no valid CTC path exists for Y;
    returns (NEG_INF, zeros(K)) so sentinel -1e30 values never corrupt downstream features.

    Returns:
        (full_loglik, gop_af) where gop_af has shape (K,).
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    K = len(target_ids)
    min_frames = min_ctc_frames(target_ids)
    if K == 0 or T == 0 or min_frames > T:
        return NEG_INF, np.zeros(K, dtype=np.float32)

    if K == 1:
        full_ll = ctc_forward_loglik(lp, target_ids, blank_id=blank_id)
        del_ll = float(np.sum(lp[:, blank_id]))
        if full_ll <= NEG_INF * 0.5 or del_ll <= NEG_INF * 0.5:
            return NEG_INF, np.zeros(1, dtype=np.float32)
        return full_ll, np.array([full_ll - del_ll], dtype=np.float32)

    L = 2 * K + 1
    S = np.full(L, blank_id, dtype=np.int64)
    S[1::2] = np.asarray(target_ids, dtype=np.int64)

    # Forward skip mask: s-2 -> s allowed when S[s] != blank and S[s] != S[s-2]
    can_skip_in = np.zeros(L, dtype=bool)
    if L >= 4:
        can_skip_in[3::2] = S[3::2] != S[1:-2:2]

    # Backward skip mask: s -> s+2 allowed when S[s] != blank and S[s] != S[s+2]
    can_skip_out = np.zeros(L, dtype=bool)
    if L >= 4:
        can_skip_out[1:-2:2] = S[1:-2:2] != S[3::2]

    # 1. Single O(T * L) Forward pass (inclusive of emission at t)
    alpha = np.full((T, L), NEG_INF, dtype=np.float64)
    alpha[0, 0] = lp[0, S[0]]
    alpha[0, 1] = lp[0, S[1]]

    prev_step = np.full(L, NEG_INF, dtype=np.float64)
    prev_skip = np.full(L, NEG_INF, dtype=np.float64)
    for t in range(1, T):
        a_prev = alpha[t - 1]
        prev_step[1:] = a_prev[:-1]
        merged = np.logaddexp(a_prev, prev_step)
        if L >= 4:
            prev_skip[2:] = a_prev[:-2]
            merged = np.where(can_skip_in, np.logaddexp(merged, prev_skip), merged)
        alpha[t] = merged + lp[t, S]

    full_ll = float(np.logaddexp(alpha[T - 1, L - 1], alpha[T - 1, L - 2]))
    if full_ll <= NEG_INF * 0.5:
        return NEG_INF, np.zeros(K, dtype=np.float32)

    # 2. Single O(T * L) Backward pass (inclusive of emission at t)
    beta = np.full((T, L), NEG_INF, dtype=np.float64)
    beta[T - 1, L - 1] = lp[T - 1, S[L - 1]]
    beta[T - 1, L - 2] = lp[T - 1, S[L - 2]]

    next_step = np.full(L, NEG_INF, dtype=np.float64)
    next_skip = np.full(L, NEG_INF, dtype=np.float64)
    for t in range(T - 2, -1, -1):
        b_next = beta[t + 1]
        next_step[:-1] = b_next[1:]
        merged = np.logaddexp(b_next, next_step)
        if L >= 4:
            next_skip[:-2] = b_next[2:]
            merged = np.where(can_skip_out, np.logaddexp(merged, next_skip), merged)
        beta[t] = merged + lp[t, S]

    # 3. Exact Prefix-Suffix stitching for all K single-phone deletions in O(T * K)
    del_lls = np.empty(K, dtype=np.float64)

    # k = 0: delete p_0 -> first entry into p_1 (state 3) at t = 0 or after all-blanks alpha[t-1, 0]
    terms_0 = np.empty(T, dtype=np.float64)
    terms_0[0] = beta[0, 3]
    if T > 1:
        terms_0[1:] = alpha[:-1, 0] + beta[1:, 3]
    del_lls[0] = _logsumexp_1d(terms_0)

    # 0 < k < K - 1: stitch prefix (blank 2k, or p_{k-1} at 2k-1 if p_{k-1} != p_{k+1}) into p_{k+1} (2k+3)
    for k in range(1, K - 1):
        if T <= 1:
            del_lls[k] = NEG_INF
            continue
        if target_ids[k - 1] != target_ids[k + 1]:
            pre = np.logaddexp(alpha[:-1, 2 * k], alpha[:-1, 2 * k - 1])
        else:
            pre = alpha[:-1, 2 * k]
        del_lls[k] = _logsumexp_1d(pre + beta[1:, 2 * k + 3])

    # k = K - 1: delete last phone p_{K-1} -> terminal states are p_{K-2} (2K-3) or blank (2K-2)
    del_lls[K - 1] = float(np.logaddexp(alpha[T - 1, 2 * K - 3], alpha[T - 1, 2 * K - 2]))

    invalid = del_lls <= NEG_INF * 0.5
    gop_af = np.where(invalid, 0.0, full_ll - del_lls).astype(np.float32)
    return full_ll, gop_af


def ctc_viterbi_align(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    blank_id: int = BLANK_ID,
) -> tuple[list[tuple[int, int]], float]:
    """Viterbi CTC forced alignment returning half-open frame spans [(start, end), ...].

    Guaranteed to return exactly len(target_ids) monotonically ordered spans when T >= K + r
    (and gracefully handles infeasible edge cases where T < K + r by interpolating spans).
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    K = len(target_ids)
    if K == 0:
        return [], 0.0
    if T == 0:
        return [(0, 0)] * K, NEG_INF

    # Edge case: audio too short to satisfy CTC feasibility T >= K + #adjacent_repeats
    min_frames = min_ctc_frames(target_ids)
    if min_frames > T:
        edges = np.linspace(0, T, K + 1).astype(int)
        spans = [(int(edges[i]), min(T, max(int(edges[i]) + 1, int(edges[i + 1])))) for i in range(K)]
        return spans, NEG_INF

    L = 2 * K + 1
    S = np.full(L, blank_id, dtype=np.int64)
    S[1::2] = np.asarray(target_ids, dtype=np.int64)

    can_skip = np.zeros(L, dtype=bool)
    if L >= 4:
        can_skip[3::2] = S[3::2] != S[1:-2:2]

    dp = np.full((T, L), NEG_INF, dtype=np.float64)
    bp = np.zeros((T, L), dtype=np.int8)  # 0: stay(s), 1: step(s-1), 2: skip(s-2)

    dp[0, 0] = lp[0, S[0]]
    dp[0, 1] = lp[0, S[1]]

    for t in range(1, T):
        emit = lp[t, S]
        # Candidate 0: stay at s
        best_val = dp[t - 1].copy()
        best_src = np.zeros(L, dtype=np.int8)

        # Candidate 1: step from s - 1
        step_val = np.full(L, NEG_INF, dtype=np.float64)
        step_val[1:] = dp[t - 1, :-1]
        better = step_val > best_val
        best_val = np.where(better, step_val, best_val)
        best_src = np.where(better, 1, best_src)

        # Candidate 2: skip blank from s - 2 (distinct consecutive phones)
        if L >= 4:
            skip_val = np.full(L, NEG_INF, dtype=np.float64)
            skip_val[2:] = dp[t - 1, :-2]
            better2 = can_skip & (skip_val > best_val)
            best_val = np.where(better2, skip_val, best_val)
            best_src = np.where(better2, 2, best_src)

        dp[t] = best_val + emit
        bp[t] = best_src

    # Backtrack from best valid terminal state (L-1 blank or L-2 last phone)
    if dp[T - 1, L - 1] >= dp[T - 1, L - 2]:
        state = L - 1
        best_score = float(dp[T - 1, L - 1])
    else:
        state = L - 2
        best_score = float(dp[T - 1, L - 2])

    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = state
        src = int(bp[t, state])
        if t > 0:
            state = max(0, state - src)

    # Extract each odd state s = 2*k + 1 frame span
    spans: list[tuple[int, int]] = []
    for k in range(K):
        odd_state = 2 * k + 1
        frames = np.where(path == odd_state)[0]
        if frames.size > 0:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
        else:
            # Should not happen for T >= K, fallback safely to previous end
            prev_end = spans[-1][1] if spans else 0
            spans.append((min(prev_end, T - 1), min(prev_end + 1, T)))
    return spans, best_score


def select_best_pronunciations(
    log_probs: np.ndarray,
    utterance: UtterancePhones,
    blank_id: int = BLANK_ID,
) -> UtterancePhones:
    """Resolve multi-pronunciation CMUdict words by greedy coordinate CTC-likelihood search.

    For words with multiple valid pronunciations (e.g. 'the', 'read', 'often'),
    tests each variant in context using exact CTC forward log-likelihood and keeps
    the best match so learners are never unfairly penalized for valid variants.
    """
    words = list(utterance.words)
    ambiguous = [i for i, w in enumerate(words) if len(w.variants) > 1]
    if not ambiguous:
        return utterance

    def _flat_ids(ws: list[WordPronunciation]) -> list[int]:
        return [pid for w in ws for pid in w.phone_ids]

    best_ll = ctc_forward_loglik(log_probs, _flat_ids(words), blank_id=blank_id)
    for wi in ambiguous:
        w = words[wi]
        best_v = w.chosen_index
        for vi in range(len(w.variants)):
            if vi == w.chosen_index:
                continue
            cand = list(words)
            cand[wi] = w.with_variant(vi)
            ll = ctc_forward_loglik(log_probs, _flat_ids(cand), blank_id=blank_id)
            if ll > best_ll + 1e-4:
                best_ll = ll
                best_v = vi
        words[wi] = w.with_variant(best_v)

    return UtterancePhones(text=utterance.text, words=words)


def _zero_shot_gop_to_0_2(lpr: float, lpm: float, gop_af: float, is_deleted: bool) -> float:
    """Calibrate raw CTC-GOP features into speechocean762's [0.0, 2.0] accuracy scale.

    Used directly after Stage 1 (zero-shot) or as a clean baseline before Mini-GOPT.
    """
    if is_deleted:
        return float(np.clip(0.35 * np.exp(min(gop_af, 0.0)), 0.0, 0.45))

    # LPR is in (-inf, 0]; 0 means canonical phone won at peak, -2 means ~13% of winner
    s_lpr = float(np.exp(0.45 * min(lpr, 0.0)))
    # LPM > 0 means canonical beat every competitor; sigmoid maps [-3, +3] -> [0, 1]
    s_lpm = float(1.0 / (1.0 + np.exp(-0.9 * (lpm + 0.5))))
    # GOP-AF > 0 means deleting this phone hurts CTC likelihood
    s_af = float(1.0 / (1.0 + np.exp(-0.65 * (gop_af - 0.5))))

    combined = 0.40 * s_lpr + 0.30 * s_lpm + 0.30 * s_af
    return float(np.clip(2.0 * combined, 0.0, 2.0))


def align_and_compute_gop(
    ctc_logits: np.ndarray,
    utterance: UtterancePhones,
    frame_ms: float = HUBERT_FRAME_MS,
    resolve_variants: bool = True,
    blank_id: int = BLANK_ID,
) -> tuple[UtterancePhones, list[AlignedPhoneme], float]:
    """Run full Kaldi-free CTC alignment + GOP-AF + frame-level diagnostics.

    Args:
        ctc_logits: (T, V) raw logits or log-probs from the CTC acoustic encoder.
        utterance: phonemized target UtterancePhones from EnglishG2P.
        frame_ms: frame stride in milliseconds (20.0 ms for HuBERT / DistilHuBERT).
        resolve_variants: whether to pick best CMUdict pronunciation variant.

    Returns:
        (resolved_utterance, aligned_phonemes, full_ctc_loglik)
    """
    lp = log_softmax(ctc_logits, axis=-1)
    T, V = lp.shape
    if V != VOCAB_SIZE:
        raise ValueError(f"Expected CTC vocab size {VOCAB_SIZE}, got {V}")

    resolved = select_best_pronunciations(lp, utterance, blank_id=blank_id) if resolve_variants else utterance
    target_ids = resolved.flat_phone_ids
    if not target_ids:
        return resolved, [], 0.0

    spans, _ = ctc_viterbi_align(lp, target_ids, blank_id=blank_id)
    full_ll, gop_af_arr = compute_batched_gop_af(lp, target_ids, blank_id=blank_id)

    probs = np.exp(lp)
    phone_pr = probs[:, FIRST_PHONE_ID:]

    aligned: list[AlignedPhoneme] = []
    p_idx = 0
    for wi, word in enumerate(resolved.words):
        n_w = len(word.phones)
        for local_i, raw_phone in enumerate(word.phones):
            if n_w == 1:
                pos = "single"
            elif local_i == 0:
                pos = "initial"
            elif local_i == n_w - 1:
                pos = "final"
            else:
                pos = "medial"

            s_f, e_f = spans[p_idx]
            # Expand 1-frame CTC spikes to +/-1 frame context while staying in [0, T)
            ctx_s = max(0, s_f - 1) if (e_f - s_f) <= 1 else s_f
            ctx_e = min(T, e_f + 1) if (e_f - s_f) <= 1 else e_f
            ctx_phone_pr = phone_pr[ctx_s:ctx_e]

            pid = phone_to_id(raw_phone)
            p39_idx = max(0, pid - FIRST_PHONE_ID)

            # Peak-aware non-blank pooling handles CTC peakiness without punishing crisp stops
            non_blank_mass = 1.0 - probs[ctx_s:ctx_e, blank_id] - probs[ctx_s:ctx_e, SIL_ID]
            weights = np.clip(non_blank_mass, 1e-4, 1.0)
            weights = weights / np.sum(weights)

            mean_phone_pr = np.sum(ctx_phone_pr * weights[:, None], axis=0)
            mean_phone_lp = np.log(np.clip(mean_phone_pr, 1e-9, 1.0))

            # Best frame probability for canonical phone inside span
            canon_logp = float(np.max(lp[s_f:e_f, pid])) if e_f > s_f else NEG_INF
            canon_prob = float(np.exp(canon_logp))
            max_any_phone_lp = float(np.max(mean_phone_lp))
            lpr = float(mean_phone_lp[p39_idx] - max_any_phone_lp)

            comp_lp = mean_phone_lp.copy()
            comp_lp[p39_idx] = NEG_INF
            best_comp_idx = int(np.argmax(comp_lp))
            lpm = float(mean_phone_lp[p39_idx] - comp_lp[best_comp_idx])

            blank_ratio = float(np.mean(probs[s_f:e_f, blank_id] > 0.7)) if e_f > s_f else 1.0
            gop_af_val = float(gop_af_arr[p_idx])

            # Deletion criterion: removing the phoneme does NOT hurt CTC likelihood AND
            # canonical probability never rises above low floor
            is_deleted = bool((gop_af_val <= 0.15 and canon_prob < 0.25) or (gop_af_val < -0.5 and canon_prob < 0.45))

            if is_deleted:
                comp_phone = "<del>"
                comp_prob = 1.0 - canon_prob
            else:
                comp_phone = ARPABET_39[best_comp_idx]
                comp_prob = float(mean_phone_pr[best_comp_idx])

            _base, st = strip_stress(raw_phone)
            score_0_2 = _zero_shot_gop_to_0_2(lpr, lpm, gop_af_val, is_deleted)

            aligned.append(
                AlignedPhoneme(
                    index=p_idx,
                    word_index=wi,
                    word_text=word.text,
                    position=pos,
                    canonical_phone=raw_phone,
                    base_phone=normalize_phone(raw_phone),
                    ipa=arpa_to_ipa(raw_phone),
                    stress=st,
                    phone_id=pid,
                    start_frame=s_f,
                    end_frame=e_f,
                    start_ms=round(s_f * frame_ms, 1),
                    end_ms=round(e_f * frame_ms, 1),
                    lpr=round(lpr, 4),
                    lpm=round(lpm, 4),
                    gop_af=round(gop_af_val, 4),
                    canonical_prob=round(canon_prob, 4),
                    blank_ratio=round(blank_ratio, 4),
                    competing_phone=comp_phone,
                    competing_prob=round(comp_prob, 4),
                    is_deleted=is_deleted,
                    posterior_39=mean_phone_lp.astype(np.float32),
                    gop_score_0_2=round(score_0_2, 4),
                )
            )
            p_idx += 1

    return resolved, aligned, full_ll
