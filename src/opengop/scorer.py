"""Zero-PyTorch ONNX Runtime INT8 Pronunciation Scorer (Tier 1 + Tier 2).

Supports three seamless operating modes with one unified API:
1. Full Scripted Mode (Encoder ONNX INT8 + Mini-GOPT ONNX + Tier 1 Head):
   Multi-granularity Phoneme + Word (+ Stress) + Utterance 4-axis scoring + L2 Coach.
2. Stage-1 Zero-Shot Mode (CTC Encoder ONNX INT8 only):
   Kaldi-free CTC Viterbi + GOP-AF calibrated phoneme/word scoring + L2 Coach.
3. Unscripted / Spontaneous Mode (text=None, e.g., long-form spontaneous speech up to 480s):
   Chunked Tier 1 Audio-Only 4-axis Accuracy / Fluency / Prosody / Total assessment.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from opengop.aligner import AlignedPhoneme, align_and_compute_gop
from opengop.audio import (
    HUBERT_FRAME_MS,
    chunk_audio,
    extract_frame_prosody,
    load_audio_16k,
    standardize_for_ssl,
)
from opengop.coach import CoachingTip, generate_phoneme_tip, generate_stress_tip
from opengop.g2p import EnglishG2P, UtterancePhones
from opengop.phonemes import VOWELS

# Fixed 52-dim per-phoneme feature vector contract shared by training & ONNX inference
PHONE_FEATURE_DIM: int = 52
_POS_MAP: dict[str, int] = {"initial": 0, "medial": 1, "final": 2, "single": 3}


def _score_to_status(score_100: float) -> str:
    """Traffic-light threshold for learner UI: green >= 80, yellow 55..79, red < 55."""
    if score_100 >= 80.0:
        return "good"
    if score_100 >= 55.0:
        return "fair"
    return "poor"


@dataclass
class PhonemeResult:
    """Public phoneme-level assessment result."""

    phone: str                 # stressed ARPAbet, e.g. "IY1"
    base_phone: str            # stress-stripped ARPAbet, e.g. "IY"
    ipa: str                   # IPA display, e.g. "iː"
    position: str              # "initial" | "medial" | "final" | "single"
    start_ms: float
    end_ms: float
    score_0_2: float           # speechocean762 scale [0, 2]
    score_100: float           # learner-friendly [0, 100]
    status: str                # "good" | "fair" | "poor"
    is_deleted: bool
    competing_phone: str       # strongest non-canonical ARPAbet or "<del>"
    lpr: float
    gop_af: float


@dataclass
class WordResult:
    """Public word-level assessment result with IPA, stress, timestamps, and tips."""

    text: str
    ipa: str
    start_ms: float
    end_ms: float
    score_0_10: float          # speechocean762 word scale [0, 10]
    score_100: float           # [0, 100]
    status: str                # "good" | "fair" | "poor"
    stress_ok: bool
    stress_score: float        # [0, 10] (10 = correct/mono-syllable, 5 = misplaced)
    phonemes: list[PhonemeResult] = field(default_factory=list)
    tips: list[CoachingTip] = field(default_factory=list)


@dataclass
class UtteranceScores:
    """Utterance-level multi-aspect scores (speechocean762 0–10 + 0–100)."""

    accuracy: float
    fluency: float
    prosody: float
    total: float
    completeness: float


@dataclass
class AssessmentResult:
    """Complete structured output from OpenGOP assessment."""

    text: str | None
    mode: str                                  # "scripted_full" | "scripted_zeroshot" | "unscripted"
    model_name: str
    duration_sec: float
    latency_ms: float
    utterance: UtteranceScores
    words: list[WordResult] = field(default_factory=list)
    tips: list[CoachingTip] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit in pure NumPy (matches PyTorch nn.GELU)."""
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))))


_TIER1_ARRAY_KEYS = (
    "mean",
    "std",
    "fc1_weight",
    "fc1_bias",
    "ln1_weight",
    "ln1_bias",
    "fc2_weight",
    "fc2_bias",
)


def _compile_tier1_head(head_cfg: dict[str, Any]) -> dict[str, Any]:
    """Pre-convert nested JSON weight lists into contiguous float32 arrays once at load time."""
    if head_cfg.get("_compiled"):
        return head_cfg
    raw_folds = head_cfg.get("folds") or [head_cfg]
    compiled_folds: list[dict[str, Any]] = []
    for fold in raw_folds:
        cf = dict(fold)
        for key in _TIER1_ARRAY_KEYS:
            if key in cf:
                cf[key] = np.ascontiguousarray(cf[key], dtype=np.float32)
        if "std" in cf:
            cf["_std_safe"] = np.maximum(cf["std"], np.float32(1e-6)).astype(np.float32, copy=False)
        compiled_folds.append(cf)
    return {
        "clamp_range": head_cfg.get("clamp_range", [0.0, 10.0]),
        "folds": compiled_folds,
        "_compiled": True,
    }


def predict_tier1_numpy_head(head_cfg: dict[str, Any], pooled_feat: np.ndarray) -> np.ndarray:
    """Run pure-NumPy Tier 1 MLP ensemble (5-fold speaker-disjoint average).

    Expects `pooled_feat` of shape (D_in,) — Attentive Statistics Pooling vector
    (mean + std over active frames = 2*D, or simple mean = D).
    """
    folds = head_cfg.get("folds") or [head_cfg]
    preds = []
    clamp_lo, clamp_hi = head_cfg.get("clamp_range", [0.0, 10.0])
    x_base = np.asarray(pooled_feat, dtype=np.float32)

    for fold in folds:
        mu = fold["mean"] if isinstance(fold["mean"], np.ndarray) else np.asarray(fold["mean"], dtype=np.float32)
        if "_std_safe" in fold:
            x = (x_base - mu) / fold["_std_safe"]
        else:
            sd = fold["std"] if isinstance(fold["std"], np.ndarray) else np.asarray(fold["std"], dtype=np.float32)
            x = (x_base - mu) / np.maximum(sd, np.float32(1e-6))

        w1 = fold["fc1_weight"] if isinstance(fold["fc1_weight"], np.ndarray) else np.asarray(fold["fc1_weight"], dtype=np.float32)
        b1 = fold["fc1_bias"] if isinstance(fold["fc1_bias"], np.ndarray) else np.asarray(fold["fc1_bias"], dtype=np.float32)
        h = x @ w1.T + b1

        if "ln1_weight" in fold:
            ln_w = fold["ln1_weight"] if isinstance(fold["ln1_weight"], np.ndarray) else np.asarray(fold["ln1_weight"], dtype=np.float32)
            ln_b = fold["ln1_bias"] if isinstance(fold["ln1_bias"], np.ndarray) else np.asarray(fold["ln1_bias"], dtype=np.float32)
            h = _layer_norm(h, ln_w, ln_b)
        h = _gelu(h)

        w2 = fold["fc2_weight"] if isinstance(fold["fc2_weight"], np.ndarray) else np.asarray(fold["fc2_weight"], dtype=np.float32)
        b2 = fold["fc2_bias"] if isinstance(fold["fc2_bias"], np.ndarray) else np.asarray(fold["fc2_bias"], dtype=np.float32)
        y = h @ w2.T + b2
        preds.append(np.clip(y, clamp_lo, clamp_hi))

    return np.mean(np.stack(preds, axis=0), axis=0).astype(np.float32)


def build_phone_feature_matrix(
    aligned: Sequence[AlignedPhoneme],
    superb_frames: np.ndarray,
    prosody: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, float]]:
    """Build exact 52-dim phoneme features, span-pooled embeddings, and acoustic stress cues.

    Shared verbatim between training feature extraction and ONNX inference to ensure
    0% train-serve skew.

    Returns:
        phone_features: (K, 52) float32
        phone_embeddings: (K, D) float32
        phone_ids: (K,) int64
        word_prosodic_stress_margin: dict[word_index -> prominence margin in standardized units]
    """
    K = len(aligned)
    T, D = superb_frames.shape
    energy_db = prosody["energy_db"]
    f0_hz = prosody["f0_hz"]
    voiced = prosody["voiced"]
    T_p = len(energy_db)

    feats = np.zeros((K, PHONE_FEATURE_DIM), dtype=np.float32)
    embs = np.zeros((K, D), dtype=np.float32)
    pids = np.zeros((K,), dtype=np.int64)

    # Compute per-word baseline energy & voiced F0 for relative stress prominence
    word_groups: dict[int, list[int]] = {}
    for k, ap in enumerate(aligned):
        word_groups.setdefault(ap.word_index, []).append(k)

    word_energy_mean: dict[int, float] = {}
    word_f0_mean: dict[int, float] = {}
    for wi, idxs in word_groups.items():
        s0 = max(0, min(T_p - 1, aligned[idxs[0]].start_frame))
        e0 = max(s0 + 1, min(T_p, aligned[idxs[-1]].end_frame))
        word_energy_mean[wi] = float(np.mean(energy_db[s0:e0]))
        vf = f0_hz[s0:e0][voiced[s0:e0] > 0.5]
        word_f0_mean[wi] = float(np.median(vf)) if vf.size > 0 else 0.0

    # Per-phone energy/F0/duration for multi-syllable stress analysis
    phone_prominence: dict[int, float] = {}
    for k, ap in enumerate(aligned):
        s_f = max(0, min(T - 1, ap.start_frame))
        e_f = max(s_f + 1, min(T, ap.end_frame))
        embs[k] = np.mean(superb_frames[s_f:e_f], axis=0)
        pids[k] = ap.phone_id

        sp = max(0, min(T_p - 1, ap.start_frame))
        ep = max(sp + 1, min(T_p, ap.end_frame))
        p_e = float(np.mean(energy_db[sp:ep]))
        rel_e = p_e - word_energy_mean[ap.word_index]

        vf = f0_hz[sp:ep][voiced[sp:ep] > 0.5]
        w_f0 = word_f0_mean[ap.word_index]
        if vf.size > 0 and w_f0 > 1.0:
            rel_f0_st = 12.0 * math.log2(max(float(np.median(vf)), 1.0) / w_f0)
        else:
            rel_f0_st = 0.0

        # Composite syllable prominence: loudness + pitch + duration
        phone_prominence[k] = 0.45 * (rel_e / 5.0) + 0.30 * (rel_f0_st / 3.0) + 0.25 * math.log1p(ap.duration_ms / 80.0)

        pos_oh = np.zeros(4, dtype=np.float32)
        pos_oh[_POS_MAP.get(ap.position, 1)] = 1.0

        feats[k, 0:39] = ap.posterior_39
        feats[k, 39] = np.clip(ap.lpr, -15.0, 0.0)
        feats[k, 40] = np.clip(ap.lpm, -15.0, 15.0)
        feats[k, 41] = np.clip(ap.gop_af, -15.0, 15.0)
        feats[k, 42] = ap.canonical_prob
        feats[k, 43] = ap.blank_ratio
        feats[k, 44] = math.log1p(ap.duration_ms / 100.0)
        feats[k, 45:49] = pos_oh
        feats[k, 49] = float(np.clip(rel_e / 10.0, -3.0, 3.0))
        feats[k, 50] = float(np.clip(rel_f0_st / 6.0, -3.0, 3.0))
        feats[k, 51] = 1.0 if ap.stress == 1 else (0.5 if ap.stress == 2 else 0.0)

    # Word-level prosodic stress contrast: primary-stressed vowel vs strongest unstressed vowel
    word_stress_margin: dict[int, float] = {}
    for wi, idxs in word_groups.items():
        primary = [k for k in idxs if aligned[k].base_phone in VOWELS and aligned[k].stress == 1]
        other_v = [k for k in idxs if aligned[k].base_phone in VOWELS and aligned[k].stress != 1]
        if primary and other_v:
            p_prom = max(phone_prominence[k] for k in primary)
            o_prom = max(phone_prominence[k] for k in other_v)
            word_stress_margin[wi] = float(p_prom - o_prom)
        else:
            word_stress_margin[wi] = 1.0  # mono-syllable -> stress trivially OK

    return feats, embs, pids, word_stress_margin


def extract_active_chunk_stats(
    frames: np.ndarray,
    prosody: dict[str, np.ndarray],
    energy_threshold_db: float = -45.0,
) -> dict[str, Any]:
    """Compute exact float64 sufficient statistics (count, mean, M2) for one chunk.

    Returns both active-speech stats (`energy_db > energy_threshold_db`) and all-frame
    fallback stats so multiple chunks can be merged identically to global pooling via
    Chan's parallel variance algorithm without train-serve skew or catastrophic cancellation.
    """
    T, D = frames.shape
    e = prosody["energy_db"][:T]
    if len(e) < T:
        e = np.pad(e, (0, T - len(e)), constant_values=-60.0)
    mask = e > energy_threshold_db
    n_active = int(np.sum(mask))

    all_f64 = np.asarray(frames, dtype=np.float64)
    if T > 0:
        mean_all = np.mean(all_f64, axis=0)
        diff_all = all_f64 - mean_all
        m2_all = np.sum(diff_all * diff_all, axis=0)
    else:
        mean_all = np.zeros(D, dtype=np.float64)
        m2_all = np.zeros(D, dtype=np.float64)

    if n_active > 0:
        act_f64 = all_f64[mask]
        mean_act = np.mean(act_f64, axis=0)
        diff_act = act_f64 - mean_act
        m2_act = np.sum(diff_act * diff_act, axis=0)
    else:
        mean_act = np.zeros(D, dtype=np.float64)
        m2_act = np.zeros(D, dtype=np.float64)

    return {
        "n_active": n_active,
        "mean_active": mean_act,
        "m2_active": m2_act,
        "n_all": int(T),
        "mean_all": mean_all,
        "m2_all": m2_all,
    }


def _merge_sufficient_stats(
    items: Sequence[tuple[int, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, int]:
    """Merge (count, mean, M2) tuples via Chan's parallel variance formula in float64."""
    n_tot = 0
    mu_tot: np.ndarray | None = None
    m2_tot: np.ndarray | None = None

    for n_c, mu_c, m2_c in items:
        if n_c <= 0:
            continue
        if mu_tot is None or m2_tot is None or n_tot == 0:
            n_tot = int(n_c)
            mu_tot = np.asarray(mu_c, dtype=np.float64).copy()
            m2_tot = np.asarray(m2_c, dtype=np.float64).copy()
        else:
            n_new = n_tot + int(n_c)
            delta = np.asarray(mu_c, dtype=np.float64) - mu_tot
            mu_tot = mu_tot + delta * (float(n_c) / float(n_new))
            m2_tot = m2_tot + np.asarray(m2_c, dtype=np.float64) + (delta * delta) * (
                float(n_tot) * float(n_c) / float(n_new)
            )
            n_tot = n_new

    if mu_tot is None or m2_tot is None or n_tot <= 0:
        raise ValueError("Cannot pool empty sufficient statistics.")

    sd_tot = np.sqrt(np.maximum(m2_tot / float(n_tot), 0.0))
    return np.concatenate([mu_tot, sd_tot], axis=0).astype(np.float32), n_tot


def pool_chunk_sufficient_stats(
    chunk_stats: Sequence[dict[str, Any]],
    min_active_frames: int = 250,
) -> tuple[np.ndarray, int, int]:
    """Combine per-chunk sufficient stats into an exact global (2*D,) [mean, std] vector.

    When multiple chunks are present, short trailing fragments with fewer than
    `min_active_frames` (~5 s at 50 Hz) are excluded (weight 0) so boundary-artifact
    fragments cannot pull utterance predictions downward, provided at least one chunk
    meets the threshold. Single-chunk utterances preserve exact `_pool_utterance_stats`
    behavior (requiring >= 5 active frames, else falling back to all frames).

    Returns:
        (pooled_2d_float32, kept_chunks, total_frames_used)
    """
    if not chunk_stats:
        raise ValueError("chunk_stats must be non-empty")

    if len(chunk_stats) == 1:
        s0 = chunk_stats[0]
        if s0["n_active"] >= 5:
            pooled, n_used = _merge_sufficient_stats([(s0["n_active"], s0["mean_active"], s0["m2_active"])])
        else:
            pooled, n_used = _merge_sufficient_stats([(s0["n_all"], s0["mean_all"], s0["m2_all"])])
        return pooled, 1, n_used

    kept = [s for s in chunk_stats if s["n_active"] >= min_active_frames]
    if kept:
        pooled, n_used = _merge_sufficient_stats(
            [(s["n_active"], s["mean_active"], s["m2_active"]) for s in kept]
        )
        return pooled, len(kept), n_used

    any_active = [s for s in chunk_stats if s["n_active"] > 0]
    if any_active:
        pooled, n_used = _merge_sufficient_stats(
            [(s["n_active"], s["mean_active"], s["m2_active"]) for s in any_active]
        )
        return pooled, len(any_active), n_used

    pooled, n_used = _merge_sufficient_stats(
        [(s["n_all"], s["mean_all"], s["m2_all"]) for s in chunk_stats]
    )
    return pooled, len(chunk_stats), n_used


def _pool_utterance_stats(frames: np.ndarray, prosody: dict[str, np.ndarray]) -> np.ndarray:
    """Compute active-speech mean + std pooling (2*D) ignoring silent padding frames."""
    T, _D = frames.shape
    e = prosody["energy_db"][:T]
    if len(e) < T:
        e = np.pad(e, (0, T - len(e)), constant_values=-60.0)
    mask = e > -45.0
    active = frames[mask] if np.sum(mask) >= 5 else frames
    mu = np.mean(active, axis=0)
    sd = np.std(active, axis=0)
    return np.concatenate([mu, sd], axis=0).astype(np.float32)


def _load_tier1_head_file(path: Path) -> dict[str, Any]:
    """Load Tier 1 utterance head from `.npz` (safe, no pickle) or `.json` and compile it."""
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            clamp = data["clamp_range"].tolist() if "clamp_range" in data else [0.0, 10.0]
            num_folds = int(data["num_folds"])
            folds: list[dict[str, Any]] = []
            for idx in range(num_folds):
                fold: dict[str, Any] = {}
                for key in _TIER1_ARRAY_KEYS:
                    k = f"fold{idx}_{key}"
                    if k in data:
                        fold[key] = data[k]
                folds.append(fold)
            return _compile_tier1_head({"clamp_range": clamp, "folds": folds})
    return _compile_tier1_head(json.loads(path.read_text(encoding="utf-8")))


class PronunciationAssessor:
    """Main public runtime API for OpenGOP ONNX INT8 pronunciation assessment."""

    def __init__(
        self,
        encoder_session: ort.InferenceSession,
        model_config: dict[str, Any],
        mini_gopt_session: ort.InferenceSession | None = None,
        tier1_head: dict[str, Any] | None = None,
        g2p: EnglishG2P | None = None,
        tier1_head_path: Path | str | None = None,
    ):
        self.encoder_sess = encoder_session
        self.config = model_config
        self.mini_gopt_sess = mini_gopt_session
        self._tier1_head = _compile_tier1_head(tier1_head) if tier1_head is not None else None
        self._tier1_head_path = Path(tier1_head_path) if tier1_head_path is not None else None
        self.g2p = g2p or EnglishG2P()
        self.frame_ms = float(model_config.get("frame_ms", HUBERT_FRAME_MS))
        self.model_name = str(model_config.get("model_name", "opengop-onnx"))
        self.encoder_input_name = self.encoder_sess.get_inputs()[0].name
        self.encoder_output_names = [o.name for o in self.encoder_sess.get_outputs()]

    @property
    def tier1_head(self) -> dict[str, Any] | None:
        """Lazily load and compile Tier 1 utterance head on first unscripted/fallback use."""
        if self._tier1_head is None and self._tier1_head_path is not None and self._tier1_head_path.exists():
            self._tier1_head = _load_tier1_head_file(self._tier1_head_path)
        return self._tier1_head

    @tier1_head.setter
    def tier1_head(self, value: dict[str, Any] | None) -> None:
        self._tier1_head = _compile_tier1_head(value) if value is not None else None

    @classmethod
    def from_local(
        cls,
        model_dir: str | Path,
        providers: Sequence[str] | None = None,
        num_threads: int = 2,
    ) -> PronunciationAssessor:
        """Load an exported OpenGOP ONNX model directory from local disk."""
        root = Path(model_dir)
        cfg_path = root / "model_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing model_config.json in {root}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        enc_file = cfg.get("encoder_onnx", "encoder_ctc_superb_int8.onnx")
        enc_path = root / enc_file
        if not enc_path.exists():
            # Fallback to FP32 if INT8 not present
            alt = root / "encoder_ctc_superb_fp32.onnx"
            if alt.exists():
                enc_path = alt
            else:
                raise FileNotFoundError(f"Missing ONNX encoder in {root}: expected {enc_file}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(num_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = list(providers) if providers else ["CPUExecutionProvider"]

        enc_sess = ort.InferenceSession(str(enc_path), sess_options=sess_opts, providers=prov)

        gopt_sess = None
        gopt_path = root / cfg.get("mini_gopt_onnx", "mini_gopt_scorer.onnx")
        if gopt_path.exists():
            gopt_sess = ort.InferenceSession(str(gopt_path), sess_options=sess_opts, providers=prov)

        # Defer parsing the 44 MB Tier-1 JSON until unscripted/fallback scoring is actually called
        t1_npz = root / cfg.get("tier1_head_npz", "tier1_utterance_head.npz")
        t1_json = root / cfg.get("tier1_head_json", "tier1_utterance_head.json")
        t1_path: Path | None = t1_npz if t1_npz.exists() else (t1_json if t1_json.exists() else None)

        return cls(
            encoder_session=enc_sess,
            model_config=cfg,
            mini_gopt_session=gopt_sess,
            tier1_head_path=t1_path,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        num_threads: int = 2,
    ) -> PronunciationAssessor:
        """Download and load an OpenGOP ONNX INT8 model directly from Hugging Face Hub."""
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
        return cls.from_local(local_dir, num_threads=num_threads)

    def _run_encoder(self, wav_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run unified ONNX encoder -> (ctc_logits (T, 42), superb_frames (T, D))."""
        inp = standardize_for_ssl(wav_16k)[None, :].astype(np.float32)
        outputs = self.encoder_sess.run(None, {self.encoder_input_name: inp})
        ctc_logits = outputs[0][0]  # (T, 42)
        if len(outputs) > 1:
            superb_frames = outputs[1][0]  # (T, D)
        else:
            superb_frames = np.zeros((ctc_logits.shape[0], int(self.config.get("hidden_dim", 768))), dtype=np.float32)
        return ctc_logits, superb_frames

    def assess_unscripted(
        self,
        audio: str | Path | bytes | tuple[np.ndarray, int],
        max_sec: float = 480.0,
        min_active_frames: int = 250,
    ) -> AssessmentResult:
        """Assess spontaneous / unscripted speech (up to 480s) with exact active-frame pooling."""
        t0 = time.perf_counter()
        wav = load_audio_16k(audio, max_sec=max_sec, apply_rms_norm=True)
        duration_sec = len(wav) / 16_000.0
        chunks = chunk_audio(wav, chunk_sec=30.0, overlap_sec=0.0, max_chunks=16)

        chunk_stats = []
        for c in chunks:
            _, frames = self._run_encoder(c)
            pros = extract_frame_prosody(c, n_frames=frames.shape[0])
            chunk_stats.append(extract_active_chunk_stats(frames, pros))
        pooled, kept_chunks, total_active_frames = pool_chunk_sufficient_stats(
            chunk_stats, min_active_frames=min_active_frames
        )

        head = self.tier1_head
        if head is not None:
            raw = predict_tier1_numpy_head(head, pooled)
            utt = UtteranceScores(
                accuracy=round(float(raw[0]), 2),
                fluency=round(float(raw[1]), 2),
                prosody=round(float(raw[2]), 2),
                total=round(float(raw[3]), 2),
                completeness=round(float(raw[4]) if len(raw) > 4 else 10.0, 2),
            )
        else:
            raise RuntimeError("Unscripted assessment requires tier1_utterance_head.json in model directory.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AssessmentResult(
            text=None,
            mode="unscripted",
            model_name=self.model_name,
            duration_sec=round(duration_sec, 2),
            latency_ms=round(latency_ms, 1),
            utterance=utt,
            words=[],
            tips=[],
            meta={
                "num_chunks": len(chunks),
                "kept_chunks": kept_chunks,
                "active_frames": total_active_frames,
                "pooling": "active_frame_sufficient_stats_f64",
            },
        )

    def assess(
        self,
        audio: str | Path | bytes | tuple[np.ndarray, int],
        text: str | None = None,
        max_sec: float = 45.0,
        resolve_variants: bool = True,
    ) -> AssessmentResult:
        """Assess pronunciation for scripted text (or unscripted if text is None)."""
        if text is None or not text.strip():
            return self.assess_unscripted(audio)

        t0 = time.perf_counter()
        wav = load_audio_16k(audio, max_sec=max_sec, apply_rms_norm=True)
        duration_sec = len(wav) / 16_000.0

        ctc_logits, superb_frames = self._run_encoder(wav)
        prosody = extract_frame_prosody(wav, n_frames=ctc_logits.shape[0])

        utt_phones: UtterancePhones = self.g2p.phonemize(text)
        resolved, aligned, full_ll = align_and_compute_gop(
            ctc_logits,
            utt_phones,
            frame_ms=self.frame_ms,
            resolve_variants=resolve_variants,
        )

        if not aligned:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return AssessmentResult(
                text=text,
                mode="scripted_zeroshot",
                model_name=self.model_name,
                duration_sec=round(duration_sec, 2),
                latency_ms=round(latency_ms, 1),
                utterance=UtteranceScores(0.0, 0.0, 0.0, 0.0, 0.0),
            )

        p_feats, p_embs, p_ids, word_stress_margin = build_phone_feature_matrix(
            aligned, superb_frames, prosody
        )

        # Predict multi-granularity scores via Mini-GOPT if available, else calibrated zero-shot GOP
        neural_stress_probs: np.ndarray | None = None
        utt_from_gopt: np.ndarray | None = None
        mode = "scripted_zeroshot"

        if self.mini_gopt_sess is not None:
            mode = "scripted_full"
            gopt_inputs = {
                "phone_features": p_feats[None, :, :].astype(np.float32),
                "phone_embeddings": p_embs[None, :, :].astype(np.float32),
                "phone_ids": p_ids[None, :].astype(np.int64),
            }
            gopt_outs = self.mini_gopt_sess.run(None, gopt_inputs)
            phone_scores_0_2 = np.clip(gopt_outs[0][0], 0.0, 2.0)
            if len(gopt_outs) > 1:
                neural_stress_probs = 1.0 / (1.0 + np.exp(-np.clip(gopt_outs[1][0], -20.0, 20.0)))
            if len(gopt_outs) > 2:
                utt_from_gopt = np.clip(gopt_outs[2][0], 0.0, 10.0)
        else:
            phone_scores_0_2 = np.array([ap.gop_score_0_2 for ap in aligned], dtype=np.float32)

        # Tier 1 audio-only utterance fallback when Mini-GOPT utterance head is unavailable
        utt_from_tier1: np.ndarray | None = None
        if utt_from_gopt is None and self.tier1_head is not None:
            pooled = _pool_utterance_stats(superb_frames, prosody)
            utt_from_tier1 = predict_tier1_numpy_head(self.tier1_head, pooled)

        # Assemble WordResults + Bilingual Coaching Tips
        words_out: list[WordResult] = []
        all_tips: list[CoachingTip] = []
        spans = resolved.word_spans

        for wi, (w_obj, (ps, pe)) in enumerate(zip(resolved.words, spans, strict=True)):
            w_aligned = aligned[ps:pe]
            w_scores = phone_scores_0_2[ps:pe]

            ph_results: list[PhonemeResult] = []
            w_tips: list[CoachingTip] = []
            cal_scores: list[float] = []
            for ap, sc in zip(w_aligned, w_scores, strict=True):
                sc_val = float(sc)
                # Guard against Transformer over-smoothing on unambiguous CTC deletions (e.g. 'world' -> 'word')
                if ap.is_deleted and ap.gop_af < -1.0:
                    sc_val = min(sc_val, float(np.clip(0.25 * sc_val + 0.75 * ap.gop_score_0_2, 0.0, 0.85)))
                cal_scores.append(sc_val)
                sc_100 = round(sc_val * 50.0, 1)
                st = _score_to_status(sc_100)
                ph_results.append(
                    PhonemeResult(
                        phone=ap.canonical_phone,
                        base_phone=ap.base_phone,
                        ipa=ap.ipa,
                        position=ap.position,
                        start_ms=ap.start_ms,
                        end_ms=ap.end_ms,
                        score_0_2=round(sc_val, 3),
                        score_100=sc_100,
                        status=st,
                        is_deleted=ap.is_deleted,
                        competing_phone=ap.competing_phone,
                        lpr=ap.lpr,
                        gop_af=ap.gop_af,
                    )
                )
                if sc_val < 1.35 or ap.is_deleted:
                    tip = generate_phoneme_tip(ap)
                    if tip is not None:
                        w_tips.append(tip)

            # Word score blends mean & worst calibrated phoneme (matching human sensitivity to key dropped sounds)
            mean_p = float(np.mean(cal_scores))
            min_p = float(np.min(cal_scores))
            word_0_10 = float(np.clip((0.75 * mean_p + 0.25 * min_p) * 5.0, 0.0, 10.0))
            word_100 = round(word_0_10 * 10.0, 1)

            # Hybrid stress check (multi-syllable words only)
            stress_ok = True
            if w_obj.num_syllables >= 2:
                margin = word_stress_margin.get(wi, 1.0)
                if neural_stress_probs is not None:
                    n_prob = float(np.mean(neural_stress_probs[ps:pe]))
                    stress_ok = not (n_prob < 0.45 or (n_prob < 0.65 and margin < -0.45))
                else:
                    stress_ok = margin >= -0.45

            if not stress_ok:
                w_tips.append(generate_stress_tip(w_obj.text, w_obj.ipa))

            # Deduplicate tips per word and keep highest-signal tips
            all_tips.extend(w_tips[:2])

            words_out.append(
                WordResult(
                    text=w_obj.text,
                    ipa=w_obj.ipa,
                    start_ms=w_aligned[0].start_ms,
                    end_ms=w_aligned[-1].end_ms,
                    score_0_10=round(word_0_10, 2),
                    score_100=word_100,
                    status=_score_to_status(word_100),
                    stress_ok=stress_ok,
                    stress_score=10.0 if stress_ok else 5.0,
                    phonemes=ph_results,
                    tips=w_tips,
                )
            )

        # Use Mini-GOPT's text+acoustic multi-granularity utterance predictions directly in Scripted Mode
        # (Mini-GOPT already fuses acoustic embeddings + 52-dim CTC-GOP-AF + prosody; Tier 1 is reserved
        # for Unscripted/Spontaneous mode where no target text is available).
        completeness = float(np.mean([1.0 if not ap.is_deleted else 0.0 for ap in aligned])) * 10.0
        if utt_from_gopt is not None:
            utt_scores = UtteranceScores(
                accuracy=round(float(utt_from_gopt[0]), 2),
                fluency=round(float(utt_from_gopt[1]), 2),
                prosody=round(float(utt_from_gopt[2]), 2),
                total=round(float(utt_from_gopt[3]), 2),
                completeness=round(float(utt_from_gopt[4]) if len(utt_from_gopt) > 4 else completeness, 2),
            )
        elif utt_from_tier1 is not None:
            utt_scores = UtteranceScores(
                accuracy=round(float(utt_from_tier1[0]), 2),
                fluency=round(float(utt_from_tier1[1]), 2),
                prosody=round(float(utt_from_tier1[2]), 2),
                total=round(float(utt_from_tier1[3]), 2),
                completeness=round(completeness, 2),
            )
        else:
            # Pure Stage-1 heuristic utterance aggregation from aligned GOP + speaking rate
            mean_acc = float(np.mean(phone_scores_0_2)) * 5.0
            active_sec = max(0.2, (aligned[-1].end_ms - aligned[0].start_ms) / 1000.0)
            phones_per_sec = len(aligned) / active_sec
            # Ideal natural English speaking rate ~9–15 phones/sec
            rate_pen = min(2.5, abs(phones_per_sec - 11.5) * 0.25)
            fluency_est = float(np.clip(mean_acc + 0.6 - rate_pen, 0.0, 10.0))
            prosody_est = float(np.clip(0.5 * mean_acc + 0.5 * fluency_est, 0.0, 10.0))
            total_est = float(np.clip(0.45 * mean_acc + 0.30 * fluency_est + 0.25 * prosody_est, 0.0, 10.0))
            utt_scores = UtteranceScores(
                accuracy=round(mean_acc, 2),
                fluency=round(fluency_est, 2),
                prosody=round(prosody_est, 2),
                total=round(total_est, 2),
                completeness=round(completeness, 2),
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AssessmentResult(
            text=text,
            mode=mode,
            model_name=self.model_name,
            duration_sec=round(duration_sec, 2),
            latency_ms=round(latency_ms, 1),
            utterance=utt_scores,
            words=words_out,
            tips=all_tips,
            meta={
                "ctc_loglik": round(float(full_ll), 3),
                "num_words": len(words_out),
                "num_phonemes": len(aligned),
            },
        )
