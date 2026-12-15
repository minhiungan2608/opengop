"""End-to-end tests for audio preprocessing, prosody extraction, and ONNX Runtime scorer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import soundfile as sf
from onnx import TensorProto, helper

from opengop.audio import TARGET_SR, extract_frame_prosody, load_audio_16k, normalize_rms
from opengop.phonemes import BLANK_ID, VOCAB_SIZE, phone_to_id
from opengop.scorer import PHONE_FEATURE_DIM, PronunciationAssessor


def _build_dummy_onnx_model_dir(root: Path, hidden_dim: int = 32) -> Path:
    """Build valid lightweight ONNX encoder + Mini-GOPT + Tier 1 JSON for true ORT E2E tests."""
    root.mkdir(parents=True, exist_ok=True)

    # 1. Encoder ONNX: input_values (1, T_wav) -> ctc_logits (1, T_f, 42), superb_frames (1, T_f, D)
    # Uses Conv1d(in=1, out=VOCAB_SIZE + hidden_dim, kernel=320, stride=320) -> exact 20ms frame stride!
    rng = np.random.default_rng(7)
    out_ch = VOCAB_SIZE + hidden_dim
    W = rng.normal(0.0, 0.02, size=(out_ch, 1, 320)).astype(np.float32)
    b = np.zeros((out_ch,), dtype=np.float32)
    b[BLANK_ID] = 1.5
    for p in ("W", "ER", "L", "D"):
        b[phone_to_id(p)] = 2.0

    X = helper.make_tensor_value_info("input_values", TensorProto.FLOAT, [1, "T_wav"])
    Y_ctc = helper.make_tensor_value_info("ctc_logits", TensorProto.FLOAT, [1, "T_f", VOCAB_SIZE])
    Y_emb = helper.make_tensor_value_info("superb_frames", TensorProto.FLOAT, [1, "T_f", hidden_dim])

    init_w = helper.make_tensor("conv_w", TensorProto.FLOAT, W.shape, W.flatten().tolist())
    init_b = helper.make_tensor("conv_b", TensorProto.FLOAT, b.shape, b.tolist())
    init_axes = helper.make_tensor("unsq_axes", TensorProto.INT64, [1], [1])
    init_splits = helper.make_tensor("split_sizes", TensorProto.INT64, [2], [VOCAB_SIZE, hidden_dim])

    nodes = [
        helper.make_node("Unsqueeze", ["input_values", "unsq_axes"], ["x_3d"]),
        helper.make_node("Conv", ["x_3d", "conv_w", "conv_b"], ["conv_out"], strides=[320], kernel_shape=[320]),
        helper.make_node("Transpose", ["conv_out"], ["trans_out"], perm=[0, 2, 1]),
        helper.make_node("Split", ["trans_out", "split_sizes"], ["ctc_logits", "superb_frames"], axis=2),
    ]
    graph = helper.make_graph(
        nodes, "dummy_encoder", [X], [Y_ctc, Y_emb], initializer=[init_w, init_b, init_axes, init_splits]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(root / "encoder_ctc_superb_int8.onnx"))

    # 2. Mini-GOPT ONNX: (1, K, 52), (1, K, D), (1, K) -> phone_scores (1, K), stress_logits (1, K), utt_scores (1, 5)
    pf_in = helper.make_tensor_value_info("phone_features", TensorProto.FLOAT, [1, "K", PHONE_FEATURE_DIM])
    pe_in = helper.make_tensor_value_info("phone_embeddings", TensorProto.FLOAT, [1, "K", hidden_dim])
    pid_in = helper.make_tensor_value_info("phone_ids", TensorProto.INT64, [1, "K"])

    ps_out = helper.make_tensor_value_info("phone_scores", TensorProto.FLOAT, [1, "K"])
    st_out = helper.make_tensor_value_info("word_stress_logits", TensorProto.FLOAT, [1, "K"])
    us_out = helper.make_tensor_value_info("utt_scores", TensorProto.FLOAT, [1, 5])

    wp = np.zeros((PHONE_FEATURE_DIM, 1), dtype=np.float32)
    wp[42, 0] = 1.5  # canonical_prob
    bp = np.array([1.2], dtype=np.float32)

    ws = np.zeros((hidden_dim, 1), dtype=np.float32)
    bs = np.array([2.0], dtype=np.float32)

    wu = np.zeros((hidden_dim, 5), dtype=np.float32)
    bu = np.array([8.0, 7.8, 7.5, 7.9, 9.5], dtype=np.float32)

    inits = [
        helper.make_tensor("wp", TensorProto.FLOAT, wp.shape, wp.flatten().tolist()),
        helper.make_tensor("bp", TensorProto.FLOAT, bp.shape, bp.tolist()),
        helper.make_tensor("ws", TensorProto.FLOAT, ws.shape, ws.flatten().tolist()),
        helper.make_tensor("bs", TensorProto.FLOAT, bs.shape, bs.tolist()),
        helper.make_tensor("wu", TensorProto.FLOAT, wu.shape, wu.flatten().tolist()),
        helper.make_tensor("bu", TensorProto.FLOAT, bu.shape, bu.tolist()),
        helper.make_tensor("sq_axis", TensorProto.INT64, [1], [2]),
    ]
    gopt_nodes = [
        helper.make_node("MatMul", ["phone_features", "wp"], ["ps_raw"]),
        helper.make_node("Add", ["ps_raw", "bp"], ["ps_3d"]),
        helper.make_node("Squeeze", ["ps_3d", "sq_axis"], ["phone_scores"]),
        helper.make_node("MatMul", ["phone_embeddings", "ws"], ["st_raw"]),
        helper.make_node("Add", ["st_raw", "bs"], ["st_3d"]),
        helper.make_node("Squeeze", ["st_3d", "sq_axis"], ["word_stress_logits"]),
        helper.make_node("ReduceMean", ["phone_embeddings"], ["pe_mean"], axes=[1], keepdims=0),
        helper.make_node("MatMul", ["pe_mean", "wu"], ["us_raw"]),
        helper.make_node("Add", ["us_raw", "bu"], ["utt_scores"]),
    ]
    g_graph = helper.make_graph(
        gopt_nodes, "dummy_mini_gopt", [pf_in, pe_in, pid_in], [ps_out, st_out, us_out], initializer=inits
    )
    g_model = helper.make_model(g_graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(g_model)
    onnx.save(g_model, str(root / "mini_gopt_scorer.onnx"))

    # 3. Tier 1 pure-NumPy head JSON (expects 2*hidden_dim stats vector)
    d_in = 2 * hidden_dim
    h_dim = 16
    tier1 = {
        "schema": "tier1_superb_mlp_v1",
        "clamp_range": [0.0, 10.0],
        "folds": [
            {
                "mean": [0.0] * d_in,
                "std": [1.0] * d_in,
                "fc1_weight": np.zeros((h_dim, d_in), dtype=np.float32).tolist(),
                "fc1_bias": [0.0] * h_dim,
                "ln1_weight": [1.0] * h_dim,
                "ln1_bias": [0.0] * h_dim,
                "fc2_weight": np.zeros((5, h_dim), dtype=np.float32).tolist(),
                "fc2_bias": [7.5, 7.2, 7.0, 7.3, 9.8],
            }
        ],
    }
    (root / "tier1_utterance_head.json").write_text(json.dumps(tier1), encoding="utf-8")

    cfg = {
        "schema_version": "opengop_v1",
        "model_name": "opengop-dummy-test",
        "hidden_dim": hidden_dim,
        "vocab_size": VOCAB_SIZE,
        "frame_ms": 20.0,
    }
    (root / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def test_rms_normalization_and_resampling(tmp_path: Path):
    # Quiet 44.1 kHz stereo sine wave -> should resample to 16 kHz mono and normalize to ~-20 dBFS
    sr_in = 44_100
    t = np.linspace(0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    sine = 0.01 * np.sin(2 * np.pi * 200.0 * t)
    stereo = np.stack([sine, sine], axis=1)
    wav_path = tmp_path / "quiet_stereo.wav"
    sf.write(str(wav_path), stereo, sr_in)

    wav = load_audio_16k(wav_path)
    assert wav.ndim == 1
    assert abs(len(wav) - TARGET_SR) <= 2
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(wav ** 2)))
    assert abs(rms_db - (-20.0)) < 0.5

    # Pure silence must NOT be amplified into noise
    silent = np.zeros(TARGET_SR, dtype=np.float32)
    assert np.max(np.abs(normalize_rms(silent))) == 0.0


def test_prosody_f0_and_energy_recovery():
    t = np.linspace(0, 1.0, TARGET_SR, endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 200.0 * t)
    pros = extract_frame_prosody(wav, n_frames=50)
    voiced_f0 = pros["f0_hz"][pros["voiced"] > 0.5]
    assert voiced_f0.size >= 30
    assert abs(float(np.median(voiced_f0)) - 200.0) < 6.0


def test_onnx_assessor_e2e_all_three_modes(tmp_path: Path):
    model_dir = _build_dummy_onnx_model_dir(tmp_path / "model")
    t = np.linspace(0, 1.5, int(1.5 * TARGET_SR), endpoint=False, dtype=np.float32)
    wav = (0.15 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)

    # 1. Full Scripted Mode (must NOT eagerly load Tier-1 JSON!)
    assessor = PronunciationAssessor.from_local(model_dir)
    assert assessor._tier1_head is None
    res_full = assessor.assess((wav, TARGET_SR), text="world")
    assert assessor._tier1_head is None
    assert res_full.mode == "scripted_full"
    assert len(res_full.words) == 1
    assert res_full.words[0].text == "world"
    assert len(res_full.words[0].phonemes) == 4
    assert 0.0 <= res_full.utterance.total <= 10.0
    # Verify JSON serializability
    payload = json.dumps(res_full.to_dict())
    assert "world" in payload

    # 2. Unscripted / Spontaneous Mode (text=None) lazily loads Tier-1 head
    res_un = assessor.assess((wav, TARGET_SR), text=None)
    assert assessor._tier1_head is not None
    assert res_un.mode == "unscripted"
    assert res_un.words == []
    assert abs(res_un.utterance.accuracy - 7.5) < 0.05
    assert res_un.meta["pooling"] == "active_frame_sufficient_stats_f64"

    # 3. Stage-1 Zero-Shot Mode (no Mini-GOPT, no Tier 1)
    (model_dir / "mini_gopt_scorer.onnx").unlink()
    (model_dir / "tier1_utterance_head.json").unlink()
    assessor_s1 = PronunciationAssessor.from_local(model_dir)
    res_s1 = assessor_s1.assess((wav, TARGET_SR), text="world")
    assert res_s1.mode == "scripted_zeroshot"
    assert len(res_s1.words) == 1
    assert 0.0 <= res_s1.utterance.total <= 10.0


def test_compile_tier1_head_bit_exact():
    """Compiled Tier-1 head must be bit-exact (0.0 diff) vs uncompiled dict."""
    from opengop.scorer import _compile_tier1_head, predict_tier1_numpy_head

    rng = np.random.default_rng(123)
    d_in, h_dim = 64, 32
    raw_cfg = {
        "clamp_range": [0.0, 10.0],
        "folds": [
            {
                "mean": rng.normal(0.0, 1.0, size=(d_in,)).astype(np.float32).tolist(),
                "std": rng.uniform(0.05, 2.0, size=(d_in,)).astype(np.float32).tolist(),
                "fc1_weight": rng.normal(0.0, 0.2, size=(h_dim, d_in)).astype(np.float32).tolist(),
                "fc1_bias": rng.normal(0.0, 0.1, size=(h_dim,)).astype(np.float32).tolist(),
                "ln1_weight": rng.uniform(0.5, 1.5, size=(h_dim,)).astype(np.float32).tolist(),
                "ln1_bias": rng.normal(0.0, 0.1, size=(h_dim,)).astype(np.float32).tolist(),
                "fc2_weight": rng.normal(0.0, 0.2, size=(5, h_dim)).astype(np.float32).tolist(),
                "fc2_bias": rng.uniform(4.0, 8.0, size=(5,)).astype(np.float32).tolist(),
            }
            for _ in range(5)
        ],
    }
    compiled = _compile_tier1_head(raw_cfg)
    for _ in range(30):
        x = rng.normal(0.0, 2.0, size=(d_in,)).astype(np.float32)
        y_raw = predict_tier1_numpy_head(raw_cfg, x)
        y_cmp = predict_tier1_numpy_head(compiled, x)
        assert float(np.max(np.abs(y_raw - y_cmp))) == 0.0


def test_active_frame_sufficient_stats_exact_chunk_invariance():
    """Chan's active-frame pooling across uneven chunks equals global pooling & drops <250f tail."""
    from opengop.scorer import (
        _pool_utterance_stats,
        extract_active_chunk_stats,
        pool_chunk_sufficient_stats,
    )

    rng = np.random.default_rng(42)
    D = 16
    # Chunk A (400 active frames around mean +2.0), Chunk B (600 active frames around mean -1.5),
    # Chunk C (80 active frames extreme outlier tail -> must be excluded when min_active_frames=250)
    f_a = rng.normal(2.0, 0.7, size=(500, D)).astype(np.float32)
    e_a = np.concatenate([np.full(400, -20.0, dtype=np.float32), np.full(100, -55.0, dtype=np.float32)])

    f_b = rng.normal(-1.5, 1.2, size=(700, D)).astype(np.float32)
    e_b = np.concatenate([np.full(100, -55.0, dtype=np.float32), np.full(600, -18.0, dtype=np.float32)])

    f_tail = rng.normal(50.0, 5.0, size=(100, D)).astype(np.float32)
    e_tail = np.concatenate([np.full(80, -20.0, dtype=np.float32), np.full(20, -55.0, dtype=np.float32)])

    global_frames = np.concatenate([f_a, f_b], axis=0)
    global_pros = {"energy_db": np.concatenate([e_a, e_b], axis=0)}
    expected = _pool_utterance_stats(global_frames, global_pros)

    stats = [
        extract_active_chunk_stats(f_a, {"energy_db": e_a}),
        extract_active_chunk_stats(f_b, {"energy_db": e_b}),
        extract_active_chunk_stats(f_tail, {"energy_db": e_tail}),
    ]
    pooled, kept, n_used = pool_chunk_sufficient_stats(stats, min_active_frames=250)
    assert kept == 2
    assert n_used == 1000
    assert np.allclose(pooled, expected, atol=1e-5), f"max diff: {np.max(np.abs(pooled - expected))}"

