"""Smoke & parity tests for PyTorch training models and Mini-GOPT ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

torch = pytest.importorskip("torch")

# Allow importing training.models when running pytest from repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opengop.scorer import PHONE_FEATURE_DIM, predict_tier1_numpy_head  # noqa: E402
from training.models import (  # noqa: E402
    MiniGOPTONNXWrapper,
    MiniGOPTScorer,
    MultiGranularityLoss,
    Tier1SuperbMLP,
)


def test_mini_gopt_forward_backward_and_onnx_parity(tmp_path: Path):
    torch.manual_seed(0)
    B, K, D = 4, 15, 64
    scorer = MiniGOPTScorer(acoustic_dim=D, d_model=64, nhead=4, num_layers=2, dropout=0.1)
    criterion = MultiGranularityLoss()

    pf = torch.randn(B, K, PHONE_FEATURE_DIM)
    pe = torch.randn(B, K, D)
    pid = torch.randint(3, 42, (B, K))
    pad_m = torch.zeros(B, K, dtype=torch.bool)
    pad_m[0, -3:] = True
    val_m = ~pad_m

    gt_p = torch.rand(B, K) * 2.0
    gt_s = torch.randint(0, 2, (B, K)).float()
    st_m = val_m.clone()
    gt_u = torch.rand(B, 5) * 10.0

    p_pred, s_log, u_pred = scorer(pf, pe, pid, pad_mask=pad_m)
    assert p_pred.shape == (B, K)
    assert s_log.shape == (B, K)
    assert u_pred.shape == (B, 5)

    losses = criterion(p_pred, gt_p, val_m, u_pred, gt_u, s_log, gt_s, st_m)
    losses["total"].backward()
    assert torch.isfinite(losses["total"]).item()

    # Export batch=1 wrapper to ONNX and verify exact numerical parity with PyTorch!
    scorer.eval()
    wrapper = MiniGOPTONNXWrapper(scorer).eval()
    onnx_path = tmp_path / "mini_gopt_test.onnx"
    pf1, pe1, pid1 = pf[:1], pe[:1], pid[:1]
    with torch.no_grad():
        pt_p, pt_s, pt_u = wrapper(pf1, pe1, pid1)
        torch.onnx.export(
            wrapper,
            (pf1, pe1, pid1),
            str(onnx_path),
            input_names=["phone_features", "phone_embeddings", "phone_ids"],
            output_names=["phone_scores", "word_stress_logits", "utt_scores"],
            opset_version=17,
            dynamo=False,
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_p, ort_s, ort_u = sess.run(
        None,
        {
            "phone_features": pf1.numpy(),
            "phone_embeddings": pe1.numpy(),
            "phone_ids": pid1.numpy(),
        },
    )
    assert np.allclose(pt_p.numpy(), ort_p, atol=1e-4)
    assert np.allclose(pt_s.numpy(), ort_s, atol=1e-4)
    assert np.allclose(pt_u.numpy(), ort_u, atol=1e-4)


def test_tier1_superb_mlp_pytorch_vs_numpy_parity():
    torch.manual_seed(11)
    D_in = 128
    mlp = Tier1SuperbMLP(in_dim=D_in, hidden=64, out_dim=5, dropout=0.0).eval()
    mu = np.random.default_rng(1).normal(0, 1, size=(D_in,)).astype(np.float32)
    sd = np.random.default_rng(2).uniform(0.5, 2.0, size=(D_in,)).astype(np.float32)

    x_raw = np.random.default_rng(3).normal(0, 1, size=(D_in,)).astype(np.float32)
    x_norm = (x_raw - mu) / sd
    with torch.no_grad():
        pt_out = mlp(torch.from_numpy(x_norm[None, :])).clamp(0.0, 10.0).numpy()[0]

    cfg = {"clamp_range": [0.0, 10.0], "folds": [mlp.export_numpy_dict(mu, sd)]}
    np_out = predict_tier1_numpy_head(cfg, x_raw)
    assert np.allclose(pt_out, np_out, atol=1e-4), f"PT={pt_out} vs NP={np_out}"
