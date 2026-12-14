"""Tests for paper-grade statistical significance tests, stratified metrics, and LaTeX builders."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.stats_and_latex import (  # noqa: E402
    export_ablation_latex_table,
    export_cross_l1_latex_table,
    export_quantization_latex_table,
    paired_bootstrap_pcc,
    steigers_z_test,
    stratified_phoneme_metrics,
    summarize_multiseed,
)


def test_steigers_z_and_bootstrap_detect_significant_gain():
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 1.0, size=1000)
    pred_strong = y + rng.normal(0.0, 0.5, size=1000)
    pred_weak = y + rng.normal(0.0, 1.2, size=1000)

    z_res = steigers_z_test(y, pred_strong, pred_weak)
    assert z_res["r_a"] > z_res["r_b"]
    assert z_res["z"] > 3.0
    assert z_res["significant_001"]

    b_res = paired_bootstrap_pcc(y, pred_strong, pred_weak, n_boot=300, seed=1)
    assert b_res["ci95_lo"] < b_res["pcc"] < b_res["ci95_hi"]
    assert b_res["delta_vs_b"] > 0.1
    assert b_res["boot_p_value"] < 0.01


def test_stratified_phoneme_metrics_on_skewed_distribution():
    # Simulate speechocean762 skew: 86% correct (2.0), 8% accented (1.4), 6% mispronounced (0.3)
    y_true = np.array([2.0] * 86 + [1.4] * 8 + [0.3] * 6)
    y_pred_good = np.clip(y_true + np.array([0.05] * 86 + [-0.05] * 8 + [0.1] * 6), 0.0, 2.0)
    y_pred_lazy = np.full_like(y_true, 1.85)  # regression-to-mean collapse

    m_good = stratified_phoneme_metrics(y_true, y_pred_good)
    m_lazy = stratified_phoneme_metrics(y_true, y_pred_lazy)

    assert m_good["n_mispronounced_lt1"] == 6
    assert m_good["mae_mispronounced_lt1"] < 0.2
    assert m_lazy["mae_mispronounced_lt1"] > 1.4
    assert m_good["mdd_auroc"] > 0.99


def test_latex_exporters_and_multiseed_summary(tmp_path: Path):
    s = summarize_multiseed([{"pcc": 0.64}, {"pcc": 0.66}, {"pcc": 0.65}], ["pcc"])
    assert abs(s["pcc"]["mean"] - 0.65) < 1e-4
    assert r"\pm" in s["pcc"]["latex"]

    t_ab = export_ablation_latex_table(
        [{"name": "Ours", "phone_pcc": "0.65", "mae_lt1": "0.31", "mdd_auroc": "0.88", "utt_acc": "0.75", "utt_flu": "0.74", "utt_tot": "0.76"}],
        tmp_path / "ab.tex",
        caption="Test",
        label="tab:ab",
    )
    assert r"\toprule" in t_ab and r"\bottomrule" in t_ab

    t_q = export_quantization_latex_table(
        [{"name": "HuBERT INT8", "size_mb": "95.0", "phone_pcc": "0.65", "utt_tot": "0.76", "parity_r": "0.998", "latency_ms": "320"}],
        tmp_path / "q.tex",
    )
    assert "HuBERT INT8" in t_q

    t_l1 = export_cross_l1_latex_table(
        {
            "Vietnamese": {"speakers": ["HQTV", "PNV", "THV", "TLV"], "utts_matched": 500, "mdd_precision": 0.62, "mdd_recall": 0.58, "mdd_f1": 0.60, "final_consonant_deletion_recall": 0.71},
            "ALL": {"speakers": ["S"] * 24, "utts_matched": 3000, "mdd_precision": 0.61, "mdd_recall": 0.57, "mdd_f1": 0.59, "final_consonant_deletion_recall": 0.69},
        },
        tmp_path / "l1.tex",
    )
    assert r"\textbf{Vietnamese}" in t_l1 and r"\textbf{Overall (6 L1s)}" in t_l1
