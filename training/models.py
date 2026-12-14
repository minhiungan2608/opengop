"""Shared PyTorch model architectures & imbalance-aware losses for OpenGOP training.

Imported by:
- training/01_train_ctc_librispeech.ipynb (Stage 1: Native CTC Phoneme Anchor)
- training/02_train_multigran_so762.ipynb (Stage 2: Mini-GOPT + Tier 1 SUPERB)
- training/03_export_onnx_int8_parity.py   (Export + Dynamic INT8 + FP32/INT8 Parity)

All pretrained backbones used in Track 1 are Apache-2.0:
- facebook/hubert-base-ls960 (94.4M params -> ~95 MB INT8 ONNX)
- ntu-spml/distilhubert      (23.5M params -> ~24 MB INT8 ONNX)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from opengop.phonemes import VOCAB_SIZE
from opengop.scorer import PHONE_FEATURE_DIM


class OpenGOPBackboneCTC(nn.Module):
    """Unified SSL speech encoder with a 42-token ARPAbet CTC head and baked SUPERB fusion.

    Supports both `facebook/hubert-base-ls960` and `ntu-spml/distilhubert`.
    """

    def __init__(
        self,
        backbone_id: str = "facebook/hubert-base-ls960",
        vocab_size: int = VOCAB_SIZE,
        ctc_dropout: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.backbone_id = backbone_id
        self.vocab_size = vocab_size

        cfg = AutoConfig.from_pretrained(backbone_id)
        cfg.output_hidden_states = True
        # Disable LayerDrop so hidden_states always has deterministic length (num_layers + 1)
        if hasattr(cfg, "layerdrop"):
            cfg.layerdrop = 0.0
        if pretrained:
            self.encoder = AutoModel.from_pretrained(backbone_id, config=cfg)
        else:
            self.encoder = AutoModel.from_config(cfg)

        self.hidden_size = int(cfg.hidden_size)
        self.num_hidden_states = int(cfg.num_hidden_layers) + 1

        # CTC phoneme projection on top of final transformer layer
        self.ctc_norm = nn.LayerNorm(self.hidden_size)
        self.ctc_drop = nn.Dropout(ctc_dropout)
        self.ctc_head = nn.Linear(self.hidden_size, vocab_size)

        # Learnable SUPERB layer fusion weights (baked into ONNX graph at export time!)
        self.superb_layer_logits = nn.Parameter(torch.zeros(self.num_hidden_states))

    def freeze_feature_extractor(self) -> None:
        """Freeze Conv1d waveform feature extractor (standard SSL fine-tuning best practice)."""
        if hasattr(self.encoder, "feature_extractor"):
            for p in self.encoder.feature_extractor.parameters():
                p.requires_grad = False
        if hasattr(self.encoder, "feature_projection"):
            for p in self.encoder.feature_projection.parameters():
                p.requires_grad = False

    def freeze_encoder_all(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_top_k_layers(self, k: int = 2) -> None:
        """Selectively unfreeze only the top-k transformer layers (Stage 2.2 fallback)."""
        self.freeze_encoder_all()
        layers = getattr(getattr(self.encoder, "encoder", None), "layers", None)
        if layers is not None and k > 0:
            for layer in layers[-k:]:
                for p in layer.parameters():
                    p.requires_grad = True
        if hasattr(getattr(self.encoder, "encoder", None), "layer_norm"):
            for p in self.encoder.encoder.layer_norm.parameters():
                p.requires_grad = True

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
        compute_superb: bool = True,
    ) -> Dict[str, torch.Tensor]:
        need_hidden = compute_superb or return_all_layers
        out = self.encoder(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=need_hidden,
        )
        last_hidden = out.last_hidden_state                      # (B, T, D)
        ctc_logits = self.ctc_head(self.ctc_drop(self.ctc_norm(last_hidden)))  # (B, T, 42)

        res: Dict[str, torch.Tensor] = {"ctc_logits": ctc_logits}
        if compute_superb:
            stacked = torch.stack(out.hidden_states, dim=0)          # (L, B, T, D)
            weights = torch.softmax(self.superb_layer_logits, dim=0) # (L,)
            res["superb_frames"] = torch.einsum("l,lbtd->btd", weights, stacked)  # (B, T, D)
            if return_all_layers:
                res["all_hidden_states"] = stacked
        elif return_all_layers:
            res["all_hidden_states"] = torch.stack(out.hidden_states, dim=0)
        return res


class UnifiedEncoderONNXWrapper(nn.Module):
    """Export wrapper producing (ctc_logits, superb_frames) in one single ONNX pass.

    Baking SUPERB layer weights directly inside the ONNX graph shrinks output tensor
    size by 13x (crucial for browser WASM memory & CPU cache locality).
    """

    def __init__(self, model: OpenGOPBackboneCTC):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.model(input_values=input_values, attention_mask=None, return_all_layers=False)
        return out["ctc_logits"], out["superb_frames"]


class _ONNXFriendlyTransformerBlock(nn.Module):
    """Explicit Pre-LN Transformer Encoder block using 100% standard ONNX ops.

    Avoids PyTorch's fused `aten::_transformer_encoder_layer_fwd` fast-path which
    breaks ONNX export and ONNX Runtime Web (WASM) compatibility.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.2):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff_drop = nn.Dropout(dropout)
        self.ff2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, K, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, K, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, K, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, K, K)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, K, D)
        x = x + self.resid_drop(self.out_proj(ctx))

        ff = self.ff2(self.ff_drop(F.gelu(self.ff1(self.norm2(x)))))
        return x + self.resid_drop(ff)


class MiniGOPTScorer(nn.Module):
    """Ultra-compact 2-layer Transformer multi-granularity pronunciation scorer (<1.8 MB FP32).

    Consumes aligned phoneme CTC-GOP features (52-dim) + span-pooled SUPERB acoustic
    embeddings (D) + canonical phone IDs (3..41) and predicts:
    - phone_scores: (B, K) in [0, 2]
    - word_stress_logits: (B, K) (pooled across word vowels for stress classification)
    - utt_scores: (B, 5) in [0, 10] (accuracy, fluency, prosodic, total, completeness)
    """

    def __init__(
        self,
        phone_feat_dim: int = PHONE_FEATURE_DIM,
        acoustic_dim: int = 768,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        max_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model
        self.feat_proj = nn.Sequential(
            nn.Linear(phone_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.emb_proj = nn.Sequential(
            nn.Linear(acoustic_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.phone_emb = nn.Embedding(vocab_size, 32)
        self.pid_proj = nn.Linear(32, d_model)

        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.layers = nn.ModuleList(
            [_ONNXFriendlyTransformerBlock(d_model, nhead, d_model * 2, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.phone_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
        )
        self.stress_head = nn.Linear(d_model, 1)

        # Attentive pooling for utterance 5-axis scoring
        self.utt_attn = nn.Linear(d_model, 1)
        self.utt_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 5),
        )

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, _ = phone_features.shape
        x = (
            self.feat_proj(phone_features)
            + self.emb_proj(phone_embeddings)
            + self.pid_proj(self.phone_emb(phone_ids))
        )
        x = x + self.pos_emb[:, :K, :]
        h = self.in_drop(self.in_norm(x))

        for layer in self.layers:
            h = layer(h, pad_mask=pad_mask)
        h = self.final_norm(h)

        # Phoneme scores in [0, 2]
        phone_scores = 2.0 * torch.sigmoid(self.phone_head(h).squeeze(-1))  # (B, K)
        # Stress logits (B, K)
        stress_logits = self.stress_head(h).squeeze(-1)

        # Attentive mean + standard deviation pooling across valid phonemes
        attn_logits = self.utt_attn(h).squeeze(-1)  # (B, K)
        if pad_mask is not None:
            attn_logits = attn_logits.masked_fill(pad_mask, -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)  # (B, K, 1)
        utt_mean = torch.sum(h * attn_w, dim=1)                    # (B, d_model)
        utt_var = torch.sum(((h - utt_mean.unsqueeze(1)) ** 2) * attn_w, dim=1)
        utt_std = torch.sqrt(torch.clamp(utt_var, min=1e-6))
        utt_vec = torch.cat([utt_mean, utt_std], dim=-1)           # (B, 2*d_model)
        utt_scores = 10.0 * torch.sigmoid(self.utt_head(utt_vec))  # (B, 5)

        return phone_scores, stress_logits, utt_scores


class MiniGOPTONNXWrapper(nn.Module):
    """Batch-1 ONNX export wrapper (drops optional pad_mask for clean static graph)."""

    def __init__(self, scorer: MiniGOPTScorer):
        super().__init__()
        self.scorer = scorer

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.scorer(phone_features, phone_embeddings, phone_ids, pad_mask=None)


class MiniGOPTEnsembleONNXWrapper(nn.Module):
    """Single ONNX graph averaging K speaker-disjoint MiniGOPTScorer folds (~9.5 MB, <3 ms)."""

    def __init__(self, scorers: list[MiniGOPTScorer]):
        super().__init__()
        self.scorers = nn.ModuleList(scorers)

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ps_list, st_list, us_list = [], [], []
        for s in self.scorers:
            p, st, u = s(phone_features, phone_embeddings, phone_ids, pad_mask=None)
            ps_list.append(p)
            st_list.append(st)
            us_list.append(u)
        return (
            torch.stack(ps_list, dim=0).mean(dim=0),
            torch.stack(st_list, dim=0).mean(dim=0),
            torch.stack(us_list, dim=0).mean(dim=0),
        )


def pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable 1 - Pearson Correlation loss (directly optimizes speechocean762 PCC)."""
    if pred.numel() < 3:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    p = pred - pred.mean()
    t = target - target.mean()
    denom = torch.sqrt(torch.sum(p * p) * torch.sum(t * t) + eps)
    if denom.item() < 1e-5:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    return 1.0 - (torch.sum(p * t) / denom)


class MultiGranularityLoss(nn.Module):
    """Imbalance-aware loss specifically calibrated for speechocean762 label skew.

    Addresses the measured train distribution:
    - Only 5.4% of phones have accuracy < 1.0 -> inverse-frequency SmoothL1 + (1 - PCC).
    - Only 1.01% of words have wrong stress (5 vs 10) -> Focal BCE restricted to multi-syllable words.
    """

    def __init__(
        self,
        w_phone: float = 1.0,
        w_utt: float = 0.8,
        w_stress: float = 0.25,
        pcc_weight: float = 0.35,
        low_phone_boost: float = 4.0,
        mid_phone_boost: float = 2.0,
    ):
        super().__init__()
        self.w_phone = w_phone
        self.w_utt = w_utt
        self.w_stress = w_stress
        self.pcc_weight = pcc_weight
        self.low_phone_boost = low_phone_boost
        self.mid_phone_boost = mid_phone_boost

    def forward(
        self,
        phone_pred: torch.Tensor,
        phone_target: torch.Tensor,
        valid_mask: torch.Tensor,
        utt_pred: torch.Tensor,
        utt_target: torch.Tensor,
        stress_logits: Optional[torch.Tensor] = None,
        stress_target: Optional[torch.Tensor] = None,
        stress_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Phone accuracy loss (weighted SmoothL1 + PCC)
        vp = phone_pred[valid_mask]
        vt = phone_target[valid_mask]
        weights = torch.ones_like(vt)
        weights = torch.where(vt < 1.8, torch.full_like(vt, self.mid_phone_boost), weights)
        weights = torch.where(vt < 1.0, torch.full_like(vt, self.low_phone_boost), weights)
        raw_l1 = F.smooth_l1_loss(vp, vt, beta=0.25, reduction="none")
        loss_phone_reg = torch.sum(raw_l1 * weights) / torch.clamp(torch.sum(weights), min=1.0)
        loss_phone_pcc = pearson_corr_loss(vp, vt)
        loss_phone = loss_phone_reg + self.pcc_weight * loss_phone_pcc

        # 2. Utterance 5-axis loss (SmoothL1 on 0-10 normalized to 0-2 scale + mean PCC)
        loss_utt_reg = F.smooth_l1_loss(utt_pred / 5.0, utt_target / 5.0, beta=0.2)
        pcc_terms = [pearson_corr_loss(utt_pred[:, i], utt_target[:, i]) for i in range(4)]
        loss_utt_pcc = torch.stack(pcc_terms).mean()
        loss_utt = loss_utt_reg + self.pcc_weight * loss_utt_pcc

        # 3. Multi-syllable Focal BCE stress loss (target: 1.0=correct stress, 0.0=wrong stress)
        loss_stress = torch.tensor(0.0, device=phone_pred.device)
        if stress_logits is not None and stress_target is not None and stress_mask is not None:
            if torch.any(stress_mask):
                sl = stress_logits[stress_mask]
                st = stress_target[stress_mask]
                bce = F.binary_cross_entropy_with_logits(sl, st, reduction="none")
                pt = torch.exp(-bce)
                # Up-weight rare wrong-stress class (st == 0) heavily
                alpha = torch.where(st < 0.5, torch.full_like(st, 0.85), torch.full_like(st, 0.15))
                loss_stress = torch.mean(alpha * ((1.0 - pt) ** 2.0) * bce)

        total = self.w_phone * loss_phone + self.w_utt * loss_utt + self.w_stress * loss_stress
        return {
            "total": total,
            "phone": loss_phone.detach(),
            "utt": loss_utt.detach(),
            "stress": loss_stress.detach(),
        }


class Tier1SuperbMLP(nn.Module):
    """Pure-NumPy-exportable Tier 1 utterance head on active-speech mean+std pooled features."""

    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 5, dropout: float = 0.30):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.ln1(self.fc1(x))))
        return self.fc2(h)

    def export_numpy_dict(self, mean: np.ndarray, std: np.ndarray) -> Dict[str, object]:
        return {
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "fc1_weight": self.fc1.weight.detach().cpu().numpy().astype(np.float32).tolist(),
            "fc1_bias": self.fc1.bias.detach().cpu().numpy().astype(np.float32).tolist(),
            "ln1_weight": self.ln1.weight.detach().cpu().numpy().astype(np.float32).tolist(),
            "ln1_bias": self.ln1.bias.detach().cpu().numpy().astype(np.float32).tolist(),
            "fc2_weight": self.fc2.weight.detach().cpu().numpy().astype(np.float32).tolist(),
            "fc2_bias": self.fc2.bias.detach().cpu().numpy().astype(np.float32).tolist(),
        }
