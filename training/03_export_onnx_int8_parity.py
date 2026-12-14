"""Export OpenGOP checkpoints to ONNX FP32 + Dynamic INT8 and verify strict FP32 vs INT8 parity.

Selective INT8 quantization rule:
- Run `quant_pre_process` first when available.
- Quantize ONLY `MatMul` and `Gemm` weights to `QUInt8` (leaving Conv1d waveform
  extractor layers in FP32 so raw-audio phonetic resolution stays crisp).
- Verify direct FP32-ONNX vs INT8-ONNX parity on real held-out utterances (Gate: r >= 0.995).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import pearsonr

from opengop.audio import load_audio_16k
from opengop.phonemes import VOCAB_SIZE
from opengop.scorer import PHONE_FEATURE_DIM, PronunciationAssessor
from training.models import (
    MiniGOPTEnsembleONNXWrapper,
    MiniGOPTONNXWrapper,
    MiniGOPTScorer,
    OpenGOPBackboneCTC,
    UnifiedEncoderONNXWrapper,
)

try:
    from onnxruntime.quantization.shape_inference import quant_pre_process
except Exception:
    quant_pre_process = None


def safe_quantize_dynamic(
    fp32_path: Path,
    int8_path: Path,
    quant_mode: str = "selective",
) -> None:
    """Apply ORT quant_pre_process + dynamic QUInt8 quantization.

    quant_mode:
      - "selective" (default, recommended): Quantize ONLY MatMul & Gemm (keep Conv1d FP32).
      - "full" (paper ablation): Quantize Conv + MatMul + Gemm to measure Conv1d degradation.
    """
    src_for_quant = fp32_path
    pre_path = fp32_path.with_name(fp32_path.stem + "_pre.onnx")
    if quant_pre_process is not None:
        try:
            quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=False)
            src_for_quant = pre_path
            print(f"  quant_pre_process OK -> {pre_path.name}")
        except Exception as e:
            print(f"  quant_pre_process skipped ({type(e).__name__}: {str(e)[:120]}) -> quantizing FP32 directly")

    ops = ["MatMul", "Gemm"] if quant_mode == "selective" else ["MatMul", "Gemm", "Conv"]
    quantize_dynamic(
        model_input=str(src_for_quant),
        model_output=str(int8_path),
        op_types_to_quantize=ops,
        weight_type=QuantType.QUInt8,
    )
    if pre_path.exists():
        pre_path.unlink()


def _safe_torch_onnx_export(module: torch.nn.Module, args: tuple, out_path: Path, **kwargs) -> None:
    """Export using stable legacy TorchScript ONNX exporter across PyTorch 2.2–2.9+."""
    import inspect
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(out_path), **kwargs)


def export_encoder_onnx(
    backbone: OpenGOPBackboneCTC,
    out_dir: Path,
    opset: int = 17,
    quant_mode: str = "selective",
    export_full_int8_ablation: bool = False,
) -> Dict[str, object]:
    """Export unified CTC + Baked-SUPERB encoder to FP32 & Dynamic INT8 ONNX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone.eval().cpu()
    wrapper = UnifiedEncoderONNXWrapper(backbone).eval()

    dummy_wav = torch.randn(1, 32_000, dtype=torch.float32)  # 2 seconds @ 16 kHz
    fp32_path = out_dir / "encoder_ctc_superb_fp32.onnx"
    int8_path = out_dir / "encoder_ctc_superb_int8.onnx"

    print(f"Exporting FP32 encoder ONNX -> {fp32_path.name} ...")
    with torch.no_grad():
        _safe_torch_onnx_export(
            wrapper,
            (dummy_wav,),
            fp32_path,
            input_names=["input_values"],
            output_names=["ctc_logits", "superb_frames"],
            dynamic_axes={
                "input_values": {0: "batch", 1: "num_samples"},
                "ctc_logits": {0: "batch", 1: "num_frames"},
                "superb_frames": {0: "batch", 1: "num_frames"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(fp32_path))

    print(f"Quantizing encoder ({quant_mode}) -> {int8_path.name} ...")
    safe_quantize_dynamic(fp32_path, int8_path, quant_mode=quant_mode)
    onnx.checker.check_model(str(int8_path))

    res = {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
    }

    if export_full_int8_ablation:
        full_path = out_dir / "encoder_ctc_superb_full_int8.onnx"
        print(f"Exporting paper ablation Full INT8 (incl. Conv1d) -> {full_path.name} ...")
        safe_quantize_dynamic(fp32_path, full_path, quant_mode="full")
        res["full_int8_path"] = str(full_path)
        res["full_int8_mb"] = round(full_path.stat().st_size / 1e6, 2)

    return res


def export_mini_gopt_onnx(
    scorer_or_wrapper: torch.nn.Module,
    acoustic_dim: int,
    out_dir: Path,
    opset: int = 17,
) -> Dict[str, object]:
    """Export compact Mini-GOPT (single or 5-fold ensemble) to ONNX FP32."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scorer_or_wrapper.eval().cpu()
    if isinstance(scorer_or_wrapper, (MiniGOPTONNXWrapper, MiniGOPTEnsembleONNXWrapper)):
        wrapper = scorer_or_wrapper
    else:
        wrapper = MiniGOPTONNXWrapper(scorer_or_wrapper).eval()

    dummy_pf = torch.randn(1, 20, PHONE_FEATURE_DIM, dtype=torch.float32)
    dummy_pe = torch.randn(1, 20, acoustic_dim, dtype=torch.float32)
    dummy_pid = torch.full((1, 20), 5, dtype=torch.int64)

    out_path = out_dir / "mini_gopt_scorer.onnx"
    print(f"Exporting Mini-GOPT ONNX -> {out_path.name} ...")
    with torch.no_grad():
        _safe_torch_onnx_export(
            wrapper,
            (dummy_pf, dummy_pe, dummy_pid),
            out_path,
            input_names=["phone_features", "phone_embeddings", "phone_ids"],
            output_names=["phone_scores", "word_stress_logits", "utt_scores"],
            dynamic_axes={
                "phone_features": {0: "batch", 1: "num_phones"},
                "phone_embeddings": {0: "batch", 1: "num_phones"},
                "phone_ids": {0: "batch", 1: "num_phones"},
                "phone_scores": {0: "batch", 1: "num_phones"},
                "word_stress_logits": {0: "batch", 1: "num_phones"},
                "utt_scores": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(out_path))
    return {"mini_gopt_path": str(out_path), "mini_gopt_mb": round(out_path.stat().st_size / 1e6, 2)}


def verify_fp32_vs_int8_parity(
    export_dir: Path,
    eval_samples: List[tuple[Path, str]],
    num_threads: int = 2,
) -> Dict[str, float]:
    """Compare FP32-ONNX vs INT8-ONNX outputs directly on real audio samples."""
    cfg_path = export_dir / "model_config.json"
    base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    fp32_cfg = dict(base_cfg, encoder_onnx="encoder_ctc_superb_fp32.onnx")
    int8_cfg = dict(base_cfg, encoder_onnx="encoder_ctc_superb_int8.onnx")

    def _build_assessor(cfg: dict) -> PronunciationAssessor:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        enc = ort.InferenceSession(str(export_dir / cfg["encoder_onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
        gopt_p = export_dir / cfg.get("mini_gopt_onnx", "mini_gopt_scorer.onnx")
        gopt = ort.InferenceSession(str(gopt_p), sess_options=opts, providers=["CPUExecutionProvider"]) if gopt_p.exists() else None
        t1_p = export_dir / cfg.get("tier1_head_json", "tier1_utterance_head.json")
        t1 = json.loads(t1_p.read_text(encoding="utf-8")) if t1_p.exists() else None
        return PronunciationAssessor(enc, cfg, mini_gopt_session=gopt, tier1_head=t1)

    a_fp32 = _build_assessor(fp32_cfg)
    a_int8 = _build_assessor(int8_cfg)

    fp32_utt, int8_utt = [], []
    fp32_ph, int8_ph = [], []
    lat_fp32, lat_int8 = [], []

    for wav_path, text in eval_samples:
        wav = load_audio_16k(wav_path)
        t0 = time.perf_counter()
        r32 = a_fp32.assess((wav, 16_000), text=text)
        lat_fp32.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        r8 = a_int8.assess((wav, 16_000), text=text)
        lat_int8.append((time.perf_counter() - t1) * 1000.0)

        fp32_utt.append(r32.utterance.total)
        int8_utt.append(r8.utterance.total)
        for w32, w8 in zip(r32.words, r8.words):
            for p32, p8 in zip(w32.phonemes, w8.phonemes):
                fp32_ph.append(p32.score_0_2)
                int8_ph.append(p8.score_0_2)

    utt_r = float(pearsonr(fp32_utt, int8_utt)[0]) if len(fp32_utt) >= 3 and np.std(fp32_utt) > 1e-6 else 1.0
    ph_r = float(pearsonr(fp32_ph, int8_ph)[0]) if len(fp32_ph) >= 3 and np.std(fp32_ph) > 1e-6 else 1.0
    utt_mae = float(np.mean(np.abs(np.array(fp32_utt) - np.array(int8_utt))))
    ph_mae = float(np.mean(np.abs(np.array(fp32_ph) - np.array(int8_ph))))

    report = {
        "n_utts": len(eval_samples),
        "n_phones": len(fp32_ph),
        "utt_total_pearson_r": round(utt_r, 5),
        "utt_total_mae_delta": round(utt_mae, 4),
        "phone_pearson_r": round(ph_r, 5),
        "phone_mae_delta": round(ph_mae, 4),
        "median_latency_fp32_ms": round(float(np.median(lat_fp32)), 1),
        "median_latency_int8_ms": round(float(np.median(lat_int8)), 1),
        "parity_gate_pass": bool(utt_r >= 0.995 and ph_r >= 0.985 and utt_mae < 0.08 and ph_mae < 0.02),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OpenGOP PyTorch checkpoints to ONNX INT8")
    parser.add_argument("--backbone-id", default="facebook/hubert-base-ls960")
    parser.add_argument("--model-name", default="opengop-hubert-base-int8")
    parser.add_argument("--backbone-ckpt", required=True, help="Path to Stage 1/2 OpenGOPBackboneCTC .pt")
    parser.add_argument("--mini-gopt-ckpt", default=None, help="Optional path to Stage 2 MiniGOPTScorer .pt")
    parser.add_argument("--tier1-json", default=None, help="Optional path to tier1_utterance_head.json")
    parser.add_argument("--out-dir", required=True, help="Destination ONNX model directory")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep FP32 ONNX next to INT8 after parity check")
    parser.add_argument("--quant-mode", choices=["selective", "full"], default="selective")
    parser.add_argument("--paper-quant-ablation", action="store_true", help="Also export & benchmark Full INT8 (incl. Conv1d) for Paper Table 3")
    parser.add_argument("--so762-dir", default=None, help="Optional speechocean762 dir for live parity check")
    parser.add_argument("--parity-n", type=int, default=40, help="Number of test samples for FP32 vs INT8 parity")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = OpenGOPBackboneCTC(backbone_id=args.backbone_id, pretrained=False)
    state = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=True)
    backbone.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state, strict=True)
    enc_info = export_encoder_onnx(
        backbone,
        out_dir,
        quant_mode=args.quant_mode,
        export_full_int8_ablation=args.paper_quant_ablation,
    )

    gopt_info: Dict[str, object] = {}
    if args.mini_gopt_ckpt:
        g_state = torch.load(args.mini_gopt_ckpt, map_location="cpu", weights_only=False)
        if "ensemble_state_dicts" in g_state:
            scorers = []
            for sd in g_state["ensemble_state_dicts"]:
                sc = MiniGOPTScorer(acoustic_dim=backbone.hidden_size)
                sc.load_state_dict(sd, strict=True)
                scorers.append(sc.eval())
            print(f"Exporting {len(scorers)}-fold Mini-GOPT Ensemble ONNX...")
            gopt_info = export_mini_gopt_onnx(MiniGOPTEnsembleONNXWrapper(scorers), backbone.hidden_size, out_dir)
        else:
            scorer = MiniGOPTScorer(acoustic_dim=backbone.hidden_size)
            scorer.load_state_dict(g_state["model_state_dict"] if "model_state_dict" in g_state else g_state, strict=True)
            gopt_info = export_mini_gopt_onnx(scorer, backbone.hidden_size, out_dir)

    if args.tier1_json:
        shutil.copy2(args.tier1_json, out_dir / "tier1_utterance_head.json")

    cfg = {
        "schema_version": "opengop_v1",
        "model_name": args.model_name,
        "backbone": args.backbone_id,
        "hidden_dim": backbone.hidden_size,
        "vocab_size": VOCAB_SIZE,
        "frame_ms": 20.0,
        "encoder_onnx": "encoder_ctc_superb_int8.onnx",
        "mini_gopt_onnx": "mini_gopt_scorer.onnx",
        "tier1_head_json": "tier1_utterance_head.json",
        "license": "Apache-2.0",
        "artifact_sizes_mb": {
            "encoder_fp32_mb": enc_info["fp32_mb"],
            "encoder_int8_mb": enc_info["int8_mb"],
            "mini_gopt_mb": gopt_info.get("mini_gopt_mb", 0.0),
        },
    }
    (out_dir / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    parity_report: Optional[Dict[str, float]] = None
    if args.so762_dir:
        so_dir = Path(args.so762_dir)
        scores = json.loads((so_dir / "resource/scores.json").read_text(encoding="utf-8"))
        samples = []
        for line in (so_dir / "test/wav.scp").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            uid, rel = line.split(None, 1)
            fp = so_dir / rel.strip()
            if fp.exists() and uid in scores:
                samples.append((fp, scores[uid]["text"]))
            if len(samples) >= args.parity_n:
                break
        parity_report = verify_fp32_vs_int8_parity(out_dir, samples)
        (out_dir / "onnx_parity_report.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")
        print("FP32 vs INT8 Parity Report:", json.dumps(parity_report, indent=2))

    if not args.keep_fp32:
        fp32_file = out_dir / "encoder_ctc_superb_fp32.onnx"
        if fp32_file.exists():
            fp32_file.unlink()
            print("Removed temporary FP32 ONNX (pass --keep-fp32 to retain).")

    print(f"Export complete -> {out_dir}")


if __name__ == "__main__":
    main()
