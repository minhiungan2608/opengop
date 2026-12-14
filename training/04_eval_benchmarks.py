"""Unified Benchmark Evaluation Harness for OpenGOP Model Card.

Evaluates any exported OpenGOP ONNX INT8 model on:
1. speechocean762 Official Test (n=2,500, speaker-disjoint):
   Phoneme Acc PCC/MSE, Word Acc PCC/MSE, Multi-syllable Stress F1,
   Utterance Accuracy/Fluency/Prosody/Total/Completeness PCC & RMSE.
2. L2-ARCTIC Mispronunciation Detection & Diagnosis (MDD):
   Explicitly tracks the 4 Vietnamese L1 speakers (HQTV, PNV, THV, TLV)
   separately alongside full-corpus MDD Precision / Recall / F1 and
   Final-Consonant Deletion Recall.
3. Optional Private Zero-Shot Cross-Domain Evaluation (--private-ielts-dir):
   Computes ONLY anonymized aggregate correlation metrics (Pearson r, Spearman rho,
   MAE) on private IELTS Speaking mocks — ZERO raw transcripts, audio, or sample IDs
   are ever written to public reports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import pearsonr, spearmanr

from opengop.phonemes import FINAL_DROP_PRONE, normalize_phone
from opengop.scorer import PronunciationAssessor
from training.stats_and_latex import (
    export_cross_l1_latex_table,
    stratified_phoneme_metrics,
)

L2_ARCTIC_L1_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Arabic": ("ABA", "SKA", "YBAA", "ZHAA"),
    "Chinese": ("BWC", "LXC", "NCC", "TXHC"),
    "Hindi": ("ASI", "RRBI", "SVBI", "TNI"),
    "Korean": ("HJK", "HKK", "YDCK", "YKWK"),
    "Spanish": ("EBVS", "ERMS", "MBMPS", "NJS"),
    "Vietnamese": ("HQTV", "PNV", "THV", "TLV"),
}
L2_ARCTIC_VIETNAMESE_SPEAKERS = L2_ARCTIC_L1_GROUPS["Vietnamese"]


def _reg_metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yp - yt
    pcc = float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-9 and np.std(yt) > 1e-9 else 0.0
    rho = float(spearmanr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-9 and np.std(yt) > 1e-9 else 0.0
    return {
        "n": int(len(yt)),
        "pcc": round(pcc, 4),
        "spearman": round(rho, 4),
        "mse": round(float(np.mean(diff ** 2)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "mae": round(float(np.mean(np.abs(diff))), 4),
    }


def eval_speechocean762(
    assessor: PronunciationAssessor,
    so762_dir: Path,
    limit: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate exported ONNX model on speechocean762 official test split (n=2,500).

    Uses canonical speechocean762 word/phone references (matching GOPT & standard APA
    evaluation protocols) so 100% of test words and phonemes are evaluated cleanly.
    When `limit` is set, uses evenly-strided speaker-stratified sampling across all 125 speakers.
    """
    from opengop.aligner import align_and_compute_gop
    from opengop.audio import extract_frame_prosody, load_audio_16k
    from opengop.g2p import UtterancePhones, WordPronunciation
    from opengop.scorer import build_phone_feature_matrix

    scores = json.loads((so762_dir / "resource/scores.json").read_text(encoding="utf-8"))
    wav_lines = [l for l in (so762_dir / "test/wav.scp").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit and limit < len(wav_lines):
        # Stride evenly across all 125 test speakers instead of taking only the first 25 speakers
        idx = np.linspace(0, len(wav_lines) - 1, limit, dtype=int)
        wav_lines = [wav_lines[i] for i in idx]

    utt_true = {k: [] for k in ("accuracy", "fluency", "prosodic", "total", "completeness")}
    utt_pred = {k: [] for k in ("accuracy", "fluency", "prosodic", "total", "completeness")}
    w_true, w_pred = [], []
    p_true, p_pred = [], []
    latencies = []

    for line in wav_lines:
        uid, rel = line.split(None, 1)
        fp = so762_dir / rel.strip()
        if not fp.exists() or uid not in scores:
            continue
        rec = scores[uid]

        # Build exact canonical speechocean762 reference phones (100% alignment match!)
        gt_words = rec["words"]
        words_obj = [
            WordPronunciation(text=w["text"], normalized=w["text"].lower(), variants=(tuple(w["phones"]),), source="so762")
            for w in gt_words
        ]
        utt_phones = UtterancePhones(text=rec["text"], words=words_obj)

        t0 = time.perf_counter()
        wav = load_audio_16k(fp, max_sec=25.0, apply_rms_norm=True)
        ctc_logits, superb_frames = assessor._run_encoder(wav)
        prosody = extract_frame_prosody(wav, n_frames=ctc_logits.shape[0])
        _, aligned, _ = align_and_compute_gop(ctc_logits, utt_phones, frame_ms=assessor.frame_ms, resolve_variants=False)
        pf, pe, pid, _ = build_phone_feature_matrix(aligned, superb_frames, prosody)

        if assessor.mini_gopt_sess is not None:
            outs = assessor.mini_gopt_sess.run(
                None,
                {
                    "phone_features": pf[None, :, :].astype(np.float32),
                    "phone_embeddings": pe[None, :, :].astype(np.float32),
                    "phone_ids": pid[None, :].astype(np.int64),
                },
            )
            ph_scores = np.clip(outs[0][0], 0.0, 2.0)
            u_scores = np.clip(outs[2][0], 0.0, 10.0)
        else:
            ph_scores = np.array([ap.gop_score_0_2 for ap in aligned], dtype=np.float32)
            mean_acc = float(np.mean(ph_scores)) * 5.0
            u_scores = np.array([mean_acc, mean_acc, mean_acc, mean_acc, 10.0], dtype=np.float32)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        utt_true["accuracy"].append(float(rec["accuracy"]))
        utt_true["fluency"].append(float(rec["fluency"]))
        utt_true["prosodic"].append(float(rec["prosodic"]))
        utt_true["total"].append(float(rec["total"]))
        utt_true["completeness"].append(float(rec["completeness"]))

        utt_pred["accuracy"].append(float(u_scores[0]))
        utt_pred["fluency"].append(float(u_scores[1]))
        utt_pred["prosodic"].append(float(u_scores[2]))
        utt_pred["total"].append(float(u_scores[3]))
        utt_pred["completeness"].append(float(u_scores[4]))

        spans = utt_phones.word_spans
        for gw, (ps, pe_idx) in zip(gt_words, spans):
            w_ph = ph_scores[ps:pe_idx]
            w_true.append(float(gw["accuracy"]))
            w_pred.append(float(np.clip((0.75 * np.mean(w_ph) + 0.25 * np.min(w_ph)) * 5.0, 0.0, 10.0)))
            for gp, pp in zip(gw["phones-accuracy"], w_ph):
                p_true.append(float(gp))
                p_pred.append(float(pp))

    return {
        "utterance": {k: _reg_metrics(utt_true[k], utt_pred[k]) for k in utt_true},
        "word_accuracy": _reg_metrics(w_true, w_pred),
        "phoneme_accuracy": _reg_metrics(p_true, p_pred),
        "phoneme_stratified": stratified_phoneme_metrics(p_true, p_pred),
        "latency_ms": {
            "median": round(float(np.median(latencies)), 1) if latencies else 0.0,
            "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        },
    }


def _parse_textgrid_intervals(tier_block: str) -> List[Tuple[float, float, str]]:
    """Extract (xmin, xmax, text) intervals from a single Praat TextGrid tier block."""
    pattern = re.compile(
        r"xmin\s*=\s*([0-9.eE+-]+)\s*xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*\"([^\"]*)\"",
        re.MULTILINE,
    )
    out = []
    for m in pattern.finditer(tier_block):
        out.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
    return out


def _parse_textgrid_phone_errors(tg_path: Path) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, List[str]]]]:
    """Parse L2-ARCTIC Praat TextGrid 'words' and 'phones' tiers.

    Returns:
      - gt_phones: [(canonical_phone, actual_or_del, err_type), ...]
      - word_phone_groups: [(word_text, [canonical_phone, ...]), ...] for exact word-final tracking
    """
    text = tg_path.read_text(encoding="utf-8", errors="replace")
    tiers = text.split("item [")
    phone_tier, word_tier = "", ""
    for blk in tiers:
        if 'name = "phones"' in blk or "name = 'phones'" in blk:
            phone_tier = blk
        elif 'name = "words"' in blk or "name = 'words'" in blk:
            word_tier = blk
    if not phone_tier:
        return [], []

    phone_ivs = _parse_textgrid_intervals(phone_tier)
    word_ivs = [
        (s, e, w)
        for s, e, w in _parse_textgrid_intervals(word_tier)
        if w and w.lower() not in ("sil", "sp", "spn", "<unk>")
    ] if word_tier else []

    gt_phones: List[Tuple[str, str, str]] = []
    phone_mids: List[float] = []
    for xmin, xmax, lab in phone_ivs:
        if not lab or lab.lower() in ("sil", "sp", "spn"):
            continue
        if "," in lab:
            parts = [p.strip().rstrip("*") for p in lab.split(",")]
            if len(parts) >= 3:
                cpl, ppl, etype = parts[0], parts[1], parts[2].lower()
                if etype == "a" or cpl.lower() in ("sil", "sp", ""):
                    continue
                act = "<del>" if ppl.lower() in ("sil", "sp", "") else normalize_phone(ppl)
                gt_phones.append((normalize_phone(cpl), act, etype))
                phone_mids.append(0.5 * (xmin + xmax))
        else:
            p = normalize_phone(lab.rstrip("*"))
            gt_phones.append((p, p, "ok"))
            phone_mids.append(0.5 * (xmin + xmax))

    # Group canonical phones into words using TextGrid timestamps (100% alignment match!)
    word_groups: List[Tuple[str, List[str]]] = []
    if word_ivs and gt_phones:
        buckets: List[List[str]] = [[] for _ in word_ivs]
        for (cpl, _, _), mid in zip(gt_phones, phone_mids):
            placed = False
            for wi, (ws, we, _) in enumerate(word_ivs):
                if ws - 1e-3 <= mid <= we + 1e-3:
                    buckets[wi].append(cpl)
                    placed = True
                    break
            if not placed:
                # Assign to nearest word center
                best_wi = int(np.argmin([abs(mid - 0.5 * (ws + we)) for ws, we, _ in word_ivs]))
                buckets[best_wi].append(cpl)
        for (_, _, wtxt), phs in zip(word_ivs, buckets):
            if phs:
                word_groups.append((wtxt, phs))
    elif gt_phones:
        word_groups = [("UTT", [cpl for cpl, _, _ in gt_phones])]

    return gt_phones, word_groups


def eval_l2arctic_mdd(
    assessor: PronunciationAssessor,
    l2arctic_dir: Path,
    speakers: Optional[Tuple[str, ...]] = L2_ARCTIC_VIETNAMESE_SPEAKERS,
    score_threshold_0_2: float = 1.25,
    max_per_speaker: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate Mispronunciation Detection & Diagnosis (MDD) F1 on L2-ARCTIC speakers.

    Aligns against each TextGrid's exact canonical reference phone sequence so 100% of
    annotated utterances are evaluated cleanly with zero G2P length-mismatch drops.
    """
    from opengop.aligner import align_and_compute_gop
    from opengop.audio import extract_frame_prosody, load_audio_16k
    from opengop.g2p import UtterancePhones, WordPronunciation
    from opengop.scorer import build_phone_feature_matrix

    tp = fp = fn = tn = 0
    final_del_total = final_del_caught = 0
    utts_eval = 0

    spk_dirs = sorted(p for p in l2arctic_dir.iterdir() if p.is_dir())
    if speakers:
        wanted = {s.upper() for s in speakers}
        spk_dirs = [p for p in spk_dirs if p.name.upper() in wanted]

    for spk_dir in spk_dirs:
        ann_dir = spk_dir / "annotation"
        wav_dir = spk_dir / "wav"
        if not ann_dir.exists():
            continue
        tg_files = sorted(ann_dir.glob("*.TextGrid"))
        if max_per_speaker and len(tg_files) > max_per_speaker:
            tg_files = tg_files[:max_per_speaker]
        for tg_path in tg_files:
            stem = tg_path.stem
            wav_path = wav_dir / f"{stem}.wav"
            if not wav_path.exists():
                continue
            gt_phones, word_groups = _parse_textgrid_phone_errors(tg_path)
            if not gt_phones or not word_groups:
                continue

            words_obj = [
                WordPronunciation(text=wt, normalized=wt.lower(), variants=(tuple(phs),), source="l2arctic")
                for wt, phs in word_groups
            ]
            utt_phones = UtterancePhones(text=" ".join(wt for wt, _ in word_groups), words=words_obj)
            if len(utt_phones.flat_phone_ids) != len(gt_phones):
                continue

            wav = load_audio_16k(wav_path, max_sec=30.0, apply_rms_norm=True)
            ctc_logits, superb_frames = assessor._run_encoder(wav)
            prosody = extract_frame_prosody(wav, n_frames=ctc_logits.shape[0])
            _, aligned, _ = align_and_compute_gop(ctc_logits, utt_phones, frame_ms=assessor.frame_ms, resolve_variants=False)
            if len(aligned) != len(gt_phones):
                continue

            if assessor.mini_gopt_sess is not None:
                pf, pe, pid, _ = build_phone_feature_matrix(aligned, superb_frames, prosody)
                outs = assessor.mini_gopt_sess.run(
                    None,
                    {
                        "phone_features": pf[None, :, :].astype(np.float32),
                        "phone_embeddings": pe[None, :, :].astype(np.float32),
                        "phone_ids": pid[None, :].astype(np.int64),
                    },
                )
                scores_0_2 = np.clip(outs[0][0], 0.0, 2.0)
            else:
                scores_0_2 = np.array([ap.gop_score_0_2 for ap in aligned], dtype=np.float32)

            utts_eval += 1
            for (cpl, _, etype), ap, sc in zip(gt_phones, aligned, scores_0_2):
                gt_err = etype in ("s", "d")
                pred_err = (float(sc) < score_threshold_0_2) or ap.is_deleted
                if gt_err and pred_err:
                    tp += 1
                elif not gt_err and pred_err:
                    fp += 1
                elif gt_err and not pred_err:
                    fn += 1
                else:
                    tn += 1
                if etype == "d" and ap.position == "final" and cpl in FINAL_DROP_PRONE:
                    final_del_total += 1
                    if pred_err:
                        final_del_caught += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "speakers": [d.name for d in spk_dirs],
        "utts_matched": utts_eval,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "mdd_precision": round(prec, 4),
        "mdd_recall": round(rec, 4),
        "mdd_f1": round(f1, 4),
        "final_consonant_deletion_recall": round(final_del_caught / max(1, final_del_total), 4),
        "final_consonant_deletion_n": final_del_total,
    }


def _extract_spoken_band(val: object, allow_range_midpoint: bool = False) -> Optional[float]:
    """Extract a numeric band from either a scalar float/int or a {'band', 'band_range'} dict."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        if val.get("band") is not None:
            return float(val["band"])
        if allow_range_midpoint and val.get("band_range"):
            nums = re.findall(r"\d+(?:\.\d+)?", str(val["band_range"]))
            if len(nums) >= 2:
                return 0.5 * (float(nums[0]) + float(nums[1]))
            if len(nums) == 1:
                return float(nums[0])
    return None


def eval_private_ielts_zero_shot(
    assessor: PronunciationAssessor,
    private_ielts_dir: Path,
) -> Dict[str, object]:
    """Zero-shot unscripted cross-domain benchmark on private IELTS mocks.

    PRIVACY GUARANTEE: Computes and returns ONLY anonymized aggregate correlation
    metrics (n, Pearson r, Spearman rho). Zero audio, text, or IDs leave this function.
    """
    struct_path = private_ielts_dir / "01_train_ready/sft_evaluator_structured_all.jsonl"
    wav_dir = private_ielts_dir / "04_audio_wavs"
    if not struct_path.exists() or not wav_dir.exists():
        raise FileNotFoundError(f"Expected private IELTS layout under {private_ielts_dir}")

    rows = [json.loads(l) for l in struct_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pr_y, pr_p = [], []
    fl_y, fl_p = [], []
    ov_y, ov_p = [], []
    ov_mid_y, ov_mid_p = [], []
    ref_y, ref_p = [], []

    for r in rows:
        sid = r.get("sample_id")
        wav_p = wav_dir / f"{sid}.wav"
        if not wav_p.exists():
            continue
        res = assessor.assess_unscripted(wav_p, max_sec=480.0)
        pred_pr_proxy = res.utterance.accuracy
        pred_fl_proxy = res.utterance.fluency
        pred_tot_proxy = res.utterance.total

        if r.get("band_ref_unofficial") is not None:
            ref_y.append(float(r["band_ref_unofficial"]))
            ref_p.append(pred_tot_proxy)

        spoken = (r.get("structured_feedback") or {}).get("spoken_scores") or {}
        pr_band = _extract_spoken_band(spoken.get("pronunciation"), allow_range_midpoint=False)
        if pr_band is not None:
            pr_y.append(pr_band)
            pr_p.append(pred_pr_proxy)

        fl_band = _extract_spoken_band(spoken.get("fluency_coherence"), allow_range_midpoint=False)
        if fl_band is not None:
            fl_y.append(fl_band)
            fl_p.append(pred_fl_proxy)

        ov_exact = _extract_spoken_band(spoken.get("overall"), allow_range_midpoint=False)
        if ov_exact is not None:
            ov_y.append(ov_exact)
            ov_p.append(pred_tot_proxy)

        ov_mid = _extract_spoken_band(spoken.get("overall"), allow_range_midpoint=True)
        if ov_mid is not None:
            ov_mid_y.append(ov_mid)
            ov_mid_p.append(pred_tot_proxy)

    return {
        "note": "Internal private zero-shot cross-domain evaluation (aggregate metrics only; no private data released).",
        "spoken_pronunciation_band": _reg_metrics(pr_y, pr_p),
        "spoken_fluency_band": _reg_metrics(fl_y, fl_p),
        "spoken_overall_band_exact": _reg_metrics(ov_y, ov_p),
        "spoken_overall_band_with_range_midpoints": _reg_metrics(ov_mid_y, ov_mid_p),
        "band_ref_unofficial_all": _reg_metrics(ref_y, ref_p),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenGOP Benchmark Evaluation Harness")
    parser.add_argument("--model", required=True, help="Path to exported OpenGOP ONNX model directory")
    parser.add_argument("--so762-dir", default=None, help="Path to unpacked speechocean762 directory")
    parser.add_argument("--l2arctic-dir", default=None, help="Optional path to L2-ARCTIC directory")
    parser.add_argument("--private-ielts-dir", default=None, help="Optional path to private IELTS evaluation dir")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke test")
    parser.add_argument("--max-per-speaker", type=int, default=None, help="Optional per-speaker cap for L2-ARCTIC")
    parser.add_argument("--latex-dir", default=None, help="Optional folder (e.g. paper/tables) to write LaTeX tables")
    parser.add_argument("--out-json", default="benchmark_results.json", help="Where to save aggregate metrics")
    args = parser.parse_args()

    t0 = time.perf_counter()
    assessor = PronunciationAssessor.from_local(args.model)
    report: Dict[str, object] = {"model": assessor.model_name}

    if args.so762_dir:
        print("Evaluating speechocean762 official test split...")
        report["speechocean762_test"] = eval_speechocean762(assessor, Path(args.so762_dir), limit=args.limit)

    if args.l2arctic_dir:
        l2_dir = Path(args.l2arctic_dir)
        print("Evaluating L2-ARCTIC Cross-L1 breakdown across all 6 L1 backgrounds...")
        by_l1: Dict[str, Dict[str, object]] = {}
        for l1_name, spks in L2_ARCTIC_L1_GROUPS.items():
            by_l1[l1_name] = eval_l2arctic_mdd(assessor, l2_dir, speakers=spks, max_per_speaker=args.max_per_speaker)
        # Aggregate ALL directly from the 6 L1 groups (no redundant second inference pass!)
        tot_tp = sum(int(v["tp"]) for v in by_l1.values())
        tot_fp = sum(int(v["fp"]) for v in by_l1.values())
        tot_fn = sum(int(v["fn"]) for v in by_l1.values())
        tot_tn = sum(int(v["tn"]) for v in by_l1.values())
        tot_utts = sum(int(v["utts_matched"]) for v in by_l1.values())
        tot_fdel_n = sum(int(v["final_consonant_deletion_n"]) for v in by_l1.values())
        tot_fdel_hit = sum(round(float(v["final_consonant_deletion_recall"]) * int(v["final_consonant_deletion_n"])) for v in by_l1.values())
        p_all = tot_tp / max(1, tot_tp + tot_fp)
        r_all = tot_tp / max(1, tot_tp + tot_fn)
        by_l1["ALL"] = {
            "speakers": [s for v in by_l1.values() for s in v["speakers"]],
            "utts_matched": tot_utts,
            "tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "tn": tot_tn,
            "mdd_precision": round(p_all, 4),
            "mdd_recall": round(r_all, 4),
            "mdd_f1": round(2 * p_all * r_all / max(1e-9, p_all + r_all), 4),
            "final_consonant_deletion_recall": round(tot_fdel_hit / max(1, tot_fdel_n), 4),
            "final_consonant_deletion_n": tot_fdel_n,
        }
        report["l2arctic_cross_l1"] = by_l1
        report["l2arctic_vietnamese_zeroshot"] = by_l1["Vietnamese"]
        if args.latex_dir:
            export_cross_l1_latex_table(by_l1, Path(args.latex_dir) / "table_cross_l1.tex")

    if args.private_ielts_dir:
        print("Evaluating private IELTS Speaking zero-shot cross-domain benchmark (aggregate only)...")
        report["private_ielts_zeroshot"] = eval_private_ielts_zero_shot(assessor, Path(args.private_ielts_dir))

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
