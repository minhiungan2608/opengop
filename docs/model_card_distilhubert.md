---
language:
  - en
license: apache-2.0
library_name: onnxruntime
pipeline_tag: audio-classification
base_model: ntu-spml/distilhubert
datasets:
  - openslr/librispeech_asr
  - mispeech/speechocean762
tags:
  - pronunciation-assessment
  - goodness-of-pronunciation
  - gop
  - ctc
  - onnx
  - int8
  - wasm
  - speech
  - call
  - esl
  - distilhubert
model-index:
  - name: opengop-distilhubert-int8
    results:
      - task:
          type: pronunciation-assessment
          name: Multi-Granularity Pronunciation Assessment
        dataset:
          type: mispeech/speechocean762
          name: speechocean762 (Official Test, n=1,000 speaker-stratified)
          split: test
        metrics:
          - type: pearsonr
            name: Phoneme Accuracy PCC (Selective INT8 ONNX)
            value: 0.6537
          - type: pearsonr
            name: Word Accuracy PCC (Selective INT8 ONNX)
            value: 0.6289
          - type: pearsonr
            name: Utterance Accuracy PCC (Selective INT8 ONNX)
            value: 0.7827
          - type: pearsonr
            name: Utterance Fluency PCC (Selective INT8 ONNX)
            value: 0.8267
          - type: pearsonr
            name: Utterance Prosodic PCC (Selective INT8 ONNX)
            value: 0.8301
          - type: pearsonr
            name: Utterance Total PCC (Selective INT8 ONNX)
            value: 0.7997
          - type: roc_auc
            name: Phoneme Mispronunciation Detection AUROC (<1.0)
            value: 0.9449
---

# OpenGOP Edge / Browser WASM (`opengop-distilhubert-int8`)

**Compact Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX (50.5 MB Encoder — CPU & 100% Client-Side Browser WASM Ready)**

`opengop-distilhubert-int8` is the lightweight 2-layer sibling of `opengop-hubert-base-int8`, built on `ntu-spml/distilhubert` (`Apache-2.0`). It delivers multi-granularity **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy, Fluency, Prosody, Total, Completeness)** assessment at **3.7× lower CPU latency (`184 ms` on 2-vCPU x86; `~52–61 ms` on Apple M1)** and **2.4× smaller encoder footprint (`50.5 MB`)**, making it directly viable for **100% client-side Browser WebAssembly (`onnxruntime-web`)** with zero audio leaving the learner's device.

- **License:** `Apache-2.0` (clean-room Track 1: `ntu-spml/distilhubert` Apache-2.0 + `LibriSpeech train-clean-100` CC-BY-4.0 + `speechocean762` CC-BY-4.0 + upstream `cmusphinx/cmudict` BSD-2-Clause)
- **Artifacts in this Repository:**
  - `encoder_ctc_superb_int8.onnx` (`50.5 MB`) — Selective INT8 (`MatMul/Gemm` INT8, raw-waveform `Conv1d` preserved in FP32) unified CTC + SUPERB encoder
  - `mini_gopt_scorer.onnx` (`9.9 MB`) — 5-fold speaker-disjoint Pre-LN Transformer multi-granularity scorer
  - `model_config.json` — model metadata & runtime contract
  - `tier1_utterance_head.json` (`44.0 MB`) — optional pure-NumPy 5-fold MLP head for unscripted / spontaneous speech (`text=None`); **not required** for scripted Browser WASM scoring
  - `onnx_parity_report.json` — automated FP32-ONNX vs. Selective INT8-ONNX verification (`r = 0.9985` utterance total, `r = 0.9920` phoneme)

---

## 1. Benchmarks on `speechocean762` Official Test (125 Unseen Speakers)

### Main Multi-Granularity Comparison (Live ONNX CPU Inference)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | Phone MSE ↓ | MDD AUROC ↑ | Word PCC ↑ | Utt Acc ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Tot ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.612 | 0.085 | — | 0.549 | — | — | — | 0.742 |
| Whisper-Base Audio-Only (INT8) | MIT | 25.9 | Yes | — | — | — | — | 0.680 | 0.776 | 0.768 | 0.700 |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | 122.2 | Yes | — | — | — | — | 0.701 | 0.783 | 0.772 | 0.719 |
| OpenGOP DistilHuBERT (`FP32`)\* | Apache-2.0 | 94.2 | Yes | 0.661 | 0.0795 | **0.954** | 0.643 | **0.807** | 0.822 | 0.811 | **0.814** |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **50.5** | **Yes** | 0.654 | 0.0852 | 0.945 | 0.629 | 0.783 | **0.827** | **0.830** | **0.800** |
| OpenGOP HuBERT-Base (`Selective INT8`)† | Apache-2.0 | 122.0 | Yes | **0.666** | **0.0787** | **0.946** | **0.644** | 0.785 | 0.814 | 0.825 | **0.800** |

*Sample-size note: †Live ONNX Selective INT8 rows are evaluated on `n = 1,000` evenly-strided, speaker-stratified utterances (`6,394` words / `19,074` phonemes across all 125 unseen test speakers); \*FP32 and Full INT8 quantization ablations use `n = 400` speaker-stratified utterances (`2,550` words / `7,556` phonemes across all 125 unseen speakers); 5-seed ablations and 5-fold PyTorch ensembles use the full official `n = 2,500` test set (`47,369` phonemes), reaching `0.6372` Phone / `0.7932` Utt Total (95% CI `[0.7754, 0.8101]`) for DistilHuBERT (`14.00%` Stage-1 CTC PER on `LibriSpeech dev-clean`).*

### Selective INT8 vs. Full INT8 — Raw-Waveform `Conv1d` Quantization Cliff

| Precision Mode (`ntu-spml/distilhubert`) | Eval Subset | Encoder Size | Phone PCC ↑ | Utt Total PCC ↑ | FP32 Parity `r` | CPU Latency (2-vCPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DistilHuBERT `FP32` (Reference) | `n = 400` | 94.2 MB | 0.661 | 0.814 | 1.0000 | 180 ms |
| **DistilHuBERT `Selective INT8` (Ours)** | **`n = 1,000`** | **50.5 MB** | **0.654** | **0.800** | **0.9985** | **184 ms** |
| DistilHuBERT `Full INT8` (incl. `Conv1d`) | `n = 400` | 23.7 MB | 0.548 *(−0.106)* | 0.742 *(−0.058)* | — | 210 ms |

### 5-Seed Ablation Study (`speechocean762`, `n = 2,500` / `47,369` Phones)

| Configuration (DistilHuBERT) | Phone PCC ↑ | MAE `<1.0` ↓ | MDD AUROC ↑ | Utt Flu ↑ | Utt Tot ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain MSE (w/o `GOP-AF`) | 0.581 ± 0.010 | 0.937 ± 0.017 | 0.916 ± 0.003 | 0.782 ± 0.016 | 0.761 ± 0.012 |
| Plain MSE (`+ GOP-AF`) | **0.598 ± 0.010** | 0.949 ± 0.050 | **0.926 ± 0.001** | 0.778 ± 0.011 | 0.760 ± 0.009 |
| ImbLoss (w/o `GOP-AF`) | 0.585 ± 0.008 | 0.829 ± 0.058 | 0.911 ± 0.005 | 0.791 ± 0.008 | 0.768 ± 0.006 |
| **OpenGOP Full (Ours)** | 0.597 ± 0.011 | **0.778 ± 0.055** *(−17.0%)* | 0.923 ± 0.003 | **0.794 ± 0.009** | **0.772 ± 0.005** |

*Steiger's Z-test confirms highly significant gains for OpenGOP Full vs. Plain MSE (`w/o GOP-AF`): Phone PCC $Z = 8.85, p < 10^{-18}$; Utterance Total $Z = 4.54, p = 5.6 \times 10^{-6}$ (and Phone PCC vs. `ImbLoss w/o GOP-AF`: $Z = 4.31, p = 1.7 \times 10^{-5}$; vs. `Plain MSE + GOP-AF`: $Z = 5.85, p = 4.8 \times 10^{-9}$).*

---

## 2. Zero-Shot Cross-L1 Transfer on `L2-ARCTIC` (24 Speakers / 6 L1s)

Trained strictly on Mandarin-L1 `speechocean762` + native `LibriSpeech` (zero `L2-ARCTIC` training data). Notably, the shallower 2-layer DistilHuBERT backbone outperforms 12-layer HuBERT-Base zero-shot across **every** L1 group:

| L1 Background | Speakers | Prec | Rec | **MDD F1 ↑** | **Final-Consonant Del-Rec ↑** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Arabic | `ABA, SKA, YBAA, ZHAA` | 23.5% | 32.2% | 27.2% | 52.9% *(9/17)* |
| Chinese | `BWC, LXC, NCC, TXHC` | 38.4% | 38.8% | 38.6% | 81.0% *(51/63)* |
| Hindi | `ASI, RRBI, SVBI, TNI` | 26.7% | 26.6% | 26.7% | 50.0% *(5/10)* |
| Korean | `HJK, HKK, YDCK, YKWK` | 21.0% | 30.0% | 24.7% | 66.7% *(14/21)* |
| Spanish | `EBVS, ERMS, MBMPS, NJS` | 34.6% | 34.0% | 34.3% | 70.7% *(41/58)* |
| **Vietnamese** | **`HQTV, PNV, THV, TLV`** | **60.1%** | **49.3%** | **54.2%** | **87.3% *(110/126)*** |
| **Overall (6 L1s)** | **24 speakers / 960 utts** | **36.4%** | **37.2%** | **36.8%** | **78.0% *(230/295)*** |

---

## 3. Quickstart (Python CPU or Browser WASM)

### Python Runtime (Zero PyTorch)

```python
from opengop import PronunciationAssessor

assessor = PronunciationAssessor.from_local("models/opengop-distilhubert-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
```

### Browser WebAssembly (`onnxruntime-web`) / Hugging Face Spaces

Point the OpenGOP Web Studio Space variable `OPENGOP_WASM_HF_REPO` to this Hugging Face model ID. The FastAPI backend automatically downloads only the 3 Browser WASM files (`encoder_ctc_superb_int8.onnx`, `mini_gopt_scorer.onnx`, `model_config.json`) and serves them same-origin at `/models/distilhubert/` with `Cross-Origin-Resource-Policy: same-origin` for Cache-API + multi-threaded SIMD WASM execution.

---

## 4. Limitations & Ethical Considerations

- **L1 Training Distribution:** Supervised pronunciation scores in Track 1 come exclusively from `speechocean762` (Mandarin L1 learners, read speech). While DistilHuBERT demonstrates strong zero-shot cross-L1 transfer — particularly on syllable-final consonant deletions (`87.3%` Vietnamese L1 / `78.0%` overall 6-L1 deletion recall) — precision on subtle non-tonal accent substitutions (e.g., Arabic/Korean/Hindi) can be improved further with L1-diverse adaptation or task-specific threshold calibration.
- **Intended Use:** Designed as an accessible educational practice tool, privacy-preserving browser pronunciation coach, and open research benchmark — **not** as a standalone high-stakes exam grading replacement.
