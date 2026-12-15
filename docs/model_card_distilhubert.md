---
language:
  - en
license: apache-2.0
library_name: onnxruntime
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
            value: 0.65
          - type: pearsonr
            name: Word Accuracy PCC (Selective INT8 ONNX)
            value: 0.63
          - type: pearsonr
            name: Utterance Accuracy PCC (Selective INT8 ONNX)
            value: 0.78
          - type: pearsonr
            name: Utterance Fluency PCC (Selective INT8 ONNX)
            value: 0.83
          - type: pearsonr
            name: Utterance Prosodic PCC (Selective INT8 ONNX)
            value: 0.83
          - type: pearsonr
            name: Utterance Total PCC (Selective INT8 ONNX)
            value: 0.80
          - type: roc_auc
            name: Phoneme Mispronunciation Detection AUROC (<1.0)
            value: 0.94
---

# OpenGOP Edge / Browser WASM (`opengop-distilhubert-int8`)

**Compact Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX (`~50 MB` Encoder — CPU & 100% Client-Side Browser WASM Ready)**

`opengop-distilhubert-int8` is the lightweight 2-layer sibling of `opengop-hubert-base-int8`, built on `ntu-spml/distilhubert` (`Apache-2.0`). It delivers multi-granularity **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy, Fluency, Prosody, Total, Completeness)** assessment at **~3.7× lower CPU latency (`~185 ms` on 2-vCPU x86; `~55–65 ms` on Apple M1)** and **~2.4× smaller encoder footprint (`~50 MB`)**, making it directly viable for **100% client-side Browser WebAssembly (`onnxruntime-web`)** with zero audio leaving the learner's device.

- **License:** `Apache-2.0` (clean-room Track 1: `ntu-spml/distilhubert` Apache-2.0 + `LibriSpeech train-clean-100` CC-BY-4.0 + `speechocean762` CC-BY-4.0 + upstream `cmusphinx/cmudict` BSD-2-Clause)
- **Artifacts in this Repository:**
  - `encoder_ctc_superb_int8.onnx` (`~50 MB`) — Selective INT8 (`MatMul/Gemm` INT8, raw-waveform `Conv1d` preserved in FP32) unified CTC + SUPERB encoder
  - `mini_gopt_scorer.onnx` (`~10 MB`) — 5-fold speaker-disjoint Pre-LN Transformer multi-granularity scorer
  - `model_config.json` — model metadata & runtime contract
  - `tier1_utterance_head.json` (`~44 MB`) — optional pure-NumPy 5-fold MLP head for unscripted / spontaneous speech (`text=None`); **not required** for scripted Browser WASM scoring
  - `onnx_parity_report.json` — automated FP32-ONNX vs. Selective INT8-ONNX verification (`>0.99` utterance parity, `~0.99` phoneme parity)

---

## 1. Engineering Summary (`speechocean762` Official Test, 125 Unseen Speakers)

### Multi-Granularity Comparison (Live ONNX CPU Inference)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | Phone MSE ↓ | MDD AUROC ↑ | Word Acc PCC ↑ | Utt Acc ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Tot ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.61 | 0.09 | — | 0.53 | 0.71 | 0.75 | 0.76 | 0.74 |
| Whisper-Base Audio-Only (INT8) | MIT | ~26 | Yes | — | — | — | — | 0.68 | 0.78 | 0.77 | 0.70 |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | ~122 | Yes | — | — | — | — | 0.70 | 0.78 | 0.77 | 0.72 |
| OpenGOP DistilHuBERT (`FP32`)\* | Apache-2.0 | ~94 | Yes | 0.66 | 0.08 | **0.95** | 0.64 | **0.81** | 0.82 | 0.81 | **0.81** |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **~50** | **Yes** | 0.65 | 0.09 | 0.94 | 0.63 | 0.78 | **0.83** | **0.83** | **0.80** |
| OpenGOP HuBERT-Base (`Selective INT8`)† | Apache-2.0 | ~122 | Yes | **0.67** | **0.08** | **0.95** | **0.64** | 0.79 | 0.81 | 0.82 | **0.80** |

*Sample-size note: †Live ONNX Selective INT8 rows are evaluated on `n = 1,000` speaker-stratified utterances across all 125 unseen test speakers; \*FP32 and Full INT8 quantization ablations use matched `n = 400` speaker-stratified utterances across all 125 unseen test speakers. All scores are rounded to two decimal places.*

### Selective INT8 vs. Full INT8 (`Conv1d` Quantization Sensitivity)

| Precision Mode (`ntu-spml/distilhubert`) | Eval Subset | Encoder Size | Phone PCC ↑ | Utt Total PCC ↑ | FP32 Parity `r` | CPU Latency (2-vCPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DistilHuBERT `FP32` (Reference) | `n = 400` | ~94 MB | 0.66 | 0.81 | 1.00 | ~180 ms |
| **DistilHuBERT `Selective INT8` (Ours)** | **`n = 1,000`** | **~50 MB** | **0.65** | **0.80** | **>0.99** | **~185 ms** |
| DistilHuBERT `Full INT8` (incl. `Conv1d`) | `n = 400` | ~24 MB | 0.55 *(−0.11 vs. matched FP32)* | 0.74 *(−0.07 vs. matched FP32)* | — | ~210 ms |

*Degradation deltas for Full INT8 are computed strictly against matched `n = 400` FP32 on the identical speaker-stratified subset.*

---

## 2. Zero-Shot Cross-L1 Transfer

Trained strictly on Mandarin-L1 `speechocean762` + native `LibriSpeech` (zero `L2-ARCTIC` training data), the shallower 2-layer DistilHuBERT backbone achieves higher **mispronunciation detection F1** and **syllable-final consonant deletion recall** across unseen L1 backgrounds compared to 12-layer HuBERT-Base (while HuBERT-Base retains slightly higher precision on several L1 groups). Transfer is strongest on syllable-final consonant deletions (notably Vietnamese L1), while subtle non-tonal vowel substitutions remain conservative at the default operating threshold.

---

## 3. Quickstart (Python CPU or Browser WASM)

### Python Runtime (Zero PyTorch)

```python
from opengop import PronunciationAssessor

assessor = PronunciationAssessor.from_pretrained("hoangkhaiminh/opengop-distilhubert-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
```

### Browser WebAssembly (`onnxruntime-web`) / Hugging Face Spaces

- **FastAPI Docker Mode:** Point `OPENGOP_WASM_HF_REPO` to this Hugging Face model ID. The backend automatically downloads only the 3 Browser WASM files (`encoder_ctc_superb_int8.onnx`, `mini_gopt_scorer.onnx`, `model_config.json`) and serves them same-origin at `/models/distilhubert/` with `Cross-Origin-Resource-Policy: same-origin` for Cache API + multi-threaded SIMD WASM execution.
- **Static Space Mode (`sdk: static`):** Host `demo/frontend/dist/` together with `LICENSE`, `NOTICE`, and `static/CMUDICT_LICENSE.txt`; weights load directly in the browser via `onnxruntime-web` with revision-pinned Cache API storage and zero server audio.

---

## 4. Limitations & Ethical Considerations

- **L1 Training Distribution:** Supervised pronunciation scores in Track 1 come exclusively from `speechocean762` (Mandarin L1 learners, read speech). While DistilHuBERT demonstrates strong zero-shot cross-L1 recall on syllable-final consonant deletions, precision on subtle non-tonal accent substitutions can be improved further with L1-diverse adaptation or task-specific threshold calibration.
- **Intended Use:** Designed as an accessible educational practice tool, privacy-preserving browser pronunciation coach, and open research benchmark — **not** as a standalone high-stakes exam grading replacement.
