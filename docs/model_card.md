---
language:
  - en
license: apache-2.0
library_name: onnxruntime
base_model: facebook/hubert-base-ls960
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
  - speech
  - call
  - esl
  - hubert
model-index:
  - name: opengop-hubert-base-int8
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
            value: 0.67
          - type: pearsonr
            name: Word Accuracy PCC (Selective INT8 ONNX)
            value: 0.64
          - type: pearsonr
            name: Utterance Accuracy PCC (Selective INT8 ONNX)
            value: 0.79
          - type: pearsonr
            name: Utterance Fluency PCC (Selective INT8 ONNX)
            value: 0.81
          - type: pearsonr
            name: Utterance Prosodic PCC (Selective INT8 ONNX)
            value: 0.82
          - type: pearsonr
            name: Utterance Total PCC (Selective INT8 ONNX)
            value: 0.80
          - type: roc_auc
            name: Phoneme Mispronunciation Detection AUROC (<1.0)
            value: 0.95
---

# OpenGOP (`opengop-hubert-base-int8`)

**Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX**

`OpenGOP` evaluates non-native English pronunciation across **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy, Fluency, Prosody, Total)** granularities in a single ONNX Runtime CPU pass — with **zero Kaldi**, **zero PyTorch at inference**, **zero GPL dependencies**, and built-in **Vietnamese / L2 articulatory coaching**.

- **License:** `Apache-2.0` (clean-room Track 1: `facebook/hubert-base-ls960` / `ntu-spml/distilhubert` Apache-2.0 + `LibriSpeech train-clean-100` CC-BY-4.0 + `speechocean762` CC-BY-4.0 + upstream `cmusphinx/cmudict` BSD-2-Clause)
- **Model Family:**
  - Flagship `opengop-hubert-base-int8`: `~122 MB` Selective INT8 Encoder + `~10 MB` 5-Fold Mini-GOPT (`~690 ms` median on 2-vCPU x86; `~70–90 ms` on Apple M1)
  - Edge / Browser WASM `opengop-distilhubert-int8`: `~50 MB` Selective INT8 Encoder + `~10 MB` 5-Fold Mini-GOPT (`~185 ms` median on 2-vCPU x86; `~55–65 ms` on Apple M1)

---

## 1. Engineering Summary (`speechocean762` Official Test, 125 Unseen Speakers)

### Multi-Granularity Comparison (Live ONNX INT8 CPU Inference)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | Phone MSE ↓ | MDD AUROC ↑ | Word Acc PCC ↑ | Utt Acc ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Tot ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.61 | 0.09 | — | 0.53 | 0.71 | 0.75 | 0.76 | 0.74 |
| Whisper-Base Audio-Only (INT8) | MIT | ~26 | Yes | — | — | — | — | 0.68 | 0.78 | 0.77 | 0.70 |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | ~122 | Yes | — | — | — | — | 0.70 | 0.78 | 0.77 | 0.72 |
| OpenGOP HuBERT-Base (`FP32`)\* | Apache-2.0 | ~378 | Yes | **0.69** | **0.07** | **0.95** | **0.65** | 0.79 | **0.83** | 0.82 | **0.80** |
| **OpenGOP HuBERT-Base (`Selective INT8`)**† | **Apache-2.0** | **~122** | **Yes** | **0.67** | **0.08** | **0.95** | **0.64** | **0.79** | 0.81 | 0.82 | **0.80** |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **~50** | **Yes** | 0.65 | 0.09 | 0.94 | 0.63 | 0.78 | **0.83** | **0.83** | **0.80** |

*Sample-size note: †Live ONNX Selective INT8 rows are evaluated on `n = 1,000` speaker-stratified utterances across all 125 unseen test speakers; \*FP32 and Full INT8 quantization ablations use matched `n = 400` speaker-stratified utterances across all 125 unseen test speakers. All scores are rounded to two decimal places.*

### Selective INT8 vs. Full INT8 (`Conv1d` Quantization Sensitivity)

| Backbone & Precision Mode | Eval Subset | Encoder Size | Phone PCC ↑ | Utt Total PCC ↑ | FP32 Parity `r` | CPU Latency (2-vCPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HuBERT-Base `FP32` (Reference) | `n = 400` | ~378 MB | 0.69 | 0.80 | 1.00 | ~710 ms |
| **HuBERT-Base `Selective INT8` (Ours)** | **`n = 1,000`** | **~122 MB** | **0.67** | **0.80** | **>0.99** | **~690 ms** |
| HuBERT-Base `Full INT8` (incl. `Conv1d`) | `n = 400` | ~95 MB | 0.58 *(−0.10 vs. matched FP32)* | 0.76 *(−0.04 vs. matched FP32)* | — | ~740 ms |
| DistilHuBERT `FP32` (Reference) | `n = 400` | ~94 MB | 0.66 | 0.81 | 1.00 | ~180 ms |
| **DistilHuBERT `Selective INT8` (Ours)** | **`n = 1,000`** | **~50 MB** | **0.65** | **0.80** | **>0.99** | **~185 ms** |
| DistilHuBERT `Full INT8` (incl. `Conv1d`) | `n = 400` | ~24 MB | 0.55 *(−0.11 vs. matched FP32)* | 0.74 *(−0.07 vs. matched FP32)* | — | ~210 ms |

*Degradation deltas for Full INT8 are computed strictly against matched `n = 400` FP32 on the identical speaker-stratified subset.*

---

## 2. Architecture & Scoring Design

- **Prefix-Suffix Exact $O(TL)$ CTC `GOP-AF`:** Computes all $K$ leave-one-out CTC deletion log-likelihoods in a single forward + backward pass (`max |diff| = 0.0` vs. naive $O(KTL)$ passes), delivering an order-of-magnitude speedup on CPU (`~25×–75×` across typical sentence lengths).
- **Imbalance-Aware 5-Fold `Mini-GOPT` ONNX (`~10 MB`):** Combines 52-dim per-phoneme CTC/GOP-AF/prosody features with span-pooled SUPERB acoustic frames, trained with inverse-frequency weighted SmoothL1 + PCC loss and multi-syllable focal stress supervision.
- **Zero-Shot Cross-L1 Generalization:** Trained strictly on native `LibriSpeech` + Mandarin-L1 `speechocean762` (zero `L2-ARCTIC` training data), the model transfers zero-shot to mispronunciation and final-consonant deletion detection across unseen L1 backgrounds (including strong Vietnamese L1 final-consonant deletion recall).

---

## 3. Quickstart (Zero PyTorch Required)

```python
from opengop import PronunciationAssessor

assessor = PronunciationAssessor.from_pretrained("hoangkhaiminh/opengop-hubert-base-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
```

---

## 4. Limitations & Ethical Considerations

- **L1 Training Distribution:** Supervised pronunciation scores in Track 1 come exclusively from `speechocean762` (Mandarin L1 learners, read speech). While zero-shot transfer is strong on syllable-final consonant deletions, recall on subtle non-tonal accent substitutions can be conservative at the default operating threshold and benefits from threshold calibration or L1-diverse adaptation.
- **Intended Use:** Designed as an accessible educational practice tool and open research benchmark, **not** as a standalone high-stakes exam grading replacement.
