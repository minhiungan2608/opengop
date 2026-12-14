---
language:
  - en
license: apache-2.0
library_name: onnxruntime
pipeline_tag: audio-classification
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
          name: speechocean762 (Official Test)
          split: test
        metrics:
          - type: pearsonr
            name: Phoneme Accuracy PCC (Selective INT8 ONNX)
            value: 0.6662
          - type: pearsonr
            name: Word Accuracy PCC (Selective INT8 ONNX)
            value: 0.6442
          - type: pearsonr
            name: Utterance Fluency PCC (Selective INT8 ONNX)
            value: 0.8144
          - type: pearsonr
            name: Utterance Prosodic PCC (Selective INT8 ONNX)
            value: 0.8246
          - type: pearsonr
            name: Utterance Total PCC (Selective INT8 ONNX)
            value: 0.8000
          - type: roc_auc
            name: Phoneme Mispronunciation Detection AUROC (<1.0)
            value: 0.9457
---

# OpenGOP (`opengop-hubert-base-int8`)

**Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX**

`OpenGOP` evaluates non-native English pronunciation across **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy, Fluency, Prosody, Total)** granularities in a single ONNX Runtime CPU pass — with **zero Kaldi**, **zero PyTorch at inference**, **zero GPL dependencies**, and built-in **Vietnamese / L2 articulatory coaching**.

- **License:** `Apache-2.0` (clean-room Track 1: `facebook/hubert-base-ls960` / `ntu-spml/distilhubert` Apache-2.0 + `LibriSpeech train-clean-100` CC-BY-4.0 + `speechocean762` CC-BY-4.0 + upstream `cmusphinx/cmudict` BSD-2-Clause)
- **Model Family:**
  - Flagship `opengop-hubert-base-int8`: `122.0 MB` Selective INT8 Encoder + `9.9 MB` 5-Fold Mini-GOPT (`686 ms` median on 2-vCPU x86, `~68–87 ms` on Apple M1)
  - Edge / Browser WASM `opengop-distilhubert-int8`: `50.5 MB` Selective INT8 Encoder + `9.9 MB` 5-Fold Mini-GOPT (`184 ms` median on 2-vCPU x86, `~52–61 ms` on Apple M1)

---

## 1. Benchmarks on `speechocean762` Official Test (125 Unseen Speakers)

### Main Multi-Granularity Comparison (Live ONNX INT8 CPU Inference)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | Phone MSE ↓ | MDD AUROC ↑ | Word PCC ↑ | Utt Acc ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Tot ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.612 | 0.085 | — | 0.549 | — | — | — | 0.742 |
| Whisper-Base Audio-Only (INT8) | MIT | 25.9 | Yes | — | — | — | — | 0.680 | 0.776 | 0.768 | 0.700 |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | 122.2 | Yes | — | — | — | — | 0.701 | 0.783 | 0.772 | 0.719 |
| OpenGOP HuBERT-Base (`FP32`)\* | Apache-2.0 | 377.9 | Yes | **0.687** | **0.0715** | **0.950** | **0.651** | 0.785 | **0.829** | 0.820 | **0.801** |
| **OpenGOP HuBERT-Base (`Selective INT8`)**† | **Apache-2.0** | **122.0** | **Yes** | **0.666** | **0.0787** | **0.946** | **0.644** | **0.785** | 0.814 | 0.825 | **0.800** |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **50.5** | **Yes** | 0.654 | 0.0852 | 0.945 | 0.629 | 0.783 | **0.827** | **0.830** | **0.800** |

*Sample-size note: †Live ONNX Selective INT8 rows are evaluated on `n = 1,000` evenly-strided, speaker-stratified utterances (`6,394` words / `19,074` phonemes across all 125 unseen test speakers); \*FP32 and Full INT8 quantization ablations use `n = 400` speaker-stratified utterances (`2,550` words / `7,556` phonemes across all 125 unseen speakers); 5-seed ablations and 5-fold PyTorch ensembles use the full official `n = 2,500` test set (`47,369` phonemes), reaching `0.6723` Phone / `0.8034` Utt Total (95% CI `[0.7868, 0.8192]`) for HuBERT-Base and `0.6372` Phone / `0.7932` Utt Total (95% CI `[0.7754, 0.8101]`) for DistilHuBERT. Stage-1 CTC anchors reach `7.16%` (HuBERT-Base) and `14.00%` (DistilHuBERT) PER on `LibriSpeech dev-clean`.*

### Selective INT8 vs. Full INT8 — Replicated Raw-Waveform `Conv1d` Quantization Cliff

| Backbone & Precision Mode | Eval Subset | Encoder Size | Phone PCC ↑ | Utt Total PCC ↑ | FP32 Parity `r` | CPU Latency (2-vCPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HuBERT-Base `FP32` (Reference) | `n = 400` | 377.9 MB | 0.687 | 0.801 | 1.0000 | 708 ms |
| **HuBERT-Base `Selective INT8` (Ours)** | **`n = 1,000`** | **122.0 MB** | **0.666** | **0.800** | **0.9937** | **686 ms** |
| HuBERT-Base `Full INT8` (incl. `Conv1d`) | `n = 400` | 95.2 MB | 0.583 *(−0.083)* | 0.764 *(−0.036)* | — | 740 ms |
| DistilHuBERT `FP32` (Reference) | `n = 400` | 94.2 MB | 0.661 | 0.814 | 1.0000 | 180 ms |
| **DistilHuBERT `Selective INT8` (Ours)** | **`n = 1,000`** | **50.5 MB** | **0.654** | **0.800** | **0.9985** | **184 ms** |
| DistilHuBERT `Full INT8` (incl. `Conv1d`) | `n = 400` | 23.7 MB | 0.548 *(−0.106)* | 0.742 *(−0.058)* | — | 210 ms |

### 5-Seed Ablation Study (`speechocean762`, `n = 2,500` / `47,369` Phones)

| Configuration | Phone PCC ↑ | MAE `<1.0` ↓ | MDD AUROC ↑ | Utt Flu ↑ | Utt Tot ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain MSE (w/o `GOP-AF`) | 0.588 ± 0.013 | 0.934 ± 0.047 | 0.920 ± 0.003 | 0.773 ± 0.014 | 0.762 ± 0.009 |
| Plain MSE (`+ GOP-AF`) | 0.610 ± 0.008 | 0.904 ± 0.051 | 0.929 ± 0.005 | 0.784 ± 0.011 | 0.772 ± 0.010 |
| ImbLoss (w/o `GOP-AF`) | 0.595 ± 0.007 | 0.827 ± 0.074 | 0.923 ± 0.004 | 0.785 ± 0.009 | 0.767 ± 0.003 |
| **OpenGOP Full (Ours)** | **0.615 ± 0.010** | **0.816 ± 0.081** | **0.926 ± 0.005** | **0.796 ± 0.001** | **0.780 ± 0.002** |

*Steiger's Z-test confirms highly significant gains for both exact $O(TL)$ `GOP-AF` ($Z=29.46, p<10^{-100}$) and Imbalance-Aware Loss ($Z=8.40, p<10^{-15}$).*

---

## 2. Zero-Shot Cross-L1 Transfer on `L2-ARCTIC` (24 Speakers / 6 L1s)

Trained strictly on Mandarin-L1 `speechocean762` + native `LibriSpeech` (zero `L2-ARCTIC` training data):

| L1 Background | Speakers | HuBERT Prec / F1 / Del-Rec | **DistilHuBERT Prec / F1 / Del-Rec** |
| :--- | :--- | :---: | :---: |
| Arabic | `ABA, SKA, YBAA, ZHAA` | 26.0% / 21.0% / 5.9% | 23.5% / 27.2% / 52.9% |
| Chinese | `BWC, LXC, NCC, TXHC` | 41.2% / 26.7% / 33.3% | 38.4% / 38.6% / 81.0% |
| Hindi | `ASI, RRBI, SVBI, TNI` | 26.5% / 12.1% / 30.0% | 26.7% / 26.7% / 50.0% |
| Korean | `HJK, HKK, YDCK, YKWK` | 18.8% / 16.5% / 9.5% | 21.0% / 24.7% / 66.7% |
| Spanish | `EBVS, ERMS, MBMPS, NJS` | 36.8% / 25.2% / 37.9% | 34.6% / 34.3% / 70.7% |
| **Vietnamese** | **`HQTV, PNV, THV, TLV`** | **63.8% / 42.9% / 65.1%** | **60.1% / 54.2% / 87.3% (110/126)** |
| **Overall (6 L1s)** | **24 speakers / 960 utts** | **40.1% / 26.9% / 44.4%** | **36.4% / 36.8% / 78.0% (230/295)** |

---

## 3. Exact $O(TL)$ Segmentation-Free `GOP-AF` Speedup (Pure NumPy CPU)

| Length $K$ (Phones) | Audio Dur. | Naive $O(KTL)$ | Batched $O(KTL)$ | **OpenGOP $O(TL)$** | Speedup | Max Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 40 | 4.8s | 140.5 ms | 39.2 ms | **5.7 ms** | 24.6× / 6.9× | `0.00e+00` |
| 80 | 9.6s | 662.9 ms | 301.5 ms | **16.1 ms** | 41.3× / 18.8× | `0.00e+00` |
| 120 | 14.4s | 2,283.6 ms | 1,117.9 ms | **30.3 ms** | **75.3× / 36.9×** | **`0.00e+00`** |

---

## 4. Quickstart (Zero PyTorch Required)

```python
from opengop import PronunciationAssessor

assessor = PronunciationAssessor.from_local("models/opengop-hubert-base-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
```

---

## 5. Limitations & Ethical Considerations

- **L1 Training Distribution:** Supervised pronunciation scores in Track 1 come exclusively from `speechocean762` (Mandarin L1 learners, read speech). While zero-shot transfer is especially strong on syllable-final consonant deletions (Vietnamese L1 final-consonant deletion recall: `65.1%` for HuBERT-Base and `87.3%` for DistilHuBERT), recall on subtle non-tonal accent substitutions (e.g., Hindi/Arabic vowels) is conservative at the default `1.25` threshold and benefits from threshold calibration or L1-diverse adaptation.
- **Intended Use:** Designed as an accessible educational practice tool and open research benchmark, **not** as a standalone high-stakes exam grading replacement.
