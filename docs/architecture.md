# OpenGOP Architecture & Mathematical Specification

## 1. Unified Single-Pass ONNX INT8 Graph

OpenGOP eliminates Kaldi HMM-GMM/TDNN dependencies by running a single **Selective INT8** quantized self-supervised speech encoder (`facebook/hubert-base-ls960` **122.0 MB** or `ntu-spml/distilhubert` **50.5 MB**, both **Apache-2.0**, preserving raw-waveform `Conv1d` in FP32 while quantizing `MatMul/Gemm` to INT8) that outputs two tensors in one forward pass:

1. **`ctc_logits`: `(1, T, 42)`** — 50 Hz (20 ms stride) frame log-probabilities over 39 canonical ARPAbet phonemes + `<blk>` (0), `<sil>` (1), `<unk>` (2).
2. **`superb_frames`: `(1, T, D)`** — multi-layer acoustic representation with learned SUPERB softmax layer weights $\sum_{l=1}^{L} w_l H_l$ **baked directly into the ONNX graph** (reducing output tensor memory by $13\times$ vs. exporting all transformer layers, critical for browser WASM execution).

### Audio Preprocessing Parity
All audio is resampled to 16 kHz mono and normalized with peak-safe RMS loudness normalization (`-20 dBFS`, max gain `+24 dB`, silence guard `rms < 1e-4`, clip `[-0.99, 0.99]`), followed by zero-mean unit-variance standardization matching HuBERT's pretraining distribution.

---

## 2. Exact $O(T \cdot L)$ Segmentation-Free CTC GOP (`GOP-AF`)

Naive computation of Segmentation-Free Deletion Goodness of Pronunciation:

$$\text{GOP-AF}_{\text{del}}(k) = \log P_{\text{CTC}}(Y \mid X) - \log P_{\text{CTC}}(Y_{\setminus k} \mid X)$$

requires $K$ independent CTC forward passes ($O(K \cdot T \cdot L)$).

In [`aligner.py`](../src/opengop/aligner.py), OpenGOP exploits the strict left-to-right monotonicity of the CTC DAG: every valid alignment of the ablated sequence $Y_{\setminus k} = (p_0, \dots, p_{k-1}, p_{k+1}, \dots, p_{K-1})$ enters state $p_{k+1}$ for the **first time** at a **unique** timestep $t$. Using a single forward table $\alpha(t, s)$ and a single emission-inclusive backward table $\beta(t, s)$ over the full state sequence $S$ ($L = 2K + 1$):

- **$k = 0$:** $\log P_{\text{CTC}}(Y_{\setminus 0} \mid X) = \text{logsumexp}\Big(\beta(0, 3), \big\{\alpha(t-1, 0) + \beta(t, 3)\big\}_{t=1}^{T-1}\Big)$
- **$0 < k < K - 1$:**
  $$\text{pre}_{k}(t-1) = \begin{cases} \log\big(e^{\alpha(t-1, 2k)} + e^{\alpha(t-1, 2k-1)}\big) & \text{if } p_{k-1} \neq p_{k+1} \\ \alpha(t-1, 2k) & \text{if } p_{k-1} = p_{k+1} \end{cases}$$
  $$\log P_{\text{CTC}}(Y_{\setminus k} \mid X) = \underset{t=1..T-1}{\text{logsumexp}}\Big(\text{pre}_k(t-1) + \beta(t, 2k+3)\Big)$$
- **$k = K - 1$:** $\log P_{\text{CTC}}(Y_{\setminus K-1} \mid X) = \text{logaddexp}\big(\alpha(T-1, 2K-3), \alpha(T-1, 2K-2)\big)$

This exact factorization has **zero approximation error** (`max |diff| = 0.0`, verified against independent scalar CTC passes including repeated adjacent phones) and reduces pure-NumPy CPU latency on Apple M1 from **140.5 ms → 5.7 ms** at `K = 40` (`4.8s`, **24.6×**) and from **2,283.6 ms → 30.3 ms** at `K = 120` (`14.4s`, **75.3×**).

---

## 3. Multi-Granularity Scorer (`Mini-GOPT`) & Imbalance Calibration

Direct inspection of `speechocean762` (2,500 train / 2,500 test utterances; 94,445 phoneme instances) reveals severe class skew:
- Only **5.4%** of training phonemes have accuracy `< 1.0` (mispronounced/dropped), while **86.5%** are `>= 1.8`.
- Only **1.01%** of training words (`160 / 15,849`) have incorrect lexical stress (`5` vs `10`).

To prevent regression-to-the-mean collapse, `MiniGOPTScorer` (`1.97 MB` per fold; `9.86 MB` 5-fold ensemble ONNX, built with explicit standard-op Pre-LN Transformer blocks for full ONNX Runtime CPU + WASM compatibility) consumes a **52-dimensional per-phoneme vector** (39-dim phone log-posterior + LPR + LPM + `GOP-AF` + canonical prob + blank ratio + log-duration + 4-dim word-position one-hot + 3-dim relative energy/F0/stress cues) alongside span-pooled SUPERB acoustic embeddings, trained with:
1. **Inverse-Frequency Weighted SmoothL1** (`4x` on `< 1.0`, `2x` on `1.0–1.8`) + **`0.35 * (1 - PCC)`** direct correlation loss.
2. **Multi-Syllable Focal BCE** (`alpha=0.85, gamma=2.0`) restricted strictly to multi-syllable words, fused at inference with pure-NumPy acoustic prominence cues (relative vowel energy, autocorrelation F0, and duration).

---

## 4. Clean-Room Licensing Boundaries

- **Track 1 (`Apache-2.0`):** `facebook/hubert-base-ls960` (`Apache-2.0`), `ntu-spml/distilhubert` (`Apache-2.0`), `LibriSpeech` (`CC-BY-4.0`), `speechocean762` (`CC-BY-4.0`), upstream `cmusphinx/cmudict` (`BSD-2-Clause`). Zero GPLv3 (`espeak-ng`, PyPI `cmudict`), zero ShareAlike (`WavLM`).
- **Track 2 (`CC-BY-NC-4.0`, optional separate release):** Fine-tuned on `L2-ARCTIC` (`CC-BY-NC-4.0`, tracking Vietnamese L1 speakers `HQTV`, `PNV`, `THV`, `TLV`).
- **Private Zero-Shot Benchmark:** Never used for training and never redistributed; evaluated strictly locally via `training/04_eval_benchmarks.py --private-ielts-dir` for anonymized aggregate cross-domain metrics.
