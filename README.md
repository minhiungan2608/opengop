# OpenGOP

**Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Runtime: ONNX INT8](https://img.shields.io/badge/Runtime-ONNX%20INT8-teal.svg)](https://onnxruntime.ai/)

> Multi-granularity English pronunciation scoring (**Phoneme**, **Word + Stress**, and **Utterance Accuracy / Fluency / Prosody / Total**) with **zero Kaldi**, **zero PyTorch at inference**, **zero GPL dependencies**, **75× faster exact $O(TL)$ Segmentation-Free `GOP-AF`**, and built-in **Vietnamese / L2 articulatory coaching**.

---

## Verified Benchmarks (`speechocean762` Official Test, 125 Unseen Speakers)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | MDD AUROC ↑ | Word PCC ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Total ↑ | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.612 | — | 0.549 | — | — | 0.742 | — |
| Whisper-Base Audio-Only (INT8) | MIT | 25.9 | Yes | — | — | — | 0.776 | 0.768 | 0.700 | — |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | 122.2 | Yes | — | — | — | 0.783 | 0.772 | 0.719 | — |
| OpenGOP HuBERT-Base (`FP32`)\* | Apache-2.0 | 377.9 | Yes | **0.687** | **0.950** | **0.651** | **0.829** | 0.820 | **0.801** | 708 ms |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **50.5** | **Yes** | 0.654 | 0.945 | 0.629 | **0.827** | **0.830** | **0.800** | **184 ms** |
| **OpenGOP HuBERT-Base (`Selective INT8`)**† | **Apache-2.0** | **122.0** | **Yes** | **0.666** | **0.946** | **0.644** | 0.814 | 0.825 | **0.800** | 686 ms |
| OpenGOP HuBERT-Base (`Full INT8 + Conv1d`)\* | Apache-2.0 | 95.2 | Yes | 0.583 | — | — | — | — | 0.764 | 740 ms |
| OpenGOP DistilHuBERT (`Full INT8 + Conv1d`)\* | Apache-2.0 | 23.7 | Yes | 0.548 | — | — | — | — | 0.742 | 210 ms |

*Evaluation protocol note: †Live ONNX Selective INT8 rows are evaluated on `n = 1,000` evenly-strided, speaker-stratified utterances (`6,394` words / `19,074` phonemes across all 125 unseen test speakers) with median 2-vCPU x86 latency; \*FP32 and Full INT8 quantization ablations use `n = 400` speaker-stratified utterances (`2,550` words / `7,556` phonemes across all 125 unseen speakers); 5-seed ablations and 5-fold PyTorch ensembles use the full official `n = 2,500` test set (`47,369` phonemes).*

### Key Scientific & Engineering Highlights
- **Exact $O(TL)$ Prefix-Suffix `GOP-AF` ([aligner.py](src/opengop/aligner.py)):** Computes all $K$ leave-one-out CTC deletion log-likelihoods in a single forward + backward pass with **bit-exact parity (`max |diff| = 0.0`)** and up to **75.3× CPU speedup** (`2,283.6 ms → 30.3 ms` at `K = 120`, Steiger's $Z = 29.46, p < 10^{-100}$).
- **Imbalance-Aware 5-Fold `Mini-GOPT` ONNX (`9.9 MB`):** Cuts MAE on the 5.4% mispronounced phoneme bucket (`< 1.0`) by **12.6%–17.0%** (`0.934 → 0.816` HuBERT-Base; `0.937 → 0.778` DistilHuBERT) while lifting full 5-fold PyTorch ensemble (`n = 2,500`) Phone PCC to **`0.6723`** and Utterance Total PCC to **`0.8034`** (95% CI `[0.787, 0.819]`).
- **Replicated `Conv1d` Quantization Cliff:** Preserving raw-waveform `Conv1d` in FP32 while quantizing `MatMul/Gemm` to INT8 avoids a **`−0.083`** (HuBERT-Base) to **`−0.106`** (DistilHuBERT) Phoneme PCC collapse and runs faster on x86 CPU than Full INT8 on both architectures (`r = 0.9937–0.9985` FP32 parity).
- **Zero-Shot Vietnamese L1 Transfer (`L2-ARCTIC` `HQTV, PNV, THV, TLV`):** Trained with zero Vietnamese audio, `HuBERT-Base` achieves **63.8% precision / 42.9% F1 / 65.1% final-consonant deletion recall**, and 2-layer `DistilHuBERT` surges to **60.1% precision / 54.2% F1 / 87.3% (110/126) final-consonant deletion recall** (`78.0%` overall across all 6 L1s!).
- **100% Clean-Room Commercial Licensing:** Built exclusively from Apache-2.0 encoders (`facebook/hubert-base-ls960`, `ntu-spml/distilhubert`), CC-BY-4.0 corpora (`LibriSpeech`, `speechocean762`), and bundled upstream `cmusphinx/cmudict` (BSD-2-Clause) — zero `espeak-ng`, zero PyPI `cmudict` (GPLv3), zero ShareAlike conflicts.

---

## Quickstart (Runtime — Zero PyTorch)

```bash
pip install -e ".[dev,demo]"
```

```python
from opengop import PronunciationAssessor

assessor = PronunciationAssessor.from_local("models/opengop-hubert-base-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
    for tip in w.tips:
        print(f"   -> {tip.message_vi}")
```

### Run the Public Interactive Web Demo Locally (0-Cost HF Spaces Ready)

```bash
# 1. Build the React + TypeScript + WASM frontend
cd demo/frontend && npm ci && npm run build && cd ../..

# 2. Launch FastAPI + ONNX INT8 CPU + Browser WASM studio on http://localhost:7860
OPENGOP_MODEL_DIR=models/opengop-hubert-base-int8 \
OPENGOP_WASM_MODEL_DIR=models/opengop-distilhubert-int8 \
uvicorn demo.backend.app:app --port 7860
```

Deploy to **Hugging Face Spaces (Free CPU Tier, 0 VND)** using `demo/Dockerfile` and `demo/README_SPACE.md` with Space variables `OPENGOP_HF_REPO` (Server CPU) and `OPENGOP_WASM_HF_REPO` (Browser WASM DistilHuBERT).

---

## Repository Structure

```text
opengop/
├── src/opengop/        # Zero-PyTorch runtime: audio, BSD CMUdict G2P, O(TL) aligner, ONNX scorer, VI/EN coach
├── training/           # Reproducible Colab notebooks, PyTorch models, ONNX INT8 parity & benchmark harness
├── demo/               # FastAPI + React/Tailwind + Browser WASM (onnxruntime-web) Studio + HF Spaces Dockerfile
├── docs/               # Technical architecture spec & Hugging Face Model Cards (HuBERT-Base & DistilHuBERT)
└── tests/              # Pytest unit, math-exactness, WASM security, and E2E ONNX verification suite
```
