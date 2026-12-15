# OpenGOP

**Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment in Selective INT8 ONNX**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Runtime: ONNX INT8](https://img.shields.io/badge/Runtime-ONNX%20INT8-teal.svg)](https://onnxruntime.ai/)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Models-yellow.svg)](https://huggingface.co/hoangkhaiminh/opengop-hubert-base-int8)
[![Live Studio](https://img.shields.io/badge/HF%20Space-OpenGOP%20Studio-blue.svg)](https://huggingface.co/spaces/hoangkhaiminh/opengop-studio)

> Multi-granularity English pronunciation scoring (**Phoneme**, **Word + Stress**, and **Utterance Accuracy / Fluency / Prosody / Total**) with **zero Kaldi**, **zero PyTorch at inference**, **zero GPL dependencies**, **Prefix-Suffix Exact $O(TL)$ CTC `GOP-AF`**, and built-in **Vietnamese / L2 articulatory coaching**.

### Published Apache-2.0 Checkpoints & Live Demo
- **Flagship CPU Model (`~122 MB`):** [`hoangkhaiminh/opengop-hubert-base-int8`](https://huggingface.co/hoangkhaiminh/opengop-hubert-base-int8)
- **Edge / Browser WASM Model (`~50 MB`):** [`hoangkhaiminh/opengop-distilhubert-int8`](https://huggingface.co/hoangkhaiminh/opengop-distilhubert-int8)
- **Interactive Browser Studio (0-Cost Static WASM Space):** [`hoangkhaiminh/opengop-studio`](https://huggingface.co/spaces/hoangkhaiminh/opengop-studio)

---

## Engineering Summary (`speechocean762` Official Test, 125 Unseen Speakers)

| System | License | Size (MB) | Kaldi-Free | Phone PCC ↑ | MDD AUROC ↑ | Word Acc PCC ↑ | Utt Acc ↑ | Utt Flu ↑ | Utt Pro ↑ | Utt Total ↑ | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GOPT (LibriSpeech, ICASSP'22) | BSD | — | No | 0.61 | — | 0.53 | 0.71 | 0.75 | 0.76 | 0.74 | — |
| Whisper-Base Audio-Only (INT8) | MIT | ~26 | Yes | — | — | — | 0.68 | 0.78 | 0.77 | 0.70 | — |
| WavLM-Base-Plus Audio-Only (INT8) | CC-BY-SA | ~122 | Yes | — | — | — | 0.70 | 0.78 | 0.77 | 0.72 | — |
| OpenGOP HuBERT-Base (`FP32`)\* | Apache-2.0 | ~378 | Yes | **0.69** | **0.95** | **0.65** | 0.79 | **0.83** | 0.82 | **0.80** | ~710 ms |
| **OpenGOP DistilHuBERT (`Selective INT8`)**† | **Apache-2.0** | **~50** | **Yes** | 0.65 | 0.94 | 0.63 | 0.78 | **0.83** | **0.83** | **0.80** | **~185 ms** |
| **OpenGOP HuBERT-Base (`Selective INT8`)**† | **Apache-2.0** | **~122** | **Yes** | **0.67** | **0.95** | **0.64** | **0.79** | 0.81 | 0.82 | **0.80** | ~690 ms |
| OpenGOP HuBERT-Base (`Full INT8 + Conv1d`)\* | Apache-2.0 | ~95 | Yes | 0.58 | — | — | — | — | — | 0.76 | ~740 ms |
| OpenGOP DistilHuBERT (`Full INT8 + Conv1d`)\* | Apache-2.0 | ~24 | Yes | 0.55 | — | — | — | — | — | 0.74 | ~210 ms |

*Evaluation protocol note: †Live ONNX Selective INT8 rows reflect speaker-stratified `n = 1,000` utterances across all 125 unseen test speakers with median 2-vCPU x86 latency; \*FP32 and Full INT8 quantization ablations use matched speaker-stratified `n = 400` utterances across all 125 unseen test speakers. Figures are rounded to two decimal places.*

### Key Engineering Highlights
- **Prefix-Suffix Exact $O(TL)$ CTC `GOP-AF` ([aligner.py](src/opengop/aligner.py)):** Computes all $K$ leave-one-out CTC deletion log-likelihoods in a single forward + backward pass with zero approximation error vs. independent CTC forward passes and an order-of-magnitude CPU speedup (up to `~75×` on longer sentences).
- **Imbalance-Aware 5-Fold `Mini-GOPT` ONNX (`~10 MB`):** Uses inverse-frequency weighted regression + PCC regularization alongside multi-syllable focal stress classification fused with pure-NumPy/TypeScript autocorrelation F0 and relative-energy cues, substantially reducing MAE on low-scoring mispronounced phonemes while sustaining `~0.67` Phone PCC and `~0.80` Utterance Total PCC.
- **Selective INT8 Quantization (`Conv1d` Preserved in FP32):** On matched `n = 400`, naive Full INT8 including raw-waveform `Conv1d` degrades Phoneme PCC by `−0.10` (HuBERT-Base) and `−0.11` (DistilHuBERT) while running slower on x86 CPU. **Selective INT8** (`MatMul/Gemm` only) cuts encoder size by `2–3×` while maintaining `>0.99` FP32–INT8 utterance parity.
- **Zero-Shot Cross-L1 & Vietnamese L1 Transfer:** Trained without any Vietnamese audio, both checkpoints transfer zero-shot to syllable-final consonant deletion detection, with the compact 2-layer DistilHuBERT model showing higher F1 and final-consonant deletion recall across L1 backgrounds while running 100% client-side in Browser WASM.
- **100% Clean-Room Commercial Licensing:** Built exclusively from Apache-2.0 encoders (`facebook/hubert-base-ls960`, `ntu-spml/distilhubert`), CC-BY-4.0 corpora (`LibriSpeech`, `speechocean762`), and bundled upstream `cmusphinx/cmudict` (BSD-2-Clause; verbatim license reproduced in [`NOTICE`](NOTICE)) — zero `espeak-ng`, zero PyPI `cmudict` (GPLv3), zero ShareAlike conflicts.

---

## Quickstart (Runtime — Zero PyTorch)

```bash
pip install -e ".[dev,demo]"
```

```python
from opengop import PronunciationAssessor

# Auto-download Apache-2.0 Selective INT8 weights from Hugging Face Hub:
assessor = PronunciationAssessor.from_pretrained("hoangkhaiminh/opengop-hubert-base-int8")
# Or compact Edge model: PronunciationAssessor.from_pretrained("hoangkhaiminh/opengop-distilhubert-int8")
result = assessor.assess("sample.wav", text="One clear word can change the world.")

print(result.utterance)
for w in result.words:
    print(f"{w.text:10s} /{w.ipa:10s}/ {w.score_100:5.1f}% [{w.status}]")
    for tip in w.tips:
        print(f"   -> {tip.message_vi}")
```

### Run the Interactive Web Studio Locally or on Free Static Hosting

```bash
# 1. Export static G2P/drill assets & license notices, then build the React + TypeScript + WASM frontend
python3 demo/frontend/scripts/export_static_assets.py
cd demo/frontend && npm ci && npm run build && cd ../..

# 2. Launch FastAPI + ONNX INT8 CPU + Browser WASM studio on http://localhost:7860
OPENGOP_MODEL_DIR=models/opengop-hubert-base-int8 \
OPENGOP_WASM_MODEL_DIR=models/opengop-distilhubert-int8 \
uvicorn demo.backend.app:app --port 7860
```

- **0-Cost Forever (Hugging Face Static Space / CDN):** Upload `demo/frontend/dist/`, `demo/README_SPACE_STATIC.md` (as `README.md`), `LICENSE`, and `NOTICE` to a Static Space (`sdk: static`) — runs 100% client-side in Browser WASM with bundled BSD CMUdict G2P, CTC variant selection, pure-TS prosody extraction, and bilingual coaching with zero server audio.
- **Self-Hosted Docker (Server CPU + Browser WASM):** Build `demo/Dockerfile` with `OPENGOP_HF_REPO` and `OPENGOP_WASM_HF_REPO` (see `demo/README_SPACE.md`).

---

## Repository Structure

```text
opengop/
├── src/opengop/        # Zero-PyTorch runtime: audio, BSD CMUdict G2P, O(TL) aligner, ONNX scorer, VI/EN coach
├── training/           # Reproducible training notebooks, PyTorch models, ONNX INT8 parity & benchmark harness
├── demo/               # FastAPI + React/Tailwind + Browser WASM (onnxruntime-web) Studio + HF Spaces Dockerfile
├── docs/               # Technical architecture spec & Hugging Face Model Cards (HuBERT-Base & DistilHuBERT)
└── tests/              # Pytest unit, math-exactness, WASM security, and E2E ONNX verification suite
```
