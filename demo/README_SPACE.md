---
title: OpenGOP — Open-Source English Pronunciation Assessment
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# OpenGOP Interactive Pronunciation Lab

Evaluate English pronunciation at **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy / Fluency / Prosody / Total)** levels — powered by our **Apache-2.0 Kaldi-Free Selective INT8 ONNX** models (`HuBERT-Base` on CPU + `DistilHuBERT` 100% client-side Browser WASM mode).

## Space Environment Variables

Configure these two variables in your Hugging Face Space **Settings → Variables and secrets**:

- `OPENGOP_HF_REPO`: Flagship Server CPU model repo (e.g., `YOUR_HF_USERNAME/opengop-hubert-base-int8`)
- `OPENGOP_WASM_HF_REPO`: Compact Browser WASM model repo (e.g., `YOUR_HF_USERNAME/opengop-distilhubert-int8`) — the Space downloads only the 3 WASM artifacts (`encoder_ctc_superb_int8.onnx`, `mini_gopt_scorer.onnx`, `model_config.json`) on startup and serves them same-origin at `/models/distilhubert/` with `Cross-Origin-Resource-Policy: same-origin`.

## Space Repository Layout (Docker SDK)

Hugging Face Docker Spaces build from the Space repository root. Stage the Space repo with:

```text
<space-root>/
├── Dockerfile              # copied from demo/Dockerfile
├── README.md               # copied from demo/README_SPACE.md
├── pyproject.toml
├── LICENSE
├── NOTICE
├── src/                    # copied from src/
└── demo/                   # copied from demo/ (backend/ + frontend/)
```
