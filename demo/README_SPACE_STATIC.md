---
title: OpenGOP Studio — Browser WASM Pronunciation Lab
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

# OpenGOP Studio — 100% Client-Side English Pronunciation Assessment

Evaluate English pronunciation at **Phoneme**, **Word (+ Stress)**, and **Utterance (Accuracy / Fluency / Prosody / Total)** levels directly in your browser — **zero server required, zero audio ever leaves your device, 100% free forever (`sdk: static`)**.

## How It Works (Zero-Cost Static Architecture)

- **100% On-Device ONNX Runtime WebAssembly:** Runs [`hoangkhaiminh/opengop-distilhubert-int8`](https://huggingface.co/hoangkhaiminh/opengop-distilhubert-int8) (`~60 MB` total: `~50 MB` Selective INT8 DistilHuBERT CTC encoder + `~10 MB` Mini-GOPT multi-granularity scorer) directly in the browser using SIMD WebAssembly and caches weights locally via the browser Cache API.
- **Prefix-Suffix Exact O(T·L) CTC GOP-AF:** Computes exact leave-one-out CTC goodness-of-pronunciation, multi-pronunciation variant selection, Viterbi forced alignment, and autocorrelation F0/energy prosody cues in pure TypeScript with zero GPL or Kaldi dependencies.
- **Offline BSD-2-Clause CMUdict G2P:** Bundles compressed CMUdict (`126,052` words, `~911 KB` gzipped, decompressed in-browser via native `DecompressionStream`) + morphological voicing assimilation + letter-to-sound fallback for arbitrary custom English sentences.
- **Bilingual VI/EN Articulatory Coach:** Highlights dropped final consonants, dark `/l/`, dental fricatives (`/θ, ð/`), tense/lax vowel confusions, and multi-syllable word stress with click-to-replay word audio slices.

## Apache-2.0 Model Checkpoints

- **Compact Browser / Edge Model (used live here):** [`hoangkhaiminh/opengop-distilhubert-int8`](https://huggingface.co/hoangkhaiminh/opengop-distilhubert-int8)
- **Flagship Server CPU Model:** [`hoangkhaiminh/opengop-hubert-base-int8`](https://huggingface.co/hoangkhaiminh/opengop-hubert-base-int8)

## Building & Deploying to a Free Hugging Face Static Space

```bash
# 1. Export pre-phonemized practice drills, bundled BSD CMUdict, and license notices into demo/frontend/public/static/
python3 demo/frontend/scripts/export_static_assets.py

# 2. Build the self-contained static bundle (demo/frontend/dist/)
cd demo/frontend
npm ci
npm run build
```

Upload the contents of `demo/frontend/dist/` together with:
- This file as `README.md` at the Space root.
- `LICENSE` and `NOTICE` at the Space root, alongside `static/CMUDICT_LICENSE.txt` (generated automatically inside `demo/frontend/dist/static/` alongside `static/LICENSE` and `static/NOTICE` to satisfy Apache-2.0 and BSD-2-Clause redistribution requirements).
- Optionally `models/distilhubert/{encoder_ctc_superb_int8.onnx,mini_gopt_scorer.onnx,model_config.json}` inside the Space repo. Note that Hugging Face Static Spaces serve Git LFS assets (`.onnx`, `.wasm`, `cmudict.json.gz`) via HTTP `302` redirects to the Hugging Face CDN with `Access-Control-Allow-Origin: *`, so browser `fetch()` works seamlessly across origins while audio processing remains 100% client-side.

> Looking to self-host the flagship **HuBERT-Base ONNX INT8** Server CPU backend alongside Browser WASM? See `demo/README_SPACE.md` and `demo/Dockerfile` in the OpenGOP repository.
