/**
 * 100% Client-Side Browser WASM Inference Engine (ONNX Runtime Web + Cache API).
 * Runs `opengop-distilhubert-int8` locally inside the user's browser — zero audio sent to any server!
 * Works identically with or without COOP/COEP headers (multi-threaded SIMD when crossOriginIsolated,
 * single-threaded SIMD on static hosts such as Hugging Face Static Spaces).
 */

import * as ort from "onnxruntime-web/wasm";
import type {
  AssessmentResult,
  CoachingTip,
  G2PWordPreview,
  PhonemeResult,
  PronunciationStatus,
  WordResult,
} from "../types";
import { arpaToIpa } from "../lib/localG2P";
import { generateLocalPhonemeTip, generateLocalStressTip } from "../lib/localCoach";
import { VOCAB_SIZE, logSoftmax2D } from "./ctcAligner";
import {
  DEFAULT_FRAME_MS,
  PHONE_FEATURE_DIM,
  TARGET_SR,
  alignAndBuildFeaturesTS,
  evaluateWordStressOk,
  extractFrameProsodyTS,
  normalizeRmsTS,
  standardizeForSslTS,
} from "./prosody";

const CACHE_NAME = "opengop-wasm-models-v2";
export const MAX_SCRIPTED_SEC = 45;
const MAX_SCRIPTED_SAMPLES = MAX_SCRIPTED_SEC * TARGET_SR;

interface WasmModelConfig {
  schema_version?: string;
  model_name?: string;
  frame_ms?: number;
  encoder_onnx?: string;
  mini_gopt_onnx?: string;
  artifact_sizes_mb?: Record<string, number>;
}

function fnv1aHex(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

function scoreToStatus(score100: number): PronunciationStatus {
  if (score100 >= 80) return "good";
  if (score100 >= 55) return "fair";
  return "poor";
}

function makeVersionedCacheKey(url: string, revision: string): string {
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}opengop_rev=${encodeURIComponent(revision)}`;
}

async function fetchModelConfig(
  cleanBase: string,
): Promise<{ config: WasmModelConfig; revision: string }> {
  const url = `${cleanBase}/model_config.json`;
  try {
    const resp = await fetch(url, { cache: "no-cache" });
    if (resp.ok) {
      const rawText = await resp.text();
      const parsed = JSON.parse(rawText) as WasmModelConfig;
      const schema = parsed.schema_version ?? "v1";
      const rev = `${schema}-${fnv1aHex(rawText)}`;
      return { config: parsed, revision: rev };
    }
  } catch {
    // Gracefully fall back to defaults if model_config.json is unreachable
  }
  return { config: {}, revision: "v2-default" };
}

async function fetchWithProgress(
  url: string,
  fileLabel: string,
  onProgress?: (msg: string) => void,
): Promise<ArrayBuffer> {
  onProgress?.(`Downloading ${fileLabel} (cached locally after first run)...`);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);

  const totalBytes = Number(resp.headers.get("content-length") ?? "0");
  if (!resp.body || !Number.isFinite(totalBytes) || totalBytes <= 0) {
    return await resp.arrayBuffer();
  }

  // Single pre-allocated buffer avoids holding both raw chunk list + merged copy in RAM
  let buffer = new Uint8Array(totalBytes);
  const reader = resp.body.getReader();
  let received = 0;
  let lastReportedMb = -1;
  const totalMb = (totalBytes / (1024 * 1024)).toFixed(1);

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      const needed = received + value.byteLength;
      if (needed > buffer.byteLength) {
        const grown = new Uint8Array(Math.max(needed, buffer.byteLength * 2));
        grown.set(buffer.subarray(0, received), 0);
        buffer = grown;
      }
      buffer.set(value, received);
      received = needed;
      const curMb = Math.floor(received / (2 * 1024 * 1024));
      if (curMb !== lastReportedMb) {
        lastReportedMb = curMb;
        const doneMb = (received / (1024 * 1024)).toFixed(1);
        onProgress?.(`Downloading ${fileLabel} (${doneMb} / ${totalMb} MB)...`);
      }
    }
  }

  return received === buffer.byteLength ? buffer.buffer : buffer.slice(0, received).buffer;
}

async function fetchCachedArrayBuffer(
  url: string,
  revision: string,
  onProgress?: (msg: string) => void,
): Promise<ArrayBuffer> {
  const fileLabel = url.split("/").pop() ?? "model.onnx";
  const cacheKey = makeVersionedCacheKey(url, revision);

  let cache: Cache | null = null;
  if (typeof caches !== "undefined") {
    try {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(cacheKey);
      if (hit) {
        onProgress?.(`Loaded cached ${fileLabel}`);
        return await hit.arrayBuffer();
      }
    } catch {
      // Cache API may be unavailable in strict third-party iframe / private browsing contexts
      cache = null;
    }
  }

  const buf = await fetchWithProgress(url, fileLabel, onProgress);

  if (cache) {
    try {
      // Evict older revisions of the same artifact URL before storing the new revision
      const existingKeys = await cache.keys();
      for (const req of existingKeys) {
        if (req.url.startsWith(`${url}?opengop_rev=`) || req.url === url) {
          await cache.delete(req);
        }
      }
      await cache.put(
        cacheKey,
        new Response(buf, {
          headers: { "Content-Type": "application/octet-stream" },
        }),
      );
    } catch {
      // Ignore quota / storage-partitioning errors cleanly
    }
  }

  return buf;
}

async function safeReleaseSession(sess: ort.InferenceSession | null): Promise<void> {
  if (!sess) return;
  try {
    await sess.release();
  } catch {
    // Ignore already-released session errors
  }
}

export class BrowserWasmAssessor {
  private encSess: ort.InferenceSession | null = null;
  private goptSess: ort.InferenceSession | null = null;
  private loadedBaseUrl: string | null = null;
  private frameMs: number = DEFAULT_FRAME_MS;
  private modelName: string = "opengop-distilhubert-int8 (WASM)";
  private loadPromise: Promise<void> | null = null;
  private loadingBaseUrl: string | null = null;

  async ensureLoaded(baseUrl: string, onProgress?: (msg: string) => void): Promise<void> {
    const cleanBase = baseUrl.replace(/\/+$/, "");
    if (this.encSess && this.loadedBaseUrl === cleanBase) return;

    // Coalesce concurrent callers targeting the same model baseUrl
    if (this.loadPromise && this.loadingBaseUrl === cleanBase) {
      return this.loadPromise;
    }

    // If an in-flight load for a different baseUrl exists, wait for it to settle before switching
    if (this.loadPromise) {
      try {
        await this.loadPromise;
      } catch {
        // Proceed with loading the newly requested baseUrl
      }
      if (this.encSess && this.loadedBaseUrl === cleanBase) return;
    }

    const doLoad = async (): Promise<void> => {
      // Release previous sessions before replacing baseUrl so WASM memory is freed
      if (this.encSess || this.goptSess) {
        const oldEnc = this.encSess;
        const oldGopt = this.goptSess;
        this.encSess = null;
        this.goptSess = null;
        this.loadedBaseUrl = null;
        await safeReleaseSession(oldEnc);
        await safeReleaseSession(oldGopt);
      }

      const canThread = typeof SharedArrayBuffer !== "undefined" && Boolean(self.crossOriginIsolated);
      ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
      ort.env.wasm.numThreads = canThread ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

      const { config, revision } = await fetchModelConfig(cleanBase);
      this.frameMs =
        typeof config.frame_ms === "number" && Number.isFinite(config.frame_ms) && config.frame_ms > 0
          ? config.frame_ms
          : DEFAULT_FRAME_MS;
      this.modelName =
        typeof config.model_name === "string" && config.model_name.trim()
          ? `${config.model_name.trim()} (WASM)`
          : "opengop-distilhubert-int8 (WASM)";

      const encFile = config.encoder_onnx || "encoder_ctc_superb_int8.onnx";
      const goptFile = config.mini_gopt_onnx || "mini_gopt_scorer.onnx";

      const encBuf = await fetchCachedArrayBuffer(`${cleanBase}/${encFile}`, revision, onProgress);
      onProgress?.("Compiling ONNX INT8 WebAssembly session...");
      const nextEnc = await ort.InferenceSession.create(encBuf, { executionProviders: ["wasm"] });

      let nextGopt: ort.InferenceSession | null = null;
      try {
        const goptBuf = await fetchCachedArrayBuffer(`${cleanBase}/${goptFile}`, revision, onProgress);
        nextGopt = await ort.InferenceSession.create(goptBuf, { executionProviders: ["wasm"] });
      } catch {
        nextGopt = null;
      }

      this.encSess = nextEnc;
      this.goptSess = nextGopt;
      this.loadedBaseUrl = cleanBase;
      onProgress?.("Local WASM engine ready");
    };

    this.loadingBaseUrl = cleanBase;
    this.loadPromise = doLoad().finally(() => {
      if (this.loadingBaseUrl === cleanBase) {
        this.loadPromise = null;
        this.loadingBaseUrl = null;
      }
    });

    return this.loadPromise;
  }

  async dispose(): Promise<void> {
    const oldEnc = this.encSess;
    const oldGopt = this.goptSess;
    this.encSess = null;
    this.goptSess = null;
    this.loadedBaseUrl = null;
    await safeReleaseSession(oldEnc);
    await safeReleaseSession(oldGopt);
  }

  async assessLocal(
    pcm16k: Float32Array,
    text: string,
    wordsPreview: G2PWordPreview[],
  ): Promise<AssessmentResult> {
    if (!this.encSess) throw new Error("WASM engine not initialized");
    const t0 = performance.now();

    let audioPcm = pcm16k;
    let truncatedToSec: number | null = null;
    if (pcm16k.length > MAX_SCRIPTED_SAMPLES) {
      audioPcm = pcm16k.subarray(0, MAX_SCRIPTED_SAMPLES);
      truncatedToSec = MAX_SCRIPTED_SEC;
    }

    const durationSec = Math.round((audioPcm.length / TARGET_SR) * 100) / 100;
    const hasAnyPhones = wordsPreview.some((w) => w.phones.length > 0);
    if (!hasAnyPhones) {
      return {
        text,
        mode: "browser_wasm_local",
        model_name: this.modelName,
        duration_sec: durationSec,
        latency_ms: Math.round((performance.now() - t0) * 10) / 10,
        utterance: { accuracy: 0, fluency: 0, prosody: 0, total: 0, completeness: 0 },
        words: [],
        tips: [],
        meta: {
          execution: "100% browser WASM (zero server audio)",
          ...(truncatedToSec !== null ? { truncated_to_sec: truncatedToSec } : {}),
        },
      };
    }

    // Match Python pipeline exactly: RMS-normalized audio for prosody, standardized for SSL encoder
    const rmsWav = normalizeRmsTS(audioPcm);
    const sslWav = standardizeForSslTS(rmsWav);

    const encOut = await this.encSess.run({
      input_values: new ort.Tensor("float32", sslWav, [1, sslWav.length]),
    });

    const ctcTensor = encOut["ctc_logits"];
    const embTensor = encOut["superb_frames"];
    const T = ctcTensor.dims[1];
    const D = embTensor.dims[2];
    const ctcData = ctcTensor.data as Float32Array;
    const embData = embTensor.data as Float32Array;

    const prosody = extractFrameProsodyTS(rmsWav, T, TARGET_SR, this.frameMs);
    const lp = logSoftmax2D(ctcData, T, VOCAB_SIZE);

    const {
      resolvedWords,
      phoneFeatures: pf,
      phoneEmbeddings: pe,
      phoneIds: pid,
      wordStressMargin,
      alignedMeta,
    } = alignAndBuildFeaturesTS(lp, embData, T, D, wordsPreview, prosody, this.frameMs, true);

    const K = alignedMeta.length;
    let phoneScores = Float32Array.from(alignedMeta.map((m) => m.zsScore));
    let stressProbs: Float32Array | null = null;
    const completenessFallback =
      (alignedMeta.reduce((acc, m) => acc + (m.isDeleted ? 0 : 1), 0) / Math.max(1, K)) * 10;
    let uttArr = [0, 0, 0, 0, completenessFallback];

    if (this.goptSess && K > 0) {
      const gOut = await this.goptSess.run({
        phone_features: new ort.Tensor("float32", pf, [1, K, PHONE_FEATURE_DIM]),
        phone_embeddings: new ort.Tensor("float32", pe, [1, K, D]),
        phone_ids: new ort.Tensor("int64", pid, [1, K]),
      });
      phoneScores = new Float32Array(gOut["phone_scores"].data as Float32Array);
      const stressTensor = gOut["word_stress_logits"];
      if (stressTensor) {
        const rawStress = stressTensor.data as Float32Array;
        stressProbs = new Float32Array(rawStress.length);
        for (let i = 0; i < rawStress.length; i++) {
          const clamped = Math.max(-20, Math.min(20, rawStress[i]));
          stressProbs[i] = 1 / (1 + Math.exp(-clamped));
        }
      }
      const uRaw = gOut["utt_scores"].data as Float32Array;
      uttArr = [
        uRaw[0],
        uRaw[1],
        uRaw[2],
        uRaw[3],
        uRaw.length > 4 ? uRaw[4] : completenessFallback,
      ];
    } else {
      const avg = (phoneScores.reduce((a, b) => a + b, 0) / Math.max(1, K)) * 5;
      uttArr = [avg, avg, avg, avg, completenessFallback];
    }

    const wordsOut: WordResult[] = [];
    const allTips: CoachingTip[] = [];
    let c2 = 0;

    for (let wi = 0; wi < resolvedWords.length; wi++) {
      const w = resolvedWords[wi];
      const phList: PhonemeResult[] = [];
      const wTips: CoachingTip[] = [];
      let sumP = 0;
      let minP = 2;
      let stressProbSum = 0;
      const nW = w.phones.length;

      for (let li = 0; li < nW; li++) {
        const k = c2++;
        const meta = alignedMeta[k];
        let sc = Math.max(0, Math.min(2, phoneScores[k]));
        if (meta.isDeleted && meta.gopAf < -1.0) {
          sc = Math.min(sc, Math.max(0, Math.min(0.85, 0.25 * sc + 0.75 * meta.zsScore)));
        }
        sumP += sc;
        if (sc < minP) minP = sc;
        if (stressProbs) stressProbSum += stressProbs[k];

        const sc100 = Math.round(sc * 500) / 10;
        const phoneRes: PhonemeResult = {
          phone: w.phones[li],
          base_phone: w.base_phones[li],
          ipa: arpaToIpa(w.phones[li]),
          position: nW === 1 ? "single" : li === 0 ? "initial" : li === nW - 1 ? "final" : "medial",
          start_ms: meta.startMs,
          end_ms: meta.endMs,
          score_0_2: Math.round(sc * 1000) / 1000,
          score_100: sc100,
          status: scoreToStatus(sc100),
          is_deleted: meta.isDeleted,
          competing_phone: meta.competingPhone,
          lpr: Math.round(meta.lpr * 1000) / 1000,
          gop_af: Math.round(meta.gopAf * 1000) / 1000,
        };
        phList.push(phoneRes);

        if (sc < 1.35 || meta.isDeleted) {
          wTips.push(generateLocalPhonemeTip(w.text, phoneRes));
        }
      }

      const wScore10 = Math.max(0, Math.min(10, (0.75 * (sumP / Math.max(1, nW)) + 0.25 * minP) * 5));
      const wScore100 = Math.round(wScore10 * 100) / 10;

      const meanStressProb = stressProbs && nW > 0 ? stressProbSum / nW : null;
      const stressOk = evaluateWordStressOk(
        w.num_syllables,
        wordStressMargin[wi] ?? 1.0,
        meanStressProb,
      );
      if (!stressOk) {
        wTips.push(generateLocalStressTip(w.text, w.ipa));
      }

      allTips.push(...wTips.slice(0, 2));

      wordsOut.push({
        text: w.text,
        ipa: w.ipa,
        start_ms: phList[0]?.start_ms ?? 0,
        end_ms: phList[phList.length - 1]?.end_ms ?? 0,
        score_0_10: Math.round(wScore10 * 100) / 100,
        score_100: wScore100,
        status: scoreToStatus(wScore100),
        stress_ok: stressOk,
        stress_score: stressOk ? 10 : 5,
        phonemes: phList,
        tips: wTips,
      });
    }

    return {
      text,
      mode: "browser_wasm_local",
      model_name: this.modelName,
      duration_sec: durationSec,
      latency_ms: Math.round((performance.now() - t0) * 10) / 10,
      utterance: {
        accuracy: Math.round(Math.max(0, Math.min(10, uttArr[0])) * 100) / 100,
        fluency: Math.round(Math.max(0, Math.min(10, uttArr[1])) * 100) / 100,
        prosody: Math.round(Math.max(0, Math.min(10, uttArr[2])) * 100) / 100,
        total: Math.round(Math.max(0, Math.min(10, uttArr[3])) * 100) / 100,
        completeness: Math.round(Math.max(0, Math.min(10, uttArr[4])) * 100) / 100,
      },
      words: wordsOut,
      tips: allTips,
      meta: {
        execution: "100% browser WASM (zero server audio)",
        threaded_simd: Boolean(self.crossOriginIsolated),
        frame_ms: this.frameMs,
        ...(truncatedToSec !== null ? { truncated_to_sec: truncatedToSec } : {}),
      },
    };
  }
}
