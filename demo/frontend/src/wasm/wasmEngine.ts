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
import { arpaToIpa, normalizePhone, phoneToId, stripStress } from "../lib/localG2P";
import { generateLocalPhonemeTip, generateLocalStressTip } from "../lib/localCoach";
import {
  ARPABET_39,
  BLANK_ID,
  FIRST_PHONE_ID,
  SIL_ID,
  VOCAB_SIZE,
  computeExactGopAfOTL,
  ctcViterbiAlignTS,
  logSoftmax2D,
} from "./ctcAligner";

const CACHE_NAME = "opengop-wasm-models-v1";
const PHONE_FEATURE_DIM = 52;

function scoreToStatus(score100: number): PronunciationStatus {
  if (score100 >= 80) return "good";
  if (score100 >= 55) return "fair";
  return "poor";
}

function normalizeRmsAndStandardize(pcm: Float32Array): Float32Array {
  const n = pcm.length;
  if (n === 0) return pcm;
  let sq = 0;
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const v = pcm[i];
    sq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sq / n);
  const rmsNorm = new Float32Array(n);
  if (rms >= 1e-4) {
    const gain = Math.min(0.1 / rms, Math.pow(10, 24 / 20), 0.99 / Math.max(peak, 1e-7));
    for (let i = 0; i < n; i++) rmsNorm[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * gain));
  } else {
    rmsNorm.set(pcm);
  }
  let sum = 0;
  for (let i = 0; i < n; i++) sum += rmsNorm[i];
  const mean = sum / n;
  let vsum = 0;
  for (let i = 0; i < n; i++) {
    const d = rmsNorm[i] - mean;
    vsum += d * d;
  }
  const std = Math.sqrt(vsum / n + 1e-7);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (rmsNorm[i] - mean) / std;
  return out;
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

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  let lastReportedMb = -1;
  const totalMb = (totalBytes / (1024 * 1024)).toFixed(1);

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const curMb = Math.floor(received / (2 * 1024 * 1024));
      if (curMb !== lastReportedMb) {
        lastReportedMb = curMb;
        const doneMb = (received / (1024 * 1024)).toFixed(1);
        onProgress?.(`Downloading ${fileLabel} (${doneMb} / ${totalMb} MB)...`);
      }
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged.buffer;
}

async function fetchCachedArrayBuffer(
  url: string,
  onProgress?: (msg: string) => void,
): Promise<ArrayBuffer> {
  const fileLabel = url.split("/").pop() ?? "model.onnx";

  let cache: Cache | null = null;
  if (typeof caches !== "undefined") {
    try {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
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
      await cache.put(
        url,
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

export class BrowserWasmAssessor {
  private encSess: ort.InferenceSession | null = null;
  private goptSess: ort.InferenceSession | null = null;
  private loadedBaseUrl: string | null = null;

  async ensureLoaded(baseUrl: string, onProgress?: (msg: string) => void): Promise<void> {
    const cleanBase = baseUrl.replace(/\/+$/, "");
    if (this.encSess && this.loadedBaseUrl === cleanBase) return;

    const canThread = typeof SharedArrayBuffer !== "undefined" && Boolean(self.crossOriginIsolated);
    ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
    ort.env.wasm.numThreads = canThread ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    ort.env.wasm.simd = true;

    const encBuf = await fetchCachedArrayBuffer(`${cleanBase}/encoder_ctc_superb_int8.onnx`, onProgress);
    onProgress?.("Compiling ONNX INT8 WebAssembly session...");
    this.encSess = await ort.InferenceSession.create(encBuf, { executionProviders: ["wasm"] });

    try {
      const goptBuf = await fetchCachedArrayBuffer(`${cleanBase}/mini_gopt_scorer.onnx`, onProgress);
      this.goptSess = await ort.InferenceSession.create(goptBuf, { executionProviders: ["wasm"] });
    } catch {
      this.goptSess = null;
    }

    this.loadedBaseUrl = cleanBase;
    onProgress?.("Local WASM engine ready");
  }

  async assessLocal(
    pcm16k: Float32Array,
    text: string,
    wordsPreview: G2PWordPreview[],
  ): Promise<AssessmentResult> {
    if (!this.encSess) throw new Error("WASM engine not initialized");
    const t0 = performance.now();

    const targetIds: number[] = [];
    const resolvedWords = wordsPreview.map((w) => {
      const ids =
        w.phone_ids && w.phone_ids.length === w.phones.length
          ? w.phone_ids
          : w.phones.map((p) => phoneToId(p));
      const basePhones =
        w.base_phones && w.base_phones.length === w.phones.length
          ? w.base_phones
          : w.phones.map((p) => normalizePhone(p));
      const stressPattern =
        w.stress_pattern && w.stress_pattern.length === w.phones.length
          ? w.stress_pattern
          : w.phones.map((p) => stripStress(p).stress);
      targetIds.push(...ids);
      return { ...w, phone_ids: ids, base_phones: basePhones, stress_pattern: stressPattern };
    });

    const K = targetIds.length;
    if (K === 0) {
      return {
        text,
        mode: "browser_wasm_local",
        model_name: "opengop-distilhubert-int8 (WASM)",
        duration_sec: Math.round((pcm16k.length / 16000) * 100) / 100,
        latency_ms: Math.round((performance.now() - t0) * 10) / 10,
        utterance: { accuracy: 0, fluency: 0, prosody: 0, total: 0, completeness: 0 },
        words: [],
        tips: [],
        meta: { execution: "100% browser WASM (zero server audio)" },
      };
    }

    const inp = normalizeRmsAndStandardize(pcm16k);
    const encOut = await this.encSess.run({
      input_values: new ort.Tensor("float32", inp, [1, inp.length]),
    });

    const ctcTensor = encOut["ctc_logits"];
    const embTensor = encOut["superb_frames"];
    const T = ctcTensor.dims[1];
    const D = embTensor.dims[2];
    const ctcData = ctcTensor.data as Float32Array;
    const embData = embTensor.data as Float32Array;

    const lp = logSoftmax2D(ctcData, T, VOCAB_SIZE);
    const spans = ctcViterbiAlignTS(lp, T, VOCAB_SIZE, targetIds);
    const { gopAf } = computeExactGopAfOTL(lp, T, VOCAB_SIZE, targetIds);

    const pf = new Float32Array(K * PHONE_FEATURE_DIM);
    const pe = new Float32Array(K * D);
    const pid = new BigInt64Array(K);
    const alignedMeta: Array<{
      lpr: number;
      gopAf: number;
      isDeleted: boolean;
      competingPhone: string;
      startMs: number;
      endMs: number;
      zsScore: number;
    }> = [];

    let cursor = 0;
    for (const w of resolvedWords) {
      const nW = w.phones.length;
      for (let li = 0; li < nW; li++) {
        const k = cursor++;
        const [sf, ef] = spans[k];
        const ctxS = ef - sf <= 1 ? Math.max(0, sf - 1) : sf;
        const ctxE = ef - sf <= 1 ? Math.min(T, ef + 1) : ef;
        const phoneId = targetIds[k];
        const p39 = Math.max(0, phoneId - FIRST_PHONE_ID);
        pid[k] = BigInt(phoneId);

        // Pool superb_frames over [sf, ef)
        const sClamped = Math.max(0, Math.min(T - 1, sf));
        const eClamped = Math.max(sClamped + 1, Math.min(T, ef));
        const invSpan = 1 / (eClamped - sClamped);
        for (let t = sClamped; t < eClamped; t++) {
          const srcOff = t * D;
          const dstOff = k * D;
          for (let d = 0; d < D; d++) pe[dstOff + d] += embData[srcOff + d] * invSpan;
        }

        // Weighted non-blank phone posterior over [ctxS, ctxE)
        const meanPr = new Float64Array(39);
        let wSum = 0;
        let maxCanonLp = -1e30;
        let blankCnt = 0;
        for (let t = ctxS; t < ctxE; t++) {
          const row = t * VOCAB_SIZE;
          const pBlk = Math.exp(lp[row + BLANK_ID]);
          const pSil = Math.exp(lp[row + SIL_ID]);
          const wt = Math.max(1e-4, Math.min(1, 1 - pBlk - pSil));
          wSum += wt;
          for (let q = 0; q < 39; q++) meanPr[q] += Math.exp(lp[row + FIRST_PHONE_ID + q]) * wt;
        }
        for (let t = sf; t < ef; t++) {
          const row = t * VOCAB_SIZE;
          if (lp[row + phoneId] > maxCanonLp) maxCanonLp = lp[row + phoneId];
          if (Math.exp(lp[row + BLANK_ID]) > 0.7) blankCnt++;
        }

        let maxPhoneLp = -1e30;
        let bestCompIdx = 0;
        let bestCompLp = -1e30;
        const pfOff = k * PHONE_FEATURE_DIM;
        for (let q = 0; q < 39; q++) {
          const lpQ = Math.log(Math.max(1e-9, meanPr[q] / Math.max(wSum, 1e-9)));
          pf[pfOff + q] = lpQ;
          if (lpQ > maxPhoneLp) maxPhoneLp = lpQ;
          if (q !== p39 && lpQ > bestCompLp) {
            bestCompLp = lpQ;
            bestCompIdx = q;
          }
        }
        const lpr = pf[pfOff + p39] - maxPhoneLp;
        const lpm = pf[pfOff + p39] - bestCompLp;
        const canonProb = Math.exp(maxCanonLp);
        const blankRatio = ef > sf ? blankCnt / (ef - sf) : 1;
        const durMs = Math.max(0, (ef - sf) * 20);
        const gAf = gopAf[k];
        const isDeleted = (gAf <= 0.15 && canonProb < 0.25) || (gAf < -0.5 && canonProb < 0.45);

        const posIdx = nW === 1 ? 3 : li === 0 ? 0 : li === nW - 1 ? 2 : 1;
        pf[pfOff + 39] = Math.max(-15, Math.min(0, lpr));
        pf[pfOff + 40] = Math.max(-15, Math.min(15, lpm));
        pf[pfOff + 41] = Math.max(-15, Math.min(15, gAf));
        pf[pfOff + 42] = canonProb;
        pf[pfOff + 43] = blankRatio;
        pf[pfOff + 44] = Math.log1p(durMs / 100);
        pf[pfOff + 45 + posIdx] = 1.0;
        const st = w.stress_pattern[li] ?? -1;
        pf[pfOff + 51] = st === 1 ? 1.0 : st === 2 ? 0.5 : 0.0;

        const zs = isDeleted
          ? Math.max(0, Math.min(0.45, 0.35 * Math.exp(Math.min(gAf, 0))))
          : Math.max(
              0,
              Math.min(
                2,
                2 *
                  (0.4 * Math.exp(0.45 * Math.min(lpr, 0)) +
                    0.3 / (1 + Math.exp(-0.9 * (lpm + 0.5))) +
                    0.3 / (1 + Math.exp(-0.65 * (gAf - 0.5)))),
              ),
            );

        alignedMeta.push({
          lpr,
          gopAf: gAf,
          isDeleted,
          competingPhone: isDeleted ? "<del>" : ARPABET_39[bestCompIdx],
          startMs: sf * 20,
          endMs: ef * 20,
          zsScore: zs,
        });
      }
    }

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

    for (const w of resolvedWords) {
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

      let stressOk = true;
      if (w.num_syllables >= 2 && stressProbs && nW > 0) {
        const meanStressProb = stressProbSum / nW;
        stressOk = meanStressProb >= 0.45;
      }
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
      model_name: "opengop-distilhubert-int8 (WASM)",
      duration_sec: Math.round((pcm16k.length / 16000) * 100) / 100,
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
      },
    };
  }
}
