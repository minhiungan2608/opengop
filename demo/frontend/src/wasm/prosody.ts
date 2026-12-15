/**
 * Pure TypeScript port of OpenGOP audio normalization, 50 Hz frame prosody extraction
 * (`src/opengop/audio.py:extract_frame_prosody`), multi-pronunciation CTC variant selection
 * (`src/opengop/aligner.py:select_best_pronunciations`), 52-dim Mini-GOPT feature assembly,
 * and hybrid prosodic+neural stress evaluation (`src/opengop/scorer.py`).
 *
 * Kept DOM- and ORT-free so both Browser WASM and automated Node parity tests execute
 * the exact same math.
 */

import type { G2PWordPreview } from "../types";
import {
  VOWELS,
  normalizePhone,
  phoneToId,
  phonesToIpaWord,
  stripStress,
} from "../lib/localG2P";
import {
  ARPABET_39,
  BLANK_ID,
  FIRST_PHONE_ID,
  NEG_INF,
  SIL_ID,
  VOCAB_SIZE,
  computeExactGopAfOTL,
  ctcForwardLogLikTS,
  ctcViterbiAlignTS,
} from "./ctcAligner";

export const TARGET_SR = 16000;
export const DEFAULT_FRAME_MS = 20.0;
export const PHONE_FEATURE_DIM = 52;

export interface FrameProsody {
  energyDb: Float32Array;
  f0Hz: Float32Array;
  voiced: Float32Array;
}

export interface ResolvedWord extends G2PWordPreview {
  variants: string[][];
  chosen_index: number;
  phone_ids: number[];
  base_phones: string[];
  stress_pattern: number[];
}

export interface AlignedPhoneMeta {
  lpr: number;
  lpm: number;
  gopAf: number;
  canonicalProb: number;
  blankRatio: number;
  isDeleted: boolean;
  competingPhone: string;
  startFrame: number;
  endFrame: number;
  startMs: number;
  endMs: number;
  zsScore: number;
}

export interface FeatureMatrixOutput {
  resolvedWords: ResolvedWord[];
  fullLL: number;
  gopAf: Float32Array;
  phoneFeatures: Float32Array;
  phoneEmbeddings: Float32Array;
  phoneIds: BigInt64Array;
  wordStressMargin: number[];
  alignedMeta: AlignedPhoneMeta[];
}

function roundTo(val: number, decimals: number): number {
  const factor = Math.pow(10, decimals);
  return Math.round(val * factor) / factor;
}

function median(values: readonly number[]): number {
  const n = values.length;
  if (n === 0) return 0;
  const sorted = Float64Array.from(values).sort();
  const mid = n >> 1;
  return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/** Peak-safe RMS loudness normalization (-20 dBFS, silence-guarded, max +24 dB). */
export function normalizeRmsTS(pcm: Float32Array): Float32Array {
  const n = pcm.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  let sq = 0;
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const v = pcm[i];
    sq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sq / n);
  if (rms < 1e-4) {
    for (let i = 0; i < n; i++) out[i] = Math.max(-0.99, Math.min(0.99, pcm[i]));
    return out;
  }

  const targetRms = Math.pow(10, -20.0 / 20.0); // 0.1
  const maxGain = Math.pow(10, 24.0 / 20.0);
  const gain = Math.min(targetRms / rms, maxGain, 0.99 / Math.max(peak, 1e-7));
  for (let i = 0; i < n; i++) {
    out[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * gain));
  }
  return out;
}

/** Zero-mean unit-variance standardization matching HuBERT / DistilHuBERT feature extractors. */
export function standardizeForSslTS(wav: Float32Array): Float32Array {
  const n = wav.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  let sum = 0;
  for (let i = 0; i < n; i++) sum += wav[i];
  const mean = sum / n;
  let vsum = 0;
  for (let i = 0; i < n; i++) {
    const d = wav[i] - mean;
    vsum += d * d;
  }
  const std = Math.sqrt(vsum / n + 1e-7);
  for (let i = 0; i < n; i++) out[i] = (wav[i] - mean) / std;
  return out;
}

/**
 * Pure TypeScript port of `src/opengop/audio.py:extract_frame_prosody`.
 * Extracts 50 Hz frame-aligned energy (dB, floored at -60) and autocorrelation F0 (75–450 Hz).
 */
export function extractFrameProsodyTS(
  wav: Float32Array,
  nFrames?: number,
  sr: number = TARGET_SR,
  hopMs: number = DEFAULT_FRAME_MS,
): FrameProsody {
  const hop = Math.max(1, Math.round((sr * hopMs) / 1000.0)); // 320 samples @ 16 kHz, 20 ms
  const win = hop * 2; // 640 samples (40 ms)
  const totalFrames = nFrames ?? Math.max(1, Math.floor(wav.length / hop));

  const energyDb = new Float32Array(totalFrames);
  energyDb.fill(-60.0);
  const f0Hz = new Float32Array(totalFrames);
  const voiced = new Float32Array(totalFrames);

  const minLag = Math.max(1, Math.floor(sr / 450.0)); // 35
  const maxLag = Math.min(win - 1, Math.floor(sr / 75.0)); // 213

  const hann = new Float32Array(win);
  if (win === 1) {
    hann[0] = 1.0;
  } else {
    const denom = win - 1;
    for (let i = 0; i < win; i++) {
      hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / denom);
    }
  }

  const padLeft = Math.floor(win / 2);
  const padRight = win;
  const padded = new Float32Array(padLeft + wav.length + padRight);
  padded.set(wav, padLeft);

  const x = new Float32Array(win);

  for (let t = 0; t < totalFrames; t++) {
    const s = t * hop;
    if (s + win > padded.length) break;

    let sumSq = 0;
    let sumVal = 0;
    for (let i = 0; i < win; i++) {
      const v = padded[s + i];
      sumSq += v * v;
      sumVal += v;
    }
    const rms = Math.sqrt(sumSq / win + 1e-12);
    const db = 20.0 * Math.log10(Math.max(rms, 1e-6));
    energyDb[t] = Math.max(-60.0, db);

    if (rms < 0.015) continue;

    const frameMean = sumVal / win;
    let ac0 = 0;
    for (let i = 0; i < win; i++) {
      const val = (padded[s + i] - frameMean) * hann[i];
      x[i] = val;
      ac0 += val * val;
    }
    if (ac0 <= 1e-9 || minLag > maxLag) continue;

    let bestIdx = 0;
    let bestPeak = -Infinity;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let ac = 0;
      const limit = win - lag;
      for (let i = 0; i < limit; i++) {
        ac += x[i] * x[i + lag];
      }
      const norm = ac / ac0;
      if (norm > bestPeak) {
        bestPeak = norm;
        bestIdx = lag - minLag;
      }
    }

    if (bestPeak >= 0.45) {
      f0Hz[t] = sr / (minLag + bestIdx);
      voiced[t] = 1.0;
    }
  }

  return { energyDb, f0Hz, voiced };
}

function buildResolvedWord(
  w: G2PWordPreview,
  variants: string[][],
  chosenIndex: number,
): ResolvedWord {
  const safeIdx = Math.max(0, Math.min(chosenIndex, variants.length - 1));
  const phones = variants[safeIdx];
  const basePhones = phones.map((p) => normalizePhone(p));
  const phoneIds = phones.map((p) => phoneToId(p));
  const stressPattern = phones.map((p) => stripStress(p).stress);
  let numSyllables = 0;
  for (const p of phones) {
    if (VOWELS.has(stripStress(p).base)) numSyllables += 1;
  }
  return {
    ...w,
    phones,
    variants,
    chosen_index: safeIdx,
    ipa: phonesToIpaWord(phones),
    phone_ids: phoneIds,
    base_phones: basePhones,
    stress_pattern: stressPattern,
    num_syllables: numSyllables,
  };
}

/**
 * Greedy coordinate CTC variant selection matching `src/opengop/aligner.py:select_best_pronunciations`.
 * Selects each multi-pronunciation word's highest-CTC-likelihood variant before Viterbi & GOP-AF.
 */
export function selectBestPronunciationsTS(
  lp: Float64Array,
  T: number,
  V: number,
  words: readonly G2PWordPreview[],
  blankId: number = BLANK_ID,
): ResolvedWord[] {
  const wordVariants: string[][][] = words.map((w) =>
    w.variants && w.variants.length > 0 ? w.variants.map((v) => [...v]) : [[...w.phones]],
  );
  const variantIds: number[][][] = wordVariants.map((vs) =>
    vs.map((v) => v.map((p) => phoneToId(p))),
  );
  const chosen: number[] = words.map(() => 0);

  const ambiguous: number[] = [];
  for (let wi = 0; wi < words.length; wi++) {
    if (wordVariants[wi].length > 1) ambiguous.push(wi);
  }

  if (ambiguous.length > 0 && T > 0) {
    const flatten = (): number[] => {
      const out: number[] = [];
      for (let i = 0; i < chosen.length; i++) {
        const ids = variantIds[i][chosen[i]];
        for (let j = 0; j < ids.length; j++) out.push(ids[j]);
      }
      return out;
    };

    let bestLL = ctcForwardLogLikTS(lp, T, V, flatten(), blankId);
    for (const wi of ambiguous) {
      const origIdx = chosen[wi];
      let bestV = origIdx;
      const nVars = wordVariants[wi].length;
      for (let vi = 0; vi < nVars; vi++) {
        if (vi === origIdx) continue;
        chosen[wi] = vi;
        const ll = ctcForwardLogLikTS(lp, T, V, flatten(), blankId);
        if (ll > bestLL + 1e-4) {
          bestLL = ll;
          bestV = vi;
        }
      }
      chosen[wi] = bestV;
    }
  }

  return words.map((w, wi) => buildResolvedWord(w, wordVariants[wi], chosen[wi]));
}

/**
 * Run CTC variant selection, Viterbi alignment, exact O(T*L) GOP-AF, and exact 52-dim
 * Mini-GOPT feature matrix + word prosodic stress margin matching `aligner.py` & `scorer.py`.
 */
export function alignAndBuildFeaturesTS(
  lp: Float64Array,
  embData: Float32Array,
  T: number,
  D: number,
  wordsPreview: readonly G2PWordPreview[],
  prosody: FrameProsody,
  frameMs: number = DEFAULT_FRAME_MS,
  resolveVariants: boolean = true,
): FeatureMatrixOutput {
  const resolvedWords = resolveVariants
    ? selectBestPronunciationsTS(lp, T, VOCAB_SIZE, wordsPreview)
    : wordsPreview.map((w) =>
        buildResolvedWord(
          w,
          w.variants && w.variants.length > 0 ? w.variants.map((v) => [...v]) : [[...w.phones]],
          0,
        ),
      );

  const targetIds: number[] = [];
  for (const w of resolvedWords) {
    for (const id of w.phone_ids) targetIds.push(id);
  }
  const K = targetIds.length;
  if (K === 0) {
    return {
      resolvedWords,
      fullLL: 0,
      gopAf: new Float32Array(0),
      phoneFeatures: new Float32Array(0),
      phoneEmbeddings: new Float32Array(0),
      phoneIds: new BigInt64Array(0),
      wordStressMargin: resolvedWords.map(() => 1.0),
      alignedMeta: [],
    };
  }

  const spans = ctcViterbiAlignTS(lp, T, VOCAB_SIZE, targetIds);
  const { fullLL, gopAf } = computeExactGopAfOTL(lp, T, VOCAB_SIZE, targetIds);

  const pf = new Float32Array(K * PHONE_FEATURE_DIM);
  const pe = new Float32Array(K * D);
  const pid = new BigInt64Array(K);
  const alignedMeta: AlignedPhoneMeta[] = new Array(K);

  const wordGroups: number[][] = [];
  let cursor = 0;
  for (let wi = 0; wi < resolvedWords.length; wi++) {
    const w = resolvedWords[wi];
    const nW = w.phones.length;
    const idxs: number[] = [];
    for (let li = 0; li < nW; li++) {
      const k = cursor++;
      idxs.push(k);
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
      const dstOff = k * D;
      for (let t = sClamped; t < eClamped; t++) {
        const srcOff = t * D;
        for (let d = 0; d < D; d++) pe[dstOff + d] += embData[srcOff + d] * invSpan;
      }

      // Weighted non-blank phone posterior over [ctxS, ctxE)
      const meanPr = new Float64Array(39);
      let wSum = 0;
      let maxCanonLp = NEG_INF;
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

      let maxPhoneLp = NEG_INF;
      let bestCompIdx = 0;
      let bestCompLp = NEG_INF;
      const pfOff = k * PHONE_FEATURE_DIM;
      for (let q = 0; q < 39; q++) {
        const clampedPr = Math.max(1e-9, Math.min(1.0, meanPr[q] / Math.max(wSum, 1e-9)));
        const lpQ = Math.log(clampedPr);
        pf[pfOff + q] = lpQ;
        if (lpQ > maxPhoneLp) maxPhoneLp = lpQ;
        if (q !== p39 && lpQ > bestCompLp) {
          bestCompLp = lpQ;
          bestCompIdx = q;
        }
      }

      const lprRaw = pf[pfOff + p39] - maxPhoneLp;
      const lpmRaw = pf[pfOff + p39] - bestCompLp;
      const canonProbRaw = Math.exp(maxCanonLp);
      const blankRatioRaw = ef > sf ? blankCnt / (ef - sf) : 1;
      const gAfRaw = gopAf[k];
      const isDeleted =
        (gAfRaw <= 0.15 && canonProbRaw < 0.25) || (gAfRaw < -0.5 && canonProbRaw < 0.45);

      const startMs = roundTo(sf * frameMs, 1);
      const endMs = roundTo(ef * frameMs, 1);
      const durMs = Math.max(0, endMs - startMs);

      const lpr = roundTo(lprRaw, 4);
      const lpm = roundTo(lpmRaw, 4);
      const gAf = roundTo(gAfRaw, 4);
      const canonProb = roundTo(canonProbRaw, 4);
      const blankRatio = roundTo(blankRatioRaw, 4);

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
        ? Math.max(0, Math.min(0.45, 0.35 * Math.exp(Math.min(gAfRaw, 0))))
        : Math.max(
            0,
            Math.min(
              2,
              2 *
                (0.4 * Math.exp(0.45 * Math.min(lprRaw, 0)) +
                  0.3 / (1 + Math.exp(-0.9 * (lpmRaw + 0.5))) +
                  0.3 / (1 + Math.exp(-0.65 * (gAfRaw - 0.5)))),
            ),
          );

      alignedMeta[k] = {
        lpr,
        lpm,
        gopAf: gAf,
        canonicalProb: canonProb,
        blankRatio,
        isDeleted,
        competingPhone: isDeleted ? "<del>" : ARPABET_39[bestCompIdx],
        startFrame: sf,
        endFrame: ef,
        startMs,
        endMs,
        zsScore: roundTo(zs, 4),
      };
    }
    wordGroups.push(idxs);
  }

  // Per-word baseline energy & voiced F0 for relative stress prominence (scorer.py:229-292)
  const { energyDb, f0Hz, voiced } = prosody;
  const Tp = energyDb.length;
  const wordEnergyMean = new Float64Array(resolvedWords.length);
  const wordF0Mean = new Float64Array(resolvedWords.length);

  for (let wi = 0; wi < resolvedWords.length; wi++) {
    const idxs = wordGroups[wi];
    if (idxs.length === 0 || Tp === 0) continue;
    const s0 = Math.max(0, Math.min(Tp - 1, alignedMeta[idxs[0]].startFrame));
    const e0 = Math.max(s0 + 1, Math.min(Tp, alignedMeta[idxs[idxs.length - 1]].endFrame));
    let eSum = 0;
    const vf: number[] = [];
    for (let t = s0; t < e0; t++) {
      eSum += energyDb[t];
      if (voiced[t] > 0.5) vf.push(f0Hz[t]);
    }
    wordEnergyMean[wi] = eSum / (e0 - s0);
    wordF0Mean[wi] = vf.length > 0 ? median(vf) : 0.0;
  }

  const phoneProminence = new Float64Array(K);
  const wordStressMargin: number[] = new Array(resolvedWords.length);

  for (let wi = 0; wi < resolvedWords.length; wi++) {
    const w = resolvedWords[wi];
    const idxs = wordGroups[wi];
    const primary: number[] = [];
    const otherV: number[] = [];

    for (let li = 0; li < idxs.length; li++) {
      const k = idxs[li];
      const meta = alignedMeta[k];
      let relE = 0.0;
      let relF0St = 0.0;

      if (Tp > 0) {
        const sp = Math.max(0, Math.min(Tp - 1, meta.startFrame));
        const ep = Math.max(sp + 1, Math.min(Tp, meta.endFrame));
        let pESum = 0;
        const vf: number[] = [];
        for (let t = sp; t < ep; t++) {
          pESum += energyDb[t];
          if (voiced[t] > 0.5) vf.push(f0Hz[t]);
        }
        const pE = pESum / (ep - sp);
        relE = pE - wordEnergyMean[wi];
        const wF0 = wordF0Mean[wi];
        if (vf.length > 0 && wF0 > 1.0) {
          relF0St = 12.0 * Math.log2(Math.max(median(vf), 1.0) / wF0);
        }
      }

      const durMs = Math.max(0, meta.endMs - meta.startMs);
      phoneProminence[k] =
        0.45 * (relE / 5.0) + 0.30 * (relF0St / 3.0) + 0.25 * Math.log1p(durMs / 80.0);

      const pfOff = k * PHONE_FEATURE_DIM;
      pf[pfOff + 49] = Math.max(-3.0, Math.min(3.0, relE / 10.0));
      pf[pfOff + 50] = Math.max(-3.0, Math.min(3.0, relF0St / 6.0));

      if (VOWELS.has(w.base_phones[li])) {
        if (w.stress_pattern[li] === 1) primary.push(k);
        else otherV.push(k);
      }
    }

    if (primary.length > 0 && otherV.length > 0) {
      let pProm = -Infinity;
      for (const k of primary) if (phoneProminence[k] > pProm) pProm = phoneProminence[k];
      let oProm = -Infinity;
      for (const k of otherV) if (phoneProminence[k] > oProm) oProm = phoneProminence[k];
      wordStressMargin[wi] = pProm - oProm;
    } else {
      wordStressMargin[wi] = 1.0;
    }
  }

  return {
    resolvedWords,
    fullLL,
    gopAf,
    phoneFeatures: pf,
    phoneEmbeddings: pe,
    phoneIds: pid,
    wordStressMargin,
    alignedMeta,
  };
}

/** Hybrid neural + prosodic word stress decision matching `src/opengop/scorer.py:726-735`. */
export function evaluateWordStressOk(
  numSyllables: number,
  wordStressMargin: number,
  meanStressProb: number | null,
): boolean {
  if (numSyllables < 2) return true;
  if (meanStressProb !== null) {
    return !(meanStressProb < 0.45 || (meanStressProb < 0.65 && wordStressMargin < -0.45));
  }
  return wordStressMargin >= -0.45;
}
