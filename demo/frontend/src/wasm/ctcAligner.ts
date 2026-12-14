/**
 * Exact O(T * L) Prefix-Suffix Segmentation-Free CTC GOP-AF & Viterbi Forced Aligner in TypeScript.
 * Direct bit-accurate port of `src/opengop/aligner.py` for 100% client-side Browser WASM scoring.
 */

export const BLANK_ID = 0;
export const SIL_ID = 1;
export const FIRST_PHONE_ID = 3;
export const VOCAB_SIZE = 42;
const NEG_INF = -1e30;

export const ARPABET_39 = [
  "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
  "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
  "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
  "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
] as const;

function logaddexp(a: number, b: number): number {
  if (a <= NEG_INF * 0.5) return b;
  if (b <= NEG_INF * 0.5) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

function logsumexp(arr: Float64Array): number {
  let m = NEG_INF;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  if (m <= NEG_INF * 0.5) return NEG_INF;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += Math.exp(arr[i] - m);
  return m + Math.log(sum);
}

export function logSoftmax2D(logits: Float32Array, T: number, V: number): Float64Array {
  const out = new Float64Array(T * V);
  for (let t = 0; t < T; t++) {
    const row = t * V;
    let m = -Infinity;
    for (let v = 0; v < V; v++) if (logits[row + v] > m) m = logits[row + v];
    let sum = 0;
    for (let v = 0; v < V; v++) sum += Math.exp(logits[row + v] - m);
    const lse = m + Math.log(sum);
    for (let v = 0; v < V; v++) out[row + v] = logits[row + v] - lse;
  }
  return out;
}

/** Exact O(T * L) Forward-Backward Prefix-Suffix GOP-AF_del (Proposition 1). */
export function computeExactGopAfOTL(
  lp: Float64Array,
  T: number,
  V: number,
  targetIds: number[],
): { fullLL: number; gopAf: Float32Array } {
  const K = targetIds.length;
  const gopAf = new Float32Array(K);
  if (K === 0 || T === 0) return { fullLL: NEG_INF, gopAf };

  const L = 2 * K + 1;
  const S = new Int32Array(L);
  S.fill(BLANK_ID);
  for (let k = 0; k < K; k++) S[2 * k + 1] = targetIds[k];

  const canSkipIn = new Uint8Array(L);
  const canSkipOut = new Uint8Array(L);
  for (let s = 3; s < L; s += 2) {
    if (S[s] !== S[s - 2]) canSkipIn[s] = 1;
  }
  for (let s = 1; s < L - 2; s += 2) {
    if (S[s] !== S[s + 2]) canSkipOut[s] = 1;
  }

  // Forward pass alpha[t, s]
  const alpha = new Float64Array(T * L);
  alpha.fill(NEG_INF);
  alpha[0] = lp[S[0]];
  if (L > 1) alpha[1] = lp[S[1]];

  for (let t = 1; t < T; t++) {
    const cur = t * L;
    const prev = (t - 1) * L;
    const lpRow = t * V;
    for (let s = 0; s < L; s++) {
      let val = alpha[prev + s];
      if (s > 0) val = logaddexp(val, alpha[prev + s - 1]);
      if (canSkipIn[s]) val = logaddexp(val, alpha[prev + s - 2]);
      alpha[cur + s] = val + lp[lpRow + S[s]];
    }
  }
  const fullLL = L === 1 ? alpha[(T - 1) * L] : logaddexp(alpha[(T - 1) * L + L - 1], alpha[(T - 1) * L + L - 2]);

  if (K === 1) {
    let blankSum = 0;
    for (let t = 0; t < T; t++) blankSum += lp[t * V + BLANK_ID];
    gopAf[0] = fullLL - blankSum;
    return { fullLL, gopAf };
  }

  // Backward pass beta[t, s] (emission-inclusive)
  const beta = new Float64Array(T * L);
  beta.fill(NEG_INF);
  beta[(T - 1) * L + L - 1] = lp[(T - 1) * V + S[L - 1]];
  beta[(T - 1) * L + L - 2] = lp[(T - 1) * V + S[L - 2]];

  for (let t = T - 2; t >= 0; t--) {
    const cur = t * L;
    const nxt = (t + 1) * L;
    const lpRow = t * V;
    for (let s = 0; s < L; s++) {
      let val = beta[nxt + s];
      if (s + 1 < L) val = logaddexp(val, beta[nxt + s + 1]);
      if (canSkipOut[s]) val = logaddexp(val, beta[nxt + s + 2]);
      beta[cur + s] = val + lp[lpRow + S[s]];
    }
  }

  // Stitch exact deletion log-likelihoods in O(T * K)
  const buf = new Float64Array(T);
  // k = 0
  buf[0] = beta[3];
  for (let t = 1; t < T; t++) buf[t] = alpha[(t - 1) * L] + beta[t * L + 3];
  gopAf[0] = fullLL - logsumexp(buf);

  // 0 < k < K - 1
  const bufMid = new Float64Array(Math.max(1, T - 1));
  for (let k = 1; k < K - 1; k++) {
    const distinct = targetIds[k - 1] !== targetIds[k + 1];
    for (let t = 1; t < T; t++) {
      const prevRow = (t - 1) * L;
      const pre = distinct
        ? logaddexp(alpha[prevRow + 2 * k], alpha[prevRow + 2 * k - 1])
        : alpha[prevRow + 2 * k];
      bufMid[t - 1] = pre + beta[t * L + 2 * k + 3];
    }
    gopAf[k] = fullLL - logsumexp(bufMid);
  }

  // k = K - 1
  const lastRow = (T - 1) * L;
  const delLast = logaddexp(alpha[lastRow + 2 * K - 3], alpha[lastRow + 2 * K - 2]);
  gopAf[K - 1] = fullLL - delLast;

  return { fullLL, gopAf };
}

/** Viterbi CTC forced alignment returning half-open [startFrame, endFrame) spans. */
export function ctcViterbiAlignTS(
  lp: Float64Array,
  T: number,
  V: number,
  targetIds: number[],
): Array<[number, number]> {
  const K = targetIds.length;
  if (K === 0) return [];
  if (T < K) {
    return targetIds.map((_, i) => {
      const s = Math.floor((i * T) / K);
      const e = Math.max(s + 1, Math.floor(((i + 1) * T) / K));
      return [s, Math.min(T, e)];
    });
  }

  const L = 2 * K + 1;
  const S = new Int32Array(L);
  S.fill(BLANK_ID);
  for (let k = 0; k < K; k++) S[2 * k + 1] = targetIds[k];

  const dp = new Float64Array(T * L);
  const bp = new Uint8Array(T * L);
  dp.fill(NEG_INF);
  dp[0] = lp[S[0]];
  dp[1] = lp[S[1]];

  for (let t = 1; t < T; t++) {
    const cur = t * L;
    const prev = (t - 1) * L;
    const lpRow = t * V;
    for (let s = 0; s < L; s++) {
      let best = dp[prev + s];
      let src = 0;
      if (s > 0 && dp[prev + s - 1] > best) {
        best = dp[prev + s - 1];
        src = 1;
      }
      if (s >= 2 && S[s] !== BLANK_ID && S[s] !== S[s - 2] && dp[prev + s - 2] > best) {
        best = dp[prev + s - 2];
        src = 2;
      }
      dp[cur + s] = best + lp[lpRow + S[s]];
      bp[cur + s] = src;
    }
  }

  let state = dp[(T - 1) * L + L - 1] >= dp[(T - 1) * L + L - 2] ? L - 1 : L - 2;
  const path = new Int32Array(T);
  for (let t = T - 1; t >= 0; t--) {
    path[t] = state;
    if (t > 0) state = Math.max(0, state - bp[t * L + state]);
  }

  const spans: Array<[number, number]> = [];
  for (let k = 0; k < K; k++) {
    const odd = 2 * k + 1;
    let first = -1;
    let last = -1;
    for (let t = 0; t < T; t++) {
      if (path[t] === odd) {
        if (first === -1) first = t;
        last = t;
      }
    }
    if (first !== -1) {
      spans.push([first, last + 1]);
    } else {
      const prevEnd = spans.length > 0 ? spans[spans.length - 1][1] : 0;
      spans.push([Math.min(prevEnd, T - 1), Math.min(prevEnd + 1, T)]);
    }
  }
  return spans;
}
