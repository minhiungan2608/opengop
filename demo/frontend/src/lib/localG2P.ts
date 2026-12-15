/**
 * 100% Client-Side BSD-2-Clause CMUdict English G2P + ARPAbet/IPA Phoneme Utilities.
 * Direct TypeScript port of `src/opengop/phonemes.py` and `src/opengop/g2p.py`:
 *   - Lazily fetches `./static/cmudict.json.gz` (126,052 words, ~911 KB) and
 *     decompresses via native `DecompressionStream("gzip")`.
 *   - Supports English morphological inflection/derivation with voicing assimilation.
 *   - Deterministic letter-to-sound (LTS) fallback for completely novel OOV words.
 */

import type { G2PWordPreview } from "../types";
import { ARPABET_39, BLANK_ID, FIRST_PHONE_ID, SIL_ID, VOCAB_SIZE } from "../wasm/ctcAligner";

export { ARPABET_39, BLANK_ID, FIRST_PHONE_ID, SIL_ID, VOCAB_SIZE };
export const UNK_TOKEN = "<unk>";
export const UNK_ID = 2;

export const PHONE_TO_ID: Readonly<Record<string, number>> = (() => {
  const map: Record<string, number> = {
    "<blk>": BLANK_ID,
    "<sil>": SIL_ID,
    "<unk>": UNK_ID,
  };
  for (let i = 0; i < ARPABET_39.length; i++) {
    map[ARPABET_39[i]] = FIRST_PHONE_ID + i;
  }
  return map;
})();

export const VOWELS: ReadonlySet<string> = new Set([
  "AA", "AE", "AH", "AO", "AW", "AY",
  "EH", "ER", "EY", "IH", "IY",
  "OW", "OY", "UH", "UW",
]);

export const VOICELESS_STOPS: ReadonlySet<string> = new Set(["P", "T", "K"]);
export const VOICED_STOPS: ReadonlySet<string> = new Set(["B", "D", "G"]);
export const SIBILANTS: ReadonlySet<string> = new Set(["S", "Z", "SH", "ZH", "CH", "JH"]);
export const VOICELESS_CONSONANTS: ReadonlySet<string> = new Set([
  "P", "T", "K", "F", "TH", "S", "SH", "CH", "HH",
]);
export const FINAL_DROP_PRONE: ReadonlySet<string> = new Set([
  "T", "D", "S", "Z", "K", "G", "P", "B", "L", "V", "F", "CH", "JH", "SH", "TH", "N", "M", "NG",
]);

/** Standard General American IPA rendering matching `src/opengop/phonemes.py`. */
export const ARPABET_TO_IPA: Readonly<Record<string, string>> = {
  AA: "ɑː",
  AE: "æ",
  AH: "ʌ",
  AO: "ɔː",
  AW: "aʊ",
  AY: "aɪ",
  B: "b",
  CH: "tʃ",
  D: "d",
  DH: "ð",
  EH: "ɛ",
  ER: "ɜːr",
  EY: "eɪ",
  F: "f",
  G: "ɡ",
  HH: "h",
  IH: "ɪ",
  IY: "iː",
  JH: "dʒ",
  K: "k",
  L: "l",
  M: "m",
  N: "n",
  NG: "ŋ",
  OW: "oʊ",
  OY: "ɔɪ",
  P: "p",
  R: "r",
  S: "s",
  SH: "ʃ",
  T: "t",
  TH: "θ",
  UH: "ʊ",
  UW: "uː",
  V: "v",
  W: "w",
  Y: "j",
  Z: "z",
  ZH: "ʒ",
};

const ALIAS_MAP: Readonly<Record<string, string>> = {
  AX: "AH",
  AXR: "ER",
  IX: "IH",
  UX: "UW",
  EL: "L",
  EM: "M",
  EN: "N",
  DX: "D",
  NX: "N",
  Q: "T",
  WH: "W",
  H: "HH",
};

const DIGIT_WORDS: Readonly<Record<string, string>> = {
  "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
  "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
  "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
  "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
  "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
  "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
  "80": "eighty", "90": "ninety", "100": "hundred", "1000": "thousand",
};

const EXTRA_VARIANTS: Readonly<Record<string, string[]>> = {
  a: ["AH0", "EY1"],
  the: ["DH AH0", "DH IY0"],
  to: ["T UW1", "T AH0"],
  of: ["AH1 V", "AH0 V"],
  and: ["AE1 N D", "AH0 N D", "AE0 N"],
  for: ["F AO1 R", "F ER0"],
  can: ["K AE1 N", "K AH0 N"],
};

const LTS_RULES: ReadonlyArray<readonly [string, readonly string[]]> = [
  ["tion", ["SH", "AH0", "N"]],
  ["sion", ["ZH", "AH0", "N"]],
  ["ough", ["AO1"]],
  ["igh", ["AY1"]],
  ["tch", ["CH"]],
  ["dge", ["JH"]],
  ["ch", ["CH"]],
  ["sh", ["SH"]],
  ["th", ["TH"]],
  ["ph", ["F"]],
  ["wh", ["W"]],
  ["ng", ["NG"]],
  ["ck", ["K"]],
  ["qu", ["K", "W"]],
  ["ee", ["IY1"]],
  ["ea", ["IY1"]],
  ["oo", ["UW1"]],
  ["ou", ["AW1"]],
  ["ow", ["OW1"]],
  ["oi", ["OY1"]],
  ["oy", ["OY1"]],
  ["ai", ["EY1"]],
  ["ay", ["EY1"]],
  ["au", ["AO1"]],
  ["aw", ["AO1"]],
  ["ie", ["IY1"]],
  ["er", ["ER0"]],
  ["ir", ["ER1"]],
  ["ur", ["ER1"]],
  ["ar", ["AA1", "R"]],
  ["or", ["AO1", "R"]],
];

const LTS_SINGLES: Readonly<Record<string, readonly string[]>> = {
  a: ["AE1"], b: ["B"], c: ["K"], d: ["D"], e: ["EH1"],
  f: ["F"], g: ["G"], h: ["HH"], i: ["IH1"], j: ["JH"],
  k: ["K"], l: ["L"], m: ["M"], n: ["N"], o: ["AA1"],
  p: ["P"], q: ["K"], r: ["R"], s: ["S"], t: ["T"],
  u: ["AH1"], v: ["V"], w: ["W"], x: ["K", "S"],
  y: ["IY0"], z: ["Z"],
};

const SUFFIX_RULES: ReadonlyArray<readonly [string, readonly string[]]> = [
  ["ly", ["L", "IY0"]],
  ["ness", ["N", "AH0", "S"]],
  ["ment", ["M", "AH0", "N", "T"]],
  ["ful", ["F", "AH0", "L"]],
  ["less", ["L", "AH0", "S"]],
  ["able", ["AH0", "B", "AH0", "L"]],
  ["er", ["ER0"]],
  ["est", ["AH0", "S", "T"]],
];

const TOKEN_RE = /[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+/g;

export function stripStress(phone: string): { base: string; stress: number } {
  const p = phone.trim().toUpperCase();
  if (p.length > 0) {
    const last = p[p.length - 1];
    if (last === "0" || last === "1" || last === "2") {
      return { base: p.slice(0, -1), stress: Number(last) };
    }
  }
  return { base: p, stress: -1 };
}

export function normalizePhone(phone: string): string {
  const { base } = stripStress(phone);
  const mapped = ALIAS_MAP[base] ?? base;
  return Object.prototype.hasOwnProperty.call(PHONE_TO_ID, mapped) ? mapped : UNK_TOKEN;
}

export function phoneToId(phone: string): number {
  const norm = normalizePhone(phone);
  return PHONE_TO_ID[norm] ?? UNK_ID;
}

export function arpaToIpa(phone: string): string {
  const { base, stress } = stripStress(phone);
  if (base === "AH" && stress === 0) return "ə";
  if (base === "ER" && stress === 0) return "ɚ";
  return ARPABET_TO_IPA[base] ?? base.toLowerCase();
}

export function phonesToIpaWord(phones: readonly string[]): string {
  if (phones.length === 0) return "";
  const vowelIndices: number[] = [];
  for (let i = 0; i < phones.length; i++) {
    if (VOWELS.has(stripStress(phones[i]).base)) {
      vowelIndices.push(i);
    }
  }
  const multiSyllable = vowelIndices.length > 1;
  const stressMarks = new Map<number, string>();

  if (multiSyllable) {
    for (let vPosIdx = 0; vPosIdx < vowelIndices.length; vPosIdx++) {
      const vi = vowelIndices[vPosIdx];
      const { stress } = stripStress(phones[vi]);
      if (stress !== 1 && stress !== 2) continue;
      const mark = stress === 1 ? "ˈ" : "ˌ";
      let insertAt: number;
      if (vPosIdx === 0) {
        insertAt = 0;
      } else {
        const prevV = vowelIndices[vPosIdx - 1];
        const gap = vi - prevV - 1;
        insertAt = gap === 0 ? vi : vi - 1;
      }
      stressMarks.set(insertAt, mark);
    }
  }

  const out: string[] = [];
  for (let i = 0; i < phones.length; i++) {
    const mark = stressMarks.get(i);
    if (mark) out.push(mark);
    out.push(arpaToIpa(phones[i]));
  }
  return out.join("");
}

export type RawLexicon = Record<string, string[]>;

let lexiconCache: RawLexicon | null = null;
let lexiconPromise: Promise<RawLexicon> | null = null;

function hasEntry(lexicon: RawLexicon, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(lexicon, key);
}

function getAllVariants(lexicon: RawLexicon, key: string): string[][] | null {
  if (!hasEntry(lexicon, key)) return null;
  const rawVars = lexicon[key];
  if (!rawVars || rawVars.length === 0) return null;
  const parsed = rawVars
    .map((v) => v.split(" ").filter(Boolean))
    .filter((v) => v.length > 0);
  return parsed.length > 0 ? parsed : null;
}

export function mergeExtraVariants(raw: RawLexicon): RawLexicon {
  for (const [word, extras] of Object.entries(EXTRA_VARIANTS)) {
    const existing = hasEntry(raw, word) ? raw[word] : (raw[word] = []);
    for (const variant of extras) {
      if (!existing.includes(variant)) {
        existing.push(variant);
      }
    }
  }
  return raw;
}

export async function loadLocalCmudict(url?: string): Promise<RawLexicon> {
  if (lexiconCache) return lexiconCache;
  if (lexiconPromise) return lexiconPromise;

  const targetUrl = url ?? new URL("./static/cmudict.json.gz", window.location.href).href;

  lexiconPromise = (async () => {
    const resp = await fetch(targetUrl);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading CMUdict at ${targetUrl}`);
    }
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;

    let jsonText: string;
    if (isGzip) {
      if (typeof DecompressionStream === "undefined") {
        throw new Error("Browser does not support DecompressionStream('gzip') for local CMUdict.");
      }
      const decompressed = new Blob([buf])
        .stream()
        .pipeThrough(new DecompressionStream("gzip"));
      jsonText = await new Response(decompressed).text();
    } else {
      jsonText = new TextDecoder("utf-8").decode(buf);
    }

    const raw = mergeExtraVariants(JSON.parse(jsonText) as RawLexicon);
    lexiconCache = raw;
    return raw;
  })().catch((err) => {
    lexiconPromise = null;
    throw err;
  });

  return lexiconPromise;
}

function appendPluralS(stemPhones: readonly string[]): string[] {
  const out = [...stemPhones];
  if (out.length === 0) return ["S"];
  const last = normalizePhone(out[out.length - 1]);
  if (SIBILANTS.has(last)) {
    out.push("IH0", "Z");
  } else if (VOICELESS_CONSONANTS.has(last)) {
    out.push("S");
  } else {
    out.push("Z");
  }
  return out;
}

function appendPastEd(stemPhones: readonly string[]): string[] {
  const out = [...stemPhones];
  if (out.length === 0) return ["D"];
  const last = normalizePhone(out[out.length - 1]);
  if (last === "T" || last === "D") {
    out.push("IH0", "D");
  } else if (VOICELESS_CONSONANTS.has(last)) {
    out.push("T");
  } else {
    out.push("D");
  }
  return out;
}

function ltsFallback(word: string): string[] {
  const w = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return ["AH0"];

  const phones: string[] = [];
  let i = 0;
  const n = w.length;

  while (i < n) {
    // Silent final 'e' when word already has a vowel
    if (i === n - 1 && w[i] === "e" && phones.some((p) => VOWELS.has(stripStress(p).base))) {
      break;
    }
    // Soft 'c' before e/i/y
    if (w[i] === "c" && i + 1 < n && "eiy".includes(w[i + 1])) {
      phones.push("S");
      i += 1;
      continue;
    }
    let matched = false;
    for (const [pat, phs] of LTS_RULES) {
      if (w.startsWith(pat, i)) {
        phones.push(...phs);
        i += pat.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    // Collapse double consonants
    if (i + 1 < n && w[i] === w[i + 1] && !"aeiou".includes(w[i])) {
      const s = LTS_SINGLES[w[i]];
      if (s) phones.push(...s);
      i += 2;
      continue;
    }
    if (w[i] === "y" && i === 0) {
      phones.push("Y");
    } else {
      const s = LTS_SINGLES[w[i]];
      if (s) phones.push(...s);
    }
    i += 1;
  }

  if (phones.length === 0) return ["AH0"];
  let primarySeen = false;
  const fixed: string[] = [];
  for (const p of phones) {
    const { base } = stripStress(p);
    if (VOWELS.has(base)) {
      if (!primarySeen) {
        fixed.push(`${base}1`);
        primarySeen = true;
      } else {
        fixed.push(`${base}0`);
      }
    } else {
      fixed.push(base);
    }
  }
  return fixed;
}

function lookupMorphological(word: string, lexicon: RawLexicon): string[][] | null {
  // Possessives ("teacher's", "students'")
  if (word.endsWith("'s") && word.length > 2) {
    const stemVars = getAllVariants(lexicon, word.slice(0, -2));
    if (stemVars) return stemVars.map((v) => appendPluralS(v));
  }
  if (word.endsWith("'") && word.length > 1) {
    const stemVars = getAllVariants(lexicon, word.slice(0, -1));
    if (stemVars) return stemVars;
  }

  // Hyphenated compounds ("open-minded", "well-known")
  if (word.includes("-")) {
    const parts = word.split("-").filter(Boolean);
    if (parts.length >= 2) {
      const merged: string[] = [];
      for (const part of parts) {
        const direct = getAllVariants(lexicon, part);
        if (direct) {
          merged.push(...direct[0]);
        } else {
          const morph = lookupMorphological(part, lexicon);
          merged.push(...(morph ? morph[0] : ltsFallback(part)));
        }
      }
      if (merged.length > 0) return [merged];
    }
  }

  // Regular plural / 3rd-person -ies / -es / -s
  if (word.endsWith("ies") && word.length > 4) {
    const stemVars = getAllVariants(lexicon, `${word.slice(0, -3)}y`);
    if (stemVars) return stemVars.map((v) => appendPluralS(v));
  }
  if (word.endsWith("es") && word.length > 3) {
    for (const cand of [word.slice(0, -2), word.slice(0, -1)]) {
      const stemVars = getAllVariants(lexicon, cand);
      if (stemVars) return stemVars.map((v) => appendPluralS(v));
    }
  }
  if (word.endsWith("s") && word.length > 2) {
    const stemVars = getAllVariants(lexicon, word.slice(0, -1));
    if (stemVars) return stemVars.map((v) => appendPluralS(v));
  }

  // Regular past -ied / -ed
  if (word.endsWith("ied") && word.length > 4) {
    const stemVars = getAllVariants(lexicon, `${word.slice(0, -3)}y`);
    if (stemVars) return stemVars.map((v) => appendPastEd(v));
  }
  if (word.endsWith("ed") && word.length > 3) {
    const candidates = [word.slice(0, -2), word.slice(0, -1)];
    if (word.length > 4 && word[word.length - 3] === word[word.length - 4]) {
      candidates.push(word.slice(0, -3));
    }
    for (const cand of candidates) {
      const stemVars = getAllVariants(lexicon, cand);
      if (stemVars) return stemVars.map((v) => appendPastEd(v));
    }
  }

  // Progressive -ing
  if (word.endsWith("ing") && word.length > 4) {
    const base = word.slice(0, -3);
    const candidates = [base, `${base}e`];
    if (word.length > 5 && word[word.length - 4] === word[word.length - 5]) {
      candidates.push(word.slice(0, -4));
    }
    for (const cand of candidates) {
      const stemVars = getAllVariants(lexicon, cand);
      if (stemVars) return stemVars.map((v) => [...v, "IH0", "NG"]);
    }
  }

  // Common derivational suffixes
  for (const [suf, sufPhones] of SUFFIX_RULES) {
    if (word.endsWith(suf) && word.length > suf.length + 2) {
      const stemStr = word.slice(0, -suf.length);
      const candidates = [stemStr, `${stemStr}e`];
      if (stemStr.endsWith("i")) {
        candidates.push(`${stemStr.slice(0, -1)}y`);
      }
      for (const cand of candidates) {
        const stemVars = getAllVariants(lexicon, cand);
        if (stemVars) return stemVars.map((v) => [...v, ...sufPhones]);
      }
    }
  }

  return null;
}

function expandNumberToken(token: string): string[] {
  if (Object.prototype.hasOwnProperty.call(DIGIT_WORDS, token)) {
    return [DIGIT_WORDS[token]];
  }
  if (token.length === 2 && /^\d+$/.test(token)) {
    const tens = `${token[0]}0`;
    const ones = token[1];
    const out: string[] = [];
    if (Object.prototype.hasOwnProperty.call(DIGIT_WORDS, tens)) {
      out.push(DIGIT_WORDS[tens]);
    }
    if (ones !== "0" && Object.prototype.hasOwnProperty.call(DIGIT_WORDS, ones)) {
      out.push(DIGIT_WORDS[ones]);
    }
    if (out.length > 0) return out;
  }
  const digits: string[] = [];
  for (const ch of token) {
    if (Object.prototype.hasOwnProperty.call(DIGIT_WORDS, ch)) {
      digits.push(DIGIT_WORDS[ch]);
    }
  }
  return digits;
}

function lookupWord(word: string, lexicon: RawLexicon): G2PWordPreview {
  const norm = word.replace(/’/g, "'").trim().toLowerCase();
  let variants: string[][];
  let source: "cmudict" | "morph" | "lts";

  const direct = getAllVariants(lexicon, norm);
  if (direct) {
    variants = direct;
    source = "cmudict";
  } else {
    const morph = lookupMorphological(norm, lexicon);
    if (morph) {
      variants = morph;
      source = "morph";
    } else {
      variants = [ltsFallback(norm)];
      source = "lts";
    }
  }

  const phones = variants[0];
  const basePhones = phones.map((p) => normalizePhone(p));
  const phoneIds = phones.map((p) => phoneToId(p));
  const stressPattern = phones.map((p) => stripStress(p).stress);
  let numSyllables = 0;
  for (const p of phones) {
    if (VOWELS.has(stripStress(p).base)) numSyllables += 1;
  }

  return {
    text: word,
    ipa: phonesToIpaWord(phones),
    phones,
    variants,
    phone_ids: phoneIds,
    base_phones: basePhones,
    stress_pattern: stressPattern,
    num_syllables: numSyllables,
    source,
  };
}

/** Synchronously phonemize using an already-loaded CMUdict lexicon (browser or Node). */
export function phonemizeWithLexicon(text: string, lexicon: RawLexicon): G2PWordPreview[] {
  const trimmed = text.trim();
  if (!trimmed) return [];
  const tokens = trimmed.match(TOKEN_RE) ?? [];
  const words: G2PWordPreview[] = [];
  for (const tok of tokens) {
    if (/^\d+$/.test(tok)) {
      for (const expanded of expandNumberToken(tok)) {
        words.push(lookupWord(expanded, lexicon));
      }
    } else {
      words.push(lookupWord(tok, lexicon));
    }
  }
  return words;
}

/** Lazily load CMUdict and phonemize an English sentence into `G2PWordPreview[]`. */
export async function phonemizeLocal(text: string): Promise<G2PWordPreview[]> {
  const trimmed = text.trim();
  if (!trimmed) return [];
  const lexicon = await loadLocalCmudict();
  return phonemizeWithLexicon(trimmed, lexicon);
}
