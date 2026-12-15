export type PronunciationStatus = "good" | "fair" | "poor";

export interface CoachingTip {
  word: string;
  error_type: string;
  target_phone: string;
  target_ipa: string;
  heard_as: string;
  heard_ipa: string;
  message_vi: string;
  message_en: string;
}

export interface PhonemeResult {
  phone: string;
  base_phone: string;
  ipa: string;
  position: string;
  start_ms: number;
  end_ms: number;
  score_0_2: number;
  score_100: number;
  status: PronunciationStatus;
  is_deleted: boolean;
  competing_phone: string;
  lpr: number;
  gop_af: number;
}

export interface WordResult {
  text: string;
  ipa: string;
  start_ms: number;
  end_ms: number;
  score_0_10: number;
  score_100: number;
  status: PronunciationStatus;
  stress_ok: boolean;
  stress_score: number;
  phonemes: PhonemeResult[];
  tips: CoachingTip[];
}

export interface UtteranceScores {
  accuracy: number;
  fluency: number;
  prosody: number;
  total: number;
  completeness: number;
}

export interface AssessmentResult {
  text: string | null;
  mode: string;
  model_name: string;
  duration_sec: number;
  latency_ms: number;
  utterance: UtteranceScores;
  words: WordResult[];
  tips: CoachingTip[];
  meta?: Record<string, unknown>;
}

export interface G2PWordPreview {
  text: string;
  ipa: string;
  phones: string[];
  variants?: string[][];
  phone_ids?: number[];
  base_phones?: string[];
  stress_pattern?: number[];
  num_syllables: number;
  source?: string;
}

export interface DrillItem {
  id: string;
  title: string;
  focus: string;
  text: string;
  words: G2PWordPreview[];
}

export interface HealthInfo {
  status: "ready" | "no_model";
  model_name: string | null;
  backbone: string | null;
  license: string;
  wasm_bundle_ready: boolean;
  wasm_model_base_url: string | null;
  error: string | null;
}
