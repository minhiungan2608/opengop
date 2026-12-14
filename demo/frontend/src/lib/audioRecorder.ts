/**
 * Pure Web Audio API 16 kHz Mono PCM16 WAV Recorder & Millisecond Word-Slice Player.
 * Works across Chrome, Safari, iOS, and Firefox with zero server-side ffmpeg dependency.
 */

export const TARGET_SAMPLE_RATE = 16000;

export interface RecordedAudio {
  wavBlob: Blob;
  pcm16k: Float32Array;
  durationSec: number;
  objectUrl: string;
}

function downsampleLinear(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return samples;
  const ratio = fromRate / toRate;
  const newLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = samples[Math.min(idx, samples.length - 1)];
    const b = samples[Math.min(idx + 1, samples.length - 1)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function encodeWavPcm16(samples: Float32Array, sampleRate = TARGET_SAMPLE_RATE): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true);  // PCM format
  view.setUint16(22, 1, true);  // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);  // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export class WavStudioRecorder {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private analyser: AnalyserNode | null = null;
  private chunks: Float32Array[] = [];
  private nativeRate = 48000;

  async start(): Promise<AnalyserNode> {
    this.chunks = [];
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: false,
      },
    });

    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.ctx = new AudioCtx();
    this.nativeRate = this.ctx.sampleRate;

    const src = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;

    // ScriptProcessorNode provides broad Safari + Chrome PCM capture without separate worklet bundle
    this.processor = this.ctx.createScriptProcessor(4096, 1, 1);
    this.processor.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(input));
    };

    src.connect(this.analyser);
    this.analyser.connect(this.processor);
    this.processor.connect(this.ctx.destination);
    return this.analyser;
  }

  stop(): RecordedAudio {
    if (this.processor) {
      this.processor.disconnect();
      this.processor.onaudioprocess = null;
    }
    if (this.analyser) this.analyser.disconnect();
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) void this.ctx.close();

    const totalLen = this.chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of this.chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const pcm16k = downsampleLinear(merged, this.nativeRate, TARGET_SAMPLE_RATE);
    const wavBlob = encodeWavPcm16(pcm16k, TARGET_SAMPLE_RATE);
    const objectUrl = URL.createObjectURL(wavBlob);

    this.processor = null;
    this.analyser = null;
    this.stream = null;
    this.ctx = null;
    this.chunks = [];

    return {
      wavBlob,
      pcm16k,
      durationSec: pcm16k.length / TARGET_SAMPLE_RATE,
      objectUrl,
    };
  }
}

export async function decodeAudioFileTo16k(file: File): Promise<RecordedAudio> {
  const arrBuf = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrBuf.slice(0));
    const ch0 = decoded.getChannelData(0);
    const mono = new Float32Array(decoded.length);
    if (decoded.numberOfChannels > 1) {
      const ch1 = decoded.getChannelData(1);
      for (let i = 0; i < decoded.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
    } else {
      mono.set(ch0);
    }
    const pcm16k = downsampleLinear(mono, decoded.sampleRate, TARGET_SAMPLE_RATE);
    const wavBlob = encodeWavPcm16(pcm16k, TARGET_SAMPLE_RATE);
    return {
      wavBlob,
      pcm16k,
      durationSec: pcm16k.length / TARGET_SAMPLE_RATE,
      objectUrl: URL.createObjectURL(wavBlob),
    };
  } finally {
    void ctx.close();
  }
}

/** Play an exact millisecond span [startMs, endMs] from a recorded WAV blob (padded by 45 ms). */
export async function playAudioSlice(wavBlob: Blob, startMs: number, endMs: number): Promise<void> {
  const arrBuf = await wavBlob.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  const decoded = await ctx.decodeAudioData(arrBuf);
  const src = ctx.createBufferSource();
  src.buffer = decoded;
  src.connect(ctx.destination);

  const pad = 0.045;
  const startSec = Math.max(0, startMs / 1000 - pad);
  const durSec = Math.max(0.15, (endMs - startMs) / 1000 + pad * 2);
  src.start(0, startSec, Math.min(durSec, Math.max(0.05, decoded.duration - startSec)));
  src.onended = () => void ctx.close();
}

export function speakReference(text: string): void {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = "en-US";
  utter.rate = 0.92;
  window.speechSynthesis.speak(utter);
}
