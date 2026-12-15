import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  AudioWaveform,
  Cpu,
  Globe,
  Mic,
  Moon,
  Play,
  RotateCcw,
  ShieldCheck,
  Square,
  Sun,
  Upload,
  Volume2,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import type {
  AssessmentResult,
  DrillItem,
  G2PWordPreview,
  HealthInfo,
  PronunciationStatus,
  WordResult,
} from "./types";
import {
  WavStudioRecorder,
  decodeAudioFileTo16k,
  playAudioSlice,
  speakReference,
  type RecordedAudio,
} from "./lib/audioRecorder";
import { BrowserWasmAssessor } from "./wasm/wasmEngine";
import { phonemizeLocal } from "./lib/localG2P";

type ModeKey = "vietnamese_pitfalls" | "minimal_pairs" | "ielts_style" | "custom";
type EngineMode = "server_cpu" | "browser_wasm";
type RuntimeMode = "detecting" | "fastapi" | "static";

const DEFAULT_STATIC_WASM_MODEL_URL =
  import.meta.env.VITE_WASM_MODEL_BASE_URL?.trim() ||
  "https://huggingface.co/hoangkhaiminh/opengop-distilhubert-int8/resolve/main";

const MODE_META: Record<ModeKey, { labelVi: string; labelEn: string }> = {
  vietnamese_pitfalls: { labelVi: "Bẫy phát âm Việt", labelEn: "Vietnamese L1 Pitfalls" },
  minimal_pairs: { labelVi: "Cặp từ dễ nhầm", labelEn: "Minimal Pairs" },
  ielts_style: { labelVi: "IELTS Speaking", labelEn: "IELTS Speaking" },
  custom: { labelVi: "Tự nhập câu", labelEn: "Custom Sentence" },
};

function statusStyle(status: PronunciationStatus) {
  if (status === "good") {
    return {
      color: "var(--good-ink)",
      backgroundColor: "var(--good-bg)",
      borderColor: "var(--good-border)",
    };
  }
  if (status === "fair") {
    return {
      color: "var(--fair-ink)",
      backgroundColor: "var(--fair-bg)",
      borderColor: "var(--fair-border)",
    };
  }
  return {
    color: "var(--poor-ink)",
    backgroundColor: "var(--poor-bg)",
    borderColor: "var(--poor-border)",
  };
}

export default function App() {
  const prefersReduced = useReducedMotion();
  const [dark, setDark] = useState(false);
  const [lang, setLang] = useState<"vi" | "en">("vi");
  const [engineMode, setEngineMode] = useState<EngineMode>("server_cpu");
  const [runtimeMode, setRuntimeMode] = useState<RuntimeMode>("detecting");
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const [mode, setMode] = useState<ModeKey>("vietnamese_pitfalls");
  const [drills, setDrills] = useState<Record<string, DrillItem[]>>({});
  const [selectedDrillIdx, setSelectedDrillIdx] = useState(0);
  const [customText, setCustomText] = useState(
    "One clear word can change how people see the entire world.",
  );
  const [customPreview, setCustomPreview] = useState<G2PWordPreview[]>([]);

  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [recorded, setRecorded] = useState<RecordedAudio | null>(null);
  const [scoring, setScoring] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [result, setResult] = useState<AssessmentResult | null>(null);
  const [selectedWordIdx, setSelectedWordIdx] = useState<number | null>(null);

  const recorderRef = useRef<WavStudioRecorder | null>(null);
  const wasmRef = useRef<BrowserWasmAssessor | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const animRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  // Auto-detect FastAPI Docker backend vs 100% client-side Static WASM Space
  useEffect(() => {
    let active = true;

    async function bootstrap() {
      let backendHealth: HealthInfo | null = null;
      if (import.meta.env.VITE_STATIC_MODE !== "true") {
        try {
          const resp = await fetch(new URL("./api/health", window.location.href).href, {
            headers: { Accept: "application/json" },
          });
          if (resp.ok) {
            const ctype = (resp.headers.get("content-type") ?? "").toLowerCase();
            if (ctype.includes("application/json")) {
              const parsed = (await resp.json()) as HealthInfo & { mode?: string };
              if (
                parsed &&
                (parsed.status === "ready" || parsed.status === "no_model") &&
                parsed.mode !== "static_wasm"
              ) {
                backendHealth = parsed;
              }
            }
          }
        } catch {
          backendHealth = null;
        }
      }

      if (!active) return;

      if (backendHealth) {
        setRuntimeMode("fastapi");
        setHealth(backendHealth);
        try {
          const r = await fetch("/api/drills");
          if (r.ok && active) {
            const d = await r.json();
            setDrills(d.categories ?? {});
          }
        } catch {
          // Ignore transient drills fetch error
        }
      } else {
        setRuntimeMode("static");
        setEngineMode("browser_wasm");
        let staticModelUrl = DEFAULT_STATIC_WASM_MODEL_URL;
        if (!import.meta.env.VITE_WASM_MODEL_BASE_URL) {
          try {
            const localCfg = await fetch(
              new URL("./models/distilhubert/model_config.json", window.location.href).href,
              { method: "HEAD" },
            );
            if (localCfg.ok) {
              staticModelUrl = new URL("./models/distilhubert", window.location.href).href;
            }
          } catch {
            // Keep HF Hub fallback
          }
        }
        if (!active) return;
        setHealth({
          status: "ready",
          model_name: "opengop-distilhubert-int8",
          backbone: "ntu-spml/distilhubert",
          license: "Apache-2.0",
          wasm_bundle_ready: true,
          wasm_model_base_url: staticModelUrl,
          error: null,
        });
        try {
          const r = await fetch(new URL("./static/drills.json", window.location.href).href);
          if (r.ok && active) {
            const d = await r.json();
            setDrills(d.categories ?? {});
          }
        } catch {
          // Ignore drills load error
        }
      }
    }

    void bootstrap();
    return () => {
      active = false;
    };
  }, []);

  // Debounced live IPA preview for Custom Sentence mode
  useEffect(() => {
    if (mode !== "custom" || runtimeMode === "detecting") return;
    const trimmed = customText.trim();
    if (!trimmed) {
      setCustomPreview([]);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      if (runtimeMode === "static") {
        void phonemizeLocal(trimmed)
          .then((words) => {
            if (!cancelled) setCustomPreview(words);
          })
          .catch(() => {});
      } else {
        fetch(`/api/g2p?text=${encodeURIComponent(trimmed)}`)
          .then((r) => r.json())
          .then((d) => {
            if (!cancelled) setCustomPreview(d.words ?? []);
          })
          .catch(() => {});
      }
    }, 200);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [mode, customText, runtimeMode]);

  // Recording timer
  useEffect(() => {
    if (!recording) return;
    const start = Date.now();
    const id = window.setInterval(() => setRecSeconds((Date.now() - start) / 1000), 100);
    return () => window.clearInterval(id);
  }, [recording]);

  const currentList = drills[mode] ?? [];
  const activeDrill = mode === "custom" ? null : currentList[selectedDrillIdx] ?? currentList[0] ?? null;
  const activeText = mode === "custom" ? customText.trim() : activeDrill?.text ?? "";
  const activePreview: G2PWordPreview[] = mode === "custom" ? customPreview : activeDrill?.words ?? [];

  function drawWaveform(analyser: AnalyserNode) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const data = new Uint8Array(analyser.frequencyBinCount);

    const render = () => {
      analyser.getByteTimeDomainData(data);
      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = dark ? "#2dd4bf" : "#0b6e6e";
      ctx.beginPath();
      const slice = width / data.length;
      for (let i = 0; i < data.length; i++) {
        const y = (data[i] / 128.0) * (height / 2);
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * slice, y);
      }
      ctx.stroke();
      animRef.current = requestAnimationFrame(render);
    };
    render();
  }

  async function runAssessment(audio: RecordedAudio) {
    if (!activeText) return;
    setScoring(true);
    setErrorMsg(null);
    setResult(null);
    setSelectedWordIdx(null);

    try {
      if (engineMode === "browser_wasm" || runtimeMode === "static") {
        const wasmBaseUrl =
          health?.wasm_model_base_url ||
          (runtimeMode === "static" ? DEFAULT_STATIC_WASM_MODEL_URL : null);
        if (!wasmBaseUrl || (runtimeMode === "fastapi" && !health?.wasm_bundle_ready)) {
          throw new Error(
            lang === "vi"
              ? "Chưa cấu hình gói DistilHuBERT WASM trên server (hãy chuyển sang CPU ONNX INT8 hoặc cấu hình biến OPENGOP_WASM_HF_REPO)."
              : "DistilHuBERT WASM bundle is not configured on this server. Switch to CPU ONNX INT8 or set OPENGOP_WASM_HF_REPO.",
          );
        }

        let wordsPreview: G2PWordPreview[];
        if (runtimeMode === "static") {
          const drillHasFullG2P =
            mode !== "custom" &&
            activeDrill !== null &&
            activeDrill.words.length > 0 &&
            activeDrill.words.every((w) => w.phone_ids && w.phone_ids.length > 0);
          if (drillHasFullG2P) {
            wordsPreview = activeDrill.words;
          } else {
            setStatusMessage(
              lang === "vi"
                ? "Đang phân tích âm vị CMUdict cục bộ..."
                : "Phonemizing locally via BSD CMUdict...",
            );
            wordsPreview = await phonemizeLocal(activeText);
          }
        } else {
          setStatusMessage(lang === "vi" ? "Đang nạp mô hình WASM cục bộ..." : "Loading local WASM engine...");
          const g2pRes = await fetch(`/api/g2p?text=${encodeURIComponent(activeText)}`).then((r) => r.json());
          wordsPreview = g2pRes.words ?? [];
        }

        if (!wasmRef.current) wasmRef.current = new BrowserWasmAssessor();
        await wasmRef.current.ensureLoaded(wasmBaseUrl, (m) => setStatusMessage(m));
        setStatusMessage(lang === "vi" ? "Đang chấm 100% trong trình duyệt..." : "Scoring locally in browser...");
        const res = await wasmRef.current.assessLocal(audio.pcm16k, activeText, wordsPreview);
        setResult(res);
        const firstIssue = res.words.findIndex((w) => w.status !== "good");
        setSelectedWordIdx(firstIssue >= 0 ? firstIssue : 0);
      } else {
        setStatusMessage(lang === "vi" ? "Đang chấm bằng ONNX INT8 CPU..." : "Scoring via ONNX INT8 CPU...");
        const fd = new FormData();
        fd.append("audio", audio.wavBlob, "recording.wav");
        fd.append("text", activeText);
        const resp = await fetch("/api/assess", { method: "POST", body: fd });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
          throw new Error(err.detail || `Server error ${resp.status}`);
        }
        const data: AssessmentResult = await resp.json();
        setResult(data);
        const firstIssue = data.words.findIndex((w) => w.status !== "good");
        setSelectedWordIdx(firstIssue >= 0 ? firstIssue : 0);
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setScoring(false);
      setStatusMessage(null);
    }
  }

  async function toggleRecording() {
    setErrorMsg(null);
    if (!recording) {
      try {
        const rec = new WavStudioRecorder();
        const analyser = await rec.start();
        recorderRef.current = rec;
        setRecSeconds(0);
        setRecording(true);
        drawWaveform(analyser);
      } catch {
        setErrorMsg(
          lang === "vi"
            ? "Không truy cập được micro. Hãy cấp quyền microphone cho trình duyệt hoặc tải file .wav lên."
            : "Microphone access denied. Grant mic permission or upload a .wav file.",
        );
      }
    } else {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      setRecording(false);
      if (recorderRef.current) {
        const audio = recorderRef.current.stop();
        setRecorded(audio);
        await runAssessment(audio);
      }
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    try {
      const audio = await decodeAudioFileTo16k(file);
      setRecorded(audio);
      await runAssessment(audio);
    } catch {
      setErrorMsg(lang === "vi" ? "Không đọc được file âm thanh này." : "Could not decode uploaded audio.");
    } finally {
      e.target.value = "";
    }
  }

  const selectedWord: WordResult | null =
    result && selectedWordIdx !== null ? result.words[selectedWordIdx] ?? null : null;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Studio Top Bar */}
      <header
        className="sticky top-0 z-20 border-b backdrop-blur-md"
        style={{
          backgroundColor: "color-mix(in srgb, var(--bg-panel) 92%, transparent)",
          borderColor: "var(--border)",
        }}
      >
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className="w-8 h-8 rounded-lg flex items-center justify-center"
              style={{ backgroundColor: "var(--accent)", color: "#ffffff" }}
            >
              <AudioWaveform className="w-4 h-4" />
            </div>
            <div className="leading-tight">
              <span className="font-semibold tracking-tight text-base">OpenGOP</span>
              <span
                className="hidden sm:inline ml-2 text-xs font-mono-phonetic px-1.5 py-0.5 rounded border"
                style={{
                  color: "var(--ink-muted)",
                  borderColor: "var(--border)",
                  backgroundColor: "var(--bg-subtle)",
                }}
              >
                Apache-2.0 · ONNX INT8
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Dual-Mode Engine Toggle */}
            <div
              className="hidden md:flex items-center rounded-lg p-0.5 border text-xs"
              style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-subtle)" }}
              role="group"
              aria-label="Inference engine"
            >
              <button
                type="button"
                disabled={runtimeMode === "static"}
                onClick={() => {
                  if (runtimeMode !== "static") setEngineMode("server_cpu");
                }}
                className={`px-2.5 py-1 rounded-md flex items-center gap-1.5 font-medium transition-colors ${
                  runtimeMode === "static" ? "opacity-45 cursor-not-allowed" : "cursor-pointer"
                }`}
                style={
                  engineMode === "server_cpu" && runtimeMode !== "static"
                    ? { backgroundColor: "var(--bg-panel)", color: "var(--ink)" }
                    : { color: "var(--ink-muted)" }
                }
                title={
                  runtimeMode === "static"
                    ? "Server CPU mode available when self-hosting Docker"
                    : "Score on server with HuBERT-Base ONNX INT8"
                }
              >
                <Cpu className="w-3.5 h-3.5" />
                CPU INT8
              </button>
              <button
                type="button"
                onClick={() => setEngineMode("browser_wasm")}
                className="px-2.5 py-1 rounded-md flex items-center gap-1.5 font-medium transition-colors cursor-pointer"
                style={
                  engineMode === "browser_wasm" || runtimeMode === "static"
                    ? { backgroundColor: "var(--bg-panel)", color: "var(--accent)" }
                    : { color: "var(--ink-muted)" }
                }
                title={
                  health?.wasm_bundle_ready || runtimeMode === "static"
                    ? "Run 100% locally in browser — zero audio sent to server"
                    : "Requires models/opengop-distilhubert-int8"
                }
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                Browser WASM
              </button>
            </div>

            <button
              type="button"
              onClick={() => setLang((l) => (l === "vi" ? "en" : "vi"))}
              className="h-8 px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 cursor-pointer"
              style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-panel)" }}
            >
              <Globe className="w-3.5 h-3.5" />
              {lang === "vi" ? "VI" : "EN"}
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="h-8 w-8 rounded-lg border flex items-center justify-center cursor-pointer"
              style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-panel)" }}
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-6xl w-full mx-auto px-4 sm:px-6 py-6 flex-1 flex flex-col gap-5">
        {/* Practice Mode Tabs */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5" role="tablist">
            {(Object.keys(MODE_META) as ModeKey[]).map((k) => {
              const active = mode === k;
              return (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => {
                    setMode(k);
                    setSelectedDrillIdx(0);
                    setResult(null);
                    setSelectedWordIdx(null);
                    setErrorMsg(null);
                  }}
                  className="px-3.5 py-1.5 rounded-lg text-sm font-medium border transition-colors cursor-pointer"
                  style={
                    active
                      ? {
                          backgroundColor: "var(--accent)",
                          color: "#ffffff",
                          borderColor: "var(--accent)",
                        }
                      : {
                          backgroundColor: "var(--bg-panel)",
                          color: "var(--ink-muted)",
                          borderColor: "var(--border)",
                        }
                  }
                >
                  {lang === "vi" ? MODE_META[k].labelVi : MODE_META[k].labelEn}
                </button>
              );
            })}
          </div>

          {runtimeMode === "static" ? (
            <div
              className="text-xs font-mono-phonetic inline-flex items-center gap-2 px-2.5 py-1 rounded-full border"
              style={{
                color: "var(--accent)",
                borderColor: "var(--border)",
                backgroundColor: "var(--bg-panel)",
              }}
              data-testid="static-wasm-status-pill"
            >
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: "var(--good-ink)" }} />
              Browser WASM · 100% On-Device · DistilHuBERT INT8
            </div>
          ) : (
            health && (
              <div className="text-xs font-mono-phonetic flex items-center gap-2" style={{ color: "var(--ink-muted)" }}>
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: health.status === "ready" ? "var(--good-ink)" : "var(--fair-ink)" }}
                />
                {health.status === "ready"
                  ? `${health.model_name} ready`
                  : lang === "vi"
                    ? "Chưa gắn model ONNX cục bộ"
                    : "Local ONNX model not mounted"}
              </div>
            )
          )}
        </div>

        {/* Two-Column Acoustic Workbench */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* LEFT 7 COLS: Practice Stage & Recorder */}
          <section
            className="lg:col-span-7 rounded-xl border p-5 sm:p-6 flex flex-col gap-5"
            style={{ backgroundColor: "var(--bg-panel)", borderColor: "var(--border)" }}
          >
            {/* Drill Selector or Custom Input */}
            {mode !== "custom" ? (
              <div className="flex flex-col gap-2">
                <div className="flex flex-wrap gap-1.5">
                  {currentList.map((d, idx) => {
                    const isSel = idx === selectedDrillIdx;
                    return (
                      <button
                        key={d.id}
                        type="button"
                        onClick={() => {
                          setSelectedDrillIdx(idx);
                          setResult(null);
                          setSelectedWordIdx(null);
                          setErrorMsg(null);
                        }}
                        className="px-2.5 py-1 rounded-md text-xs font-medium border transition-colors cursor-pointer"
                        style={
                          isSel
                            ? {
                                backgroundColor: "var(--accent-soft)",
                                color: "var(--accent)",
                                borderColor: "var(--accent)",
                              }
                            : {
                                backgroundColor: "var(--bg-canvas)",
                                color: "var(--ink-muted)",
                                borderColor: "var(--border)",
                              }
                        }
                      >
                        {d.title}
                      </button>
                    );
                  })}
                </div>
                {activeDrill && (
                  <p className="text-xs leading-relaxed" style={{ color: "var(--ink-muted)" }}>
                    {activeDrill.focus}
                  </p>
                )}
              </div>
            ) : (
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium" style={{ color: "var(--ink-muted)" }}>
                  {lang === "vi"
                    ? "Nhập bất kỳ câu tiếng Anh nào (CMUdict tự tạo phiên âm IPA ngay):"
                    : "Enter any English sentence (instant BSD CMUdict IPA preview):"}
                </label>
                <textarea
                  rows={2}
                  value={customText}
                  onChange={(e) => {
                    setCustomText(e.target.value);
                    setResult(null);
                    setSelectedWordIdx(null);
                  }}
                  className="w-full rounded-lg border px-3 py-2 text-sm resize-none focus:outline-none"
                  style={{
                    backgroundColor: "var(--bg-canvas)",
                    borderColor: "var(--border-strong)",
                    color: "var(--ink)",
                  }}
                  placeholder="Type an English sentence to practice..."
                />
              </div>
            )}

            {/* Interactive Sentence Stage */}
            <div
              className="rounded-xl border p-5 min-h-[144px] flex flex-col justify-between gap-4"
              style={{ backgroundColor: "var(--bg-canvas)", borderColor: "var(--border)" }}
            >
              <div className="flex flex-wrap gap-x-2.5 gap-y-3 items-end">
                {result
                  ? result.words.map((w, idx) => {
                      const st = statusStyle(w.status);
                      const isSel = selectedWordIdx === idx;
                      return (
                        <button
                          key={`${w.text}-${idx}`}
                          type="button"
                          onClick={() => {
                            setSelectedWordIdx(idx);
                            if (recorded) void playAudioSlice(recorded.wavBlob, w.start_ms, w.end_ms);
                          }}
                          className="group flex flex-col items-start px-2.5 py-1.5 rounded-lg border transition-all cursor-pointer text-left"
                          style={{
                            ...st,
                            boxShadow: isSel ? "0 0 0 2px var(--accent)" : undefined,
                          }}
                          title={lang === "vi" ? "Bấm để xem âm vị và nghe lại từ bạn đọc" : "Click to inspect phonemes & replay word"}
                        >
                          <span className="text-lg sm:text-xl font-semibold leading-tight flex items-center gap-1.5">
                            {w.text}
                            <span className="text-[11px] font-mono-phonetic opacity-80">{Math.round(w.score_100)}%</span>
                          </span>
                          <span className="text-xs font-mono-phonetic opacity-80">/{w.ipa}/</span>
                        </button>
                      );
                    })
                  : activePreview.map((w, idx) => (
                      <button
                        key={`${w.text}-${idx}`}
                        type="button"
                        onClick={() => speakReference(w.text)}
                        className="flex flex-col items-start px-1.5 py-1 rounded-md hover:opacity-80 cursor-pointer text-left"
                        title={lang === "vi" ? "Bấm nghe phát âm mẫu" : "Click to hear reference"}
                      >
                        <span className="text-xl sm:text-2xl font-medium leading-tight">{w.text}</span>
                        <span className="text-xs font-mono-phonetic" style={{ color: "var(--ink-muted)" }}>
                          /{w.ipa}/
                        </span>
                      </button>
                    ))}
              </div>

              <div className="flex items-center justify-between pt-2 border-t text-xs" style={{ borderColor: "var(--border)" }}>
                <button
                  type="button"
                  onClick={() => speakReference(activeText)}
                  className="inline-flex items-center gap-1.5 font-medium hover:underline cursor-pointer"
                  style={{ color: "var(--accent)" }}
                >
                  <Volume2 className="w-3.5 h-3.5" />
                  {lang === "vi" ? "Nghe câu mẫu" : "Listen to reference"}
                </button>
                {result && (
                  <span style={{ color: "var(--ink-muted)" }}>
                    {lang === "vi"
                      ? "Bấm vào từng từ để nghe lại đoạn bạn đọc & xem khẩu hình"
                      : "Click any word to replay your slice & view articulatory tips"}
                  </span>
                )}
              </div>
            </div>

            {/* Single Focused Studio Recorder Bar */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
              <button
                type="button"
                disabled={scoring || !activeText}
                onClick={toggleRecording}
                className="h-12 px-5 rounded-xl font-semibold text-sm inline-flex items-center justify-center gap-2 transition-opacity disabled:opacity-50 cursor-pointer shrink-0"
                style={{
                  backgroundColor: recording ? "var(--poor-ink)" : "var(--accent)",
                  color: "#ffffff",
                }}
              >
                {recording ? <Square className="w-4 h-4 fill-current" /> : <Mic className="w-4 h-4" />}
                {recording
                  ? `${lang === "vi" ? "Dừng & Chấm" : "Stop & Score"} (${recSeconds.toFixed(1)}s)`
                  : scoring
                    ? lang === "vi"
                      ? "Đang chấm..."
                      : "Scoring..."
                    : lang === "vi"
                      ? "Ghi âm đọc câu"
                      : "Record sentence"}
              </button>

              <div
                className="flex-1 h-12 rounded-xl border px-3 flex items-center justify-between gap-2 overflow-hidden"
                style={{ backgroundColor: "var(--bg-canvas)", borderColor: "var(--border)" }}
              >
                {recording ? (
                  <canvas ref={canvasRef} width={320} height={40} className="w-full h-10" />
                ) : statusMessage ? (
                  <span className="text-xs font-mono-phonetic" style={{ color: "var(--accent)" }}>
                    {statusMessage}
                  </span>
                ) : recorded ? (
                  <div className="flex items-center justify-between w-full gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => void playAudioSlice(recorded.wavBlob, 0, recorded.durationSec * 1000)}
                      className="inline-flex items-center gap-1.5 font-medium cursor-pointer"
                      style={{ color: "var(--accent)" }}
                    >
                      <Play className="w-3.5 h-3.5" />
                      {lang === "vi" ? `Nghe lại (${recorded.durationSec.toFixed(1)}s)` : `Replay (${recorded.durationSec.toFixed(1)}s)`}
                    </button>
                    <button
                      type="button"
                      onClick={() => void runAssessment(recorded)}
                      disabled={scoring}
                      className="inline-flex items-center gap-1 cursor-pointer"
                      style={{ color: "var(--ink-muted)" }}
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      {lang === "vi" ? "Chấm lại" : "Re-score"}
                    </button>
                  </div>
                ) : (
                  <span className="text-xs" style={{ color: "var(--ink-muted)" }}>
                    {lang === "vi" ? "Sẵn sàng ghi âm 16 kHz mono WAV" : "Ready for 16 kHz mono WAV capture"}
                  </span>
                )}
              </div>

              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={handleFileUpload}
              />
              <button
                type="button"
                disabled={scoring || recording}
                onClick={() => fileInputRef.current?.click()}
                className="h-12 px-3.5 rounded-xl border text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer shrink-0"
                style={{
                  backgroundColor: "var(--bg-panel)",
                  borderColor: "var(--border)",
                  color: "var(--ink)",
                }}
              >
                <Upload className="w-4 h-4" />
                WAV
              </button>
            </div>

            {errorMsg && (
              <div
                className="rounded-lg border px-3.5 py-2.5 text-xs flex items-start gap-2"
                style={statusStyle("poor")}
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{errorMsg}</span>
              </div>
            )}
          </section>

          {/* RIGHT 5 COLS: 4-Axis Scores & Phoneme Diagnostic Inspector */}
          <aside className="lg:col-span-5 flex flex-col gap-4">
            {/* 4-Axis Utterance Meter */}
            <div
              className="rounded-xl border p-5 flex flex-col gap-4"
              style={{ backgroundColor: "var(--bg-panel)", borderColor: "var(--border)" }}
            >
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold">
                  {lang === "vi" ? "Điểm tổng quan 4 trục" : "Utterance 4-axis assessment"}
                </h2>
                {result && (
                  <span className="text-xs font-mono-phonetic" style={{ color: "var(--ink-muted)" }}>
                    {result.latency_ms.toFixed(0)} ms · {result.model_name}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3">
                {[
                  { key: "accuracy", labelVi: "Độ chính xác", labelEn: "Accuracy", val: result?.utterance.accuracy },
                  { key: "fluency", labelVi: "Độ trôi chảy", labelEn: "Fluency", val: result?.utterance.fluency },
                  { key: "prosody", labelVi: "Ngữ điệu", labelEn: "Prosody", val: result?.utterance.prosody },
                  { key: "total", labelVi: "Tổng điểm", labelEn: "Total", val: result?.utterance.total },
                ].map((axis) => {
                  const pct = axis.val !== undefined ? Math.min(100, Math.max(0, axis.val * 10)) : 0;
                  return (
                    <div
                      key={axis.key}
                      className="rounded-lg border p-3 flex flex-col gap-1.5"
                      style={{ backgroundColor: "var(--bg-canvas)", borderColor: "var(--border)" }}
                    >
                      <div className="flex items-baseline justify-between">
                        <span className="text-xs" style={{ color: "var(--ink-muted)" }}>
                          {lang === "vi" ? axis.labelVi : axis.labelEn}
                        </span>
                        <span className="text-base font-semibold font-mono-phonetic">
                          {axis.val !== undefined ? axis.val.toFixed(1) : "—"}
                          <span className="text-[11px] font-normal opacity-60">/10</span>
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: "var(--border)" }}>
                        <motion.div
                          className="h-full rounded-full"
                          style={{ backgroundColor: "var(--accent)" }}
                          initial={false}
                          animate={{ width: `${pct}%` }}
                          transition={prefersReduced ? { duration: 0 } : { type: "spring", stiffness: 220, damping: 28 }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Word & Phoneme Drilldown Inspector */}
            <div
              className="rounded-xl border p-5 flex flex-col gap-3.5"
              style={{ backgroundColor: "var(--bg-panel)", borderColor: "var(--border)" }}
            >
              <AnimatePresence mode="wait">
                {selectedWord ? (
                  <motion.div
                    key={`${selectedWord.text}-${selectedWordIdx}`}
                    initial={prefersReduced ? false : { opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.16 }}
                    className="flex flex-col gap-3.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <h3 className="text-base font-semibold flex items-center gap-2">
                          {selectedWord.text}
                          <span className="text-sm font-normal font-mono-phonetic" style={{ color: "var(--ink-muted)" }}>
                            /{selectedWord.ipa}/
                          </span>
                        </h3>
                        <span className="text-xs font-mono-phonetic" style={{ color: "var(--ink-muted)" }}>
                          {selectedWord.start_ms.toFixed(0)}–{selectedWord.end_ms.toFixed(0)} ms
                          {!selectedWord.stress_ok && (lang === "vi" ? " · Lệch trọng âm" : " · Stress mismatch")}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5">
                        {recorded && (
                          <button
                            type="button"
                            onClick={() => void playAudioSlice(recorded.wavBlob, selectedWord.start_ms, selectedWord.end_ms)}
                            className="px-2.5 py-1 rounded-md border text-xs font-medium inline-flex items-center gap-1 cursor-pointer"
                            style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-canvas)" }}
                          >
                            <Play className="w-3 h-3" />
                            {lang === "vi" ? "Bạn đọc" : "Yours"}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => speakReference(selectedWord.text)}
                          className="px-2.5 py-1 rounded-md border text-xs font-medium inline-flex items-center gap-1 cursor-pointer"
                          style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-canvas)" }}
                        >
                          <Volume2 className="w-3 h-3" />
                          {lang === "vi" ? "Mẫu" : "Ref"}
                        </button>
                      </div>
                    </div>

                    {/* Phoneme Bars */}
                    <div className="flex flex-col gap-2">
                      {selectedWord.phonemes.map((ph, pIdx) => {
                        const st = statusStyle(ph.status);
                        return (
                          <div key={`${ph.phone}-${pIdx}`} className="flex items-center gap-2.5 text-xs">
                            <span
                              className="w-10 text-center py-0.5 rounded border font-mono-phonetic font-semibold shrink-0"
                              style={st}
                            >
                              /{ph.ipa}/
                            </span>
                            <div className="flex-1 flex flex-col gap-0.5">
                              <div className="h-2 rounded-full overflow-hidden" style={{ backgroundColor: "var(--bg-subtle)" }}>
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${Math.min(100, Math.max(4, ph.score_100))}%`,
                                    backgroundColor: st.color,
                                  }}
                                />
                              </div>
                            </div>
                            <span className="w-10 text-right font-mono-phonetic shrink-0">
                              {Math.round(ph.score_100)}%
                            </span>
                            <span
                              className="w-20 text-right font-mono-phonetic text-[11px] truncate shrink-0"
                              style={{ color: ph.status === "good" ? "var(--ink-muted)" : st.color }}
                            >
                              {ph.is_deleted
                                ? lang === "vi"
                                  ? "nuốt âm"
                                  : "dropped"
                                : ph.status !== "good"
                                  ? `≈ ${ph.competing_phone}`
                                  : "OK"}
                            </span>
                          </div>
                        );
                      })}
                    </div>

                    {/* Articulatory Coaching Tips */}
                    {selectedWord.tips.length > 0 ? (
                      <div className="flex flex-col gap-2 pt-2 border-t" style={{ borderColor: "var(--border)" }}>
                        {selectedWord.tips.map((tip, ti) => (
                          <div
                            key={ti}
                            className="rounded-lg border p-3 text-xs leading-relaxed"
                            style={statusStyle(tip.error_type === "deletion" ? "poor" : "fair")}
                          >
                            {lang === "vi" ? tip.message_vi : tip.message_en}
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div
                        className="rounded-lg border px-3 py-2 text-xs flex items-center gap-2"
                        style={statusStyle("good")}
                      >
                        <CheckCircle2 className="w-4 h-4 shrink-0" />
                        {lang === "vi"
                          ? "Từ này bạn phát âm rõ ràng và đầy đủ âm vị."
                          : "Clear articulation across all target phonemes."}
                      </div>
                    )}
                  </motion.div>
                ) : (
                  <div className="py-6 text-center flex flex-col items-center gap-2" style={{ color: "var(--ink-muted)" }}>
                    <AudioWaveform className="w-6 h-6 opacity-50" />
                    <p className="text-xs max-w-xs leading-relaxed">
                      {lang === "vi"
                        ? "Bấm Ghi âm đọc câu mẫu để xem phân tích chi tiết từng âm vị IPA, lỗi nuốt âm cuối và hướng dẫn chỉnh khẩu hình."
                        : "Record the sentence above to inspect per-phoneme IPA scores, dropped final consonants, and articulatory feedback."}
                    </p>
                  </div>
                )}
              </AnimatePresence>
            </div>
          </aside>
        </div>
      </main>
    </div>
  );
}
