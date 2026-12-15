"""Audio loading, peak-safe RMS normalization, and lightweight prosody cues.

All operations use pure NumPy / SciPy / soundfile (zero PyTorch / torchaudio).
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR: int = 16_000
RMS_NORM_DBFS: float = -20.0
RMS_MAX_GAIN_DB: float = 24.0
HUBERT_FRAME_MS: float = 20.0  # 320 samples @ 16 kHz -> 50 Hz


def normalize_rms(
    wav: np.ndarray,
    target_dbfs: float = RMS_NORM_DBFS,
    max_gain_db: float = RMS_MAX_GAIN_DB,
) -> np.ndarray:
    """Peak-safe RMS loudness normalization (-20 dBFS, silence-guarded, max +24 dB).

    Matches the exact normalization used across OpenGOP training and inference pipelines
    so acoustic loudness variance across microphones does not bias pronunciation scores.
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms < 1e-4:
        return np.clip(wav, -0.99, 0.99).astype(np.float32)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    peak = float(np.max(np.abs(wav)))
    gain = min(target_rms / rms, max_gain, 0.99 / max(peak, 1e-7))
    return np.clip(wav * gain, -0.99, 0.99).astype(np.float32)


def resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    """Downmix stereo to mono and polyphase-resample to 16 kHz float32."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    if orig_sr != TARGET_SR:
        g = math.gcd(int(orig_sr), TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, int(orig_sr) // g).astype(np.float32)
    return wav


def load_audio_16k(
    source: str | Path | bytes | tuple[np.ndarray, int],
    max_sec: float = 60.0,
    apply_rms_norm: bool = True,
) -> np.ndarray:
    """Load audio from path, raw WAV/FLAC bytes, or (array, sr) tuple as 16 kHz mono float32."""
    if isinstance(source, tuple) and len(source) == 2:
        wav, sr = source
        wav = resample_to_16k(np.asarray(wav, dtype=np.float32), int(sr))
    elif isinstance(source, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
        wav = resample_to_16k(wav, sr)
    else:
        wav, sr = sf.read(str(source), dtype="float32", always_2d=False)
        wav = resample_to_16k(wav, sr)

    if max_sec > 0:
        max_len = int(max_sec * TARGET_SR)
        if len(wav) > max_len:
            wav = wav[:max_len]

    if apply_rms_norm:
        wav = normalize_rms(wav)
    return wav.astype(np.float32)


def standardize_for_ssl(wav: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance standardization matching HuBERT / Wav2Vec2 feature extractors."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    mean = float(np.mean(wav))
    std = float(np.sqrt(np.var(wav) + 1e-7))
    return ((wav - mean) / std).astype(np.float32)


def chunk_audio(
    wav: np.ndarray,
    chunk_sec: float = 30.0,
    overlap_sec: float = 0.0,
    max_chunks: int = 16,
) -> list[np.ndarray]:
    """Slice long-form spontaneous speech (e.g., up to 480s) into bounded windows."""
    chunk_len = int(chunk_sec * TARGET_SR)
    hop_len = max(1, int((chunk_sec - overlap_sec) * TARGET_SR))
    if len(wav) == 0:
        return [np.zeros(TARGET_SR, dtype=np.float32)]
    chunks: list[np.ndarray] = []
    for start in range(0, len(wav), hop_len):
        c = wav[start : start + chunk_len]
        if len(c) < int(0.4 * TARGET_SR) and chunks:
            break
        chunks.append(c)
        if len(chunks) >= max_chunks or start + chunk_len >= len(wav):
            break
    return chunks


def extract_frame_prosody(
    wav: np.ndarray,
    n_frames: int | None = None,
    sr: int = TARGET_SR,
    hop_ms: float = HUBERT_FRAME_MS,
) -> dict[str, np.ndarray]:
    """Extract fast 50 Hz frame-aligned energy (dB) and coarse F0 (Hz) for stress/prosody cues.

    Uses pure NumPy autocorrelation (75–450 Hz) so it runs in < 5 ms on CPU without librosa.
    """
    hop = max(1, round(sr * hop_ms / 1000.0))  # 320 samples
    win = hop * 2                                    # 640 samples (40 ms)
    if n_frames is None:
        n_frames = max(1, len(wav) // hop)

    energy_db = np.full(n_frames, -60.0, dtype=np.float32)
    f0_hz = np.zeros(n_frames, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=np.float32)

    min_lag = max(1, int(sr / 450.0))  # ~35 samples
    max_lag = min(win - 1, int(sr / 75.0))  # ~213 samples
    hann = np.hanning(win).astype(np.float32)

    padded = np.pad(wav.astype(np.float32), (win // 2, win), mode="constant")
    for t in range(n_frames):
        s = t * hop
        frame = padded[s : s + win]
        if len(frame) < win:
            break
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        db = 20.0 * math.log10(max(rms, 1e-6))
        energy_db[t] = max(-60.0, db)
        if rms < 0.015:
            continue
        x = (frame - np.mean(frame)) * hann
        ac = np.correlate(x, x, mode="full")[win - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac_norm = ac / ac[0]
        seg = ac_norm[min_lag : max_lag + 1]
        if seg.size == 0:
            continue
        best_idx = int(np.argmax(seg))
        peak_val = float(seg[best_idx])
        if peak_val >= 0.45:
            f0_hz[t] = float(sr) / float(min_lag + best_idx)
            voiced[t] = 1.0

    return {"energy_db": energy_db, "f0_hz": f0_hz, "voiced": voiced}
