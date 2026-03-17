"""
SynthShield — Audio Detection Engine
Heuristic deepfake detector: no model downloads required.
Dependencies: librosa, numpy, scipy
"""

import numpy as np
import librosa
import librosa.feature
import librosa.effects
from dataclasses import dataclass, field
from typing import Optional
import io


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

@dataclass
class EvidenceFlag:
    name: str
    score: float      # 0–100 (higher = more suspicious / synthetic)
    detail: str


@dataclass
class AudioDetectionResult:
    overall_score: float          # 0–100
    verdict: str                  # "REAL" / "SUSPICIOUS" / "FAKE"
    flags: list[EvidenceFlag] = field(default_factory=list)
    error: Optional[str] = None


# ─────────────────────────────────────────────
# Constants / tuning knobs
# ─────────────────────────────────────────────

SR           = 22050   # resample target
N_FFT        = 2048
HOP_LENGTH   = 512
N_MELS       = 128
FRAME_LEN    = 2048    # for jitter/shimmer
HOP_JITTER   = 256


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(v)))


def _load_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Load audio from raw bytes using librosa."""
    buf = io.BytesIO(audio_bytes)
    y, sr = librosa.load(buf, sr=SR, mono=True)
    return y, sr


# ─────────────────────────────────────────────
# 1. Spectral Anomaly
#    Mel-spectrogram statistics + unnatural gaps/peaks
# ─────────────────────────────────────────────

def analyze_spectral_anomaly(y: np.ndarray, sr: int) -> EvidenceFlag:
    """
    Scores based on:
    a) Mel-spectrogram kurtosis — synthetic voices are too uniform (low kurtosis)
    b) Spectral flatness — vocoders raise flatness across frequency bands
    c) Missing frequency bands  — TTS often silences bands it never learned
    """
    # ── Mel spectrogram ──────────────────────────────────────────────────────
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    S_db = librosa.power_to_db(S, ref=np.max)   # (n_mels, T) in dB

    # (a) Per-band temporal kurtosis — real speech has bursty energy (high kurtosis)
    band_kurtosis = []
    for band in S_db:
        mu = band.mean()
        sigma = band.std() + 1e-8
        k = np.mean(((band - mu) / sigma) ** 4)
        band_kurtosis.append(k)
    mean_kurtosis = float(np.mean(band_kurtosis))
    # Real speech kurtosis is typically >> 3; TTS hovers near 1.5–2.5
    kurtosis_score = _clamp((4.0 - mean_kurtosis) / 2.5 * 100)

    # (b) Spectral flatness (Wiener entropy): closer to 1 → noise/synth
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mean_flatness = float(np.mean(flatness))
    flatness_score = _clamp(mean_flatness * 600)   # 0.10 → 60

    # (c) Silent frequency band detection
    #     Check how many mel bands are near-silent (< -60 dB median)
    silent_bands = np.sum(np.median(S_db, axis=1) < -60)
    silent_ratio = silent_bands / N_MELS
    silent_score = _clamp(silent_ratio * 200)   # >50 % silent → 100

    score = _clamp(kurtosis_score * 0.45 + flatness_score * 0.35 + silent_score * 0.20)
    detail = (
        f"Mel kurtosis={mean_kurtosis:.2f} (low = synthetic), "
        f"spectral flatness={mean_flatness:.4f}, "
        f"silent bands={silent_bands}/{N_MELS}"
    )
    return EvidenceFlag("Spectral Anomaly", round(score, 1), detail)


# ─────────────────────────────────────────────
# 2. Voice Naturalness
#    F0 variation, jitter (period irregularity), shimmer (amplitude irregularity)
# ─────────────────────────────────────────────

def _extract_f0(y: np.ndarray, sr: int) -> np.ndarray:
    """Return array of voiced F0 values (Hz) using librosa piptrack."""
    pitches, magnitudes = librosa.piptrack(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
    )
    # Pick highest-magnitude pitch per frame
    idx = np.argmax(magnitudes, axis=0)
    f0 = pitches[idx, np.arange(pitches.shape[1])]
    # Keep only voiced frames
    voiced_threshold = np.percentile(magnitudes[magnitudes > 0], 20) if magnitudes.any() else 0
    f0_voiced = f0[magnitudes[idx, np.arange(pitches.shape[1])] > voiced_threshold]
    f0_voiced = f0_voiced[f0_voiced > 0]
    return f0_voiced


def _compute_jitter(y: np.ndarray, sr: int) -> float:
    """
    Jitter ≈ mean absolute difference between consecutive period lengths,
    normalised by mean period. Computed on short-time energy peaks.
    """
    # Use zero-crossing-based period estimation as a lightweight proxy
    frames = librosa.util.frame(y, frame_length=FRAME_LEN, hop_length=HOP_JITTER)
    # ZCR per frame → proxy for local pitch period
    zcr = np.array([np.mean(librosa.zero_crossings(f)) for f in frames.T])
    zcr = zcr[zcr > 0]
    if len(zcr) < 3:
        return 0.0
    diffs = np.abs(np.diff(zcr))
    return float(np.mean(diffs) / (np.mean(zcr) + 1e-8))


def _compute_shimmer(y: np.ndarray, sr: int) -> float:
    """
    Shimmer ≈ mean absolute difference between consecutive RMS frames,
    normalised by mean RMS.
    """
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LEN, hop_length=HOP_JITTER)[0]
    rms = rms[rms > 0]
    if len(rms) < 3:
        return 0.0
    diffs = np.abs(np.diff(rms))
    return float(np.mean(diffs) / (np.mean(rms) + 1e-8))


def analyze_voice_naturalness(y: np.ndarray, sr: int) -> EvidenceFlag:
    """
    TTS / vocoder output:
    - F0 varies too smoothly (low std dev / coefficient of variation)
    - Jitter ~0  (perfect period regularity)
    - Shimmer ~0 (perfect amplitude regularity)
    """
    f0 = _extract_f0(y, sr)

    if len(f0) < 10:
        return EvidenceFlag("Voice Naturalness", 50.0,
                            "Insufficient pitched frames for analysis.")

    f0_cv = float(np.std(f0) / (np.mean(f0) + 1e-6))   # coefficient of variation
    # Real speech CV ~0.10–0.25; TTS often < 0.05
    f0_score = _clamp((0.15 - f0_cv) / 0.15 * 100)

    jitter   = _compute_jitter(y, sr)
    shimmer  = _compute_shimmer(y, sr)

    # Very low jitter/shimmer → too regular → synthetic
    # Typical real speech: jitter 0.01–0.05, shimmer 0.05–0.15
    jitter_score  = _clamp((0.03 - jitter)  / 0.03  * 100)
    shimmer_score = _clamp((0.08 - shimmer) / 0.08  * 100)

    score = _clamp(f0_score * 0.50 + jitter_score * 0.25 + shimmer_score * 0.25)
    detail = (
        f"F0 CV={f0_cv:.4f} (low = monotone = synthetic), "
        f"jitter={jitter:.4f}, shimmer={shimmer:.4f}"
    )
    return EvidenceFlag("Voice Naturalness", round(score, 1), detail)


# ─────────────────────────────────────────────
# 3. Temporal Consistency
#    Frame-to-frame spectral stability + transition naturalness
# ─────────────────────────────────────────────

def analyze_temporal_consistency(y: np.ndarray, sr: int) -> EvidenceFlag:
    """
    Real speech has smooth but varied transitions. Synthetic audio can exhibit:
    a) Unnaturally abrupt spectral jumps (seam artefacts from concatenation)
    b) Unnaturally uniform frame distances (no natural co-articulation variation)
    """
    # MFCC matrix  (13 coefficients × T frames)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=13, n_fft=N_FFT, hop_length=HOP_LENGTH
    )

    # Frame-to-frame Euclidean distances
    delta = np.diff(mfcc, axis=1)               # (13, T-1)
    dists = np.linalg.norm(delta, axis=0)        # (T-1,)

    if len(dists) < 5:
        return EvidenceFlag("Temporal Consistency", 50.0, "Audio too short.")

    mean_d = float(np.mean(dists))
    std_d  = float(np.std(dists))
    cv_d   = std_d / (mean_d + 1e-6)            # low CV → too uniform

    # (a) Abrupt jump detection — frames > 3σ from mean
    threshold = mean_d + 3 * std_d
    n_jumps = int(np.sum(dists > threshold))
    jump_rate = n_jumps / len(dists)
    # More than 2 % jump rate is suspicious (concatenative TTS seams)
    jump_score = _clamp(jump_rate * 2000)        # 0.02 → 40, 0.05 → 100

    # (b) Uniformity — real speech CV typically 0.4–0.8
    uniformity_score = _clamp((0.40 - cv_d) / 0.40 * 100)

    # (c) MFCC delta-delta (acceleration) variance
    #     Synthetic voices have low second-order variation
    delta2 = np.diff(mfcc, n=2, axis=1)
    acc_var = float(np.var(delta2))
    acc_score = _clamp((20.0 - acc_var) / 20.0 * 100)  # < 20 → suspicious

    score = _clamp(jump_score * 0.30 + uniformity_score * 0.40 + acc_score * 0.30)
    detail = (
        f"MFCC frame dist CV={cv_d:.3f} (low = uniform = synthetic), "
        f"abrupt transitions={n_jumps} ({jump_rate:.2%}), "
        f"delta2 variance={acc_var:.2f}"
    )
    return EvidenceFlag("Temporal Consistency", round(score, 1), detail)


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

WEIGHTS = {
    "Spectral Anomaly":     0.35,
    "Voice Naturalness":    0.40,
    "Temporal Consistency": 0.25,
}


def detect_audio(audio_bytes: bytes) -> AudioDetectionResult:
    """
    Main entry-point.
    Accepts raw audio bytes (wav / mp3 / flac / ogg — anything librosa supports).
    Returns AudioDetectionResult with overall score, verdict, and per-flag breakdown.
    """
    try:
        y, sr = _load_audio(audio_bytes)
    except Exception as e:
        return AudioDetectionResult(overall_score=0, verdict="ERROR", error=str(e))

    if len(y) < sr * 0.5:   # require at least 0.5 s
        return AudioDetectionResult(
            overall_score=0, verdict="ERROR",
            error="Audio too short (minimum 0.5 s required)."
        )

    flags: list[EvidenceFlag] = []

    try:
        flags.append(analyze_spectral_anomaly(y, sr))
    except Exception as e:
        flags.append(EvidenceFlag("Spectral Anomaly", 50.0, f"Error: {e}"))

    try:
        flags.append(analyze_voice_naturalness(y, sr))
    except Exception as e:
        flags.append(EvidenceFlag("Voice Naturalness", 50.0, f"Error: {e}"))

    try:
        flags.append(analyze_temporal_consistency(y, sr))
    except Exception as e:
        flags.append(EvidenceFlag("Temporal Consistency", 50.0, f"Error: {e}"))

    overall = sum(WEIGHTS.get(f.name, 0) * f.score for f in flags)
    overall = _clamp(overall)

    if overall < 35:
        verdict = "REAL"
    elif overall < 65:
        verdict = "SUSPICIOUS"
    else:
        verdict = "FAKE"

    return AudioDetectionResult(
        overall_score=round(overall, 1),
        verdict=verdict,
        flags=flags,
    )
