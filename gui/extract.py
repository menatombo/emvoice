"""Extract emvoice features from an audio file."""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from gui.paths import ROOT  # sets LIBROSA_DATA_DIR before librosa import

from emvoice.energy import HnrFrames, RmsEnergyFrames
from emvoice.formants import FormantAmplitudeFrames, FormantFrames
from emvoice.frames import BaseFrames
from emvoice.pitch import (
    JitterFrames,
    PitchFrames,
    PitchHarmonicsFrames,
    PitchPulseFrames,
    ShimmerFrames,
)
from emvoice.signal import AudioSignal, FormantAudioSignal
from emvoice.spectral import (
    AlphaRatioFrames,
    HammarIndexFrames,
    MelSpecFrames,
    MfccFrames,
    SpecFrames,
    SpectralFluxFrames,
    SpectralSlopeFrames,
)

ProgressFn = Optional[Callable[[str], None]]


@dataclass
class ExtractConfig:
    frame_len: int = 1024
    hop_len: Optional[int] = None
    fmin: float = 75.0
    fmax: float = 600.0
    n_mfcc: int = 4
    n_harmonics: int = 20
    max_formants: int = 5


@dataclass
class ExtractResult:
    filename: str
    sr: int
    duration_s: float
    n_samples: int
    n_frames: int
    frame_len: int
    hop_len: int
    signal: np.ndarray
    times: np.ndarray
    pitch_hz: np.ndarray
    voiced_flag: np.ndarray
    voiced_prob: np.ndarray
    jitter: np.ndarray
    shimmer: np.ndarray
    hnr_db: np.ndarray
    rms_db: np.ndarray
    alpha_ratio_db: np.ndarray
    hammarberg_db: np.ndarray
    spectral_flux: np.ndarray
    spectral_slopes: np.ndarray
    formant_hz: np.ndarray
    formant_bw: np.ndarray
    formant_amp_db: np.ndarray
    mfcc: np.ndarray
    spec: np.ndarray
    spec_freqs: np.ndarray
    summary: dict[str, float] = field(default_factory=dict)

    def to_rows(self) -> tuple[list[str], list[list[object]]]:
        n_formants = self.formant_hz.shape[1]
        n_mfcc = self.mfcc.shape[1]
        n_slopes = self.spectral_slopes.shape[1]
        header = [
            "time_s",
            "pitch_hz",
            "voiced_flag",
            "voiced_prob",
            "jitter",
            "shimmer",
            "hnr_db",
            "rms_db",
            "alpha_ratio_db",
            "hammarberg_db",
            "spectral_flux",
        ]
        header.extend([f"spectral_slope_{i + 1}" for i in range(n_slopes)])
        for i in range(n_formants):
            header.extend(
                [f"f{i + 1}_hz", f"f{i + 1}_bw_hz", f"f{i + 1}_amp_db"]
            )
        header.extend([f"mfcc_{i + 1}" for i in range(n_mfcc)])

        rows: list[list[object]] = []
        for i in range(self.n_frames):
            row: list[object] = [
                float(self.times[i]),
                _csv_num(self.pitch_hz[i]),
                int(bool(self.voiced_flag[i])),
                _csv_num(self.voiced_prob[i]),
                _csv_num(self.jitter[i]),
                _csv_num(self.shimmer[i]),
                _csv_num(self.hnr_db[i]),
                _csv_num(self.rms_db[i]),
                _csv_num(self.alpha_ratio_db[i]),
                _csv_num(self.hammarberg_db[i]),
                _csv_num(self.spectral_flux[i]),
            ]
            row.extend(_csv_num(v) for v in self.spectral_slopes[i])
            for j in range(n_formants):
                row.extend(
                    [
                        _csv_num(self.formant_hz[i, j]),
                        _csv_num(self.formant_bw[i, j]),
                        _csv_num(self.formant_amp_db[i, j]),
                    ]
                )
            row.extend(_csv_num(v) for v in self.mfcc[i])
            rows.append(row)
        return header, rows

    def write_csv(self, path: Path) -> None:
        header, rows = self.to_rows()
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)


def _csv_num(value: object) -> object:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return number


def _nanmean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _align(values: np.ndarray, n_frames: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.shape[0] == n_frames:
        return arr
    if arr.shape[0] == n_frames - 1:
        pad_shape = (1,) + arr.shape[1:]
        pad = np.full(pad_shape, np.nan, dtype=float)
        return np.concatenate([pad, arr], axis=0)
    out_shape = (n_frames,) + arr.shape[1:]
    out = np.full(out_shape, np.nan, dtype=float)
    n = min(n_frames, arr.shape[0])
    out[:n] = arr[:n]
    return out


def _formant_matrix(formant_frames: FormantFrames, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    max_formants = formant_frames.max_formants
    hz = np.full((n_frames, max_formants), np.nan, dtype=float)
    bw = np.full((n_frames, max_formants), np.nan, dtype=float)
    for i, frame in enumerate(formant_frames.frames[:n_frames]):
        for j, pair in enumerate(frame[:max_formants]):
            hz[i, j] = pair[0]
            bw[i, j] = pair[1]
    return hz, bw


def extract_features(
    filename: str | Path,
    config: Optional[ExtractConfig] = None,
    progress: ProgressFn = None,
) -> ExtractResult:
    config = config or ExtractConfig()
    hop_len = config.hop_len or max(1, config.frame_len // 4)
    path = Path(filename)
    report = progress or (lambda _msg: None)

    report("Loading audio")
    audio = AudioSignal.from_file(str(path))
    n_samples = int(audio.sig.shape[0])
    duration_s = n_samples / float(audio.sr)

    report("Framing signal")
    sig_frames = BaseFrames.from_signal(
        audio, frame_len=config.frame_len, hop_len=hop_len
    )
    n_frames = int(sig_frames.frames.shape[0])
    times = sig_frames.ts

    report("Estimating pitch (pYIN)")
    pitch = PitchFrames.from_signal(
        audio,
        frame_len=config.frame_len,
        hop_len=hop_len,
        lower=config.fmin,
        upper=config.fmax,
        method="pyin",
    )

    report("Detecting glottal pulses")
    pulses = PitchPulseFrames.from_signal_and_pitch_frames(audio, pitch)

    report("Computing jitter and shimmer")
    jitter = JitterFrames.from_pitch_pulse_frames(pulses)
    shimmer = ShimmerFrames.from_pitch_pulse_frames(pulses)

    report("Computing spectrogram")
    spec = SpecFrames.from_signal(
        audio, frame_len=config.frame_len, hop_len=hop_len
    )

    report("Computing energy features")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hnr = HnrFrames.from_frames(sig_frames)
        rms = RmsEnergyFrames.from_spec_frames(spec)

    report("Computing spectral features")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alpha = AlphaRatioFrames.from_spec_frames(spec)
        hammar = HammarIndexFrames.from_spec_frames(spec)
        slopes = SpectralSlopeFrames.from_spec_frames(spec)
        flux = SpectralFluxFrames.from_spec_frames(spec)
        mel = MelSpecFrames.from_spec_frames(spec)
        mfcc = MfccFrames.from_mel_spec_frames(mel, n_mfcc=config.n_mfcc)

    report("Estimating formants")
    formant_audio = FormantAudioSignal.from_audio_signal(audio)
    formant_sig_frames = BaseFrames.from_signal(
        formant_audio, frame_len=config.frame_len, hop_len=hop_len
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        formants = FormantFrames.from_frames(
            formant_sig_frames, max_formants=config.max_formants
        )
        harmonics = PitchHarmonicsFrames.from_spec_and_pitch_frames(
            spec, pitch, n_harmonics=config.n_harmonics
        )
        formant_amp = FormantAmplitudeFrames.from_formant_harmonics_and_pitch_frames(
            formants, harmonics, pitch
        )

    formant_hz, formant_bw = _formant_matrix(formants, n_frames)
    formant_amp_db = _align(formant_amp.frames, n_frames)
    if formant_amp_db.ndim == 1:
        formant_amp_db = formant_amp_db.reshape(-1, 1)

    result = ExtractResult(
        filename=str(path),
        sr=int(audio.sr),
        duration_s=duration_s,
        n_samples=n_samples,
        n_frames=n_frames,
        frame_len=config.frame_len,
        hop_len=hop_len,
        signal=np.asarray(audio.sig, dtype=float),
        times=_align(times, n_frames),
        pitch_hz=_align(pitch.frames, n_frames),
        voiced_flag=_align(pitch.flag.astype(float), n_frames).astype(bool),
        voiced_prob=_align(pitch.prob, n_frames),
        jitter=_align(jitter.frames, n_frames),
        shimmer=_align(shimmer.frames, n_frames),
        hnr_db=_align(hnr.frames, n_frames),
        rms_db=_align(rms.frames, n_frames),
        alpha_ratio_db=_align(alpha.frames, n_frames),
        hammarberg_db=_align(hammar.frames, n_frames),
        spectral_flux=_align(flux.frames, n_frames),
        spectral_slopes=_align(slopes.frames, n_frames),
        formant_hz=formant_hz,
        formant_bw=formant_bw,
        formant_amp_db=formant_amp_db,
        mfcc=_align(mfcc.frames, n_frames),
        spec=np.abs(np.asarray(spec.frames)),
        spec_freqs=np.asarray(spec.freqs),
    )

    result.summary = {
        "duration_s": duration_s,
        "sample_rate_hz": float(audio.sr),
        "n_frames": float(n_frames),
        "mean_pitch_hz": _nanmean(result.pitch_hz),
        "mean_jitter": _nanmean(result.jitter),
        "mean_shimmer": _nanmean(result.shimmer),
        "mean_hnr_db": _nanmean(result.hnr_db),
        "mean_rms_db": _nanmean(result.rms_db),
        "mean_alpha_ratio_db": _nanmean(result.alpha_ratio_db),
        "mean_hammarberg_db": _nanmean(result.hammarberg_db),
        "mean_f1_hz": _nanmean(result.formant_hz[:, 0]),
        "mean_f2_hz": _nanmean(result.formant_hz[:, 1])
        if result.formant_hz.shape[1] > 1
        else float("nan"),
        "voiced_frame_ratio": float(np.mean(result.voiced_flag)),
    }
    report("Done")
    return result


# Keep ROOT imported so LIBROSA_DATA_DIR is always set.
_ = ROOT
