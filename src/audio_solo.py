"""Standalone audio steganography: hide encrypted secrets in any uploaded audio file.

Encrypts with AES-256-GCM, pads to a constant length so payload size cannot be inferred
from capacity consumption, protects with Reed-Solomon ECC, and embeds across normalized
16 kHz STFT magnitudes using key-seeded Quantization Index Modulation (QIM).
"""
import hashlib
import io
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src import media_io
from src.audio import stft_embed as A
from src.channel import attacks
from src.crypto.secret import coded_nbits, decode_secret, derive_key, encode_secret
from src.eval.metrics import snr

MAX_SECRET = 80
PLAIN_LEN = 1 + MAX_SECRET
NBITS = coded_nbits(PLAIN_LEN)
SAMPLE_RATE = A.SAMPLE_RATE
MAX_REPS = 8
MAX_SECONDS = 30
STRENGTH = {
    "subtle": 0.50,
    "balanced": 0.80,
    "robust": 1.05,
}


def stego_key(passphrase: str) -> int:
    return int.from_bytes(hashlib.sha256(("audio:" + passphrase).encode()).digest()[:6], "big") % 10**9


def _reps(n_samples: int) -> int:
    n_frames = n_samples // A.N_FFT
    n_bins = len(A._band_bins(A.N_FFT, SAMPLE_RATE, A.BAND_HZ))
    slots = n_frames * n_bins
    return min(MAX_REPS, slots // NBITS)


def read_audio_bytes(data: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG via soundfile, falling back to ffmpeg for MP3/M4A if available."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), int(sr)
    except Exception as sf_err:
        if not media_io._has_ffmpeg():
            raise ValueError(
                "Unsupported audio format or unreadable file. Please upload WAV, FLAC, or OGG audio."
            ) from sf_err
        suffix = Path(filename).suffix or ".audio"
        with tempfile.TemporaryDirectory() as d:
            src_p = Path(d) / f"in{suffix}"
            wav_p = Path(d) / "decoded.wav"
            src_p.write_bytes(data)
            try:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(src_p), "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav_p)],
                    check=True,
                    capture_output=True,
                )
            except subprocess.CalledProcessError as ff_err:
                raise ValueError("Could not decode uploaded audio file.") from ff_err
            audio, sr = sf.read(wav_p, dtype="float32", always_2d=False)
            return np.asarray(audio, dtype=np.float32), int(sr)


def prepare(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, dict]:
    """Convert uploaded audio to mono 16 kHz int16 capped at MAX_SECONDS."""
    arr = np.asarray(audio)
    orig_channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    orig_duration = float(len(arr) / max(sample_rate, 1))

    if arr.ndim > 1:
        mono = arr.astype(np.float64).mean(axis=1)
    else:
        mono = arr.astype(np.float64)

    if np.issubdtype(arr.dtype, np.integer):
        mono = mono / 32768.0

    trimmed = False
    max_raw = MAX_SECONDS * max(sample_rate, 1)
    if len(mono) > max_raw:
        mono = mono[:max_raw]
        trimmed = True

    if sample_rate != SAMPLE_RATE:
        g = math.gcd(SAMPLE_RATE, int(sample_rate))
        mono = resample_poly(mono, SAMPLE_RATE // g, int(sample_rate) // g)

    pcm = np.clip(np.rint(mono * 32767.0), -32768, 32767).astype(np.int16)
    reps = _reps(len(pcm))
    if reps < 1:
        min_sec = (NBITS / len(A._band_bins(A.N_FFT, SAMPLE_RATE, A.BAND_HZ))) * (A.N_FFT / SAMPLE_RATE)
        raise ValueError(
            f"Audio clip is too short ({len(pcm) / SAMPLE_RATE:.2f}s). Upload at least {min_sec:.1f}s of audio."
        )

    return pcm, {
        "original_sample_rate": int(sample_rate),
        "original_channels": orig_channels,
        "original_duration_s": round(orig_duration, 2),
        "sample_rate": SAMPLE_RATE,
        "samples": int(len(pcm)),
        "duration_s": round(float(len(pcm) / SAMPLE_RATE), 2),
        "trimmed_to_30s": trimmed,
    }


def apply_attack(audio: np.ndarray, attack: str) -> np.ndarray:
    """Apply lossless/signal/codec channel simulation to stego audio."""
    if not attack or attack == "none":
        return audio
    if attack == "resample_8k":
        x = audio.astype(np.float64)
        down = resample_poly(x, 1, 2)
        up = resample_poly(down, 2, 1)
        out = attacks._fit(up, len(audio))
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16)
    if attack == "noise_35db":
        x = audio.astype(np.float64)
        rms = float(np.sqrt(np.mean(x**2)) + 1e-9)
        sigma = rms / (10.0 ** (35.0 / 20.0))
        rng = np.random.default_rng(2026)
        noisy = x + rng.normal(0.0, sigma, size=x.shape)
        return np.clip(np.rint(noisy), -32768, 32767).astype(np.int16)
    if attack in ("mp3_128", "mp3_64"):
        if not media_io._has_ffmpeg():
            raise ValueError(f"Simulated attack '{attack}' requires FFmpeg on the host.")
        kbps = int(attack.split("_")[1])
        return attacks.mp3(audio, kbps, sample_rate=SAMPLE_RATE)
    raise ValueError(f"Unknown audio channel test: {attack}")


def waveform_summary(orig: np.ndarray, stego: np.ndarray, buckets: int = 120) -> dict:
    """Compute peak-envelope buckets for cover, stego, and 20x amplified residual waveforms."""
    n = min(len(orig), len(stego))
    if n < buckets:
        buckets = max(1, n)
    step = n // buckets
    trimmed = n // step * step
    o = orig[:trimmed].astype(np.float64).reshape(buckets, step) / 32768.0
    s = stego[:trimmed].astype(np.float64).reshape(buckets, step) / 32768.0
    diff20 = np.clip((s - o) * 20.0, -1.0, 1.0)
    return {
        "orig": [round(float(v), 4) for v in np.max(np.abs(o), axis=1)],
        "stego": [round(float(v), 4) for v in np.max(np.abs(s), axis=1)],
        "residual_20x": [round(float(v), 4) for v in np.max(np.abs(diff20), axis=1)],
    }


def embed(raw_audio: np.ndarray, sample_rate: int, secret: str, passphrase: str, strength: str = "balanced"):
    """Embed encrypted secret into uploaded audio. Returns (orig_pcm, stego_pcm, info_dict)."""
    raw = secret.encode("utf-8")
    if not raw:
        raise ValueError("The secret message cannot be empty.")
    if len(raw) > MAX_SECRET:
        raise ValueError(f"Secret is {len(raw)} bytes; maximum allowed is {MAX_SECRET} bytes.")
    if strength not in STRENGTH:
        raise ValueError(f"Strength must be one of {list(STRENGTH)}.")

    orig_pcm, prep_meta = prepare(raw_audio, sample_rate)
    reps = _reps(len(orig_pcm))
    plain = bytes([len(raw)]) + raw + bytes(MAX_SECRET - len(raw))
    bits = encode_secret(plain, derive_key(passphrase))
    stego_pcm = A.embed(orig_pcm, bits, stego_key(passphrase), delta=STRENGTH[strength], reps=reps)

    snr_val = snr(orig_pcm, stego_pcm)
    info = {
        **prep_meta,
        "reps": int(reps),
        "delta": float(STRENGTH[strength]),
        "snr_db": round(float(snr_val if math.isfinite(snr_val) else 99.0), 2),
        "bits": int(NBITS),
        "waveform": waveform_summary(orig_pcm, stego_pcm),
    }
    return orig_pcm, stego_pcm, info


def extract(
    raw_audio: np.ndarray,
    sample_rate: int,
    passphrase: str,
    strength: str = "auto",
    attack: str = "none",
) -> dict:
    """Extract and authenticate secret from stego audio after optional channel simulation."""
    pcm, _ = prepare(raw_audio, sample_rate)
    pcm_ch = apply_attack(pcm, attack)
    reps = _reps(len(pcm_ch))
    key = derive_key(passphrase)
    skey = stego_key(passphrase)
    names = ["balanced", "robust", "subtle"] if strength == "auto" else [strength]

    for name in names:
        if name not in STRENGTH:
            continue
        bits = A.extract(pcm_ch, NBITS, skey, delta=STRENGTH[name], reps=reps)
        plain = decode_secret(bits, key)
        if plain is not None and len(plain) == PLAIN_LEN and plain[0] <= MAX_SECRET:
            return {
                "recovered": True,
                "secret": plain[1 : 1 + plain[0]].decode("utf-8", errors="replace"),
                "strength": name,
                "attack": None if attack == "none" else attack,
            }

    return {
        "recovered": False,
        "secret": None,
        "strength": None,
        "attack": None if attack == "none" else attack,
    }
