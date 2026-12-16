"""Standalone video steganography: hide encrypted secrets in any uploaded video file.

Encrypts with AES-256-GCM, pads to a constant length, protects with Reed-Solomon ECC, and
embeds across the luminance (Y) channel using key-seeded 8x8 DCT QIM (Standard or
Motion-Aware) while keeping chroma channels (Cr, Cb) unchanged.
"""
import hashlib
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src import media_io
from src.channel import attacks
from src.crypto.secret import coded_nbits, decode_secret, derive_key, encode_secret
from src.eval.metrics import psnr, ssim
from src.video import dct_embed as D
from src.video import motion_embed as M

MAX_SECRET = 80
PLAIN_LEN = 1 + MAX_SECRET
NBITS = coded_nbits(PLAIN_LEN)
MAX_SIDE = 720
MAX_FRAMES = 150
STRENGTH = {
    "subtle": 32.0,
    "balanced": 64.0,
    "robust": 96.0,
}
MODES = ("standard", "motion")
MAX_REPS = {
    "standard": 16,
    "motion": 48,
}


def stego_key(passphrase: str) -> int:
    return int.from_bytes(hashlib.sha256(("video:" + passphrase).encode()).digest()[:6], "big") % 10**9


def _reps(t: int, h8: int, w8: int, mode: str) -> int:
    slots = t * (h8 // 8) * (w8 // 8) * len(D.COEFFS)
    return min(MAX_REPS[mode], slots // NBITS)


def read_video_bytes(data: bytes, filename: str = "") -> tuple[np.ndarray, float]:
    """Decode uploaded video file (.mp4, .mkv, .avi, .mov, .webm) into BGR frames + fps."""
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.TemporaryDirectory() as d:
        src_p = Path(d) / f"upload{suffix}"
        src_p.write_bytes(data)
        cap = cv2.VideoCapture(str(src_p))
        if not cap.isOpened():
            raise ValueError("Unsupported or unreadable video file. Use MP4, MKV, AVI, MOV, or WEBM.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not np.isfinite(fps) or fps < 1.0 or fps > 120.0:
            fps = 25.0
        frames = []
        try:
            while len(frames) < MAX_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                frames.append(frame)
        finally:
            cap.release()
    if len(frames) < 4:
        raise ValueError(f"Video is too short ({len(frames)} frames). Upload a video with at least 4 frames.")
    return np.stack(frames, axis=0).astype(np.uint8), fps


def write_lossless_mkv(path: str | Path, frames_bgr: np.ndarray, fps: float = 25.0) -> None:
    """Save BGR video losslessly using FFV1 inside Matroska (.mkv)."""
    _, h, w, _ = frames_bgr.shape
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), float(fps), (w, h), True)
    if not vw.isOpened():
        raise RuntimeError("Could not initialize lossless FFV1 MKV encoder.")
    try:
        for fr in np.ascontiguousarray(frames_bgr, dtype=np.uint8):
            vw.write(fr)
    finally:
        vw.release()


def prepare(frames_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Scale large frames to <= MAX_SIDE and crop cleanly to 8x8 DCT macroblock boundaries."""
    t, h, w, _ = frames_bgr.shape
    scale = MAX_SIDE / max(h, w)
    if scale < 1.0:
        nh = max(64, int(round(h * scale)))
        nw = max(64, int(round(w * scale)))
        resized = np.empty((t, nh, nw, 3), dtype=np.uint8)
        for i in range(t):
            resized[i] = cv2.resize(frames_bgr[i], (nw, nh), interpolation=cv2.INTER_AREA)
        work = resized
    else:
        work = frames_bgr

    _, ch, cw, _ = work.shape
    h8, w8 = (ch // 8) * 8, (cw // 8) * 8
    if h8 < 64 or w8 < 64:
        raise ValueError(f"Video resolution ({cw}x{ch}) is too small; minimum is 64x64 pixels.")
    work = work[:, :h8, :w8, :].copy()
    return work, {
        "frames": int(t),
        "width": int(w8),
        "height": int(h8),
        "original_width": int(w),
        "original_height": int(h),
        "scaled": bool(scale < 1.0 or h8 != ch or w8 != cw),
    }


def _bgr_to_ycc(frames_bgr: np.ndarray) -> np.ndarray:
    out = np.empty_like(frames_bgr)
    for i, fr in enumerate(frames_bgr):
        out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)
    return out


def _ycc_to_bgr(frames_ycc: np.ndarray) -> np.ndarray:
    out = np.empty_like(frames_ycc)
    for i, fr in enumerate(frames_ycc):
        out[i] = cv2.cvtColor(fr, cv2.COLOR_YCrCb2BGR)
    return out


def apply_attack(frames_bgr: np.ndarray, attack: str) -> np.ndarray:
    """Apply channel degradation attack cleanly to BGR frames."""
    if not attack or attack == "none":
        return frames_bgr
    if attack == "drop_10":
        rng = np.random.default_rng(2026)
        return attacks.frame_drop(frames_bgr, 0.10, rng)
    if attack == "resize_75":
        return attacks.resize(frames_bgr, 0.75)
    if attack in ("h264_crf23", "h264_crf28"):
        if not media_io._has_ffmpeg():
            raise ValueError(f"Simulated attack '{attack}' requires FFmpeg on the host.")
        crf = int(attack.replace("h264_crf", ""))
        ycc = _bgr_to_ycc(frames_bgr)
        ycc[..., 0] = attacks.h264(ycc[..., 0], crf)
        return _ycc_to_bgr(ycc)
    raise ValueError(f"Unknown video channel test: {attack}")


def difference_map(orig_frame: np.ndarray, stego_frame: np.ndarray, gain: float = 20.0) -> np.ndarray:
    """20x amplified absolute difference heatmap between original and stego keyframes."""
    d = np.abs(orig_frame.astype(np.float64) - stego_frame.astype(np.float64)).max(axis=2) * gain
    return cv2.applyColorMap(np.clip(d, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def embed(
    frames_bgr: np.ndarray,
    fps: float,
    secret: str,
    passphrase: str,
    mode: str = "standard",
    strength: str = "balanced",
):
    """Embed secret into BGR video luminance blocks. Returns (orig_bgr, stego_bgr, info_dict)."""
    raw = secret.encode("utf-8")
    if not raw:
        raise ValueError("The secret message cannot be empty.")
    if len(raw) > MAX_SECRET:
        raise ValueError(f"Secret is {len(raw)} bytes; maximum allowed is {MAX_SECRET} bytes.")
    if mode not in MODES:
        raise ValueError(f"Mode must be one of {MODES}.")
    if strength not in STRENGTH:
        raise ValueError(f"Strength must be one of {list(STRENGTH)}.")

    orig_bgr, prep_meta = prepare(frames_bgr)
    t, h8, w8, _ = orig_bgr.shape
    reps = _reps(t, h8, w8, mode)
    if reps < 2:
        raise ValueError(
            f"Video capacity ({t} frames x {w8}x{h8}) is too small for {mode} mode; try a longer or higher-resolution clip."
        )

    plain = bytes([len(raw)]) + raw + bytes(MAX_SECRET - len(raw))
    bits = encode_secret(plain, derive_key(passphrase))
    ycc = _bgr_to_ycc(orig_bgr)
    orig_y = ycc[..., 0].copy()

    if mode == "motion":
        stego_y = M.embed(orig_y, bits, stego_key(passphrase), delta=STRENGTH[strength], reps=reps)
    else:
        stego_y = D.embed(orig_y, bits, stego_key(passphrase), delta=STRENGTH[strength], reps=reps)

    ycc[..., 0] = stego_y
    stego_bgr = _ycc_to_bgr(ycc)
    actual_y = _bgr_to_ycc(stego_bgr)[..., 0]

    psnr_val = psnr(orig_bgr, stego_bgr)
    ssim_val = ssim(orig_y, actual_y)
    info = {
        **prep_meta,
        "fps": round(float(fps), 2),
        "mode": mode,
        "strength": strength,
        "reps": int(reps),
        "delta": float(STRENGTH[strength]),
        "psnr_db": round(float(psnr_val), 2),
        "ssim": round(float(ssim_val), 4),
        "bits": int(NBITS),
    }
    return orig_bgr, stego_bgr, info


def extract(
    frames_bgr: np.ndarray,
    passphrase: str,
    mode: str = "auto",
    strength: str = "auto",
    attack: str = "none",
) -> dict:
    """Extract and decrypt secret from uploaded/generated video after optional channel simulation."""
    prep_bgr, _ = prepare(frames_bgr)
    ch_bgr = apply_attack(prep_bgr, attack)
    y = _bgr_to_ycc(ch_bgr)[..., 0]
    t, h8, w8 = y.shape

    key = derive_key(passphrase)
    skey = stego_key(passphrase)
    modes = ["standard", "motion"] if mode == "auto" else [mode]
    strengths = ["balanced", "robust", "subtle"] if strength == "auto" else [strength]

    for m in modes:
        if m not in MODES:
            continue
        reps = _reps(t, h8, w8, m)
        if reps < 2:
            continue
        for st in strengths:
            if st not in STRENGTH:
                continue
            if m == "motion":
                bits = M.extract(y, NBITS, skey, delta=STRENGTH[st], reps=reps)
            else:
                bits = D.extract(y, NBITS, skey, delta=STRENGTH[st], reps=reps)
            plain = decode_secret(bits, key)
            if plain is not None and len(plain) == PLAIN_LEN and plain[0] <= MAX_SECRET:
                return {
                    "recovered": True,
                    "secret": plain[1 : 1 + plain[0]].decode("utf-8", errors="replace"),
                    "mode": m,
                    "strength": st,
                    "attack": None if attack == "none" else attack,
                }

    return {
        "recovered": False,
        "secret": None,
        "mode": None,
        "strength": None,
        "attack": None if attack == "none" else attack,
    }
