"""Read and write the clips used by the project (luma-only video, 16-bit audio)."""
import shutil
import subprocess

import cv2
import numpy as np
import soundfile as sf


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _probe_size(path: str) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def read_luma(path: str) -> np.ndarray:
    """Decode a video file into a (frames, height, width) uint8 luma array."""
    if _has_ffmpeg():
        w, h = _probe_size(path)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
             "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w).copy()

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from video: {path}")
    return np.stack(frames, axis=0).astype(np.uint8)


def write_luma(path: str, frames: np.ndarray, fps: int = 25) -> None:
    """Save a (frames, height, width) uint8 array as a lossless FFV1 video."""
    _, h, w = frames.shape
    if _has_ffmpeg():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "ffv1", str(path)],
            input=np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), check=True)
        return

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), float(fps), (w, h), False)
    if not vw.isOpened():
        raise RuntimeError(f"Cannot initialize lossless FFV1 writer for {path}")
    try:
        for fr in np.ascontiguousarray(frames, dtype=np.uint8):
            vw.write(fr)
    finally:
        vw.release()


def read_wav(path: str) -> np.ndarray:
    """Read a mono 16-bit WAV file as an int16 array."""
    audio, _ = sf.read(str(path), dtype="int16")
    return audio


def write_wav(path: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
