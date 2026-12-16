"""Signal complexity and capacity profiler for multimodal steganography carriers.

Supports both CREMA-D transform-domain arrays (audio int16, video frames uint8,
still image uint8) and standalone spatial/acoustic metrics for image, audio, and video.

Limitations:
    Texture variance, acoustic sample dynamism, and inter-frame motion variance are
    classical masking heuristics for relative allocation, NOT proof of immunity against
    trained ML steganalysis detectors.
"""
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional

import cv2
import numpy as np

from src.audio import stft_embed as A
from src.crossmodal import erasure as E
from src.crossmodal import image_carrier as I
from src.video import dct_embed as VS
from src.video import motion_embed as VM

# Each transform-domain carrier fragment carries 4 CRC32 + INNER_NSYM (32) parity bytes.
PIECE_OVERHEAD_BYTES = 4 + E.INNER_NSYM


@dataclass(frozen=True)
class ImageCarrierProfile:
    width: int
    height: int
    raw_capacity_bytes: int
    overhead_bytes: int
    max_usable_payload_bytes: int
    laplacian_variance: float
    mean_intensity: float
    std_intensity: float
    edge_density: float
    complexity_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioCarrierProfile:
    sample_rate: int
    total_samples: int
    duration_seconds: float
    raw_capacity_bytes: int
    overhead_bytes: int
    max_usable_payload_bytes: int
    rms_energy: float
    sample_diff_variance: float
    mean_abs_diff: float
    complexity_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VideoCarrierProfile:
    width: int
    height: int
    num_frames: int
    fps: float
    video_mode: str
    raw_capacity_bytes: int
    overhead_bytes: int
    max_usable_payload_bytes: int
    frame_diff_variance: float
    keyframe_laplacian_variance: float
    complexity_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MultimodalTriadProfile:
    image: ImageCarrierProfile
    audio: AudioCarrierProfile
    video: VideoCarrierProfile
    total_usable_capacity_bytes: int
    capacity_shares: Dict[str, float]
    detector_risks: Optional[Dict[str, Optional[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image": self.image.to_dict(),
            "audio": self.audio.to_dict(),
            "video": self.video.to_dict(),
            "total_usable_capacity_bytes": self.total_usable_capacity_bytes,
            "capacity_shares": self.capacity_shares,
            "detector_risks": self.detector_risks,
        }


def profile_image_array(still: np.ndarray, reps: int = I.REPS) -> ImageCarrierProfile:
    """Compute spatial complexity (Laplacian variance, Sobel edge density) and QIM net capacity."""
    arr = np.asarray(still, dtype=np.uint8)
    gray = arr if arr.ndim == 2 else cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    raw_bytes = I.capacity_bits(size=min(h, w), reps=reps) // 8
    usable_bytes = max(0, raw_bytes - PIECE_OVERHEAD_BYTES)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobelx, sobely)
    edge_density = float(np.count_nonzero(grad_mag > 50.0) / max(1, h * w))

    log_lap = math.log10(max(1.0, lap_var))
    raw_score = 1.0 / (1.0 + math.exp(-1.5 * (log_lap - 2.0)))
    complexity_score = round(max(0.05, min(1.0, raw_score)), 4)

    return ImageCarrierProfile(
        width=int(w),
        height=int(h),
        raw_capacity_bytes=int(raw_bytes),
        overhead_bytes=PIECE_OVERHEAD_BYTES,
        max_usable_payload_bytes=int(usable_bytes),
        laplacian_variance=round(lap_var, 2),
        mean_intensity=round(mean_val, 2),
        std_intensity=round(std_val, 2),
        edge_density=round(edge_density, 4),
        complexity_score=complexity_score,
    )


def profile_audio_array(
    audio: np.ndarray,
    sample_rate: int = A.SAMPLE_RATE,
    reps: int = A.REPS,
) -> AudioCarrierProfile:
    """Compute acoustic complexity (RMS energy, sample difference variance) and STFT capacity."""
    samples = np.asarray(audio, dtype=np.int16)
    total_samples = len(samples)
    raw_bytes = A.capacity_bits(total_samples, reps=reps) // 8
    usable_bytes = max(0, raw_bytes - PIECE_OVERHEAD_BYTES)

    norm = samples.astype(np.float64) / 32768.0
    rms_energy = float(np.sqrt(np.mean(norm ** 2))) if total_samples > 0 else 0.0

    if total_samples > 1:
        diffs = np.diff(norm)
        diff_var = float(np.var(diffs))
        mean_abs_diff = float(np.mean(np.abs(diffs)))
    else:
        diff_var = 0.0
        mean_abs_diff = 0.0

    log_diff = math.log10(max(1e-7, diff_var))
    raw_score = 1.0 / (1.0 + math.exp(-1.2 * (log_diff - (-3.5))))
    complexity_score = round(max(0.05, min(1.0, raw_score)), 4)

    return AudioCarrierProfile(
        sample_rate=int(sample_rate),
        total_samples=int(total_samples),
        duration_seconds=round(total_samples / max(1, sample_rate), 3),
        raw_capacity_bytes=int(raw_bytes),
        overhead_bytes=PIECE_OVERHEAD_BYTES,
        max_usable_payload_bytes=int(usable_bytes),
        rms_energy=round(rms_energy, 4),
        sample_diff_variance=round(diff_var, 6),
        mean_abs_diff=round(mean_abs_diff, 6),
        complexity_score=complexity_score,
    )


def profile_video_array(
    frames: np.ndarray,
    video_mode: str = "standard",
    fps: float = 25.0,
    max_sample_frames: int = 30,
) -> VideoCarrierProfile:
    """Compute temporal/spatial complexity and DCT or motion-aware capacity."""
    arr = np.asarray(frames, dtype=np.uint8)
    num_frames, h, w = arr.shape[:3]
    embed_mod = VM if video_mode == "motion" else VS
    raw_bytes = embed_mod.capacity_bits((num_frames, h, w), embed_mod.REPS) // 8
    usable_bytes = max(0, raw_bytes - PIECE_OVERHEAD_BYTES)

    if num_frames <= max_sample_frames:
        indices = list(range(num_frames))
    else:
        indices = np.linspace(0, num_frames - 1, max_sample_frames, dtype=int).tolist()

    sampled = [arr[i] if arr[i].ndim == 2 else cv2.cvtColor(arr[i], cv2.COLOR_BGR2GRAY) for i in indices]
    lap_vars = [float(cv2.Laplacian(f, cv2.CV_64F).var()) for f in sampled]
    avg_lap = float(np.mean(lap_vars)) if lap_vars else 0.0

    diff_vars = [
        float(np.var(sampled[i].astype(np.float64) - sampled[i - 1].astype(np.float64)))
        for i in range(1, len(sampled))
    ]
    avg_diff = float(np.mean(diff_vars)) if diff_vars else 0.0

    log_motion = math.log10(max(1e-2, avg_diff))
    motion_score = 1.0 / (1.0 + math.exp(-1.0 * (log_motion - 1.0)))

    log_tex = math.log10(max(1.0, avg_lap))
    tex_score = 1.0 / (1.0 + math.exp(-1.5 * (log_tex - 2.0)))

    blended = 0.60 * motion_score + 0.40 * tex_score
    complexity_score = round(max(0.05, min(1.0, blended)), 4)

    return VideoCarrierProfile(
        width=int(w),
        height=int(h),
        num_frames=int(num_frames),
        fps=float(fps),
        video_mode=video_mode,
        raw_capacity_bytes=int(raw_bytes),
        overhead_bytes=PIECE_OVERHEAD_BYTES,
        max_usable_payload_bytes=int(usable_bytes),
        frame_diff_variance=round(avg_diff, 2),
        keyframe_laplacian_variance=round(avg_lap, 2),
        complexity_score=complexity_score,
    )


def profile_clip_triad(
    audio: np.ndarray,
    frames: np.ndarray,
    still: np.ndarray,
    video_mode: str = "standard",
    detector_risks: Optional[Dict[str, Optional[float]]] = None,
) -> MultimodalTriadProfile:
    """Profile Image, Audio, and Video carriers jointly into a MultimodalTriadProfile."""
    img_prof = profile_image_array(still)
    aud_prof = profile_audio_array(audio)
    vid_prof = profile_video_array(frames, video_mode=video_mode)

    total = (
        img_prof.max_usable_payload_bytes
        + aud_prof.max_usable_payload_bytes
        + vid_prof.max_usable_payload_bytes
    )
    if total > 0:
        shares = {
            "image": round(img_prof.max_usable_payload_bytes / total, 4),
            "audio": round(aud_prof.max_usable_payload_bytes / total, 4),
            "video": round(vid_prof.max_usable_payload_bytes / total, 4),
        }
    else:
        shares = {"image": 0.0, "audio": 0.0, "video": 0.0}

    return MultimodalTriadProfile(
        image=img_prof,
        audio=aud_prof,
        video=vid_prof,
        total_usable_capacity_bytes=total,
        capacity_shares=shares,
        detector_risks=detector_risks,
    )
