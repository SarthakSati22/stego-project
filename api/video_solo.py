"""Standalone video steganography endpoints: upload video, embed secret, download stego MKV, and verify extraction."""
import uuid

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api.main import OUT
from src import media_io, video_solo

router = APIRouter(prefix="/video")
MAX_UPLOAD = 60 * 1024 * 1024


async def _read_upload(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "Video file is larger than 60 MB.")
    return data


@router.get("/options")
def options():
    has_ff = media_io._has_ffmpeg()
    attacks = [
        {"id": "none", "label": "None (Lossless MKV FFV1)"},
        {"id": "resize_75", "label": "75% Spatial Downscale / Restore"},
        {"id": "drop_10", "label": "10% Frame Drop & Repeat"},
    ]
    if has_ff:
        attacks.extend([
            {"id": "h264_crf23", "label": "H.264 CRF 23 Re-encoding"},
            {"id": "h264_crf28", "label": "H.264 CRF 28 Re-encoding"},
        ])
    return {
        "max_secret_bytes": video_solo.MAX_SECRET,
        "max_side": video_solo.MAX_SIDE,
        "max_frames": video_solo.MAX_FRAMES,
        "ffmpeg_available": has_ff,
        "attacks": attacks,
    }


@router.post("/embed")
async def embed(
    file: UploadFile = File(...),
    secret: str = Form(...),
    passphrase: str = Form(...),
    mode: str = Form("standard"),
    strength: str = Form("balanced"),
):
    if not passphrase:
        raise HTTPException(400, "A passphrase is required.")
    raw_bytes = await _read_upload(file)
    try:
        frames, fps = video_solo.read_video_bytes(raw_bytes, file.filename or "upload.mp4")
        orig_bgr, stego_bgr, info = video_solo.embed(frames, fps, secret, passphrase, mode=mode, strength=strength)
    except ValueError as e:
        raise HTTPException(400, str(e))

    job = "v" + uuid.uuid4().hex[:11]
    folder = OUT / job
    folder.mkdir(parents=True, exist_ok=True)
    video_solo.write_lossless_mkv(folder / "stego.mkv", stego_bgr, fps=fps)

    mid = len(orig_bgr) // 2
    cv2.imwrite(str(folder / "orig_frame.png"), orig_bgr[mid])
    cv2.imwrite(str(folder / "stego_frame.png"), stego_bgr[mid])
    cv2.imwrite(str(folder / "diff_frame.png"), video_solo.difference_map(orig_bgr[mid], stego_bgr[mid]))

    info.update(job_id=job, keyframe_index=int(mid))
    return info


@router.post("/extract")
async def extract(
    passphrase: str = Form(...),
    file: UploadFile | None = File(None),
    job_id: str = Form(""),
    mode: str = Form("auto"),
    strength: str = Form("auto"),
    attack: str = Form("none"),
):
    if not passphrase:
        raise HTTPException(400, "A passphrase is required.")
    if file is not None and file.filename:
        raw_bytes = await _read_upload(file)
        try:
            frames, _ = video_solo.read_video_bytes(raw_bytes, file.filename)
        except ValueError as e:
            raise HTTPException(400, str(e))
    elif job_id:
        path = OUT / job_id / "stego.mkv"
        if not job_id.startswith("v") or not path.exists():
            raise HTTPException(404, "Unknown video job_id.")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise HTTPException(500, "Could not reopen generated stego video.")
        buf = []
        try:
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                buf.append(fr)
        finally:
            cap.release()
        import numpy as np
        frames = np.stack(buf, axis=0).astype(np.uint8)
    else:
        raise HTTPException(400, "Upload a video file or provide a job_id.")

    try:
        return video_solo.extract(frames, passphrase, mode=mode, strength=strength, attack=attack)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/file/{job_id}/{name}")
def get_file(job_id: str, name: str):
    if not job_id.startswith("v"):
        raise HTTPException(404, "Not found.")
    if name == "stego":
        path = OUT / job_id / "stego.mkv"
        if not path.exists():
            raise HTTPException(404, "Not found.")
        return FileResponse(path, media_type="video/x-matroska", filename=f"{job_id}_stego.mkv")
    if name in ("orig_frame", "stego_frame", "diff_frame"):
        path = OUT / job_id / f"{name}.png"
        if not path.exists():
            raise HTTPException(404, "Not found.")
        return FileResponse(path, media_type="image/png")
    raise HTTPException(404, "Not found.")
