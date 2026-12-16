"""Standalone audio steganography endpoints: upload audio, embed secret, download stego WAV, and verify extraction."""
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api.main import OUT
from src import audio_solo, media_io

router = APIRouter(prefix="/audio")
MAX_UPLOAD = 30 * 1024 * 1024


async def _read_upload(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "Audio file is larger than 30 MB.")
    return data


@router.get("/options")
def options():
    has_ff = media_io._has_ffmpeg()
    attacks = [
        {"id": "none", "label": "None (Lossless WAV)"},
        {"id": "resample_8k", "label": "8 kHz Re-sampling (Bandlimit Test)"},
        {"id": "noise_35db", "label": "Additive Channel Noise (35 dB SNR)"},
    ]
    if has_ff:
        attacks.extend([
            {"id": "mp3_128", "label": "MP3 128 kbps Re-encoding"},
            {"id": "mp3_64", "label": "MP3 64 kbps Re-encoding"},
        ])
    return {
        "max_secret_bytes": audio_solo.MAX_SECRET,
        "sample_rate": audio_solo.SAMPLE_RATE,
        "ffmpeg_available": has_ff,
        "attacks": attacks,
    }


@router.post("/embed")
async def embed(
    file: UploadFile = File(...),
    secret: str = Form(...),
    passphrase: str = Form(...),
    strength: str = Form("balanced"),
):
    if not passphrase:
        raise HTTPException(400, "A passphrase is required.")
    raw_bytes = await _read_upload(file)
    try:
        arr, sr = audio_solo.read_audio_bytes(raw_bytes, file.filename or "upload.wav")
        orig_pcm, stego_pcm, info = audio_solo.embed(arr, sr, secret, passphrase, strength)
    except ValueError as e:
        raise HTTPException(400, str(e))

    job = "a" + uuid.uuid4().hex[:11]
    folder = OUT / job
    folder.mkdir(parents=True, exist_ok=True)
    media_io.write_wav(str(folder / "original.wav"), orig_pcm, audio_solo.SAMPLE_RATE)
    media_io.write_wav(str(folder / "stego.wav"), stego_pcm, audio_solo.SAMPLE_RATE)

    info.update(job_id=job, strength=strength)
    return info


@router.post("/extract")
async def extract(
    passphrase: str = Form(...),
    file: UploadFile | None = File(None),
    job_id: str = Form(""),
    strength: str = Form("auto"),
    attack: str = Form("none"),
):
    if not passphrase:
        raise HTTPException(400, "A passphrase is required.")
    if file is not None and file.filename:
        raw_bytes = await _read_upload(file)
        try:
            arr, sr = audio_solo.read_audio_bytes(raw_bytes, file.filename)
        except ValueError as e:
            raise HTTPException(400, str(e))
    elif job_id:
        path = OUT / job_id / "stego.wav"
        if not job_id.startswith("a") or not path.exists():
            raise HTTPException(404, "Unknown audio job_id.")
        arr = media_io.read_wav(str(path))
        sr = audio_solo.SAMPLE_RATE
    else:
        raise HTTPException(400, "Upload an audio file or provide a job_id.")

    try:
        return audio_solo.extract(arr, sr, passphrase, strength=strength, attack=attack)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/file/{job_id}/{name}")
def get_file(job_id: str, name: str):
    if not job_id.startswith("a") or name not in ("original", "stego"):
        raise HTTPException(404, "Not found.")
    path = OUT / job_id / f"{name}.wav"
    if not path.exists():
        raise HTTPException(404, "Not found.")
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"{job_id}_{name}.wav" if name == "stego" else None,
    )
