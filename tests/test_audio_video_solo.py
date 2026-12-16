"""Unit and FastAPI integration tests for standalone Audio & Video steganography."""
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api.app3 import app
from src import audio_solo, video_solo


def _make_stereo_audio(seconds: float = 2.0, sr: int = 44100) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False)
    rng = np.random.default_rng(7)
    sig = 0.30 * np.sin(2 * np.pi * 440.0 * t) + 0.18 * rng.normal(size=t.shape)
    sig = np.clip(sig, -0.95, 0.95)
    return np.stack([sig, sig * 0.9], axis=1).astype(np.float32)


def _make_color_video(frames: int = 20, h: int = 128, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(11)
    base = rng.integers(50, 200, size=(frames, h, w, 3), dtype=np.uint8)
    # Add smooth moving block across frames for motion mask diversity
    for i in range(frames):
        cx = 20 + (i * 3) % 70
        base[i, 30:70, cx : cx + 30, :] = 220
    return base


@pytest.mark.parametrize("strength", ["subtle", "balanced", "robust"])
def test_audio_solo_roundtrip_and_wrong_key(strength):
    raw = _make_stereo_audio(seconds=2.0, sr=44100)
    _, stego, info = audio_solo.embed(raw, 44100, "Secret WAV 2026!", "pass-123", strength=strength)
    assert info["sample_rate"] == 16000
    assert info["snr_db"] > 10.0
    assert len(info["waveform"]["orig"]) > 0

    rec = audio_solo.extract(stego, 16000, "pass-123", strength="auto", attack="none")
    assert rec["recovered"] is True
    assert rec["secret"] == "Secret WAV 2026!"

    bad = audio_solo.extract(stego, 16000, "wrong-key", strength="auto", attack="none")
    assert bad["recovered"] is False


def test_audio_solo_noise_resilience():
    raw = _make_stereo_audio(seconds=2.5, sr=16000)
    _, stego, _ = audio_solo.embed(raw, 16000, "Resilient payload", "robust-pass", strength="robust")
    rec = audio_solo.extract(stego, 16000, "robust-pass", strength="robust", attack="noise_35db")
    assert rec["recovered"] is True
    assert rec["secret"] == "Resilient payload"


@pytest.mark.parametrize("mode", ["standard", "motion"])
def test_video_solo_roundtrip_and_mkv(tmp_path, mode):
    frames = _make_color_video(frames=24, h=128, w=128)
    _, stego, info = video_solo.embed(frames, 25.0, f"Hidden video ({mode})", "vid-key", mode=mode, strength="balanced")
    assert info["psnr_db"] > 20.0
    assert info["ssim"] > 0.7

    mkv = tmp_path / "stego.mkv"
    video_solo.write_lossless_mkv(mkv, stego, fps=25.0)
    reloaded, _ = video_solo.read_video_bytes(mkv.read_bytes(), "stego.mkv")

    rec = video_solo.extract(reloaded, "vid-key", mode="auto", strength="auto", attack="none")
    assert rec["recovered"] is True
    assert rec["secret"] == f"Hidden video ({mode})"
    assert rec["mode"] == mode

    bad = video_solo.extract(reloaded, "bad-key", mode="auto", strength="auto")
    assert bad["recovered"] is False


def test_api_solo_audio_and_video_endpoints():
    client = TestClient(app)

    # 1. Audio endpoints
    assert client.get("/audio/options").status_code == 200
    buf = io.BytesIO()
    sf.write(buf, _make_stereo_audio(1.8, 16000), 16000, format="WAV", subtype="PCM_16")
    buf.seek(0)

    r_emb = client.post(
        "/audio/embed",
        files={"file": ("cover.wav", buf.read(), "audio/wav")},
        data={"secret": "API Audio Test", "passphrase": "pw1", "strength": "balanced"},
    )
    assert r_emb.status_code == 200
    a_job = r_emb.json()["job_id"]

    r_dl = client.get(f"/audio/file/{a_job}/stego")
    assert r_dl.status_code == 200

    # Blind extract via re-uploaded WAV bytes
    r_ext = client.post(
        "/audio/extract",
        files={"file": ("stego.wav", r_dl.content, "audio/wav")},
        data={"passphrase": "pw1"},
    )
    assert r_ext.status_code == 200
    assert r_ext.json()["recovered"] is True
    assert r_ext.json()["secret"] == "API Audio Test"

    # 2. Video endpoints
    assert client.get("/video/options").status_code == 200
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        vp = Path(d) / "cover.mkv"
        video_solo.write_lossless_mkv(vp, _make_color_video(20, 128, 128), fps=25.0)
        v_bytes = vp.read_bytes()

    r_vemb = client.post(
        "/video/embed",
        files={"file": ("cover.mkv", v_bytes, "video/x-matroska")},
        data={"secret": "API Video Test", "passphrase": "pw2", "mode": "standard", "strength": "balanced"},
    )
    assert r_vemb.status_code == 200
    v_job = r_vemb.json()["job_id"]

    assert client.get(f"/video/file/{v_job}/orig_frame").status_code == 200
    assert client.get(f"/video/file/{v_job}/stego_frame").status_code == 200
    assert client.get(f"/video/file/{v_job}/diff_frame").status_code == 200
    r_vdl = client.get(f"/video/file/{v_job}/stego")
    assert r_vdl.status_code == 200

    # Blind extract via re-uploaded MKV bytes
    r_vext = client.post(
        "/video/extract",
        files={"file": ("stego.mkv", r_vdl.content, "video/x-matroska")},
        data={"passphrase": "pw2"},
    )
    assert r_vext.status_code == 200
    assert r_vext.json()["recovered"] is True
    assert r_vext.json()["secret"] == "API Video Test"
