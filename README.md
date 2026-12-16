# CipherVeil — Adaptive Cross-Modal Steganography

Authenticated, error-corrected data hiding across **Image**, **Audio**, and **Video** carriers featuring constrained **Markowitz Portfolio payload allocation**, Reed-Solomon fault tolerance, and standalone multi-carrier web workspaces.

CipherVeil encrypts secrets with **AES-256-GCM**, adds **Reed-Solomon** forward error correction, embeds across transform domains (**Dithered DCT-QIM**, **STFT-QIM**, and **Motion-Aware 8x8 DCT-QIM**), and routes payload bytes across carriers to balance perceptual quality, channel robustness, and modeled statistical risk.

---

## Key Capabilities

- **Cryptographic Framing & ECC (`src/crypto`)**
  - Key derivation via PBKDF2-HMAC-SHA256 (`100,000` iterations).
  - Authenticated encryption using **AES-256-GCM** (96-bit random nonce + 128-bit authentication tag).
  - Byte-level error correction via **Reed-Solomon (`RSCodec`, 32 parity symbols)** and constant-length payload framing so message size cannot be inferred from output carrier files.
- **Transform-Domain Carrier Embedders**
  - **Still Image (`src/photo.py`, `src/crossmodal/image_stealth.py`):** Key-seeded pseudorandom dithered `8x8` DCT-QIM on luminance (`Y`) channels, preserving color channels (`Cr`, `Cb`).
  - **Audio (`src/audio/stft_embed.py`, `src/audio_solo.py`):** Non-overlapping 512-point STFT log-magnitude QIM across the mid-frequency band (`1–4 kHz`) with deterministic repetition and `16 kHz` polyphase normalization for uploaded WAV/FLAC/OGG files.
  - **Video (`src/video/dct_embed.py`, `src/video/motion_embed.py`, `src/video_solo.py`):** `8x8` luma DCT-QIM over low/mid-frequency AC coefficients, with a **Motion-Aware** mode targeting the top 30% highest inter-frame motion blocks and lossless FFV1 Matroska (`.mkv`) output.
- **Cross-Modal Payload Allocation (`src/portfolio`, `src/crossmodal`, `src/allocator`)**
  - **8 Comparative Allocation Models (`src/portfolio/strategies.py`, `risk_portfolio.py`):**
    1. **Portfolio (Markowitz QP)** — Constrained Mean-Variance Sequential Least Squares Programming (`SLSQP`) balancing modeled variance proxy ($b^T \Sigma b$) against capacity share across $\lambda \in [0.00, 1.00]$ with spectral covariance regularization and Hamiltonian exact-byte rounding.
    2. **Adaptive (Feature & Capacity Weighted)**
    3. **Fixed Baseline (1/3 Split + Water-filling)**
    4. **Capacity-Proportional ($b_i \propto C_i$)**
    5. **Square-Root-Law ($b_i \propto \sqrt{C_i}$)**
    6. **Random Key-Seeded Split**
    7. **Max-Complexity Greedy**
    8. **Minimax Risk**
  - **Fault-Tolerant Erasure Coding & Detector Plans (`src/crossmodal/erasure.py`):** Reed-Solomon 2-of-3 parity (`erasure_2of3`, `erasure_2of3_motion` — survives complete loss of any one carrier), 3x replication (`replicate_3`), `split3`, detector-weighted `risk_split3`, and single-carrier baselines.
  - **Dual-Carrier Feedback (`src/pipeline.py`, `src/steganalysis`):** Compares fixed vs. adaptive audio/video splits guided by trained fusion steganalysis scores.
- **CipherVeil Web Workbench (`api/`, `frontend/`)**
  - **Image Steganography:** Upload PNG/JPEG/BMP/WEBP photos, inspect side-by-side cover vs. stego outputs, view 20x amplified luminance difference maps, download lossless PNGs, and test JPEG re-compression resilience (`Q90` down to `Q30`).
  - **Audio Steganography:** Upload audio clips, inspect cover/stego playback and 20x acoustic residual envelopes, download lossless WAVs, and run blind extraction / `8 kHz` bandlimit / AWGN noise checks.
  - **Video Steganography:** Upload MP4/MKV/AVI/MOV/WEBM clips, switch Standard vs. Motion-Aware DCT modes, inspect keyframes & PSNR/SSIM metrics, download lossless FFV1 `.mkv` outputs, and verify blind re-upload extraction.
  - **Audio & Video:** Dual-carrier synchronized STFT + DCT experiments with steganalysis detector feedback.
  - **Main Workbench:** Full tri-modal orchestration combining all 8 optimization strategies (live Efficient Frontier plot & 3x3 covariance matrix) alongside original Erasure Coding and Detector Risk plans.

---

## Architecture Overview

```text
Plaintext Secret + Passphrase
        │
        ▼  PBKDF2-HMAC-SHA256 ──► AES-256-GCM (Nonce + Ciphertext + Tag)
        │
        ▼  Reed-Solomon ECC + Constant-Length Framing
        │
        ├──► Markowitz QP / 8 Allocation Models / 2-of-3 RS Erasure Coding
        │
        ├──► Image Carrier  (Dithered 8x8 DCT-QIM on Luminance Y)
        ├──► Audio Carrier  (1–4 kHz STFT Log-Magnitude QIM)
        └──► Video Carrier  (Standard or Motion-Aware 8x8 DCT-QIM on Luma)
```

---

## Evaluation Protocol (`configs/default.yaml`)

- **Clip Format:** `2 s` synchronized clips; audio at `16 kHz`, mono, `16-bit PCM`; video at `128x128`, `25 fps`.
- **Dataset Split:** `70%` train, `15%` validation, `15%` test split strictly by clip (`data/manifest.csv`).
- **Payload Sizes:** `32`, `64`, and `128` bytes prior to AES-GCM framing and Reed-Solomon coding.
- **Channel Attacks (`src/channel/attacks.py`):**
  - MP3 compression at `128 kbps` and `64 kbps`
  - H.264 and H.265 re-encoding at `CRF 23` and `CRF 28`
  - Random frame drop (`5%`, `10%`), spatial downscale/restore (`75%`), `8 kHz` resampling, `35 dB` AWGN noise, and still-image JPEG re-compression
- **Metrics (`src/eval/metrics.py`):**
  - **Fidelity:** Video PSNR & SSIM, Audio SNR, Image PSNR
  - **Integrity:** Bit Error Rate (BER) and authenticated recovery rate
  - **Detectability & Risk:** Steganalysis fusion accuracy/AUC (`src/steganalysis`), LSB chi-square diagnostics, and modeled portfolio variance proxy ($b^T \Sigma b$)

---

## Project Layout

```text
stego-project/
├── api/                 # FastAPI routers (main.py, photo.py, audio_solo.py, video_solo.py, portfolio.py, three.py, app3.py, app_deploy.py, db.py)
├── configs/             # Experiment protocol parameters (default.yaml)
├── deploy_space/        # Packaged sample CREMA-D clips & manifest for standalone demos
├── docs/                # Project notes and technical documentation
├── frontend/            # React + Vite CipherVeil workbench (5-tab UI + SVG Efficient Frontier plot)
├── report/              # Evaluation outputs and figures
├── scripts/             # Dataset preparation and experiment runners
├── src/
│   ├── allocator/       # Adaptive heuristic & detector-feedback allocators
│   ├── audio/           # STFT-QIM audio embedder and extractor
│   ├── channel/         # Real-codec FFmpeg and signal degradation attacks
│   ├── crossmodal/      # 3-carrier pipeline, 2-of-3 RS erasure coding, image carrier, risk share
│   ├── crypto/          # PBKDF2 key derivation, AES-256-GCM, Reed-Solomon ECC
│   ├── eval/            # PSNR, SSIM, SNR, and BER metrics
│   ├── portfolio/       # Markowitz Mean-Variance QP, profiler, covariance regularization, 8 strategies, detectability helpers
│   ├── steganalysis/    # Feature extraction and trained fusion detectors
│   ├── video/           # Standard and Motion-Aware 8x8 DCT-QIM embedders
│   ├── audio_solo.py    # Standalone audio upload/embed/extract workflow
│   ├── media_io.py      # Lossless FFV1 MKV and 16-bit WAV I/O (FFmpeg + OpenCV/SoundFile fallback)
│   ├── photo.py         # Standalone color photograph dithered-QIM pipeline
│   ├── pipeline.py      # Dual-carrier audio + video pipeline
│   └── video_solo.py    # Standalone video upload/embed/extract workflow
├── tests/               # Unit and FastAPI integration test suites
├── Dockerfile           # Combined backend + frontend container build
├── render.yaml          # Render web service deployment configuration
└── requirements.txt     # Python runtime dependencies
```

---

## Setup & Running Locally

### Prerequisites

- **Python 3.11+**
- **Node.js 18+** (for frontend development or production rebuilds)
- **FFmpeg** (optional; enables real-codec MP3 / H.264 / H.265 codec attacks. Lossless OpenCV FFV1 `.mkv`, SoundFile `.wav`/`.flac`/`.ogg`, and image QIM workflows operate with zero external FFmpeg binary)

### 1. Backend Installation

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Build Frontend & Launch Combined App

```bash
cd frontend
npm install
npm run build
cd ..

python -m uvicorn api.app_deploy:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser (or run `npm run dev` inside `frontend/` with `uvicorn api.app3:app --reload --port 8000` for hot reload during development).

### 3. Run Tests

```bash
python -m pytest tests/test_portfolio.py tests/test_audio_video_solo.py tests/test_allocator.py tests/test_crossmodal.py tests/test_riskshare.py tests/test_crypto.py tests/test_metrics.py tests/test_photo.py -v
```

*(Codec attack tests in `tests/test_attacks.py`, `tests/test_audio.py`, and `tests/test_video.py` require `ffmpeg` on `PATH`; `tests/test_env.py` checks optional PyTorch installation.)*

---

## Container Deployment

Build and run the combined FastAPI + React service via the included `Dockerfile`:

```bash
docker build -t cipherveil-stego .
docker run -p 7860:7860 cipherveil-stego
```
