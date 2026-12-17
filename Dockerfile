# syntax=docker/dockerfile:1
#
# Afro Remix Engine — RunPod Serverless worker image.
#
# Stage 1 of Ron's Afro Beats / mashup app: YouTube URL in (yt-dlp fetch
# inside the worker), Demucs htdemucs stem separation, librosa BPM/key/
# section analysis, stems out. Phase 2 (ACE-Step Afro repaint) will be a
# separate worker; it is NOT in this image.
#
# EVERY download in this file happens where this Dockerfile is built —
# inside GitHub Actions — or, for the baked model weights, is frozen
# into the image there. A cold RunPod worker downloads NOTHING at job
# time, and nothing is ever downloaded on Ron's phone or on the Muse
# VM. (The earlier local-download route flooded Ron with approval
# cards; this route exists to make that impossible.)
#
# Base: CUDA 12.4 runtime, same as the proven CineBook VoiceBox lane;
# the pip wheels are prebuilt and bundle their own CUDA runtime.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch-home \
    HF_HOME=/opt/hf-cache \
    AFRO_WORK=/tmp/afro-remix \
    PATH=/opt/venvs/afro/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        rubberband-cli \
        libsndfile1 \
        sox \
        git \
        curl \
        ca-certificates \
        python3 \
        python3-venv \
        python3-dev \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Engine venv — torch 2.6.0 (cu124) pinned first (as the VoiceBox lane),
# then Demucs + librosa + yt-dlp + the RunPod serverless SDK.
# ---------------------------------------------------------------------------
RUN python3 -m venv /opt/venvs/afro \
    && /opt/venvs/afro/bin/pip install --upgrade pip \
    && /opt/venvs/afro/bin/pip install \
        torch==2.6.0 torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && /opt/venvs/afro/bin/pip install \
        demucs librosa yt-dlp runpod soundfile

# ---------------------------------------------------------------------------
# Bake the Demucs htdemucs weights into the image, here in the build,
# so no worker ever downloads them at job time.
# ---------------------------------------------------------------------------
RUN /opt/venvs/afro/bin/python -c \
    "from demucs.pretrained import get_model; m = get_model('htdemucs'); print('htdemucs weights baked:', m.sources)"

# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
COPY handler.py yt_fetch.py /opt/afro/
WORKDIR /opt/afro
RUN /opt/venvs/afro/bin/python /opt/afro/handler.py --selftest

CMD ["/opt/venvs/afro/bin/python", "-u", "/opt/afro/handler.py"]
