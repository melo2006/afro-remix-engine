#!/usr/bin/env python3
"""YouTube fetch module for the Afro Remix Engine worker.

PRIMARY input path of the worker (Ron's rule, Dec 17, 2026): Ron pastes a
YouTube share link in the app; the worker — running on RunPod, never on
Ron's phone and never on the Muse VM — downloads that exact version's
audio with yt-dlp, extracts the best audio stream directly (no MP4 video
download unless a future video mode asks for it), and hands a clean WAV
to the stem-separation stage.

This module is exercised by handler.py only when a job carries a
``youtube_url``. The build test for this lane uses a self-generated test
track sent as base64; this module is shipped as code and is NOT run
against any copyrighted song during the build test.
"""

import subprocess
import sys
from pathlib import Path


def run(cmd, timeout=None):
    proc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def fetch_youtube_audio(youtube_url: str, workdir: Path) -> Path:
    """Download the best audio stream of a YouTube URL and return a WAV.

    Uses yt-dlp's bestaudio extraction (audio only — the MP4 video is
    not downloaded), then converts to 44.1 kHz stereo WAV with ffmpeg,
    the working format Demucs expects.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    raw_base = workdir / "youtube_source"
    rc, out, err = run([
        sys.executable, "-m", "yt_dlp",
        "-f", "bestaudio/best",
        "--no-playlist",
        "--no-warnings",
        "-o", str(raw_base) + ".%(ext)s",
        youtube_url,
    ], timeout=600)
    if rc != 0:
        raise RuntimeError(f"yt-dlp failed (rc={rc}): {err[-500:]}")
    candidates = sorted(workdir.glob("youtube_source.*"))
    if not candidates:
        raise RuntimeError("yt-dlp reported success but no file landed")
    src = candidates[0]
    wav = workdir / "source.wav"
    rc, out, err = run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-ac", "2", "-ar", "44100", str(wav),
    ], timeout=600)
    if rc != 0:
        raise RuntimeError(f"ffmpeg convert failed (rc={rc}): {err[-500:]}")
    return wav
