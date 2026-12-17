#!/usr/bin/env python3
"""Afro Remix Engine — RunPod Serverless handler.

One job = one song in, separated stems + musical analysis out. This is
stage 1 of Ron's Afro Beats / mashup app (the "engine"): it does NOT
remix yet — it splits a song into its stems and reads its tempo, key
and structure so the remix/mashup stages (phase 2: ACE-Step Afro
repaint) have something true to work from.

PRIMARY input path — a YouTube URL (Ron's rule, Dec 17, 2026). Ron
pastes the share link of the exact version he wants; the worker fetches
that audio itself with yt-dlp (see yt_fetch.py), converts it with
ffmpeg, then separates and analyses it. Same flow runs for song 2 of a
mashup: two jobs (or one job per song), then the remix stage combines.

Job input (exactly one audio source):

    {
      "youtube_url": "https://youtu.be/…",   # PRIMARY path
      "audio_url":   "https://…",            # fallback: direct audio URL
      "audio_b64":   "…",                    # fallback: base64 audio bytes
      "filename":    "song.mp3",             # name for the b64 fallback
      "mode":        "analyze",              # only mode in phase 1
      "max_seconds": 0                       # >0 trims the working copy
    }

Job output:

    {
      "analysis": {"bpm": …, "key": "A minor", "duration_s": …,
                   "section_hints_s": […]},
      "stems": {"vocals": {"format": "mp3", "bytes": …, "audio_b64": "…"},
                "drums": {…}, "bass": {…}, "other": {…}},
      "source": {"kind": "youtube_url|audio_url|audio_b64", …},
      "elapsed_s": …
    }

Model weights (Demucs htdemucs) are baked into the image at build time
(see Dockerfile) — a cold worker downloads nothing at job time.
"""

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yt_fetch import fetch_youtube_audio  # noqa: E402

WORK_ROOT = Path(os.environ.get("AFRO_WORK", "/tmp/afro-remix"))
STEM_NAMES = ("vocals", "drums", "bass", "other")
# Tonic names indexed by pitch class (0 = C … 11 = B), for both modes.
TONIC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# Krumhansl-Schmuckler key profiles
KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def run(cmd, timeout=None):
    proc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def ffprobe_duration(path):
    rc, out, _ = run(["ffprobe", "-v", "error", "-show_entries",
                      "format=duration", "-of",
                      "default=noprint_wrappers=1:nokey=1", str(path)])
    if rc != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def fetch_audio_url(url, workdir, filename="source_audio"):
    dst = workdir / filename
    req = urllib.request.Request(url, headers={"User-Agent": "afro-remix-engine/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dst, "wb") as fh:
        fh.write(resp.read())
    return dst


def to_working_wav(src, workdir, max_seconds=0):
    wav = workdir / "source.wav"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if max_seconds and max_seconds > 0:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-ac", "2", "-ar", "44100", str(wav)]
    rc, _, err = run(cmd, timeout=600)
    if rc != 0:
        raise RuntimeError(f"ffmpeg convert failed (rc={rc}): {err[-500:]}")
    return wav


def separate_stems(wav, workdir):
    """Demucs htdemucs 4-stem separation. Weights are baked in the image."""
    out_dir = workdir / "demucs"
    rc, _, err = run(
        [sys.executable, "-m", "demucs", "-n", "htdemucs",
         "-o", str(out_dir), str(wav)],
        timeout=1800)
    if rc != 0:
        raise RuntimeError(f"demucs failed (rc={rc}): {err[-800:]}")
    stem_dir = out_dir / "htdemucs" / wav.stem
    stems = {}
    for name in STEM_NAMES:
        p = stem_dir / f"{name}.wav"
        if not p.exists():
            raise RuntimeError(f"demucs did not produce stem {name}")
        stems[name] = p
    return stems


def analyse(wav):
    """librosa analysis: BPM, key (Krumhansl), section hints."""
    import librosa
    import numpy as np

    y, sr = librosa.load(str(wav), sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    # Correlate the song's pitch-class profile against the Krumhansl
    # profile rotated to every candidate tonic, major and minor.
    best = None
    for mode, profile, root_pc in (
            [("major", KS_MAJOR, i) for i in range(12)] +
            [("minor", KS_MINOR, i) for i in range(12)]):
        prof = np.array(profile)
        rolled_prof = np.roll(prof, root_pc)
        corr = np.corrcoef(chroma_mean, rolled_prof)[0, 1]
        if best is None or corr > best[0]:
            best = (corr, TONIC_NAMES[root_pc], mode)
    key = f"{best[1]} {best[2]}"

    # Section hints: boundaries from the segment similarity matrix,
    # thinned to at most 12 hints, always including 0.
    try:
        import librosa.segment
        R = librosa.segment.recurrence_matrix(chroma, width=9, mode="affinity")
        bounds = librosa.segment.agglomerative(chroma, 8)
        times = librosa.frames_to_time(bounds, sr=sr)
        hints = sorted({0.0} | {round(float(t), 2) for t in times if 0 < t < duration})
    except Exception:
        hints = [0.0]
    return {"bpm": round(bpm, 2), "key": key, "duration_s": round(duration, 2),
            "section_hints_s": hints[:12]}


def encode_stem_mp3(wav_path, workdir, name):
    mp3 = workdir / f"stem_{name}.mp3"
    rc, _, err = run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
                      "-ac", "2", "-ar", "44100", "-b:a", "128k", str(mp3)],
                     timeout=600)
    if rc != 0:
        raise RuntimeError(f"stem encode failed for {name}: {err[-300:]}")
    data = mp3.read_bytes()
    return {"format": "mp3", "bytes": len(data),
            "duration_s": ffprobe_duration(mp3),
            "audio_b64": base64.b64encode(data).decode("ascii")}


def handler(job):
    started = time.time()
    job_input = job.get("input") or {}
    mode = job_input.get("mode", "analyze")
    if mode != "analyze":
        return {"error": f"unknown mode {mode!r}; phase 1 supports 'analyze'"}
    max_seconds = int(job_input.get("max_seconds") or 0)

    workdir = Path(tempfile.mkdtemp(prefix="afro-", dir=str(WORK_ROOT)))
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    youtube_url = job_input.get("youtube_url")
    audio_url = job_input.get("audio_url")
    audio_b64 = job_input.get("audio_b64") or job_input.get("audio_base64")

    if youtube_url:
        wav = fetch_youtube_audio(youtube_url, workdir)
        source = {"kind": "youtube_url", "url": youtube_url}
    elif audio_url:
        raw = fetch_audio_url(audio_url, workdir)
        wav = to_working_wav(raw, workdir, max_seconds)
        source = {"kind": "audio_url", "url": audio_url}
    elif audio_b64:
        filename = job_input.get("filename", "song.mp3")
        raw = workdir / filename
        raw.write_bytes(base64.b64decode(audio_b64))
        wav = to_working_wav(raw, workdir, max_seconds)
        source = {"kind": "audio_b64", "filename": filename}
    else:
        return {"error": "no audio source: send youtube_url (primary), "
                         "audio_url, or audio_b64"}

    if youtube_url and max_seconds > 0:
        wav = to_working_wav(wav, workdir, max_seconds)

    analysis = analyse(wav)
    stems = separate_stems(wav, workdir)
    out_stems = {name: encode_stem_mp3(path, workdir, name)
                 for name, path in stems.items()}
    return {"mode": mode, "source": source, "analysis": analysis,
            "stems": out_stems, "elapsed_s": round(time.time() - started, 2)}


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        # Build-time smoke test: imports and tool presence only. Model
        # weights were baked by the Dockerfile before this runs.
        import librosa  # noqa: F401
        import demucs  # noqa: F401
        import yt_dlp  # noqa: F401
        for tool in ("ffmpeg", "ffprobe", "rubberband", "yt-dlp"):
            rc, _, _ = run([tool, "-version"] if tool != "rubberband"
                           else [tool, "--help"])
            assert rc == 0, f"missing tool {tool}"
        print("selftest ok")
    else:
        import runpod
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        runpod.serverless.start({"handler": handler})
