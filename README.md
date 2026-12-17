# Afro Remix Engine — Serverless Stem & Analysis Lane

Stage 1 of Ron's Afro Beats / mashup app, running as a **RunPod
Serverless** endpoint instead of a local install: a job arrives, a flex
worker wakes wherever RunPod has a free card, separates and analyses
the song, and scales back to zero. Idle cost: **$0** (`workersMin: 0`).

This lane exists because the first attempt — downloading the Demucs
models onto the Muse VM — flooded Ron with per-file approval cards.
On this lane **every download happens inside GitHub Actions (image
build) or inside RunPod (image pull + the worker's own YouTube
fetch)**. Nothing downloads on Ron's phone, and nothing downloads on
the Muse VM.

## The flow (per song)

1. **YouTube URL in — the primary path.** Ron pastes a YouTube share
   link. The worker fetches that exact version's audio itself with
   **yt-dlp** (best-audio extraction; the MP4 video is not downloaded
   unless a future video mode needs it) and converts it to WAV with
   **ffmpeg**. (`audio_url` and `audio_b64` are optional fallbacks —
   the MP3-upload route Ron said must never be the required path.)
2. **Demucs `htdemucs`** separates the song into 4 stems: vocals,
   drums, bass, other. Weights are baked into the image at build time.
3. **librosa** reads BPM, musical key (Krumhansl profiles) and section
   hints.
4. Stems come back as 128 kbps MP3 (base64) plus the analysis JSON.

For a mashup, the same flow runs for song 2, and the remix stage
(phase 2, not in this image) combines them. Phase 2 — an ACE-Step
Afro repaint worker — is planned and deliberately not built yet.

## Image

`ghcr.io/melo2006/afro-remix-engine:latest`, built and pushed by the
GitHub Actions workflow in this repo. The repo — and therefore the
package — is **public on purpose**: RunPod can pull a public image
with no registry credentials, and the image contains only code and
public model weights. **No song is ever baked in.**

## Job contract

```json
{"input": {
  "youtube_url": "https://youtu.be/…",
  "mode": "analyze",
  "max_seconds": 0
}}
```

Output: `analysis` (`bpm`, `key`, `duration_s`, `section_hints_s`),
`stems` (`vocals`/`drums`/`bass`/`other`, each `format`/`bytes`/
`duration_s`/`audio_b64`), `source`, `elapsed_s`.

## Calling it

Through the **custom.runpod** connector helper (the API key lives in
the Secure Vault and reaches requests only as a surrogate on the
approved call to `api.runpod.ai`):

```bash
python3 ~/workspace/custom-connectors/custom.runpod/bin/runpod.py health --endpoint <ENDPOINT_ID>
python3 ~/workspace/custom-connectors/custom.runpod/bin/runpod.py run    --endpoint <ENDPOINT_ID> --payload-file payload.json
python3 ~/workspace/custom-connectors/custom.runpod/bin/runpod.py status --endpoint <ENDPOINT_ID> --job <JOB_ID>
```

## Files

- `handler.py` — the serverless worker (job in → stems + analysis out).
- `yt_fetch.py` — the YouTube fetch module (yt-dlp best-audio → WAV).
- `Dockerfile` — engine venv + baked htdemucs weights + handler.
- `.github/workflows/build.yml` — image build & publish.
