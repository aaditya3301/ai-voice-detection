---
title: AI Voice Detection
emoji: 🎤
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# AI Voice Detection API

A FastAPI prototype using Wav2Vec2 and a trained classification head to estimate whether a voice sample is human or synthetic. Scores are model predictions, not proof of identity or provenance.

## Local setup

Install the dependencies in `requirements.txt` and configure a unique server-only `API_KEY` of at least 32 characters. Place a trusted weights-only compatible checkpoint in `models/voice_detector_best.pth` or configure the existing model download. Run `python app.py` in an isolated environment.

## API

`POST /detect` requires the `x-api-key` header containing the configured key. Submit language, audioFormat and audioBase64 in JSON. Max encoded audio size 14 million characters, decoded size 10 MiB, analysis duration 10 seconds.

`GET /health` provides a status check. The `test_api.py` client reads its key from the same environment; use only synthetic or authorized voice samples. No test credentials are included.

**Security:** Revoke any previously exposed API key if still active; it remains in older Git history. Keep requests private and authenticated, enforce upstream body/rate limits, and validate the model checkpoint and performance before deployment. No claim of production readiness or reliable forensic accuracy.
