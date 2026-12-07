---
name: qwen3-tts
description: >-
  Generate natural Bahasa Indonesia speech, multilingual styled speech, and
  zero-shot or profile-based voice cloning via the remote Qwen3-TTS MCP server
  running on Colab GPU. Supports dynamic ngrok BASE_URL and API_KEY updates at
  runtime without restarting Antigravity. Use this skill whenever the user asks
  to synthesize speech/audio, create voiceovers, clone a voice from a local
  audio file, manage cloned voice profiles, or update/connect a new Colab ngrok
  BASE_URL and API_KEY.
---

# Qwen3-TTS Audio Generation & Voice Cloning Workflow

Use the `qwen3-tts` MCP tools to synthesize speech or clone voices on the remote Colab GPU server while saving output audio locally.

## Dynamic Connection (Free ngrok & Ephemeral Colab Runtime)

Because free ngrok URLs change whenever the Colab runtime restarts:

1. **When the user provides a `BASE_URL` and/or `API_KEY` in chat**:
   - Call `tts_configure(base_url=..., api_key=...)` **first** before running TTS or cloning tools.
   - `tts_configure` normalizes the URL (strips trailing `/`, `/docs`, `/health`), saves it locally (`~/.config/qwen3-tts-mcp/connection.json`), preserves the previous `api_key` if the user only sent a new ngrok `base_url`, and verifies `/health`.
   - You can also pass `base_url` and `api_key` directly to any `tts_*` tool for a one-off override.
2. **When a tool fails due to Colab sleep / new ngrok URL / missing config**:
   - If any `tts_*` call fails with `404` (ngrok endpoint offline), `502`/`503`, connection timeout/error, `401` (unauthorized), or `"TTS_BASE_URL belum dikonfigurasi"`, **do NOT ask the user to edit `mcp_config.json` or restart Antigravity**.
   - Instead, ask the user to paste the latest `BASE_URL` (and `API_KEY` if rotated) from **Cell 6** of `tts-runtime.ipynb` directly in chat, then call `tts_configure(...)` and immediately retry the task.
3. **Check active endpoint**:
   - Call `tts_get_config()` to inspect the active `base_url` and masked `api_key`, or `tts_health()` to confirm the remote Colab GPU server is reachable.

## Tool Selection

| Need | MCP Tool | Key Arguments |
|---|---|---|
| Set / update dynamic URL & key | `tts_configure` | `base_url`, `api_key` *(optional if unchanged)*, `save=True`, `verify=True` |
| Inspect active URL & key | `tts_get_config` | *(none)* |
| Check server/GPU/loaded models | `tts_health` | *(optional `base_url`, `api_key`)* |
| List models, speakers, & saved voices | `tts_list_models_and_speakers` | *(optional `base_url`, `api_key`)* |
| Bahasa Indonesia TTS | `tts_indonesian` | `text`, `response_format` (`wav`/`mp3`/`ogg`/`opus`/`flac`), `speed`, `output_path` |
| Multilingual TTS + style/emotion | `tts_custom_voice` | `text`, `speaker`, `language`, `instruct`, `response_format`, `output_path` |
| Register reusable cloned voice | `tts_register_voice` | `name`, `ref_audio_path`, `ref_text` *(optional; auto-transcribed via Whisper if omitted)*, `language` |
| Transcribe existing voice profile | `tts_transcribe_voice` | `voice_id`, `language` *(optional)* |
| Voice cloning (one-shot or profile) | `tts_voice_clone` | `text` + **either** `voice_id` **or** `ref_audio_path` (+ optional `ref_text`, auto-transcribed via Whisper if omitted) |
| Delete saved voice profile | `tts_delete_voice` | `voice_id` |

Built-in `tts_custom_voice` speakers: `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`, `Ryan`, `Aiden`, `Ono_Anna`, `Sohee`.

## Standard Procedure

1. **Configure or verify connection**:
   - If the user included a URL (e.g. `https://*.ngrok-free.app`) or key (`qtts_live_...`) in their message, run `tts_configure` immediately.
   - Otherwise, proceed directly (or run `tts_health` if unsure whether Colab is still awake).
2. **Choose the right synthesis tool**:
   - Default to `tts_indonesian` for Bahasa Indonesia text unless the user requests voice cloning or a style-instructed multilingual speaker.
   - For multilingual text with emotion/tone instructions, use `tts_custom_voice` with `instruct`.
3. **Voice cloning from local files**:
   - Verify the local `ref_audio_path` exists on disk before calling the tool (WAV/MP3/OGG/FLAC/M4A, 3–15 seconds of clean speech recommended).
   - Provide `ref_text` (exact transcript of the reference audio) if you already know it; otherwise omit `ref_text` and the server will automatically transcribe it with Whisper `large-v3` to enable high-accuracy ICL mode (`x_vector_only_mode=false`).
   - If the user plans to generate multiple lines with the same voice, register it once with `tts_register_voice` and reuse `voice_id` in `tts_voice_clone`. Use `tts_transcribe_voice` to upgrade any older profile missing `ref_text`.
4. **Report output clearly**:
   - After synthesis, report `saved_path`, `format`, `bytes`, `model`, and `latency_ms` returned by the MCP tool.

## Emotion / expression

Use `emotion` (e.g. `happy`/`senang`, `sad`/`sedih`, `angry`/`marah`, `whisper`/`berbisik`, blends like `sad+hopeful`) and optional `intensity` (low/medium/high) with `tts_custom_voice` (also works for Indonesian text) or `tts_voice_clone` (with `voice_id`). Call `tts_list_emotions` for the full list. Check `emotion_mode` in the result: `instruct` (real), `voice_variant` (`<name>_<emotion>` voice), or `prosody` (tempo only).
