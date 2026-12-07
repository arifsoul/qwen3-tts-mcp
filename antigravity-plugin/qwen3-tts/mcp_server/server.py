#!/usr/bin/env python3
"""
Thin MCP Server wrapper for Qwen3-TTS Production Runtime.

Connects AI Agents (Antigravity, Claude Desktop, Cursor, etc.) to your remote
Colab / GPU Qwen3-TTS HTTP API using `TTS_BASE_URL` and `TTS_API_KEY`.

Configuration (environment variables, or automatic fallback to
`data/secrets/runtime_connection.json`):
  TTS_BASE_URL    Public HTTPS URL of your Qwen3-TTS server (e.g. https://tts.yourdomain.com)
  TTS_API_KEY     API key (e.g. qtts_live_...)
  TTS_OUTPUT_DIR  Default directory where generated audio files are saved (default: ./tts_outputs)
  TTS_TIMEOUT     HTTP timeout in seconds (default: 180)

Run:
  python3 mcp_server/server.py                          # stdio transport (default for IDE/Desktop)
  python3 mcp_server/server.py --transport streamable-http --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONN_FILE = PROJECT_ROOT / "data" / "secrets" / "runtime_connection.json"

# In-memory dynamic connection override (updated at runtime via tts_configure)
_RUNTIME_CONFIG: Dict[str, str] = {}


def _local_config_path() -> Path:
    custom = os.getenv("TTS_LOCAL_CONFIG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    return (Path.home() / ".config" / "qwen3-tts-mcp" / "connection.json").resolve()


def _is_placeholder(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    upper = v.upper()
    return any(
        marker in upper
        for marker in ("GANTI-DENGAN", "GANTI_DENGAN", "<YOUR-", "<BASE_URL>", "<API_KEY>")
    )


def _normalize_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    for suffix in ("/docs", "/health", "/v1"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)].rstrip("/")
    return clean


def _mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:10]}...{api_key[-4:]}"


def _read_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_local_config(base_url: str, api_key: str) -> Path:
    cfg_path = _local_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": base_url,
        "api_key": api_key,
        "updated_at": int(time.time()),
    }
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        cfg_path.chmod(0o600)
    except OSError:
        pass
    return cfg_path


def _resolve_connection(
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[str, str, float]:
    """
    Load (base_url, api_key, timeout) with dynamic priority:
      1. Explicit per-call override (base_url / api_key argument)
      2. Active runtime override set via `tts_configure`
      3. Saved local config (~/.config/qwen3-tts-mcp/connection.json)
      4. Optional synced connection file (TTS_CONNECTION_FILE)
      5. Environment variables (TTS_BASE_URL / TTS_API_KEY)
      6. Project runtime_connection.json fallback
    """
    timeout = float(os.getenv("TTS_TIMEOUT", "180"))
    saved = _read_json_file(_local_config_path())

    synced_path_raw = os.getenv("TTS_CONNECTION_FILE", "").strip()
    synced = _read_json_file(Path(synced_path_raw).expanduser()) if synced_path_raw else {}
    default_conn = _read_json_file(DEFAULT_CONN_FILE)

    base_candidates = [
        base_url_override or "",
        _RUNTIME_CONFIG.get("base_url", ""),
        str(saved.get("base_url") or ""),
        str(synced.get("api_url") or synced.get("base_url") or ""),
        os.getenv("TTS_BASE_URL", ""),
        str(default_conn.get("api_url") or default_conn.get("local_url") or ""),
    ]
    key_candidates = [
        api_key_override or "",
        _RUNTIME_CONFIG.get("api_key", ""),
        str(saved.get("api_key") or ""),
        str(synced.get("api_key") or ""),
        os.getenv("TTS_API_KEY", ""),
        str(default_conn.get("api_key") or ""),
    ]

    base_url = next((_normalize_base_url(c) for c in base_candidates if not _is_placeholder(c)), "")
    api_key = next((c.strip() for c in key_candidates if not _is_placeholder(c)), "")

    if not base_url:
        raise RuntimeError(
            "TTS_BASE_URL belum dikonfigurasi. Panggil tool `tts_configure(base_url=..., api_key=...)` "
            "dengan URL ngrok & API Key terbaru dari Colab Cell 6, atau kirim langsung parameter "
            "`base_url` dan `api_key`."
        )
    return base_url, api_key, timeout


def _build_client(
    client_override: Optional[httpx.Client] = None,
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if client_override is not None:
        _, api_key, _ = _resolve_connection(base_url_override, api_key_override)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return client_override, False, headers

    base_url, api_key, timeout = _resolve_connection(base_url_override, api_key_override)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(
        base_url=base_url,
        headers={"ngrok-skip-browser-warning": "true"},
        timeout=timeout,
        follow_redirects=True,
    )
    return client, True, headers


def _get_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if base_url is None and api_key is None:
        return _build_client()
    return _build_client(base_url_override=base_url, api_key_override=api_key)


def _resolve_output_path(output_path: Optional[str], prefix: str, fmt: str) -> Path:
    if output_path and output_path.strip():
        target = Path(output_path).expanduser().resolve()
    else:
        out_dir = Path(os.getenv("TTS_OUTPUT_DIR", str(PROJECT_ROOT / "data" / "tmp" / "mcp_outputs"))).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        target = out_dir / f"{prefix}_{ts}.{fmt}"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _save_audio_result(
    resp: httpx.Response,
    output_path: Optional[str],
    prefix: str,
    fmt: str,
    return_base64: bool = False,
) -> Dict[str, Any]:
    resp.raise_for_status()
    target = _resolve_output_path(output_path, prefix=prefix, fmt=fmt)
    target.write_bytes(resp.content)
    result: Dict[str, Any] = {
        "saved_path": str(target),
        "bytes": len(resp.content),
        "format": fmt,
        "content_type": resp.headers.get("content-type"),
        "model": resp.headers.get("X-TTS-Model"),
        "model_repo": resp.headers.get("X-TTS-Model-Repo"),
        "voice": resp.headers.get("X-TTS-Voice"),
        "language": resp.headers.get("X-TTS-Language"),
        "sample_rate": resp.headers.get("X-TTS-Sample-Rate"),
        "chunks": resp.headers.get("X-TTS-Chunks"),
        "latency_ms": resp.headers.get("X-TTS-Latency-Ms"),
        "emotion": resp.headers.get("X-TTS-Emotion"),
        "emotion_mode": resp.headers.get("X-TTS-Emotion-Mode"),
    }
    if return_base64:
        result["audio_base64"] = base64.b64encode(resp.content).decode("ascii")
    return result


mcp = _MCPServer(
    name="qwen3-tts-runtime",
    instructions=(
        "MCP wrapper for Qwen3-TTS Production API (Bahasa Indonesia, Multilingual CustomVoice + Style, "
        "and Zero-Shot/Profile Voice Cloning). Supports dynamic BASE_URL and API_KEY updates at runtime "
        "via `tts_configure` (ideal for free ngrok URLs that change when Colab restarts) or per-call "
        "`base_url`/`api_key` overrides. Generated audio is saved to local files and metadata is returned."
    ),
)


@mcp.tool()
def tts_configure(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    save: bool = True,
    verify: bool = True,
) -> Dict[str, Any]:
    """
    Dynamically set or update the Qwen3-TTS server `base_url` and/or `api_key` at runtime
    without restarting Antigravity or editing `mcp_config.json`.
    When Colab restarts with a new free ngrok URL, pass the new `base_url` (and `api_key` if changed);
    existing `api_key` is preserved automatically if omitted.
    """
    if not base_url and not api_key:
        raise ValueError("Provide at least one of 'base_url' or 'api_key'.")

    if base_url is not None:
        cleaned_url = _normalize_base_url(base_url)
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        _RUNTIME_CONFIG["base_url"] = cleaned_url

    if api_key is not None and api_key.strip():
        _RUNTIME_CONFIG["api_key"] = api_key.strip()

    resolved_url, resolved_key, _ = _resolve_connection()

    saved_path: Optional[str] = None
    if save:
        saved_path = str(_save_local_config(resolved_url, resolved_key))

    result: Dict[str, Any] = {
        "configured": True,
        "base_url": resolved_url,
        "api_key_set": bool(resolved_key),
        "api_key_masked": _mask_api_key(resolved_key),
        "saved_to": saved_path,
    }

    if verify:
        client, should_close, _ = _get_client(resolved_url, resolved_key or None)
        try:
            resp = client.get("/health")
            resp.raise_for_status()
            result["health"] = resp.json()
        finally:
            if should_close:
                client.close()

    return result


@mcp.tool()
def tts_get_config() -> Dict[str, Any]:
    """Show the currently active Qwen3-TTS `base_url` and masked `api_key` configuration."""
    cfg_path = _local_config_path()
    try:
        resolved_url, resolved_key, timeout = _resolve_connection()
        return {
            "configured": True,
            "base_url": resolved_url,
            "api_key_set": bool(resolved_key),
            "api_key_masked": _mask_api_key(resolved_key),
            "timeout_seconds": timeout,
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }
    except RuntimeError as exc:
        return {
            "configured": False,
            "error": str(exc),
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }


@mcp.tool()
def tts_health(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Check health, GPU status, loaded models, and queue depth of the Qwen3-TTS server."""
    client, should_close, _ = _get_client(base_url, api_key)
    try:
        resp = client.get("/health")
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_models_and_speakers(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """List available Qwen3-TTS models, built-in speakers, Indonesian speaker, and registered cloned voices."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        r_models = client.get("/v1/models", headers=headers)
        r_models.raise_for_status()
        r_speakers = client.get("/v1/speakers", headers=headers)
        r_speakers.raise_for_status()
        return {
            "models": r_models.json().get("models", []),
            "speakers": r_speakers.json(),
        }
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_indonesian(
    text: str,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize natural Bahasa Indonesia speech using `alkhrzmy/qwen3-tts-0.6b-indonesian`.
    Supports `emotion`, `intensity`, and inline `[emotion]` tags (e.g. `[sedih] Aku kecewa. [/] Normal.`).
    Saves audio to `output_path` (or TTS_OUTPUT_DIR) and returns file path + synthesis metadata.
    Optional `base_url` and `api_key` override the active connection for this call.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "model": "qwen3-indonesian",
            "speaker": "indonesian_speaker",
            "language": "id",
            "response_format": response_format,
            "speed": speed,
        }
        if emotion:
            payload["emotion"] = emotion
        if intensity:
            payload["intensity"] = intensity
        resp = client.post(
            "/v1/tts/custom-voice",
            headers=headers,
            json=payload,
        )
        return _save_audio_result(
            resp, output_path=output_path, prefix="tts_id", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_emotions(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """List all supported emotions/expressions (English + Bahasa Indonesia aliases) and intensities."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.get("/v1/emotions", headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_custom_voice(
    text: str,
    speaker: str = "Vivian",
    language: str = "Auto",
    instruct: Optional[str] = None,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize multilingual speech with style/emotion instructions using `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`.
    Built-in speakers: Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee.
    `emotion` accepts English or Indonesian names (happy/senang, sad/sedih, angry/marah, whisper/berbisik, ...)
    or blends like 'sad+hopeful'; use `tts_list_emotions` for the full list. Works for Indonesian text too.
    Optional `base_url` and `api_key` override the active connection for this call.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "model": "qwen3-custom-voice",
            "speaker": speaker,
            "language": language,
            "response_format": response_format,
            "speed": speed,
        }
        if instruct:
            payload["instruct"] = instruct
        if emotion:
            payload["emotion"] = emotion
        if intensity:
            payload["intensity"] = intensity
        resp = client.post("/v1/tts/custom-voice", headers=headers, json=payload)
        return _save_audio_result(
            resp, output_path=output_path, prefix="tts_custom", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_register_voice(
    name: str,
    ref_audio_path: str,
    ref_text: Optional[str] = None,
    language: str = "Auto",
    description: Optional[str] = None,
    auto_transcribe: Optional[bool] = None,
    x_vector_only_mode: Optional[bool] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Register a reusable cloned voice profile from a local 3-15s audio file (WAV/MP3/OGG/FLAC/M4A).
    If `ref_text` is omitted (and `x_vector_only_mode` is not True), the server automatically
    transcribes the reference audio with Whisper so ICL voice cloning is enabled automatically.
    Returns `voice_id` and the resolved `ref_text` which can be reused across `tts_voice_clone` calls.
    Optional `base_url` and `api_key` override the active connection for this call.
    """
    audio_file = Path(ref_audio_path).expanduser().resolve()
    if not audio_file.exists():
        raise FileNotFoundError(f"Reference audio file not found: {audio_file}")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        data: Dict[str, str] = {"name": name, "language": language}
        if ref_text:
            data["ref_text"] = ref_text
        if description:
            data["description"] = description
        if auto_transcribe is not None:
            data["auto_transcribe"] = "true" if auto_transcribe else "false"
        if x_vector_only_mode is not None:
            data["x_vector_only_mode"] = "true" if x_vector_only_mode else "false"
        with open(audio_file, "rb") as fh:
            resp = client.post(
                "/v1/voices",
                headers=headers,
                data=data,
                files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
            )
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_transcribe_voice(
    voice_id: str,
    language: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Transcribe (or re-transcribe) an already registered voice profile using Whisper on the server,
    updating its `ref_text` and enabling ICL mode (`x_vector_only_mode=false`).
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {}
        if language:
            payload["language"] = language
        resp = client.post(
            f"/v1/voices/{voice_id}/transcribe",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_voice_clone(
    text: str,
    voice_id: Optional[str] = None,
    ref_audio_path: Optional[str] = None,
    ref_text: Optional[str] = None,
    language: str = "Auto",
    auto_transcribe: Optional[bool] = None,
    x_vector_only_mode: Optional[bool] = None,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize speech using Voice Cloning with emotion/expression support.
    Supports `emotion`, `intensity`, and inline `[emotion]` tags in `text` (e.g. `[sedih] Aku kecewa. [tertawa] Haha! [/] Normal.`) across all languages.
    For emotional segments, renders expression via CustomVoice and applies the cloned voice's timbre using OpenVoice v2 ToneColorConverter (or `<name>_<emotion>` if registered).
    Provide EITHER `voice_id` (registered via `tts_register_voice`) OR `ref_audio_path` (one-shot local audio file).
    For one-shot cloning, if `ref_text` is omitted the server automatically transcribes `ref_audio_path` with Whisper for ICL mode.
    Optional `base_url` and `api_key` override the active connection for this call.
    """
    if bool(voice_id) == bool(ref_audio_path):
        raise ValueError("Provide exactly one of 'voice_id' or 'ref_audio_path'.")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        if voice_id:
            resp = client.post(
                "/v1/tts/voice-clone",
                headers=headers,
                json={
                    "text": text,
                    "voice_id": voice_id,
                    "language": language,
                    "response_format": response_format,
                    "speed": speed,
                    **({"emotion": emotion} if emotion else {}),
                    **({"intensity": intensity} if intensity else {}),
                },
            )
        else:
            assert ref_audio_path is not None
            audio_file = Path(ref_audio_path).expanduser().resolve()
            if not audio_file.exists():
                raise FileNotFoundError(f"Reference audio file not found: {audio_file}")
            form: Dict[str, str] = {
                "text": text,
                "language": language,
                "response_format": response_format,
                "speed": str(speed),
            }
            if ref_text:
                form["ref_text"] = ref_text
            if auto_transcribe is not None:
                form["auto_transcribe"] = "true" if auto_transcribe else "false"
            if x_vector_only_mode is not None:
                form["x_vector_only_mode"] = "true" if x_vector_only_mode else "false"
            if emotion:
                form["emotion"] = emotion
            if intensity:
                form["intensity"] = intensity
            with open(audio_file, "rb") as fh:
                resp = client.post(
                    "/v1/tts/voice-clone/upload",
                    headers=headers,
                    data=form,
                    files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
                )
        return _save_audio_result(
            resp, output_path=output_path, prefix="tts_clone", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_delete_voice(
    voice_id: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete a registered cloned voice profile by its `voice_id`."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.delete(f"/v1/voices/{voice_id}", headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Qwen3-TTS MCP Server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
