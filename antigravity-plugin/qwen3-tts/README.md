# Antigravity Local Plugin: `qwen3-tts`

Bundel lengkap **MCP Server + Skill** untuk menghubungkan Antigravity lokal di laptop Anda ke server GPU Qwen3-TTS di Google Colab — **mendukung `BASE_URL` (ngrok gratis) & `API_KEY` dinamis langsung dari chat tanpa restart Antigravity**.

## Cara Pasang di Laptop Lokal (3 Langkah)

1. **Salin folder `qwen3-tts` ini** ke direktori plugin global Antigravity:
   - **macOS / Linux**: `~/.gemini/config/plugins/qwen3-tts/`
   - **Windows**: `%USERPROFILE%\.gemini\config\plugins\qwen3-tts\`

2. **Install dependensi ringan MCP** (tanpa PyTorch/GPU):
   ```bash
   pip install -r mcp_server/requirements.txt
   ```

3. **Atur path `server.py` di `mcp_config.json`**:
   - Ganti path di `args[0]` dengan path absolut ke `mcp_server/server.py` di laptop Anda.
   - Default `"command"` sudah menggunakan `"python"` *(jika di macOS/Linux hanya tersedia `python3`, ganti menjadi `"python3"` atau path penuh virtualenv Anda)*.
   - `TTS_BASE_URL` dan `TTS_API_KEY` boleh dibiarkan kosong `""` lalu dikirim dinamis lewat chat!
   - Reload/restart Antigravity sekali saja agar plugin terdeteksi.

## Cara Update `BASE_URL` & `API_KEY` Secara Dinamis Saat Colab Restart

Setiap kali Colab dinyalakan ulang dan mendapat URL ngrok baru dari **Cell 6** `tts-runtime.ipynb`, Anda **tidak perlu edit `mcp_config.json` atau restart Antigravity**. Cukup kirim di chat Antigravity lokal, misalnya:

- Pertama kali:
  > *"Set TTS ke `https://xxxx.ngrok-free.app` dengan API key `qtts_live_...`, lalu buatkan audio bahasa Indonesia: Halo semuanya!"*
- Saat Colab restart dan URL ngrok berubah (API key biasanya tetap sama di Google Drive):
  > *"Update base URL TTS ke `https://yyyy.ngrok-free.app`, lalu clone suara dari `C:/audio/suara_saya.wav`."*

Agent akan otomatis memanggil tool `tts_configure`, memverifikasi `/health`, dan menyimpan URL/key terbaru ke `~/.config/qwen3-tts-mcp/connection.json` (tetap diingat untuk sesi chat berikutnya sampai Anda menggantinya lagi).

> **Bonus (Google Drive Desktop)**: jika folder `qwen3-tts-mcp` tersinkronisasi lokal lewat Google Drive for Desktop, Anda juga bisa menambahkan `"TTS_CONNECTION_FILE": "/path/ke/Google Drive/My Drive/qwen3-tts-mcp/data/secrets/runtime_connection.json"` di `env` `mcp_config.json` agar URL terbaru otomatis terbaca tanpa perlu paste sama sekali.
