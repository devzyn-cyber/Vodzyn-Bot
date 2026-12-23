# Vodzyn-Bot
AI Discord Bot powered by Gemini

## Fitur Utama
- Chat AI santai dengan persona **Dev** dan long-term memory berbasis SQLite (`data/dev_memory.db`)
- **Vision Engine**: memahami gambar, OCR, screenshot error/aplikasi, dokumen visual, diagram/tabel, dan perbandingan hingga 4 gambar per permintaan
- **Reply-Aware**: memahami teks maupun gambar dari pesan yang di-reply
- **Memory Management**: anti-duplikasi semantik, pembaruan fakta lama, `!memory` bernomor, `!forget <nomor>`, dan `!forget all` dengan konfirmasi
- **Backup Security**: `!backup` dibatasi ke `OWNER_ID` (ID Discord numerik)
- **Auto Startup**: bot Discord berjalan otomatis dan hanya sekali saat `gunicorn` mengimpor `app:app`

## Environment Variables
- `DISCORD_TOKEN` (wajib): token bot Discord
- `GEMINI_KEY` (wajib): API key Google Gemini
- `CHANNEL_ID` (opsional): ID channel utama bot (default tetap sesuai konfigurasi lama)
- `OWNER_ID` (opsional, direkomendasikan): ID Discord numerik pemilik bot untuk akses `!backup`
- `PORT` (opsional): port server Flask (default `8080`)
- `DATA_DIR` (opsional): folder data SQLite (default `data`)
- `DB_PATH` (opsional): path database SQLite (default `data/dev_memory.db`)
- `BACKUP_DIR` (opsional): folder backup SQLite (default `data/backups`)
- `AUTO_START_BOT` (opsional): set `0` untuk menonaktifkan auto-start Discord saat pengujian/impor modul (default `1`)
- `CLOUDFLARE_ACCOUNT_ID` (opsional): Account ID Cloudflare untuk fitur `!gambar` / `!img` (Workers AI FLUX.1 schnell)
- `CLOUDFLARE_API_TOKEN` (opsional): API Token Cloudflare dengan izin Workers AI
- `CF_IMAGE_MODEL` (opsional): model gambar Cloudflare (default `@cf/black-forest-labs/flux-1-schnell`)
- `CF_IMAGE_STEPS` (opsional): jumlah step `1..8` (default `4`)
- `IMAGE_GEN_COOLDOWN` (opsional): jeda per user dalam detik (default `15`)
