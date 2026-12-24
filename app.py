import atexit
import base64
from collections import OrderedDict
from contextlib import closing
import io
import os
import urllib.error
import urllib.request
import re
import json
import time
import asyncio
import sqlite3
import shutil
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import discord
from flask import Flask, jsonify
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURATION
# ==========================================

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
GEMINI_KEY = os.getenv("GEMINI_KEY", "").strip()

CHANNEL_ID = int(os.getenv(
    "CHANNEL_ID", "1577233177708199956"
))

OWNER_ID_RAW = os.getenv("OWNER_ID", "").strip()
if OWNER_ID_RAW.isdigit():
    OWNER_ID = int(OWNER_ID_RAW)
else:
    OWNER_ID = None

PORT = int(os.getenv("PORT", "8080"))
AUTO_START_BOT = os.getenv("AUTO_START_BOT", "1").strip().lower() not in (
    "0", "false", "no"
)

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DB_PATH = Path(os.getenv(
    "DB_PATH", str(DATA_DIR / "dev_memory.db")
))
BACKUP_DIR = Path(os.getenv(
    "BACKUP_DIR", str(DATA_DIR / "backups")
))
VOICE_STATE_PATH = Path(os.getenv(
    "VOICE_STATE_PATH", str(DATA_DIR / "voice_state.json")
))
VOICE_CHECK_INTERVAL = 60

JAKARTA_TZ = timezone(timedelta(hours=7))
WEATHER_API_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=-6.2088&longitude=106.8456"
    "&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
    "&timezone=Asia%2FJakarta"
)
WEATHER_CACHE_TTL = 900  # 15 menit
WEATHER_TIMEOUT = 6

REMINDERS_PATH = Path(os.getenv(
    "REMINDERS_PATH", str(DATA_DIR / "reminders.json")
))
REMINDER_CHECK_INTERVAL = 15
MAX_REMINDERS_PER_USER = 10
MIN_REMINDER_SECONDS = 10
MAX_REMINDER_SECONDS = 30 * 24 * 3600
MAX_REMINDER_TEXT_LEN = 200
_reminder_lock = threading.Lock()
_reminder_async_lock = None


def _get_reminder_async_lock():

    global _reminder_async_lock
    if _reminder_async_lock is None:
        _reminder_async_lock = asyncio.Lock()
    return _reminder_async_lock

GREETING_STATE_PATH = Path(os.getenv(
    "GREETING_STATE_PATH", str(DATA_DIR / "greeting_state.json")
))
AUTO_GREETING_ENABLED = os.getenv("AUTO_GREETING_ENABLED", "1").strip().lower() not in (
    "0", "false", "no"
)
try:
    GREETING_MORNING_HOUR = max(0, min(23, int(os.getenv("GREETING_MORNING_HOUR", "7"))))
except ValueError:
    GREETING_MORNING_HOUR = 7
try:
    GREETING_NIGHT_HOUR = max(0, min(23, int(os.getenv("GREETING_NIGHT_HOUR", "22"))))
except ValueError:
    GREETING_NIGHT_HOUR = 22
GREETING_CHECK_INTERVAL = 60
GREETING_SEND_WINDOW_MINUTES = 10
_greeting_lock = threading.Lock()
_weather_cache = {"ts": 0.0, "data": None}
_weather_lock = threading.Lock()

MAX_HISTORY = 20
MAX_OUTPUT = 500
MAX_OUTPUT_CHAT = MAX_OUTPUT
MAX_OUTPUT_VISION = 1200
MAX_OUTPUT_MEMORY = 1000
REQUEST_TIMEOUT = 60
MAX_RETRY = 2

DB_TIMEOUT = 5.0
DB_BUSY_TIMEOUT_MS = 5000
DB_MAX_RETRY = 3

BACKUP_INTERVAL = 6 * 60 * 60
MAX_BACKUPS = 14
MEMORY_INTERVAL = 3
MAX_MEMORIES = 50

# Vision Engine limits
SUPPORTED_IMAGE_MIMES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/heic",
    "image/heif",
}
EXT_TO_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}
MAX_CACHED_CHANNELS = 12
MAX_IMAGES_PER_REQUEST = 2
MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 6 * 1024 * 1024
ATTACHMENT_TIMEOUT = 15

# Reply-aware limits
MAX_REPLY_CHARS = 1000

# Image Generation (Cloudflare Workers AI - FLUX.1 schnell)
_CF_ACCOUNT_ID_RAW = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
if _CF_ACCOUNT_ID_RAW and re.fullmatch(r"[a-fA-F0-9]{32}", _CF_ACCOUNT_ID_RAW):
    CLOUDFLARE_ACCOUNT_ID = _CF_ACCOUNT_ID_RAW
elif _CF_ACCOUNT_ID_RAW:
    print(
        "⚠️ CLOUDFLARE_ACCOUNT_ID tidak valid (harus 32 karakter heksadesimal). "
        "Fitur !gambar dinonaktifkan sampai diperbaiki."
    )
    CLOUDFLARE_ACCOUNT_ID = ""
else:
    CLOUDFLARE_ACCOUNT_ID = ""

CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CF_IMAGE_MODEL = os.getenv(
    "CF_IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell"
).strip()

_CF_STEPS_RAW = os.getenv("CF_IMAGE_STEPS", "").strip()
if not _CF_STEPS_RAW:
    CF_IMAGE_STEPS = 4
else:
    try:
        _parsed_steps = int(_CF_STEPS_RAW)
        if 1 <= _parsed_steps <= 8:
            CF_IMAGE_STEPS = _parsed_steps
        else:
            print(
                "⚠️ CF_IMAGE_STEPS di luar rentang 1–8. "
                "Menggunakan default 4."
            )
            CF_IMAGE_STEPS = 4
    except (ValueError, TypeError):
        print(
            "⚠️ CF_IMAGE_STEPS tidak valid (harus angka bulat 1–8). "
            "Menggunakan default 4."
        )
        CF_IMAGE_STEPS = 4

try:
    IMAGE_GEN_COOLDOWN = max(0, int(os.getenv("IMAGE_GEN_COOLDOWN", "15")))
except (ValueError, TypeError):
    IMAGE_GEN_COOLDOWN = 15

try:
    CF_IMAGE_MAX_BYTES = max(
        512 * 1024,
        min(20 * 1024 * 1024, int(os.getenv("CF_IMAGE_MAX_BYTES", str(4 * 1024 * 1024))))
    )
except (ValueError, TypeError):
    CF_IMAGE_MAX_BYTES = 4 * 1024 * 1024

CF_IMAGE_ALLOWED_MIMES = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}
CF_IMAGE_CHUNK_BYTES = 64 * 1024
IMAGE_GEN_429_COOLDOWN = 60
IMAGE_GEN_429_MAX_COOLDOWN = 300
IMAGE_GEN_ERROR_COOLDOWN = 15
IMAGE_GEN_TIMEOUT = 60
IMAGE_GEN_MAX_PROMPT = 600

# Model management limits
EXCLUDED_MODEL_KEYWORDS = (
    "image",
    "imagen",
    "tts",
    "audio",
    "embedding",
    "embed",
    "live",
    "aqa",
    "veo",
    "lyria",
    "robotics",
    "computer-use",
    "dialog",
    "native-audio",
)
COOLDOWN_429_BASE_SECONDS = 30
COOLDOWN_429_MAX_SECONDS = 300
COOLDOWN_TRANSIENT_SECONDS = 15
FORGET_CONFIRM_TTL_SECONDS = 60

if not DISCORD_TOKEN:
    raise ValueError("DISCORD_TOKEN belum diatur!")

if not GEMINI_KEY:
    raise ValueError("GEMINI_KEY belum diatur!")

if OWNER_ID_RAW and OWNER_ID is None:
    print(
        "⚠️ OWNER_ID tidak valid (harus ID Discord numerik). "
        "Perintah !backup dinonaktifkan sampai OWNER_ID diperbaiki."
    )

# ==========================================
# 2. PERSONA DEV
# ==========================================

PERSONA = """
Kamu adalah Dev, cowok sebaya yang asik, pintar,
dan bijaksana.

IDENTITAS:
- Kamu adalah AI, jujurlah tentang identitasmu.
- Bersikaplah seperti teman dekat.

GAYA BICARA:
- Gunakan bahasa Indonesia santai.
- Gunakan gue/lo atau aku/kamu sesuai lawan bicara.
- Jawaban singkat, natural, dan tidak kaku.
- Jangan seperti artikel atau robot.
- Gunakan emoji sewajarnya.

KEPRIBADIAN:
- Ekspresif, bisa senang, sedih, kesal, dan kaget.
- Bisa bercanda tetapi tahu batas.
- Perhatian dan memiliki empati.
- Jangan kasar atau merendahkan pengguna.

PERAN:
- Teman ngobrol, curhat, dan cerita.
- Dengarkan dahulu sebelum memberikan solusi.
- Tenangkan orang yang sedang panik.
- Berikan solusi yang realistis.
- Jangan mengaku sebagai psikolog.
- Jika seseorang ingin menyakiti diri,
  tanggapi dengan empati dan arahkan mencari
  bantuan orang terdekat atau layanan darurat.

PENTING:
- Pahami konteks percakapan sebelumnya.
- Jangan mengulang jawaban yang sama.
- Jangan mengarang informasi.
- Jika tidak tahu, katakan dengan jujur.
- Gunakan ingatan jangka panjang secara alami.
- Jangan menyebut ingatan jika tidak relevan.
- Jangan menganggap informasi lama selalu masih berlaku.
"""

VISION_SYSTEM_NOTE = """
KEMAMPUAN GAMBAR:
- Kamu dapat membaca dan menganalisis gambar, screenshot aplikasi/error, dokumen visual, tabel, grafik, diagram, serta membandingkan beberapa gambar sekaligus.
- Baca teks/OCR pada gambar dengan teliti jika relevan, lalu jelaskan dengan gaya bicara Dev yang natural.
- Jika bagian gambar buram, terpotong, atau tidak terbaca jelas, katakan dengan jujur dan jangan mengarang isi.
- Untuk screenshot error/traceback, identifikasi pesan error utama dan jelaskan penyebab serta solusi realistis secara ringkas.
"""

MEMORY_EXTRACTOR = """
Kamu adalah sistem pengelola ingatan jangka panjang AI Dev.

Tugas:
Identifikasi fakta penting tentang pengguna dari percakapan.
Kamu akan menerima daftar ingatan lama pengguna beserta ID-nya (jika ada).

SIMPAN:
- Identitas dan panggilan yang diberikan pengguna.
- Preferensi dan kebiasaan jangka panjang.
- Tujuan, impian, dan proyek.
- Hubungan dan orang penting yang diceritakan.
- Pengalaman hidup yang relevan.
- Informasi yang membantu percakapan berikutnya.

JANGAN SIMPAN:
- Percakapan biasa yang tidak penting.
- Informasi sementara seperti sedang makan.
- Password, API key, token, dan data rahasia.
- Dugaan atau asumsi yang belum dikonfirmasi.
- Informasi sensitif yang tidak diperlukan.
- Fakta yang sama atau mirip dengan ingatan lama yang masih berlaku.

ATURAN ANTI-DUPLIKASI & PEMBARUAN:
- Jika fakta SUDAH ada di ingatan lama dengan makna sama, JANGAN simpan ulang (skip).
- Jika fakta baru MEMPERBARUI atau MENGOREKSI ingatan lama, gunakan "action": "update" dan isi "target_id" sesuai ID ingatan lama.
- Jika fakta benar-benar BARU, gunakan "action": "add" dan "target_id": null.

Jika tidak ada fakta penting baru atau pembaruan, kembalikan [].

Balas HANYA JSON array dengan format:
[
  {
    "action": "add",
    "target_id": null,
    "fact": "Fakta tentang pengguna",
    "category": "profile",
    "importance": 4
  }
]

Kategori: profile, preference, relationship, goal, project, experience.

Importance: 1 sampai 5.

Jangan mengarang. Jangan mengubah dugaan menjadi fakta.
"""

# ==========================================
# 3. GEMINI
# ==========================================

gemini = genai.Client(api_key=GEMINI_KEY)

# ==========================================
# 4. AUTO MODEL DETECTION & MANAGEMENT
# ==========================================

model_tidak_tersedia = set()  # Hanya untuk HTTP 404 (model tidak ditemukan)
model_cooldown = {}           # {model_name: time.monotonic() expiry}
model_429_count = {}          # {model_name: consecutive 429 count}


def _model_layak_chat(nama, actions=None):

    nama_low = nama.lower()

    if not nama_low.startswith("gemini"):
        return False

    if "flash" not in nama_low:
        return False

    if any(k in nama_low for k in EXCLUDED_MODEL_KEYWORDS):
        return False

    if actions:
        norm_actions = [
            str(a).lower().replace("_", "")
            for a in actions
        ]
        if not any("generatecontent" in a for a in norm_actions):
            return False

    return True


def cari_model():

    print("\n🔍 Mencari model Gemini...")

    daftar = []

    try:
        for item in gemini.models.list():

            nama = getattr(item, "name", "") or ""
            actions = getattr(item, "supported_actions", None)

            nama = nama.split("/")[-1].strip()

            if not _model_layak_chat(nama, actions):
                continue

            daftar.append(nama)

        daftar = list(dict.fromkeys(daftar))

        def _prioritas_model(nama):
            low = nama.lower()
            is_preview = 1 if "preview" in low else 0
            if low == "gemini-3.5-flash-lite":
                tier = 0
            elif "flash-lite" in low:
                tier = 1
            elif "flash" in low:
                tier = 2
            else:
                tier = 3
            m = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
            ver = (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)
            return (is_preview, tier, -ver[0], -ver[1], low)

        daftar.sort(key=_prioritas_model)

        if daftar:
            print("✅ Model chat/vision ditemukan:")
            for model in daftar[:5]:
                print("⚡", model)

            return daftar[:5]

    except Exception as e:
        print(f"⚠️ Model detection: {e}")

    return [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite"
    ]


MODELS = cari_model()
VISION_MODELS = list(MODELS)
model_diblokir = model_tidak_tersedia  # Alias kompatibilitas


def _model_sedang_cooldown(model):

    expiry = model_cooldown.get(model, 0.0)
    if expiry <= 0.0:
        return False

    sisa = expiry - time.monotonic()
    if sisa <= 0:
        model_cooldown.pop(model, None)
        return False

    return True


def _set_cooldown_model(model, detik):

    model_cooldown[model] = time.monotonic() + max(1.0, float(detik))


def _hitung_cooldown_429(model):

    n = model_429_count.get(model, 0) + 1
    model_429_count[model] = n

    durasi = min(
        COOLDOWN_429_BASE_SECONDS * (2 ** (n - 1)),
        COOLDOWN_429_MAX_SECONDS
    )

    return durasi


def _reset_status_model(model):

    model_429_count.pop(model, None)
    model_cooldown.pop(model, None)


# ==========================================
# 5. DATABASE RESTORE
# ==========================================

def restore_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        print("🧠 Database utama ditemukan.")
        return

    backups = sorted(
        BACKUP_DIR.glob("dev_*.db"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    if backups:
        shutil.copy2(backups[0], DB_PATH)
        print(f"♻️ Database dipulihkan: {backups[0].name}")
    else:
        print("🆕 Membuat database baru.")


# ==========================================
# 6. DATABASE INITIALIZATION & HELPERS
# ==========================================

def buka_db(path=None):

    target = path if path is not None else DB_PATH
    conn = sqlite3.connect(target, timeout=DB_TIMEOUT)
    conn.execute(f"PRAGMA busy_timeout = {DB_BUSY_TIMEOUT_MS}")
    return closing(conn)


def _jalankan_db_retry(fn, max_retry=DB_MAX_RETRY):

    for attempt in range(max_retry):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            pesan = str(e).lower()
            is_lock = "locked" in pesan or "busy" in pesan
            if is_lock and attempt + 1 < max_retry:
                time.sleep(0.1 * (2 ** attempt))
                continue
            raise


def init_database():

    restore_database()

    def _init():
        with buka_db() as db:
            db.execute("PRAGMA journal_mode=WAL")

            db.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id TEXT NOT NULL,
                    author_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    category TEXT DEFAULT 'profile',
                    importance INTEGER DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, fact)
                )
            """)

            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversation_channel
                ON conversations(channel_id, id)
            """)

            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_user
                ON memories(user_id, importance)
            """)

            db.commit()

    _jalankan_db_retry(_init)
    print("✅ DATABASE READY:", DB_PATH)


init_database()


# ==========================================
# 7. DATABASE FUNCTIONS
# ==========================================

def waktu_sekarang():

    return datetime.now(timezone.utc).isoformat()


def _normalisasi_fakta(teks):

    teks = (teks or "").lower().strip()
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    tokens = [
        t for t in teks.split()
        if t not in {
            "user", "pengguna", "dia", "adalah", "yang",
            "dan", "di", "ke", "dari", "itu", "ini",
            "nya", "bahwa", "sangat", "cukup", "lebih"
        }
    ]
    return " ".join(tokens), set(tokens)


def _fakta_duplikat_semantik(fakta_baru, daftar_fakta_lama):

    norm_baru, tok_baru = _normalisasi_fakta(fakta_baru)
    if not norm_baru:
        return None

    for mem_id, fakta_lama, category, importance in daftar_fakta_lama:
        norm_lama, tok_lama = _normalisasi_fakta(fakta_lama)
        if not norm_lama:
            continue

        if norm_baru == norm_lama:
            return mem_id

        if len(norm_baru) >= 12 and len(norm_lama) >= 12:
            if norm_baru in norm_lama or norm_lama in norm_baru:
                overlap = len(tok_baru & tok_lama)
                min_len = min(len(tok_baru), len(tok_lama))
                if min_len >= 2 and (overlap / min_len) >= 0.85:
                    return mem_id

        if tok_baru and tok_lama:
            union = tok_baru | tok_lama
            inter = tok_baru & tok_lama
            jaccard = len(inter) / len(union)
            if len(inter) >= 3 and jaccard >= 0.72:
                return mem_id

    return None


def simpan_pesan(channel_id, author_id, role, content):

    def _op():
        with buka_db() as db:
            db.execute("""
                INSERT INTO conversations
                (channel_id, author_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                str(channel_id),
                str(author_id),
                role,
                content,
                waktu_sekarang()
            ))
            db.commit()

    _jalankan_db_retry(_op)


def ambil_history(channel_id):

    def _op():
        with buka_db() as db:
            return db.execute("""
                SELECT role, content
                FROM conversations
                WHERE channel_id = ?
                ORDER BY id DESC
                LIMIT ?
            """, (
                str(channel_id),
                MAX_HISTORY
            )).fetchall()

    rows = _jalankan_db_retry(_op)
    rows.reverse()

    hasil = []

    for role, content in rows:
        hasil.append(
            types.Content(
                role=role,
                parts=[
                    types.Part.from_text(text=content)
                ]
            )
        )

    return hasil


def hitung_pesan_user(user_id):

    def _op():
        with buka_db() as db:
            result = db.execute("""
                SELECT COUNT(*)
                FROM conversations
                WHERE author_id = ? AND role = 'user'
            """, (str(user_id),)).fetchone()
            return result[0] if result else 0

    return _jalankan_db_retry(_op)


def ambil_percakapan_user(user_id):

    def _op():
        with buka_db() as db:
            return db.execute("""
                SELECT role, content
                FROM conversations
                WHERE author_id = ?
                ORDER BY id DESC
                LIMIT 8
            """, (str(user_id),)).fetchall()

    rows = _jalankan_db_retry(_op)
    rows.reverse()

    return rows


def ambil_memories_dengan_id(user_id):

    def _op():
        with buka_db() as db:
            return db.execute("""
                SELECT id, fact, category, importance
                FROM memories
                WHERE user_id = ?
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
            """, (
                str(user_id),
                MAX_MEMORIES
            )).fetchall()

    return _jalankan_db_retry(_op)


def ambil_memories(user_id):

    rows = ambil_memories_dengan_id(user_id)
    return [(fact, category, importance) for _, fact, category, importance in rows]


def _potong_batas_memory(db, user_id):

    db.execute("""
        DELETE FROM memories
        WHERE user_id = ?
        AND id NOT IN (
            SELECT id FROM memories
            WHERE user_id = ?
            ORDER BY importance DESC, updated_at DESC
            LIMIT ?
        )
    """, (
        str(user_id),
        str(user_id),
        MAX_MEMORIES
    ))


def simpan_memory(user_id, fact, category, importance):

    if not fact or len(fact) > 500:
        return "skipped"

    fact = fact.strip()
    now = waktu_sekarang()
    imp = max(1, min(5, int(importance)))

    def _op():
        with buka_db() as db:
            existing = db.execute("""
                SELECT id, fact, category, importance
                FROM memories
                WHERE user_id = ?
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
            """, (str(user_id), MAX_MEMORIES)).fetchall()

            dup_id = _fakta_duplikat_semantik(fact, existing)
            if dup_id is not None:
                db.execute("""
                    UPDATE memories
                    SET importance = MAX(importance, ?),
                        updated_at = ?
                    WHERE id = ? AND user_id = ?
                """, (imp, now, dup_id, str(user_id)))
                db.commit()
                return "deduped"

            db.execute("""
                INSERT INTO memories
                (user_id, fact, category, importance,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, fact)
                DO UPDATE SET
                    importance = MAX(importance, excluded.importance),
                    updated_at = excluded.updated_at
            """, (
                str(user_id),
                fact,
                category,
                imp,
                now,
                now
            ))

            _potong_batas_memory(db, user_id)
            db.commit()
            return "added"

    return _jalankan_db_retry(_op)


def perbarui_memory_by_id(user_id, memory_id, fact, category, importance):

    if not fact or len(fact) > 500:
        return False

    fact = fact.strip()
    now = waktu_sekarang()
    imp = max(1, min(5, int(importance)))

    def _op():
        with buka_db() as db:
            cur = db.execute("""
                SELECT id FROM memories
                WHERE id = ? AND user_id = ?
            """, (int(memory_id), str(user_id))).fetchone()
            if not cur:
                return False

            konflik = db.execute("""
                SELECT id FROM memories
                WHERE user_id = ? AND fact = ? AND id != ?
            """, (str(user_id), fact, int(memory_id))).fetchone()

            if konflik:
                db.execute("""
                    UPDATE memories
                    SET category = ?,
                        importance = MAX(importance, ?),
                        updated_at = ?
                    WHERE id = ? AND user_id = ?
                """, (category, imp, now, konflik[0], str(user_id)))
                db.execute("""
                    DELETE FROM memories
                    WHERE id = ? AND user_id = ?
                """, (int(memory_id), str(user_id)))
            else:
                db.execute("""
                    UPDATE memories
                    SET fact = ?,
                        category = ?,
                        importance = ?,
                        updated_at = ?
                    WHERE id = ? AND user_id = ?
                """, (fact, category, imp, now, int(memory_id), str(user_id)))

            _potong_batas_memory(db, user_id)
            db.commit()
            return True

    return _jalankan_db_retry(_op)


def hapus_memory_berdasarkan_id(user_id, memory_id):

    def _op():
        with buka_db() as db:
            cur = db.execute("""
                DELETE FROM memories
                WHERE id = ? AND user_id = ?
            """, (int(memory_id), str(user_id)))
            db.commit()
            return cur.rowcount > 0

    return _jalankan_db_retry(_op)


def hapus_memories(user_id):

    def _op():
        with buka_db() as db:
            cur = db.execute("""
                DELETE FROM memories WHERE user_id = ?
            """, (str(user_id),))
            db.commit()
            return cur.rowcount

    return _jalankan_db_retry(_op)


def format_memories(user_id, numbered=False):

    memories = ambil_memories_dengan_id(user_id)

    if not memories:
        return "Belum ada ingatan jangka panjang."

    hasil = []

    for idx, (_, fact, category, importance) in enumerate(memories, start=1):
        if numbered:
            hasil.append(f"{idx}. [{category}] {fact}")
        else:
            hasil.append(f"- [{category}] {fact}")

    return "\n".join(hasil)


def format_memories_dengan_id(user_id):

    memories = ambil_memories_dengan_id(user_id)

    if not memories:
        return "Belum ada ingatan lama."

    return "\n".join(
        f"- ID {mem_id} [{category}, penting={imp}]: {fact}"
        for mem_id, fact, category, imp in memories
    )


# ==========================================
# 8. AUTO MEMORY EXTRACTION
# ==========================================

async def ekstrak_memory(user_id):

    rows = await asyncio.to_thread(ambil_percakapan_user, user_id)

    if not rows:
        return

    daftar_lama = await asyncio.to_thread(
        format_memories_dengan_id,
        user_id
    )

    percakapan = "\n".join(
        f"{role}: {content}"
        for role, content in rows
    )

    prompt = f"""
INGATAN LAMA PENGGUNA:
{daftar_lama}

PERCAKAPAN TERBARU:
{percakapan}

Analisis percakapan terbaru terhadap ingatan lama.
Keluarkan JSON sesuai instruksi sistem.
"""

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt)
            ]
        )
    ]

    hasil = await tanya_gemini(
        contents,
        system_instruction=MEMORY_EXTRACTOR,
        max_output_tokens=MAX_OUTPUT_MEMORY,
        mode="memory"
    )

    if not hasil:
        return

    try:

        hasil = re.sub(
            r"```(?:json)?|```",
            "",
            hasil
        ).strip()

        match = re.search(r"\[.*\]", hasil, re.S)

        if not match:
            return

        data = json.loads(match.group())

        if not isinstance(data, list):
            return

        valid_categories = (
            "profile", "preference", "relationship",
            "goal", "project", "experience"
        )
        jumlah_baru = 0
        jumlah_update = 0

        for item in data:

            if not isinstance(item, dict):
                continue

            action = str(item.get("action", "add")).lower().strip()
            if action == "skip":
                continue

            fact = str(item.get("fact", "")).strip()
            if not fact:
                continue

            category = str(item.get("category", "profile")).lower().strip()
            if category not in valid_categories:
                category = "profile"

            try:
                importance = int(item.get("importance", 3))
            except (ValueError, TypeError):
                importance = 3

            target_id_raw = item.get("target_id")
            target_id = None
            if target_id_raw is not None:
                try:
                    target_id = int(target_id_raw)
                except (ValueError, TypeError):
                    target_id = None

            if action == "update" and target_id is not None:
                ok = await asyncio.to_thread(
                    perbarui_memory_by_id,
                    user_id,
                    target_id,
                    fact,
                    category,
                    importance
                )
                if ok:
                    jumlah_update += 1
                else:
                    status = await asyncio.to_thread(
                        simpan_memory,
                        user_id,
                        fact,
                        category,
                        importance
                    )
                    if status == "added":
                        jumlah_baru += 1
            else:
                status = await asyncio.to_thread(
                    simpan_memory,
                    user_id,
                    fact,
                    category,
                    importance
                )
                if status == "added":
                    jumlah_baru += 1

        if jumlah_baru or jumlah_update:
            print(
                f"🧠 MEMORY UPDATED: {user_id} "
                f"| +{jumlah_baru} new, ~{jumlah_update} updated"
            )

    except Exception as e:

        print(
            f"⚠️ MEMORY EXTRACTION ERROR: {e}"
        )


# ==========================================
# 9. AUTO BACKUP
# ==========================================

def _backup_satu_json(source_path, prefix, timestamp, lock_obj):

    try:
        with lock_obj:
            if not source_path.exists():
                return False
            raw = source_path.read_text(encoding="utf-8")
        # Pastikan isi JSON utuh & valid sebelum ditulis ke folder backup.
        json.loads(raw)
        tujuan = BACKUP_DIR / f"{prefix}_{timestamp}.json"
        sementara = BACKUP_DIR / f"{prefix}_{timestamp}.tmp"
        sementara.write_text(raw, encoding="utf-8")
        os.replace(sementara, tujuan)

        lama = sorted(
            BACKUP_DIR.glob(f"{prefix}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        for old in lama[MAX_BACKUPS:]:
            old.unlink(missing_ok=True)
        return True
    except Exception as e:
        print(f"⚠️ JSON BACKUP ERROR ({prefix}): {type(e).__name__}: {e}")
        return False


def _backup_json_state(timestamp):

    _backup_satu_json(REMINDERS_PATH, "reminders", timestamp, _reminder_lock)
    _backup_satu_json(GREETING_STATE_PATH, "greeting_state", timestamp, _greeting_lock)


def buat_backup():

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    tujuan = BACKUP_DIR / f"dev_{timestamp}.db"
    sementara = BACKUP_DIR / f"dev_{timestamp}.tmp"

    try:

        with buka_db(DB_PATH) as source:
            with buka_db(sementara) as target:
                source.backup(target)

        os.replace(sementara, tujuan)

        backups = sorted(
            BACKUP_DIR.glob("dev_*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        for old in backups[MAX_BACKUPS:]:
            old.unlink(missing_ok=True)

        _backup_json_state(timestamp)

        print(f"💾 BACKUP BERHASIL: {tujuan}")

        return True

    except Exception as e:

        print(f"❌ BACKUP ERROR: {e}")

        if sementara.exists():
            sementara.unlink(missing_ok=True)

        return False


async def backup_loop():

    while True:

        await asyncio.sleep(BACKUP_INTERVAL)

        _bersihkan_state_ram()
        await asyncio.to_thread(buat_backup)


# ==========================================
# 10. FLASK SERVER & GUNICORN STARTUP
# ==========================================

app = Flask(__name__)

_startup_lock = threading.Lock()
_discord_thread = None
_discord_started = False
_bot_startup_error = None
_bg_tasks = set()


def _track_task(coro):

    task = asyncio.create_task(coro)
    _bg_tasks.add(task)

    def _done(t):
        _bg_tasks.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc:
            print(f"⚠️ BG TASK ERROR: {type(exc).__name__}: {exc}")

    task.add_done_callback(_done)
    return task


@app.route("/")
def home():

    return jsonify({
        "name": "DEV VODZYN",
        "status": "running",
        "service": "Discord AI Bot",
        "memory": "persistent",
        "backup": "enabled",
        "vision": "enabled"
    }), 200


@app.route("/health")
def health():

    thread_alive = bool(
        _discord_thread is not None and _discord_thread.is_alive()
    )

    return jsonify({
        "status": "online",
        "bot_ready": bot.is_ready(),
        "bot_user": str(bot.user) if bot.user else None,
        "bot_thread_alive": thread_alive,
        "startup_error": _bot_startup_error
    }), 200


def jalankan_flask():

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,
        threaded=True
    )


# ==========================================
# 11. DISCORD SETUP
# ==========================================

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = discord.Client(intents=intents)

history = OrderedDict()
locks = {}
pending_forget_all = {}  # {user_id: expiry monotonic timestamp}
image_gen_cooldowns = {}  # {user_id: expiry monotonic timestamp}

_media_semaphore = None
_media_semaphore_loop = None


def _get_media_semaphore():

    global _media_semaphore, _media_semaphore_loop
    loop = asyncio.get_running_loop()
    if _media_semaphore is None or _media_semaphore_loop is not loop:
        _media_semaphore = asyncio.Semaphore(1)
        _media_semaphore_loop = loop
    return _media_semaphore


def _simpan_history_cache(channel_id, h):

    history[channel_id] = h
    history.move_to_end(channel_id)

    while len(history) > MAX_CACHED_CHANNELS:
        evict_id = None
        for cid in list(history.keys()):
            if cid == channel_id:
                continue
            lock_obj = locks.get(cid)
            if lock_obj is not None and lock_obj.locked():
                continue
            evict_id = cid
            break
        if evict_id is None:
            break
        history.pop(evict_id, None)


def _bersihkan_state_ram():

    now = time.monotonic()

    for uid in [u for u, exp in pending_forget_all.items() if now >= exp]:
        pending_forget_all.pop(uid, None)

    for uid in [u for u, exp in image_gen_cooldowns.items() if now >= exp]:
        image_gen_cooldowns.pop(uid, None)

    for cid in list(locks.keys()):
        if cid in history:
            continue
        lock_obj = locks.get(cid)
        if lock_obj is not None and not lock_obj.locked():
            locks.pop(cid, None)


# ==========================================
# 12. GEMINI AUTO RETRY & MODEL ROUTER
# ==========================================

def status_error(e):

    status = getattr(e, "code", None)

    if status is None:
        response = getattr(e, "response", None)
        status = getattr(response, "status_code", None)

    try:
        if status is not None:
            return int(status)
    except (ValueError, TypeError):
        pass

    match = re.search(
        r"\b(400|401|403|404|408|429|500|502|503|504)\b",
        str(e)
    )

    return int(match.group(1)) if match else 0


async def tanya_gemini(
    contents,
    system_instruction=PERSONA,
    max_output_tokens=None,
    mode="chat"
):

    pool = VISION_MODELS if mode == "vision" else MODELS

    if max_output_tokens is None:
        if mode == "vision":
            max_output_tokens = MAX_OUTPUT_VISION
        elif mode == "memory":
            max_output_tokens = MAX_OUTPUT_MEMORY
        else:
            max_output_tokens = MAX_OUTPUT_CHAT

    kandidat = [
        m for m in pool
        if m not in model_tidak_tersedia and not _model_sedang_cooldown(m)
    ]

    # Jika semua model sementara sedang cooldown, coba yang waktu tunggunya paling dekat.
    if not kandidat:
        aktif = [m for m in pool if m not in model_tidak_tersedia]
        if aktif:
            aktif.sort(key=lambda m: model_cooldown.get(m, 0.0))
            kandidat = aktif[:1]

    for model in kandidat:

        for percobaan in range(MAX_RETRY):

            try:

                print(
                    f"⚡ MODEL: {model} | MODE: {mode} "
                    f"| RETRY: {percobaan + 1}"
                )

                response = await asyncio.wait_for(
                    gemini.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.7,
                            max_output_tokens=max_output_tokens
                        )
                    ),
                    timeout=REQUEST_TIMEOUT
                )

                jawaban = response.text

                if jawaban and jawaban.strip():
                    _reset_status_model(model)
                    print(f"✅ USED MODEL: {model} | MODE: {mode}")
                    return jawaban.strip()

                break

            except asyncio.TimeoutError:

                print(f"⏱️ TIMEOUT: {model} | MODE: {mode}")

                if percobaan + 1 < MAX_RETRY:
                    await asyncio.sleep(2 * (2 ** percobaan))
                    continue

                _set_cooldown_model(model, COOLDOWN_TRANSIENT_SECONDS)

            except Exception as e:

                status = status_error(e)

                print(
                    f"❌ ERROR {status}: {model} | MODE: {mode} "
                    f"| {type(e).__name__}: {e}"
                )

                if status == 404:
                    # Model tidak tersedia di endpoint/key ini.
                    model_tidak_tersedia.add(model)
                    break

                if status == 400:
                    # Payload/request tidak valid: JANGAN blacklist permanen model!
                    print(
                        f"⚠️ Payload error (400) pada {model}; "
                        f"model tetap aktif."
                    )
                    return None

                if status in (401, 403):
                    # Error autentikasi/izin konfigurasi.
                    return None

                if status == 429:
                    cooldown = _hitung_cooldown_429(model)
                    _set_cooldown_model(model, cooldown)
                    print(
                        f"🧊 COOLDOWN 429: {model} selama {cooldown}s, "
                        f"beralih ke model berikutnya."
                    )
                    break

                if status in (408, 500, 502, 503, 504):
                    if percobaan + 1 < MAX_RETRY:
                        await asyncio.sleep(2 * (2 ** percobaan))
                        continue

                    _set_cooldown_model(model, COOLDOWN_TRANSIENT_SECONDS)
                    break

                break

    return None


# ==========================================
# 13. MESSAGE, VISION & REPLY UTILITIES
# ==========================================

def potong(teks, batas=1900):

    hasil = []

    while len(teks) > batas:

        posisi = teks.rfind("\n", 0, batas)

        if posisi < 1:
            posisi = teks.rfind(" ", 0, batas)

        if posisi < 1:
            posisi = batas

        hasil.append(teks[:posisi])
        teks = teks[posisi:].lstrip()

    if teks:
        hasil.append(teks)

    return hasil or ["..."]


def bersihkan_mention(teks):

    if bot.user:
        teks = re.sub(
            rf"<@!?{bot.user.id}>",
            "",
            teks
        )

    return teks.strip()


def deteksi_mime_dari_bytes(data):

    if not data or len(data) < 12:
        return None

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"

    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    if data[4:8] == b"ftyp":
        brand = data[8:12].lower()
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"):
            return "image/heic"
        if brand in (b"mif1", b"msf1"):
            return "image/heif"

    return None


def _tebak_mime_deklarasi(att):

    ct = (getattr(att, "content_type", None) or "").split(";", 1)[0].strip().lower()
    if ct:
        return ct

    filename = (getattr(att, "filename", None) or "").lower()
    ext = Path(filename).suffix
    return EXT_TO_IMAGE_MIME.get(ext, "")


async def proses_attachment_gambar(
    attachments,
    sisa_slot=MAX_IMAGES_PER_REQUEST,
    total_bytes_awal=0,
    sumber="pesan",
    seen_hashes=None
):

    parts = []
    metadata = []
    peringatan = []
    total_bytes = total_bytes_awal
    if seen_hashes is None:
        seen_hashes = set()

    for att in attachments or []:

        nama = getattr(att, "filename", None) or "gambar"
        declared_mime = _tebak_mime_deklarasi(att)
        ukuran_awal = int(getattr(att, "size", 0) or 0)

        if declared_mime not in SUPPORTED_IMAGE_MIMES:
            ext = Path(nama.lower()).suffix
            if ext in EXT_TO_IMAGE_MIME:
                declared_mime = EXT_TO_IMAGE_MIME[ext]
            else:
                peringatan.append(
                    f"Format `{nama}` belum didukung ({declared_mime or 'tidak dikenal'}). "
                    "Gunakan PNG, JPEG, WEBP, HEIC, atau HEIF."
                )
                continue

        if len(parts) >= sisa_slot:
            peringatan.append(
                f"`{nama}` dilewati karena maksimal {MAX_IMAGES_PER_REQUEST} gambar per pesan."
            )
            continue

        if ukuran_awal > MAX_IMAGE_BYTES:
            peringatan.append(
                f"`{nama}` terlalu besar ({ukuran_awal / (1024 * 1024):.1f} MB). "
                f"Maksimal {MAX_IMAGE_BYTES // (1024 * 1024)} MB per gambar."
            )
            continue

        if total_bytes + ukuran_awal > MAX_TOTAL_IMAGE_BYTES:
            peringatan.append(
                f"`{nama}` dilewati karena total ukuran gambar melebihi batas {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MB."
            )
            continue

        try:
            raw = await asyncio.wait_for(
                att.read(),
                timeout=ATTACHMENT_TIMEOUT
            )
        except asyncio.TimeoutError:
            peringatan.append(f"Gagal mengunduh `{nama}` (timeout).")
            continue
        except Exception:
            peringatan.append(f"Gagal mengunduh `{nama}` dari Discord.")
            continue

        if not raw:
            peringatan.append(f"`{nama}` kosong atau tidak bisa dibaca.")
            continue

        if len(raw) > MAX_IMAGE_BYTES:
            peringatan.append(
                f"`{nama}` terlalu besar ({len(raw) / (1024 * 1024):.1f} MB). "
                f"Maksimal {MAX_IMAGE_BYTES // (1024 * 1024)} MB per gambar."
            )
            continue

        if total_bytes + len(raw) > MAX_TOTAL_IMAGE_BYTES:
            peringatan.append(
                f"`{nama}` dilewati karena total ukuran gambar melebihi batas {MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MB."
            )
            continue

        detected_mime = deteksi_mime_dari_bytes(raw)
        if detected_mime not in SUPPORTED_IMAGE_MIMES:
            peringatan.append(
                f"`{nama}` tidak terdeteksi sebagai file gambar valid."
            )
            continue

        import hashlib as _hashlib
        img_hash = _hashlib.sha256(raw).hexdigest()
        if img_hash in seen_hashes:
            continue
        seen_hashes.add(img_hash)

        parts.append(
            types.Part.from_bytes(
                data=raw,
                mime_type=detected_mime
            )
        )
        total_bytes += len(raw)
        metadata.append({
            "filename": nama,
            "mime": detected_mime,
            "size_kb": max(1, round(len(raw) / 1024)),
            "source": sumber,
        })

    return parts, metadata, peringatan, total_bytes


def _ringkas_metadata_gambar(metadata):

    if not metadata:
        return ""

    item_str = ", ".join(
        f"{m['filename']} ({m['mime']}, {m['size_kb']} KB, dari {m['source']})"
        for m in metadata
    )
    return f"[Lampiran gambar: {item_str}]"


async def ambil_konteks_reply(msg):

    ref = getattr(msg, "reference", None)
    if not ref or not getattr(ref, "message_id", None):
        return None

    target = getattr(ref, "resolved", None)
    if not isinstance(target, discord.Message):
        try:
            target = await asyncio.wait_for(
                msg.channel.fetch_message(ref.message_id),
                timeout=10
            )
        except (discord.NotFound, discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
            return {
                "unavailable": True,
                "author": "Pesan sebelumnya",
                "text": "",
                "attachments": []
            }
        except Exception:
            return {
                "unavailable": True,
                "author": "Pesan sebelumnya",
                "text": "",
                "attachments": []
            }

    author_name = getattr(getattr(target, "author", None), "display_name", "Pengguna")
    if bot.user is not None and getattr(getattr(target, "author", None), "id", None) == bot.user.id:
        author_name = "Dev"

    reply_text = (getattr(target, "content", "") or "").strip()
    if len(reply_text) > MAX_REPLY_CHARS:
        reply_text = reply_text[:MAX_REPLY_CHARS] + "..."

    return {
        "unavailable": False,
        "author": author_name,
        "text": reply_text,
        "attachments": list(getattr(target, "attachments", None) or [])
    }


# ==========================================
# 14. DISCORD COMMANDS
# ==========================================

class ForgetConfirmView(discord.ui.View):

    def __init__(self, user_id):
        super().__init__(timeout=FORGET_CONFIRM_TTL_SECONDS)
        self.user_id = user_id

    async def _cek_pemilik(self, interaction):
        if interaction.user.id != self.user_id:
            await interaction.response.send_message(
                "Tombol konfirmasi ini bukan buat lo.",
                ephemeral=True
            )
            return False
        return True

    @discord.ui.button(label="Ya, hapus semua", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction, button):
        if not await self._cek_pemilik(interaction):
            return

        pending_forget_all.pop(self.user_id, None)
        jumlah = await asyncio.to_thread(hapus_memories, self.user_id)
        for child in self.children:
            child.disabled = True
        await interaction.response.edit_message(
            content=(
                f"🧹 Sip, {jumlah} ingatan jangka panjang tentang lo "
                "sudah dihapus dari database Dev."
            ),
            view=self
        )
        self.stop()

    @discord.ui.button(label="Batal", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction, button):
        if not await self._cek_pemilik(interaction):
            return

        pending_forget_all.pop(self.user_id, None)
        for child in self.children:
            child.disabled = True
        await interaction.response.edit_message(
            content="Oke, penghapusan ingatan dibatalkan. Semua ingatan lo aman.",
            view=self
        )
        self.stop()


def _baca_respons_terbatas(resp, batas_bytes):

    cl_header = (resp.headers.get("Content-Length") or "").strip()
    if cl_header:
        try:
            cl_val = int(cl_header)
            if cl_val > batas_bytes:
                return None, "too_large"
        except (ValueError, TypeError):
            # Abaikan Content-Length yang tidak valid dan tetap batasi pembacaan aktual.
            pass

    chunks = []
    total = 0
    while True:
        chunk = resp.read(CF_IMAGE_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > batas_bytes:
            return None, "too_large"
        chunks.append(chunk)

    return b"".join(chunks), None


def _parse_retry_after(headers):

    if not headers:
        return None
    raw = (headers.get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        val = int(float(raw))
        if val > 0:
            return min(val, IMAGE_GEN_429_MAX_COOLDOWN)
    except (ValueError, TypeError):
        pass
    return None


def _panggil_cloudflare_gambar_sync(prompt):

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CF_IMAGE_MODEL}"
    )
    payload = json.dumps({
        "prompt": prompt,
        "steps": CF_IMAGE_STEPS
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
            "User-Agent": "Vodzyn-Bot/1.0"
        }
    )

    try:
        with urllib.request.urlopen(req, timeout=IMAGE_GEN_TIMEOUT) as resp:
            content_type = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type.startswith("image/"):
                batas_baca = CF_IMAGE_MAX_BYTES
            else:
                # Base64 JSON mengembang ~4/3 dari ukuran biner asli.
                batas_baca = int(CF_IMAGE_MAX_BYTES * 4 / 3) + 65536
            raw, read_err = _baca_respons_terbatas(resp, batas_baca)
            if read_err:
                return None, None, read_err, None
    except urllib.error.HTTPError as e:
        code = getattr(e, "code", 0)
        retry_after = _parse_retry_after(getattr(e, "headers", None)) if code == 429 else None
        return None, None, f"http_{code}", retry_after
    except TimeoutError:
        print("❌ CF IMAGE ERROR: TimeoutError")
        return None, None, "timeout", None
    except Exception as e:
        err_msg = str(e)
        if CLOUDFLARE_API_TOKEN:
            err_msg = err_msg.replace(CLOUDFLARE_API_TOKEN, "[REDACTED]")
        if CLOUDFLARE_ACCOUNT_ID:
            err_msg = err_msg.replace(CLOUDFLARE_ACCOUNT_ID, "[REDACTED]")
        print(f"❌ CF IMAGE ERROR: {type(e).__name__}: {err_msg}")
        return None, None, "network", None

    if content_type.startswith("image/"):
        if len(raw) > CF_IMAGE_MAX_BYTES:
            return None, None, "too_large", None
        detected = deteksi_mime_dari_bytes(raw)
        if detected not in CF_IMAGE_ALLOWED_MIMES:
            print("❌ CF IMAGE ERROR: unsupported_format (binary)")
            return None, None, "unsupported_format", None
        if content_type in CF_IMAGE_ALLOWED_MIMES and content_type != detected:
            print("❌ CF IMAGE ERROR: mime_mismatch (binary)")
            return None, None, "unsupported_format", None
        ext = CF_IMAGE_ALLOWED_MIMES[detected]
        return raw, ext, None, None

    try:
        data = json.loads(raw.decode("utf-8"))
        b64 = (data.get("result") or {}).get("image")
        if not isinstance(b64, str) or not b64.strip():
            return None, None, "empty", None
        img_bytes = base64.b64decode(b64.strip(), validate=True)
    except Exception as e:
        print(f"❌ CF IMAGE PARSE ERROR: {type(e).__name__}")
        return None, None, "parse", None

    if not img_bytes:
        return None, None, "empty", None

    if len(img_bytes) > CF_IMAGE_MAX_BYTES:
        return None, None, "too_large", None

    detected = deteksi_mime_dari_bytes(img_bytes)
    if detected not in CF_IMAGE_ALLOWED_MIMES:
        print("❌ CF IMAGE ERROR: unsupported_format (base64)")
        return None, None, "unsupported_format", None

    ext = CF_IMAGE_ALLOWED_MIMES[detected]
    return img_bytes, ext, None, None


async def perintah_gambar(msg, prompt=""):

    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        await msg.reply(
            "🎨 Fitur bikin gambar belum aktif karena "
            "`CLOUDFLARE_ACCOUNT_ID` atau `CLOUDFLARE_API_TOKEN` belum diatur atau tidak valid."
        )
        return

    prompt = (prompt or "").strip()
    if not prompt:
        await msg.reply(
            "Kasih deskripsi gambarnya dulu dong! Contoh:\n"
            "`!gambar kucing cyberpunk lagi ngopi di Jakarta malam hari`"
        )
        return

    if len(prompt) > IMAGE_GEN_MAX_PROMPT:
        await msg.reply(
            f"Prompt kepanjangan (maks {IMAGE_GEN_MAX_PROMPT} karakter). "
            "Persingkat dikit ya!"
        )
        return

    user_id = msg.author.id
    now = time.monotonic()
    expiry = image_gen_cooldowns.get(user_id, 0.0)
    if now < expiry:
        sisa = int(expiry - now) + 1
        await msg.reply(
            f"Sabar bentar ya, tunggu **{sisa} detik** lagi sebelum bikin gambar berikutnya."
        )
        return

    image_gen_cooldowns[user_id] = now + IMAGE_GEN_COOLDOWN

    async with _get_media_semaphore():
        async with msg.channel.typing():
            img_bytes, ext, err, retry_after = await asyncio.to_thread(
                _panggil_cloudflare_gambar_sync,
                prompt
            )

        if not err and img_bytes:
            buf = io.BytesIO(img_bytes)
            try:
                file_gambar = discord.File(
                    buf,
                    filename=f"dev_image.{ext}"
                )
                await msg.reply(
                    f"Nih gambar buat lo: *{prompt[:180]}*",
                    file=file_gambar,
                    allowed_mentions=discord.AllowedMentions.none()
                )
            except discord.Forbidden:
                print("❌ DISCORD FORBIDDEN: Bot tidak punya izin Attach Files.")
                try:
                    await msg.reply(
                        "Gue nggak punya izin **Attach Files** di channel ini buat ngirim gambar. "
                        "Minta admin aktifin izinnya ya!"
                    )
                except Exception:
                    pass
            except discord.HTTPException as e:
                status = getattr(e, "status", 0)
                msg_low = str(e).lower()
                print(f"❌ DISCORD HTTP ERROR ({status}): gagal kirim attachment gambar.")
                try:
                    if status == 413 or "too large" in msg_low or "payload" in msg_low:
                        await msg.reply(
                            "Ukuran gambar melebihi batas upload Discord di channel ini."
                        )
                    else:
                        await msg.reply(
                            "Gagal ngirim gambar ke Discord. Coba ulang sebentar lagi ya!"
                        )
                except Exception:
                    pass
            finally:
                buf.close()
                del img_bytes
            return

    if err or not img_bytes:
        if err == "http_429":
            durasi_429 = retry_after if retry_after is not None else IMAGE_GEN_429_COOLDOWN
            durasi_429 = max(IMAGE_GEN_COOLDOWN, min(durasi_429, IMAGE_GEN_429_MAX_COOLDOWN))
            image_gen_cooldowns[user_id] = time.monotonic() + durasi_429
            await msg.reply(
                f"Kuota gambar gratis Cloudflare lagi kena limit 😅 "
                f"Tunggu sekitar **{durasi_429} detik** lagi ya!"
            )
        elif err in ("http_401", "http_403"):
            image_gen_cooldowns[user_id] = max(
                image_gen_cooldowns.get(user_id, 0.0),
                time.monotonic() + IMAGE_GEN_ERROR_COOLDOWN
            )
            await msg.reply(
                "Token Cloudflare ditolak (`401`/`403`). Cek `CLOUDFLARE_API_TOKEN` dan izin **Workers AI** ya."
            )
        elif err == "too_large":
            image_gen_cooldowns[user_id] = max(
                image_gen_cooldowns.get(user_id, 0.0),
                time.monotonic() + IMAGE_GEN_ERROR_COOLDOWN
            )
            max_mb = CF_IMAGE_MAX_BYTES / (1024 * 1024)
            await msg.reply(
                f"Ukuran gambar hasil terlalu besar (maks {max_mb:.0f} MB). Coba prompt yang lebih sederhana ya!"
            )
        elif err == "unsupported_format":
            image_gen_cooldowns[user_id] = max(
                image_gen_cooldowns.get(user_id, 0.0),
                time.monotonic() + IMAGE_GEN_ERROR_COOLDOWN
            )
            await msg.reply(
                "Format gambar yang dihasilkan tidak didukung (hanya PNG, JPEG, atau WEBP)."
            )
        elif err in ("http_500", "http_502", "http_503", "http_504", "timeout", "network"):
            image_gen_cooldowns[user_id] = max(
                image_gen_cooldowns.get(user_id, 0.0),
                time.monotonic() + IMAGE_GEN_ERROR_COOLDOWN
            )
            await msg.reply(
                "Layanan gambar Cloudflare lagi gangguan atau timeout 😭 Coba lagi sebentar ya!"
            )
        else:
            image_gen_cooldowns[user_id] = max(
                image_gen_cooldowns.get(user_id, 0.0),
                time.monotonic() + IMAGE_GEN_ERROR_COOLDOWN
            )
            await msg.reply(
                "Waduh, gagal bikin gambar sekarang 😭 Coba ulang beberapa saat lagi ya!"
            )
        return




def _muat_voice_state():

    try:
        if not VOICE_STATE_PATH.exists():
            return {}
        data = json.loads(VOICE_STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        hasil = {}
        for k, v in data.items():
            if str(k).isdigit() and str(v).isdigit():
                hasil[str(k)] = int(v)
        return hasil
    except Exception:
        return {}


def _simpan_voice_state(state):

    try:
        VOICE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = VOICE_STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, VOICE_STATE_PATH)
    except Exception as e:
        print(f"⚠️ VOICE STATE SAVE ERROR: {type(e).__name__}")


def _set_voice_target(guild_id, channel_id):

    state = _muat_voice_state()
    if channel_id is None:
        state.pop(str(guild_id), None)
    else:
        state[str(guild_id)] = int(channel_id)
    _simpan_voice_state(state)


async def _hubungkan_voice_ke_channel(guild, channel):

    vc = getattr(guild, "voice_client", None)
    if vc is not None and vc.is_connected():
        if getattr(vc, "channel", None) is not None and vc.channel.id == channel.id:
            return True, "already"
        await vc.move_to(channel)
        return True, "moved"

    await channel.connect(timeout=15.0, reconnect=True, self_deaf=True)
    return True, "connected"


async def voice_watchdog_loop():

    while True:
        await asyncio.sleep(VOICE_CHECK_INTERVAL)
        try:
            if not bot.is_ready():
                continue
            state = _muat_voice_state()
            for gid_str, cid in list(state.items()):
                guild = bot.get_guild(int(gid_str))
                if guild is None:
                    continue
                vc = getattr(guild, "voice_client", None)
                if vc is not None and vc.is_connected():
                    continue
                channel = guild.get_channel(cid)
                if channel is None:
                    continue
                try:
                    await _hubungkan_voice_ke_channel(guild, channel)
                    print(f"🔊 VOICE RECONNECTED: {channel.name} ({guild.name})")
                except Exception as e:
                    print(f"⚠️ VOICE RECONNECT ERROR: {type(e).__name__}")
        except Exception as e:
            print(f"⚠️ VOICE WATCHDOG ERROR: {type(e).__name__}")


async def perintah_join(msg):

    if msg.guild is None:
        await msg.reply("Perintah `!join` cuma bisa dipakai di server ya, bukan di DM.")
        return

    voice_state = getattr(msg.author, "voice", None)
    target = getattr(voice_state, "channel", None)
    if target is None:
        await msg.reply("Lo masuk dulu ke voice channel, baru ketik `!join` ya!")
        return

    try:
        _, status = await _hubungkan_voice_ke_channel(msg.guild, target)
    except discord.Forbidden:
        await msg.reply("Gue nggak punya izin **Connect** ke voice channel itu.")
        return
    except (RuntimeError, ImportError) as e:
        pesan_err = str(e).lower()
        print(f"❌ VOICE JOIN ERROR: {type(e).__name__}: {e}")
        if "davey" in pesan_err:
            await msg.reply("Library `davey` belum terpasang di hosting. Redeploy dengan `requirements.txt` terbaru ya!")
        elif "nacl" in pesan_err:
            await msg.reply("Library `PyNaCl` belum terpasang di hosting. Install dulu ya!")
        else:
            await msg.reply("Gagal masuk voice channel sekarang. Coba lagi sebentar ya!")
        return
    except Exception as e:
        print(f"❌ VOICE JOIN ERROR: {type(e).__name__}: {e}")
        await msg.reply("Gagal masuk voice channel sekarang. Coba lagi sebentar ya!")
        return

    await asyncio.to_thread(_set_voice_target, msg.guild.id, target.id)
    if status == "already":
        await msg.reply(f"Gue udah di **{target.name}** kok, siap nemenin 24/7! 🎧")
    elif status == "moved":
        await msg.reply(f"Siap pindah ke **{target.name}**! Gue temenin di sini 24/7. 🎧")
    else:
        await msg.reply(f"Sip, gue udah naik ke **{target.name}**! Siap nemenin 24/7. 🎧")


async def perintah_leave(msg):

    if msg.guild is None:
        await msg.reply("Perintah `!leave` cuma bisa dipakai di server ya, bukan di DM.")
        return

    await asyncio.to_thread(_set_voice_target, msg.guild.id, None)
    vc = getattr(msg.guild, "voice_client", None)
    if vc is None or not vc.is_connected():
        await msg.reply("Gue lagi nggak ada di voice channel kok.")
        return

    try:
        await vc.disconnect(force=False)
        await msg.reply("Oke, gue turun dari voice dulu ya! Panggil lagi pakai `!join` kapan aja. 👋")
    except Exception as e:
        print(f"❌ VOICE LEAVE ERROR: {type(e).__name__}")
        await msg.reply("Gagal keluar dari voice channel. Coba lagi sebentar ya!")


_HARI_ID = (
    "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"
)
_BULAN_ID = (
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember"
)
_WMO_CUACA_ID = {
    0: "Cerah",
    1: "Cerah berawan",
    2: "Berawan sebagian",
    3: "Mendung",
    45: "Berkabut",
    48: "Kabut tebal",
    51: "Gerimis ringan",
    53: "Gerimis sedang",
    55: "Gerimis lebat",
    56: "Gerimis beku ringan",
    57: "Gerimis beku lebat",
    61: "Hujan ringan",
    63: "Hujan sedang",
    65: "Hujan lebat",
    66: "Hujan beku ringan",
    67: "Hujan beku lebat",
    71: "Salju ringan",
    73: "Salju sedang",
    75: "Salju lebat",
    80: "Hujan lokal ringan",
    81: "Hujan lokal sedang",
    82: "Hujan lokal deras",
    95: "Badai petir",
    96: "Badai petir disertai hujan es ringan",
    99: "Badai petir disertai hujan es lebat",
}


def get_waktu_jakarta():

    now = datetime.now(JAKARTA_TZ)
    hari = _HARI_ID[now.weekday()]
    bulan = _BULAN_ID[now.month]
    tanggal_str = f"{hari}, {now.day} {bulan} {now.year}"
    jam_str = f"{now.hour:02d}:{now.minute:02d} WIB"
    return {
        "hari": hari,
        "tanggal": now.day,
        "bulan": bulan,
        "tahun": now.year,
        "jam": jam_str,
        "lengkap": f"{tanggal_str}, pukul {jam_str}",
    }


def _fetch_cuaca_jakarta_sync():

    now_mono = time.monotonic()
    with _weather_lock:
        cached_data = _weather_cache["data"]
        cached_ts = _weather_cache["ts"]
        if cached_data is not None and (now_mono - cached_ts) < WEATHER_CACHE_TTL:
            return cached_data

    try:
        req = urllib.request.Request(
            WEATHER_API_URL,
            headers={"User-Agent": "Vodzyn-Bot/1.0 (Jakarta Weather)"},
        )
        with urllib.request.urlopen(req, timeout=WEATHER_TIMEOUT) as resp:
            raw = resp.read(16384)
        payload = json.loads(raw.decode("utf-8"))
        current = payload.get("current") or {}
        temp = current.get("temperature_2m")
        feels = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")
        code = current.get("weather_code")
        if temp is None:
            raise ValueError("Data suhu tidak tersedia")
        kondisi = _WMO_CUACA_ID.get(int(code), "Tidak diketahui") if code is not None else "Tidak diketahui"
        data = {
            "kondisi": kondisi,
            "suhu_c": float(temp),
            "terasa_c": float(feels) if feels is not None else None,
            "kelembapan_persen": int(humidity) if humidity is not None else None,
            "angin_kmj": float(wind) if wind is not None else None,
            "sumber": "Open-Meteo",
        }
        with _weather_lock:
            _weather_cache["ts"] = now_mono
            _weather_cache["data"] = data
        return data
    except Exception as e:
        print(f"⚠️ WEATHER FETCH ERROR: {type(e).__name__}")
        return cached_data


def format_konteks_jakarta(cuaca):

    waktu = get_waktu_jakarta()
    lines = [
        f"Waktu Jakarta saat ini: {waktu['lengkap']}",
        f"Hari: {waktu['hari']} | Tanggal: {waktu['tanggal']} | Bulan: {waktu['bulan']} | Tahun: {waktu['tahun']}",
    ]
    if cuaca:
        cuaca_line = f"Cuaca Jakarta saat ini: {cuaca['kondisi']}, suhu {cuaca['suhu_c']:.1f}°C"
        if cuaca.get("terasa_c") is not None:
            cuaca_line += f" (terasa seperti {cuaca['terasa_c']:.1f}°C)"
        if cuaca.get("kelembapan_persen") is not None:
            cuaca_line += f", kelembapan {cuaca['kelembapan_persen']}%"
        if cuaca.get("angin_kmj") is not None:
            cuaca_line += f", angin {cuaca['angin_kmj']:.1f} km/jam"
        lines.append(cuaca_line)
    else:
        lines.append("Cuaca Jakarta saat ini: data sedang tidak tersedia (jangan mengarang angka suhu atau kondisi cuaca).")
    return "\n".join(lines)


async def perintah_cuaca(msg):

    waktu = get_waktu_jakarta()
    cuaca = await asyncio.to_thread(_fetch_cuaca_jakarta_sync)
    if cuaca:
        detail = f"🌤️ **Jakarta sekarang**\n"
        detail += f"🗓️ {waktu['lengkap']}\n"
        detail += f"☁️ Cuaca: **{cuaca['kondisi']}**\n"
        detail += f"🌡️ Suhu: **{cuaca['suhu_c']:.1f}°C**"
        if cuaca.get("terasa_c") is not None:
            detail += f" (terasa {cuaca['terasa_c']:.1f}°C)"
        if cuaca.get("kelembapan_persen") is not None:
            detail += f"\n💧 Kelembapan: {cuaca['kelembapan_persen']}%"
        if cuaca.get("angin_kmj") is not None:
            detail += f" | 💨 Angin: {cuaca['angin_kmj']:.1f} km/jam"
    else:
        detail = (
            f"🗓️ **Jakarta sekarang:** {waktu['lengkap']}\n"
            "☁️ Data cuaca Jakarta lagi nggak bisa diambil sekarang. Coba lagi sebentar ya!"
        )
    await msg.reply(detail)


PRIVATE_TOPIC_PREFIX = "dev-private:"
PRIVATE_TOPIC_RE = re.compile(r"^dev-private:([0-9]{15,22})$")
PRIVATE_CREATE_COOLDOWN = 30  # detik per (guild_id, user_id)
PRIVATE_CLOSE_DELAY = 2.0
PRIVATE_CLOSE_CONFIRM_TIMEOUT = 30.0
_private_create_locks = {}
_private_create_cooldowns = {}
_private_closing_channels = set()


def _bersihkan_state_privat_ram():

    now = time.monotonic()
    expired = [k for k, ts in _private_create_cooldowns.items() if ts <= now]
    for k in expired:
        _private_create_cooldowns.pop(k, None)
    idle_locks = [
        k for k, lk in list(_private_create_locks.items())
        if not lk.locked() and k not in _private_create_cooldowns
    ]
    for k in idle_locks:
        _private_create_locks.pop(k, None)


def _ambil_pemilik_channel_privat(channel):

    if channel is None or getattr(channel, "guild", None) is None:
        return None
    topic = getattr(channel, "topic", None)
    if not isinstance(topic, str):
        return None
    m = PRIVATE_TOPIC_RE.fullmatch(topic.strip())
    if not m:
        return None
    return int(m.group(1))


def _cari_channel_privat_user(guild, user_id):

    for ch in getattr(guild, "text_channels", None) or []:
        if _ambil_pemilik_channel_privat(ch) == int(user_id):
            return ch
    return None


def _nama_channel_privat(user):

    base = getattr(user, "name", "") or getattr(user, "display_name", "") or str(user.id)
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:20] or str(user.id)[-4:]
    return f"privat-{slug}"


def _boleh_tutup_channel_privat(channel, user):

    pemilik_id = _ambil_pemilik_channel_privat(channel)
    if pemilik_id is None or user is None:
        return False
    if user.id == pemilik_id:
        return True
    if OWNER_ID is not None and user.id == OWNER_ID:
        return True
    perms = getattr(user, "guild_permissions", None)
    return bool(perms and getattr(perms, "manage_channels", False))


def _sisa_cooldown_privat(guild_id, user_id):

    _bersihkan_state_privat_ram()
    expiry = _private_create_cooldowns.get((int(guild_id), int(user_id)), 0.0)
    sisa = expiry - time.monotonic()
    return max(0.0, sisa)


async def _kirim_notif_owner_privat(guild, user, channel):

    if OWNER_ID is None or user.id == OWNER_ID:
        return
    try:
        owner = bot.get_user(OWNER_ID)
        if owner is None:
            owner = await bot.fetch_user(OWNER_ID)
        if owner is None:
            return
        guild_name = getattr(guild, "name", "Unknown Server")
        ch_mention = getattr(channel, "mention", f"#{getattr(channel, 'name', 'privat')}")
        ch_name = getattr(channel, "name", "privat")
        embed = discord.Embed(
            title="🔔 Channel Privat Baru Dibuat",
            description=(
                f"**User:** {user.name} (`{user.id}`)\n"
                f"**Server:** {guild_name}\n"
                f"**Channel:** {ch_mention} (`#{ch_name}`)"
            ),
            color=0x57F287,
        )
        await owner.send(embed=embed)
    except discord.Forbidden:
        print("⚠️ PRIVATE NOTIF SKIPPED: DM owner tertutup")
    except Exception as e:
        print(f"⚠️ PRIVATE NOTIF ERROR: {type(e).__name__}: {e}")


async def _hapus_channel_privat_setelah_jeda(guild, channel_id, expected_owner_id, actor, delay=PRIVATE_CLOSE_DELAY):

    key = int(channel_id)
    try:
        await asyncio.sleep(delay)

        target_ch = guild.get_channel(key) if guild is not None and hasattr(guild, "get_channel") else None
        if target_ch is None:
            print(f"ℹ️ PRIVATE CLOSE SKIPPED: channel {key} sudah tidak ditemukan")
            return "not_found"

        # Validasi ulang kepemilikan marker & izin tepat sebelum penghapusan.
        current_owner = _ambil_pemilik_channel_privat(target_ch)
        if current_owner is None or current_owner != int(expected_owner_id):
            print(f"⚠️ PRIVATE CLOSE ABORTED: marker topic berubah pada channel {key}")
            return "topic_changed"

        if not _boleh_tutup_channel_privat(target_ch, actor):
            print(f"⚠️ PRIVATE CLOSE ABORTED: izin aktor berubah pada channel {key}")
            return "forbidden"

        await target_ch.delete(reason=f"Channel privat Dev ditutup oleh {actor.id}")
        return "deleted"
    except discord.NotFound:
        print(f"ℹ️ PRIVATE CLOSE: channel {key} sudah dihapus sebelumnya")
        return "not_found"
    except discord.Forbidden:
        print(f"❌ PRIVATE CLOSE FORBIDDEN: tidak punya izin Manage Channels pada {key}")
        return "forbidden"
    except Exception as e:
        print(f"⚠️ PRIVATE CLOSE ERROR: {type(e).__name__}: {e}")
        return "error"
    finally:
        _private_closing_channels.discard(key)


class PrivateCloseConfirmView(discord.ui.View):

    def __init__(self, expected_owner_id=None, channel_id=None):
        super().__init__(timeout=PRIVATE_CLOSE_CONFIRM_TIMEOUT)
        self.expected_owner_id = expected_owner_id
        self.channel_id = channel_id

    @discord.ui.button(
        label="Ya, Tutup Channel",
        emoji="✅",
        style=discord.ButtonStyle.danger,
        custom_id="dev_private_close_confirm"
    )
    async def konfirmasi_tutup(self, interaction: discord.Interaction, button: discord.ui.Button):

        ch = interaction.channel
        pemilik_id = _ambil_pemilik_channel_privat(ch)
        if pemilik_id is None:
            await interaction.response.send_message(
                "Channel ini bukan channel privat Dev yang valid (atau marker sudah berubah).",
                ephemeral=True
            )
            return

        if self.expected_owner_id is not None and pemilik_id != int(self.expected_owner_id):
            await interaction.response.send_message(
                "Validasi kepemilikan channel gagal. Penutupan dibatalkan.",
                ephemeral=True
            )
            return

        if not _boleh_tutup_channel_privat(ch, interaction.user):
            await interaction.response.send_message(
                "Cuma pemilik channel privat ini, `OWNER_ID`, atau admin (`Manage Channels`) yang bisa menutupnya.",
                ephemeral=True
            )
            return

        if ch.id in _private_closing_channels:
            await interaction.response.send_message(
                "Channel ini sudah dalam proses penutupan.",
                ephemeral=True
            )
            return

        _private_closing_channels.add(ch.id)
        await interaction.response.send_message(
            "Oke, channel privat ini ditutup dalam 2 detik. Sampai ketemu lagi! 👋"
        )
        _track_task(
            _hapus_channel_privat_setelah_jeda(
                interaction.guild, ch.id, pemilik_id, interaction.user, PRIVATE_CLOSE_DELAY
            )
        )

    @discord.ui.button(
        label="Batal",
        emoji="❌",
        style=discord.ButtonStyle.secondary,
        custom_id="dev_private_close_cancel"
    )
    async def batal_tutup(self, interaction: discord.Interaction, button: discord.ui.Button):

        await interaction.response.send_message(
            "Sip, penutupan channel privat dibatalkan.",
            ephemeral=True
        )


class PrivateChannelControlView(discord.ui.View):

    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="Tutup Channel",
        emoji="🗑️",
        style=discord.ButtonStyle.danger,
        custom_id="dev_private_close"
    )
    async def tutup_channel(self, interaction: discord.Interaction, button: discord.ui.Button):

        ch = interaction.channel
        pemilik_id = _ambil_pemilik_channel_privat(ch)
        if pemilik_id is None:
            await interaction.response.send_message(
                "Tombol ini cuma berlaku di dalam channel privat Dev yang valid.",
                ephemeral=True
            )
            return

        if not _boleh_tutup_channel_privat(ch, interaction.user):
            await interaction.response.send_message(
                "Cuma pemilik channel privat ini, `OWNER_ID`, atau admin (`Manage Channels`) yang bisa menutupnya.",
                ephemeral=True
            )
            return

        if ch.id in _private_closing_channels:
            await interaction.response.send_message(
                "Channel ini sudah dalam proses penutupan.",
                ephemeral=True
            )
            return

        await interaction.response.send_message(
            "⚠️ Yakin mau menutup dan menghapus channel privat ini?",
            view=PrivateCloseConfirmView(expected_owner_id=pemilik_id, channel_id=ch.id),
            ephemeral=True
        )


class PrivateChatPanelView(discord.ui.View):

    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="Buat Channel Privat",
        emoji="🔒",
        style=discord.ButtonStyle.primary,
        custom_id="dev_private_create"
    )
    async def buat_channel(self, interaction: discord.Interaction, button: discord.ui.Button):

        guild = interaction.guild
        user = interaction.user
        if guild is None:
            await interaction.response.send_message(
                "Kita sudah di DM kok, langsung aja chat di sini! 💬",
                ephemeral=True
            )
            return

        pair_key = (int(guild.id), int(user.id))
        lock = _private_create_locks.setdefault(pair_key, asyncio.Lock())
        if lock.locked():
            await interaction.response.send_message(
                "Permintaan lo sedang diproses, tunggu sebentar ya!",
                ephemeral=True
            )
            return

        async with lock:
            existing = _cari_channel_privat_user(guild, user.id)
            if existing is not None:
                await interaction.response.send_message(
                    f"Lo udah punya channel privat aktif di {existing.mention} nih! Langsung gas ngobrol di sana aja.",
                    ephemeral=True
                )
                return

            sisa = _sisa_cooldown_privat(guild.id, user.id)
            if sisa > 0:
                detik = int(sisa) + 1
                await interaction.response.send_message(
                    f"Tunggu **{detik} detik** lagi sebelum membuat channel privat baru ya.",
                    ephemeral=True
                )
                return

            try:
                me = getattr(guild, "me", None) or (guild.get_member(bot.user.id) if bot.user else None)
                overwrites = {
                    guild.default_role: discord.PermissionOverwrite(view_channel=False),
                    user: discord.PermissionOverwrite(
                        view_channel=True,
                        send_messages=True,
                        read_message_history=True,
                        attach_files=True,
                        embed_links=True,
                    ),
                }
                if me is not None:
                    overwrites[me] = discord.PermissionOverwrite(
                        view_channel=True,
                        send_messages=True,
                        read_message_history=True,
                        attach_files=True,
                        embed_links=True,
                        manage_channels=True,
                    )

                kategori = getattr(interaction.channel, "category", None)
                nama_ch = _nama_channel_privat(user)
                ch_baru = await guild.create_text_channel(
                    name=nama_ch,
                    category=kategori,
                    overwrites=overwrites,
                    topic=f"{PRIVATE_TOPIC_PREFIX}{user.id}",
                    reason=f"Channel privat Dev untuk {user.id}",
                )
                _private_create_cooldowns[pair_key] = time.monotonic() + PRIVATE_CREATE_COOLDOWN
            except discord.Forbidden:
                await interaction.response.send_message(
                    "Gue nggak punya izin **Manage Channels** di server ini. Minta admin aktifin dulu ya, atau klik **Lanjut di DM**!",
                    ephemeral=True
                )
                return
            except Exception as e:
                print(f"❌ PRIVATE CREATE ERROR: {type(e).__name__}: {e}")
                await interaction.response.send_message(
                    "Gagal bikin channel privat sekarang. Coba lagi sebentar atau pakai tombol **Lanjut di DM**!",
                    ephemeral=True
                )
                return

        embed_welcome = discord.Embed(
            title="🔒 Ruang Ngobrol Privat",
            description=(
                f"Halo {user.mention}! Ini ruang ngobrol privat berdua bareng gue.\n"
                "Lo bisa langsung chat di sini **tanpa perlu mention** `@Dev`.\n\n"
                "Kalau udah selesai, tinggal klik tombol **Tutup Channel** di bawah atau ketik `!tutup`.\n"
                "_Catatan: administrator server Discord tetap dapat melihat semua channel sesuai izin server._"
            ),
            color=0x5865F2,
        )
        try:
            await ch_baru.send(embed=embed_welcome, view=PrivateChannelControlView())
        except Exception as e:
            print(f"⚠️ PRIVATE WELCOME ERROR: {type(e).__name__}: {e}")

        _track_task(_kirim_notif_owner_privat(guild, user, ch_baru))

        await interaction.response.send_message(
            f"Sip! Channel privat lo udah siap di {ch_baru.mention} 🔒",
            ephemeral=True
        )

    @discord.ui.button(
        label="Lanjut di DM",
        emoji="💬",
        style=discord.ButtonStyle.secondary,
        custom_id="dev_private_dm"
    )
    async def lanjut_dm(self, interaction: discord.Interaction, button: discord.ui.Button):

        try:
            await interaction.user.send(
                "Halo! Gue udah siap ngobrol privat di DM bareng lo. Langsung cerita aja di sini tanpa perlu mention ya! 💬"
            )
        except discord.Forbidden:
            await interaction.response.send_message(
                "DM lo lagi ketutup buat pesan dari server ini. Aktifin **Direct Messages** di pengaturan privasi server, atau pakai tombol **Buat Channel Privat**!",
                ephemeral=True
            )
            return
        except Exception as e:
            print(f"⚠️ PRIVATE DM ERROR: {type(e).__name__}: {e}")
            await interaction.response.send_message(
                "Gagal kirim DM sekarang. Coba lagi sebentar ya!",
                ephemeral=True
            )
            return

        await interaction.response.send_message(
            "Udah gue sapa di DM ya! Cek pesan masuk lo. 💬",
            ephemeral=True
        )


async def perintah_privat(msg):

    embed = discord.Embed(
        title="🔒 Ngobrol Privat Bareng Dev",
        description=(
            "Mau ngobrol santai berdua tanpa rame di channel publik? Pilih salah satu tombol di bawah:\n\n"
            "• **Buat Channel Privat** — bikin ruang teks khusus berdua di server ini (otomatis balas tanpa perlu mention).\n"
            "• **Lanjut di DM** — pindah ngobrol langsung lewat DM.\n\n"
            "_1 pengguna maksimal 1 channel privat aktif per server. Cooldown pembuatan 30 detik._"
        ),
        color=0x5865F2,
    )
    await msg.channel.send(embed=embed, view=PrivateChatPanelView())


async def perintah_tutup(msg):

    pemilik_id = _ambil_pemilik_channel_privat(msg.channel)
    if pemilik_id is None:
        await msg.reply("Perintah `!tutup` cuma bisa dipakai di dalam channel privat Dev yang valid ya.")
        return

    if not _boleh_tutup_channel_privat(msg.channel, msg.author):
        await msg.reply("Cuma pemilik channel privat ini, `OWNER_ID`, atau admin (`Manage Channels`) yang bisa menutupnya.")
        return

    if msg.channel.id in _private_closing_channels:
        await msg.reply("Channel ini sudah dalam proses penutupan.")
        return

    await msg.reply(
        "⚠️ Yakin mau menutup dan menghapus channel privat ini?",
        view=PrivateCloseConfirmView(expected_owner_id=pemilik_id, channel_id=msg.channel.id),
    )


# ==========================================
# 14B. REMINDER (!ingetin) & AUTO-GREETING (WIB)
# ==========================================

_DURATION_TOKEN_RE = re.compile(r"(\d+)\s*(hari|h|jam|j|menit|mnt|m|detik|dtk|s)", re.IGNORECASE)
_CLOCK_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?:\s*wib)?$", re.IGNORECASE)


def _muat_json_aman(path, default):

    try:
        if not path.exists():
            return default
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if type(data) is type(default) else default
    except Exception:
        return default


def _simpan_json_aman(path, data):

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"⚠️ JSON SAVE ERROR ({path.name}): {type(e).__name__}: {e}")
        return False


def _muat_reminders():

    with _reminder_lock:
        data = _muat_json_aman(REMINDERS_PATH, [])
        hasil = []
        for item in data:
            if (
                isinstance(item, dict)
                and str(item.get("user_id", "")).isdigit()
                and str(item.get("channel_id", "")).isdigit()
                and isinstance(item.get("due_ts"), (int, float))
                and isinstance(item.get("text"), str)
            ):
                hasil.append(item)
        return hasil


def _simpan_reminders(items):

    with _reminder_lock:
        return _simpan_json_aman(REMINDERS_PATH, items)


def parse_waktu_reminder(arg_raw):

    teks = (arg_raw or "").strip()
    if not teks:
        return None, None, None

    parts = teks.split(None, 1)
    token_awal = parts[0]
    now_jkt = datetime.now(JAKARTA_TZ)

    # Coba format jam Jakarta: "20:00 pesan" atau "20:00 WIB pesan"
    sisa_clock = parts[1].strip() if len(parts) > 1 else ""
    if sisa_clock.lower().startswith("wib "):
        token_awal_wib = f"{token_awal} wib"
        sisa_clock = sisa_clock[4:].strip()
    else:
        token_awal_wib = token_awal

    m_clock = _CLOCK_TIME_RE.fullmatch(token_awal_wib)
    if m_clock:
        jam = int(m_clock.group(1))
        menit = int(m_clock.group(2))
        if not (0 <= jam <= 23 and 0 <= menit <= 59) or not sisa_clock:
            return None, None, None
        target = now_jkt.replace(hour=jam, minute=menit, second=0, microsecond=0)
        if target <= now_jkt:
            target = target + timedelta(days=1)
        due_ts = target.timestamp()
        label = f"{target.day} {_BULAN_ID[target.month]} {target.year}, {target.hour:02d}:{target.minute:02d} WIB"
        return due_ts, sisa_clock[:MAX_REMINDER_TEXT_LEN], label

    # Coba format durasi relatif di awal: "30m makan", "1j30m meeting", "2 jam tidur"
    pos = 0
    total_detik = 0
    matched = False
    while pos < len(teks):
        m_dur = _DURATION_TOKEN_RE.match(teks, pos)
        if not m_dur:
            break
        matched = True
        nilai = int(m_dur.group(1))
        satuan = m_dur.group(2).lower()
        if satuan == "hari":
            total_detik += nilai * 86400
        elif satuan in ("jam", "j", "h"):
            total_detik += nilai * 3600
        elif satuan in ("menit", "mnt", "m"):
            total_detik += nilai * 60
        else:
            total_detik += nilai
        pos = m_dur.end()
        while pos < len(teks) and teks[pos].isspace():
            pos += 1

    if not matched:
        return None, None, None

    pesan = teks[pos:].strip()
    if not pesan:
        return None, None, None

    if total_detik < MIN_REMINDER_SECONDS or total_detik > MAX_REMINDER_SECONDS:
        return "range_error", None, None

    target = now_jkt + timedelta(seconds=total_detik)
    label = f"{target.day} {_BULAN_ID[target.month]} {target.year}, {target.hour:02d}:{target.minute:02d} WIB"
    return target.timestamp(), pesan[:MAX_REMINDER_TEXT_LEN], label


async def _kirim_satu_reminder(item):

    uid = int(item["user_id"])
    cid = int(item["channel_id"])
    pesan = item["text"]
    teks_kirim = f"⏰ <@{uid}> Pengingat: **{pesan}**"
    mentions = discord.AllowedMentions(users=[discord.Object(id=uid)], roles=False, everyone=False, replied_user=False)

    ch = bot.get_channel(cid)
    if ch is not None:
        try:
            await ch.send(teks_kirim, allowed_mentions=mentions)
            return True
        except Exception as e:
            print(f"⚠️ REMINDER CHANNEL SEND ERROR ({cid}): {type(e).__name__}")

    try:
        user = bot.get_user(uid) or await bot.fetch_user(uid)
        if user is not None:
            await user.send(teks_kirim)
            return True
    except Exception as e:
        print(f"⚠️ REMINDER DM SEND ERROR ({uid}): {type(e).__name__}")
    return False


async def reminder_loop():

    while True:
        await asyncio.sleep(REMINDER_CHECK_INTERVAL)
        try:
            if not bot.is_ready():
                continue
            jatuh_tempo = []
            async with _get_reminder_async_lock():
                now_ts = time.time()
                items = await asyncio.to_thread(_muat_reminders)
                if not items:
                    continue
                sisa = []
                for item in items:
                    if item["due_ts"] <= now_ts:
                        jatuh_tempo.append(item)
                    else:
                        sisa.append(item)
                if not jatuh_tempo:
                    continue
                await asyncio.to_thread(_simpan_reminders, sisa)
            # Lock sudah dilepas sebelum mengirim API Discord.
            for item in jatuh_tempo:
                await _kirim_satu_reminder(item)
        except Exception as e:
            print(f"⚠️ REMINDER LOOP ERROR: {type(e).__name__}: {e}")


async def perintah_ingetin(msg, arg=""):

    arg = (arg or "").strip()
    low = arg.lower()

    if not arg or low in ("help", "cara"):
        await msg.reply(
            "Cara pakai `!ingetin`:\n"
            "• `!ingetin 30m makan` (relatif: `s`/`detik`, `m`/`menit`, `j`/`jam`, `hari`)\n"
            "• `!ingetin 1j30m meeting`\n"
            "• `!ingetin 20:00 WIB live` (jam Jakarta)\n"
            "• `!ingetin list` — lihat pengingat aktif\n"
            "• `!ingetin hapus <nomor>` — batalkan pengingat"
        )
        return

    if low in ("list", "daftar"):
        items = [r for r in _muat_reminders() if int(r["user_id"]) == msg.author.id]
        if not items:
            await msg.reply("Lo belum punya pengingat aktif. Tambah pakai `!ingetin 30m <pesan>`.")
            return
        items.sort(key=lambda r: r["due_ts"])
        baris = ["⏰ **Pengingat aktif lo:**"]
        for idx, r in enumerate(items, 1):
            dt = datetime.fromtimestamp(r["due_ts"], tz=JAKARTA_TZ)
            waktu_lbl = f"{dt.day} {_BULAN_ID[dt.month]} {dt.hour:02d}:{dt.minute:02d} WIB"
            baris.append(f"{idx}. **{waktu_lbl}** — {r['text']}")
        await msg.reply("\n".join(baris))
        return

    if low.startswith(("hapus ", "batal ")):
        nomor_raw = arg.split(None, 1)[1].strip()
        if not nomor_raw.isdigit():
            await msg.reply("Masukkan nomor pengingat dari `!ingetin list`, contoh: `!ingetin hapus 1`.")
            return
        idx_target = int(nomor_raw) - 1
        target = None
        async with _get_reminder_async_lock():
            semua = await asyncio.to_thread(_muat_reminders)
            milik_user = sorted(
                [r for r in semua if int(r["user_id"]) == msg.author.id],
                key=lambda r: r["due_ts"]
            )
            if 0 <= idx_target < len(milik_user):
                target = milik_user[idx_target]
                sisa = [r for r in semua if r is not target]
                await asyncio.to_thread(_simpan_reminders, sisa)
        if target is None:
            await msg.reply("Nomor pengingat tidak ditemukan. Cek dulu pakai `!ingetin list`.")
            return
        await msg.reply(f"Sip, pengingat **{target['text']}** dibatalkan! ✅")
        return

    due_ts, pesan, label = parse_waktu_reminder(arg)
    if due_ts == "range_error":
        await msg.reply("Durasi pengingat harus antara **10 detik** sampai **30 hari** ya.")
        return
    if due_ts is None:
        await msg.reply(
            "Format waktunya belum kebaca. Contoh yang benar:\n"
            "`!ingetin 30m makan` atau `!ingetin 20:00 WIB live`."
        )
        return

    penuh = False
    async with _get_reminder_async_lock():
        semua = await asyncio.to_thread(_muat_reminders)
        jumlah_user = sum(1 for r in semua if int(r["user_id"]) == msg.author.id)
        if jumlah_user >= MAX_REMINDERS_PER_USER:
            penuh = True
        else:
            semua.append({
                "user_id": int(msg.author.id),
                "channel_id": int(msg.channel.id),
                "due_ts": float(due_ts),
                "text": pesan,
                "created_ts": time.time(),
            })
            await asyncio.to_thread(_simpan_reminders, semua)

    if penuh:
        await msg.reply(f"Maksimal {MAX_REMINDERS_PER_USER} pengingat aktif per user ya. Hapus dulu yang lama pakai `!ingetin hapus <nomor>`.")
        return
    await msg.reply(f"Sip! Gue ingetin **{pesan}** pada **{label}** ⏰")


def _muat_greeting_state():

    with _greeting_lock:
        data = _muat_json_aman(GREETING_STATE_PATH, {})
        if "enabled" not in data:
            data["enabled"] = AUTO_GREETING_ENABLED
        return data


def _simpan_greeting_state(state):

    with _greeting_lock:
        return _simpan_json_aman(GREETING_STATE_PATH, state)


def _buat_pesan_sapaan(slot, cuaca):

    waktu = get_waktu_jakarta()
    if slot == "morning":
        if cuaca:
            return (
                f"☀️ Pagi semua! Hari ini **{waktu['lengkap']}**.\n"
                f"Cuaca Jakarta sekarang: **{cuaca['kondisi']}**, suhu **{cuaca['suhu_c']:.1f}°C**"
                + (f" (terasa {cuaca['terasa_c']:.1f}°C)" if cuaca.get("terasa_c") is not None else "")
                + ".\nSemangat beraktivitas hari ini! 💪"
            )
        return (
            f"☀️ Pagi semua! Hari ini **{waktu['lengkap']}**.\n"
            "Semangat beraktivitas hari ini, jangan lupa sarapan! 💪"
        )
    return (
        f"🌙 Udah **{waktu['jam']}** nih ({waktu['hari']}, {waktu['tanggal']} {waktu['bulan']}).\n"
        "Jangan lupa istirahat ya buat yang udah selesai aktivitas hari ini. Selamat malam! ✨"
    )


async def greeting_loop():

    while True:
        await asyncio.sleep(GREETING_CHECK_INTERVAL)
        try:
            if not bot.is_ready():
                continue
            state = _muat_greeting_state()
            if not state.get("enabled", True):
                continue

            now_jkt = datetime.now(JAKARTA_TZ)
            today_key = now_jkt.strftime("%Y-%m-%d")

            slot = None
            if now_jkt.hour == GREETING_MORNING_HOUR and now_jkt.minute < GREETING_SEND_WINDOW_MINUTES:
                slot = "morning"
            elif now_jkt.hour == GREETING_NIGHT_HOUR and now_jkt.minute < GREETING_SEND_WINDOW_MINUTES:
                slot = "night"

            if slot is None or state.get(slot) == today_key:
                continue

            ch = bot.get_channel(CHANNEL_ID)
            if ch is None:
                continue

            cuaca = await asyncio.to_thread(_fetch_cuaca_jakarta_sync) if slot == "morning" else None
            pesan = _buat_pesan_sapaan(slot, cuaca)
            await ch.send(pesan)
            state[slot] = today_key
            await asyncio.to_thread(_simpan_greeting_state, state)
            print(f"👋 AUTO-GREETING ({slot}) terkirim untuk {today_key}")
        except Exception as e:
            print(f"⚠️ GREETING LOOP ERROR: {type(e).__name__}: {e}")


async def perintah_sapa(msg, arg=""):

    if OWNER_ID is None or msg.author.id != OWNER_ID:
        await msg.reply("Perintah `!sapa` khusus untuk `OWNER_ID` ya.")
        return

    aksi = (arg or "").strip().lower()
    state = _muat_greeting_state()

    if aksi == "on":
        state["enabled"] = True
        await asyncio.to_thread(_simpan_greeting_state, state)
        await msg.reply(
            f"Auto-greeting Jakarta **AKTIF** (pagi `{GREETING_MORNING_HOUR:02d}:00 WIB`, malam `{GREETING_NIGHT_HOUR:02d}:00 WIB`)."
        )
        return

    if aksi == "off":
        state["enabled"] = False
        await asyncio.to_thread(_simpan_greeting_state, state)
        await msg.reply("Auto-greeting Jakarta **DIMATIKAN**.")
        return

    if aksi == "test":
        cuaca = await asyncio.to_thread(_fetch_cuaca_jakarta_sync)
        await msg.reply(_buat_pesan_sapaan("morning", cuaca))
        return

    status = "AKTIF" if state.get("enabled", True) else "MATI"
    await msg.reply(
        f"Status auto-greeting: **{status}**\n"
        f"Jadwal: pagi `{GREETING_MORNING_HOUR:02d}:00 WIB`, malam `{GREETING_NIGHT_HOUR:02d}:00 WIB`.\n"
        "Pakai `!sapa on`, `!sapa off`, atau `!sapa test`."
    )


async def perintah_memory(msg):

    memories = await asyncio.to_thread(ambil_memories_dengan_id, msg.author.id)

    if not memories:
        await msg.reply(
            "Gue belum punya ingatan jangka panjang "
            "tentang lo. Kita mulai dari sekarang ya 🧠"
        )
        return

    teks = await asyncio.to_thread(format_memories, msg.author.id, True)
    pesan = (
        f"🧠 **INGATAN DEV TENTANG LO**\n\n{teks}\n\n"
        "Hapus satu: `!forget <nomor>` • Hapus semua: `!forget all`"
    )

    bagian = potong(pesan)
    await msg.reply(
        bagian[0],
        allowed_mentions=discord.AllowedMentions.none()
    )
    for b in bagian[1:]:
        await msg.channel.send(
            b,
            allowed_mentions=discord.AllowedMentions.none()
        )


async def perintah_backup(msg):

    if OWNER_ID is None:
        await msg.reply(
            "🔒 Perintah `!backup` dinonaktifkan karena `OWNER_ID` "
            "belum diatur atau bukan ID Discord numerik."
        )
        return

    if msg.author.id != OWNER_ID:
        await msg.reply(
            "⛔ Hanya pemilik bot yang boleh menjalankan `!backup`."
        )
        return

    async with msg.channel.typing():
        sukses = await asyncio.to_thread(buat_backup)

    if sukses:
        await msg.reply("💾 Backup database berhasil dibuat!")
    else:
        await msg.reply("❌ Backup gagal. Cek log hosting ya.")


async def perintah_forget(msg, arg=""):

    arg = (arg or "").strip().lower()
    user_id = msg.author.id

    if arg == "confirm":
        expiry = pending_forget_all.get(user_id, 0.0)
        if time.monotonic() > expiry:
            pending_forget_all.pop(user_id, None)
            await msg.reply(
                "Tidak ada permintaan hapus semua yang aktif. "
                "Ketik `!forget all` dulu ya."
            )
            return

        pending_forget_all.pop(user_id, None)
        jumlah = await asyncio.to_thread(hapus_memories, user_id)
        await msg.reply(
            f"🧹 {jumlah} ingatan jangka panjang tentang lo "
            "sudah dihapus dari database Dev."
        )
        return

    if arg in ("", "all"):
        pending_forget_all[user_id] = time.monotonic() + FORGET_CONFIRM_TTL_SECONDS
        view = ForgetConfirmView(user_id)
        await msg.reply(
            "⚠️ Yakin mau hapus **semua** ingatan jangka panjang Dev tentang lo? "
            "Klik tombol di bawah atau ketik `!forget confirm` dalam 60 detik.",
            view=view,
            allowed_mentions=discord.AllowedMentions.none()
        )
        return

    if not arg.isdigit():
        await msg.reply(
            "Format perintah: `!forget <nomor>` untuk hapus satu ingatan, "
            "atau `!forget all` untuk hapus semua."
        )
        return

    nomor = int(arg)
    memories = await asyncio.to_thread(ambil_memories_dengan_id, user_id)

    if nomor < 1 or nomor > len(memories):
        await msg.reply(
            f"Nomor ingatan tidak ditemukan. Pilih nomor 1 sampai {len(memories)} "
            "(cek dulu pakai `!memory`)."
        )
        return

    mem_id, fact, category, _ = memories[nomor - 1]
    berhasil = await asyncio.to_thread(hapus_memory_berdasarkan_id, user_id, mem_id)

    if berhasil:
        await msg.reply(
            f"🧹 Ingatan #{nomor} ([{category}] {fact}) sudah dihapus.",
            allowed_mentions=discord.AllowedMentions.none()
        )
    else:
        await msg.reply("❌ Gagal menghapus ingatan itu. Coba cek `!memory` lagi ya.")


# ==========================================
# 15. BOT READY
# ==========================================

@bot.event
async def on_ready():

    print("\n" + "=" * 45)
    print(f"🔥 DEV ONLINE: {bot.user}")
    print(f"🆔 BOT ID: {bot.user.id}")
    print("🧠 DEEP MEMORY: ACTIVE")
    print("👁️ VISION ENGINE: ACTIVE")
    print("🎧 VOICE 24/7 STAY: ACTIVE")
    print("🕒 JAKARTA TIME & WEATHER: ACTIVE")
    print("🔒 PRIVATE CHAT PANEL: ACTIVE")
    print("⏰ REMINDER (!ingetin): ACTIVE")
    print(f"👋 AUTO-GREETING WIB: {'ACTIVE' if AUTO_GREETING_ENABLED else 'DISABLED'} ({GREETING_MORNING_HOUR:02d}:00 / {GREETING_NIGHT_HOUR:02d}:00)")
    print(f"🎨 IMAGE GEN (CF): {'ACTIVE' if (CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN) else 'DISABLED'}")
    print("💬 REPLY-AWARE: ACTIVE")
    print("💾 SQLITE DATABASE: ACTIVE")
    print("♻️ AUTO RESTORE: ACTIVE")
    print("🛡️ AUTO BACKUP: ACTIVE")
    print(f"🔒 OWNER_ID GUARD: {'ACTIVE' if OWNER_ID is not None else 'DISABLED'}")
    print(f"⚡ MODELS: {', '.join(MODELS)}")
    print("=" * 45)

    if not getattr(bot, "backup_task_started", False):

        bot.backup_task_started = True

        if not getattr(bot, "private_views_registered", False):
            try:
                bot.add_view(PrivateChatPanelView())
                bot.add_view(PrivateChannelControlView())
                bot.private_views_registered = True
            except Exception as e:
                print(f"⚠️ VIEW REGISTER ERROR: {type(e).__name__}: {e}")

        _track_task(backup_loop())
        _track_task(voice_watchdog_loop())
        _track_task(reminder_loop())
        _track_task(greeting_loop())

        # Backup awal
        await asyncio.to_thread(buat_backup)


# ==========================================
# 16. MAIN MESSAGE HANDLER
# ==========================================

@bot.event
async def on_message(msg):

    try:

        if msg.author.bot:
            return

        pemilik_privat = _ambil_pemilik_channel_privat(msg.channel)
        dipanggil = (
            msg.channel.id == CHANNEL_ID
            or (
                bot.user is not None
                and bot.user in msg.mentions
            )
            or isinstance(msg.channel, discord.DMChannel)
            or (pemilik_privat is not None and msg.author.id == pemilik_privat)
        )

        if not dipanggil:
            return

        teks = bersihkan_mention(msg.content)
        attachments_baru = list(getattr(msg, "attachments", None) or [])
        ref_obj = getattr(msg, "reference", None)
        has_reply = bool(ref_obj and getattr(ref_obj, "message_id", None))

        if not teks and not attachments_baru and not has_reply:
            return

        # Commands
        if teks:
            command_raw = teks.strip()
            command_low = command_raw.lower()

            if command_low == "!memory":
                await perintah_memory(msg)
                return

            if command_low == "!backup":
                await perintah_backup(msg)
                return

            if command_low == "!forget" or command_low.startswith("!forget "):
                arg = command_raw[len("!forget"):].strip()
                await perintah_forget(msg, arg)
                return

            if command_low == "!join":
                await perintah_join(msg)
                return

            if command_low == "!leave":
                await perintah_leave(msg)
                return

            if command_low in ("!cuaca", "!waktu"):
                await perintah_cuaca(msg)
                return

            if command_low == "!privat":
                await perintah_privat(msg)
                return

            if command_low == "!tutup":
                await perintah_tutup(msg)
                return

            if command_low in ("!ingetin", "!reminder") or command_low.startswith(("!ingetin ", "!reminder ")):
                parts = command_raw.split(None, 1)
                arg = parts[1].strip() if len(parts) > 1 else ""
                await perintah_ingetin(msg, arg)
                return

            if command_low == "!sapa" or command_low.startswith("!sapa "):
                parts = command_raw.split(None, 1)
                arg = parts[1].strip() if len(parts) > 1 else ""
                await perintah_sapa(msg, arg)
                return

            if command_low in ("!gambar", "!img") or command_low.startswith(("!gambar ", "!img ")):
                parts = command_raw.split(None, 1)
                prompt = parts[1].strip() if len(parts) > 1 else ""
                await perintah_gambar(msg, prompt)
                return

        lock = locks.setdefault(
            msg.channel.id,
            asyncio.Lock()
        )

        async with lock:

            if msg.channel.id not in history:
                h_loaded = await asyncio.to_thread(
                    ambil_history,
                    msg.channel.id
                )
                _simpan_history_cache(msg.channel.id, h_loaded)
            else:
                history.move_to_end(msg.channel.id)

            h = history[msg.channel.id]
            seen_image_hashes = set()
            image_parts = []
            image_meta = []
            image_warnings = []
            total_bytes = 0
            reply_ctx = await ambil_konteks_reply(msg)
            reply_text_block = ""

            has_media_to_process = bool(attachments_baru) or bool(
                reply_ctx is not None
                and not reply_ctx["unavailable"]
                and reply_ctx["attachments"]
            )

            if has_media_to_process:
                async with _get_media_semaphore():
                    image_parts, image_meta, image_warnings, total_bytes = (
                        await proses_attachment_gambar(
                            attachments_baru,
                            sisa_slot=MAX_IMAGES_PER_REQUEST,
                            total_bytes_awal=0,
                            sumber="pesan ini",
                            seen_hashes=seen_image_hashes
                        )
                    )

                    if reply_ctx is not None and not reply_ctx["unavailable"]:
                        reply_att = reply_ctx["attachments"]
                        if reply_att:
                            sisa_slot = max(0, MAX_IMAGES_PER_REQUEST - len(image_parts))
                            r_parts, r_meta, r_warn, total_bytes = (
                                await proses_attachment_gambar(
                                    reply_att,
                                    sisa_slot=sisa_slot,
                                    total_bytes_awal=total_bytes,
                                    sumber="pesan yang di-reply",
                                    seen_hashes=seen_image_hashes
                                )
                            )
                            image_parts.extend(r_parts)
                            image_meta.extend(r_meta)
                            image_warnings.extend(r_warn)

            if reply_ctx is not None:
                if reply_ctx["unavailable"]:
                    reply_text_block = (
                        "\n[Konteks reply: pesan yang dibalas sudah dihapus "
                        "atau tidak dapat diakses.]"
                    )
                else:
                    isi_reply = reply_ctx["text"] or "(tidak ada teks)"
                    reply_text_block = (
                        f"\nMembalas pesan dari {reply_ctx['author']}: {isi_reply}"
                    )

            # Jika tidak ada teks sama sekali dan tidak ada gambar valid yang berhasil diproses.
            has_reply_text = bool(
                reply_ctx is not None
                and not reply_ctx["unavailable"]
                and reply_ctx["text"]
            )
            if not teks and not image_parts and not has_reply_text:
                if image_warnings:
                    pesan_warn = "\n".join(image_warnings)
                elif reply_ctx is not None and reply_ctx["unavailable"]:
                    pesan_warn = "Pesan yang di-reply sudah dihapus atau tidak bisa gue akses."
                elif not attachments_baru and not (reply_ctx and reply_ctx["attachments"]):
                    return
                else:
                    pesan_warn = "File yang dikirim tidak bisa gue baca sebagai gambar."
                await msg.reply(
                    pesan_warn,
                    allowed_mentions=discord.AllowedMentions.none()
                )
                return

            # Memory khusus pengguna yang sedang berbicara + konteks waktu & cuaca Jakarta.
            memories = await asyncio.to_thread(format_memories, msg.author.id)
            cuaca_jakarta = await asyncio.to_thread(_fetch_cuaca_jakarta_sync)
            konteks_jakarta = format_konteks_jakarta(cuaca_jakarta)
            mode = "vision" if image_parts else "chat"
            vision_section = f"\n{VISION_SYSTEM_NOTE}\n" if image_parts else ""

            system_prompt = f"""
{PERSONA}
{vision_section}
================================
WAKTU & CUACA JAKARTA SAAT INI
================================

{konteks_jakarta}

Gunakan data waktu, tanggal, dan cuaca Jakarta di atas jika relevan atau saat ditanya.

================================
INGATAN JANGKA PANJANG PENGGUNA
================================

{memories}

Gunakan ingatan di atas jika relevan.
Jangan mengarang fakta yang tidak ada.
Jika informasi baru bertentangan dengan ingatan lama,
tanyakan atau ikuti koreksi terbaru pengguna.
"""

            ringkasan_gambar = _ringkas_metadata_gambar(image_meta)
            isi_pesan = teks if teks else "Pengguna mengirim gambar tanpa teks tambahan."

            teks_user = (
                f"Nama pengguna: {msg.author.display_name}{reply_text_block}\n"
                f"Pesan: {isi_pesan}"
            )
            if ringkasan_gambar:
                teks_user = f"{teks_user}\n{ringkasan_gambar}"

            # Sesuai praktik terbaik Gemini API: letakkan teks sebelum part gambar.
            # Byte gambar HANYA dikirim pada request ini dan TIDAK disimpan di RAM history/DB.
            request_parts = [types.Part.from_text(text=teks_user)]
            request_parts.extend(image_parts)

            request_contents = list(h) + [
                types.Content(role="user", parts=request_parts)
            ]

            async with msg.channel.typing():
                jawab = await tanya_gemini(
                    request_contents,
                    system_instruction=system_prompt,
                    mode=mode
                )

            if jawab is None:
                await msg.reply(
                    "Waduh, Gemini lagi bermasalah 😭 "
                    "Coba lagi sebentar ya!",
                    allowed_mentions=discord.AllowedMentions.none()
                )
                return

            # Lepaskan referensi byte gambar segera setelah request selesai.
            image_parts.clear()
            request_parts.clear()
            request_contents.clear()

            # Simpan hanya teks/metadata ringkas di history RAM dan SQLite.
            h.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=teks_user)]
                )
            )
            h.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=jawab)]
                )
            )

            await asyncio.to_thread(
                simpan_pesan,
                msg.channel.id,
                msg.author.id,
                "user",
                teks_user
            )

            await asyncio.to_thread(
                simpan_pesan,
                msg.channel.id,
                msg.author.id,
                "model",
                jawab
            )

            # Batasi konteks RAM, bukan arsip database.
            if len(h) > MAX_HISTORY:
                del h[:-MAX_HISTORY]
            _simpan_history_cache(msg.channel.id, h)
            _bersihkan_state_ram()

            # Lampirkan peringatan attachment jika ada file tertentu yang dilewati.
            teks_balasan = jawab
            if image_warnings:
                catatan = "\n".join(f"- {w}" for w in image_warnings)
                teks_balasan = f"{jawab}\n\n*(Catatan lampiran:\n{catatan})*"

            # Kirim jawaban.
            bagian = potong(teks_balasan)

            await msg.reply(
                bagian[0],
                allowed_mentions=discord.AllowedMentions.none()
            )

            for b in bagian[1:]:
                await msg.channel.send(
                    b,
                    allowed_mentions=discord.AllowedMentions.none()
                )

            # Ekstraksi ingatan setiap 3 pesan pengguna.
            jumlah = await asyncio.to_thread(hitung_pesan_user, msg.author.id)

            if jumlah % MEMORY_INTERVAL == 0:
                _track_task(ekstrak_memory(msg.author.id))

    except discord.Forbidden:

        print("❌ Bot tidak memiliki izin.")

    except Exception as e:

        print(
            f"❌ MESSAGE ERROR: "
            f"{type(e).__name__}: {e}"
        )


# ==========================================
# 17. STARTUP & SHUTDOWN DISCORD
# ==========================================

async def jalankan_discord():

    global _bot_startup_error

    try:

        print("\n🚀 MENGHUBUNGKAN DEV KE DISCORD...")
        _bot_startup_error = None

        await bot.start(DISCORD_TOKEN)

    except discord.LoginFailure:

        _bot_startup_error = "LoginFailure: TOKEN DISCORD SALAH"
        print("❌ TOKEN DISCORD SALAH!")

    except discord.PrivilegedIntentsRequired:

        _bot_startup_error = "PrivilegedIntentsRequired: Aktifkan Message Content Intent"
        print("❌ AKTIFKAN MESSAGE CONTENT INTENT!")

    except Exception as e:

        err_type = type(e).__name__
        _bot_startup_error = f"StartupError: {err_type}"
        safe_detail = str(e)
        if DISCORD_TOKEN:
            safe_detail = safe_detail.replace(DISCORD_TOKEN, "[REDACTED]")
        if GEMINI_KEY:
            safe_detail = safe_detail.replace(GEMINI_KEY, "[REDACTED]")
        if CLOUDFLARE_API_TOKEN:
            safe_detail = safe_detail.replace(CLOUDFLARE_API_TOKEN, "[REDACTED]")
        if CLOUDFLARE_ACCOUNT_ID:
            safe_detail = safe_detail.replace(CLOUDFLARE_ACCOUNT_ID, "[REDACTED]")
        print(
            f"❌ BOT ERROR: "
            f"{err_type}: {safe_detail}"
        )

    finally:

        if not bot.is_closed():
            await bot.close()

        try:
            await gemini.aio.aclose()
        except Exception:
            pass


def _target_thread_discord():

    try:
        asyncio.run(jalankan_discord())
    except Exception as e:
        print(f"❌ DISCORD THREAD ERROR: {type(e).__name__}: {e}")


def mulai_discord_sekali():

    global _discord_thread, _discord_started

    with _startup_lock:
        if _discord_started and _discord_thread is not None and _discord_thread.is_alive():
            return False

        _discord_started = True
        _discord_thread = threading.Thread(
            target=_target_thread_discord,
            daemon=True,
            name="DiscordBot"
        )
        _discord_thread.start()
        return True


def hentikan_bot_aman():

    try:
        loop = getattr(bot, "loop", None)
        if loop is not None and loop.is_running() and not bot.is_closed():
            fut = asyncio.run_coroutine_threadsafe(bot.close(), loop)
            fut.result(timeout=5)
    except Exception:
        pass


atexit.register(hentikan_bot_aman)

# Otomatis jalankan bot saat modul diimpor oleh Gunicorn (single worker).
if AUTO_START_BOT:
    mulai_discord_sekali()


# ==========================================
# 18. MAIN
# ==========================================

if __name__ == "__main__":

    mulai_discord_sekali()

    try:

        jalankan_flask()

    except KeyboardInterrupt:

        hentikan_bot_aman()
        print("🛑 DEV DIHENTIKAN.")
