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
from datetime import datetime, timezone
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

        daftar.sort(key=lambda n: (
            1 if "preview" in n.lower() else 0,
            0 if "flash-lite" in n.lower() else 1,
            n.lower()
        ))

        if daftar:
            print("✅ Model chat/vision ditemukan:")
            for model in daftar[:5]:
                print("⚡", model)

            return daftar[:5]

    except Exception as e:
        print(f"⚠️ Model detection: {e}")

    return [
        "gemini-2.5-flash-lite",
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

        _track_task(backup_loop())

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

        dipanggil = (
            msg.channel.id == CHANNEL_ID
            or (
                bot.user is not None
                and bot.user in msg.mentions
            )
            or isinstance(msg.channel, discord.DMChannel)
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

            # Memory khusus pengguna yang sedang berbicara.
            memories = await asyncio.to_thread(format_memories, msg.author.id)
            mode = "vision" if image_parts else "chat"
            vision_section = f"\n{VISION_SYSTEM_NOTE}\n" if image_parts else ""

            system_prompt = f"""
{PERSONA}
{vision_section}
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
