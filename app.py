
import os
import re
import json
import asyncio
import sqlite3
import shutil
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

PORT = int(os.getenv("PORT", "8080"))

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DB_PATH = Path(os.getenv(
    "DB_PATH", str(DATA_DIR / "dev_memory.db")
))
BACKUP_DIR = Path(os.getenv(
    "BACKUP_DIR", str(DATA_DIR / "backups")
))

MAX_HISTORY = 20
MAX_OUTPUT = 500
REQUEST_TIMEOUT = 60
MAX_RETRY = 2

BACKUP_INTERVAL = 6 * 60 * 60
MAX_BACKUPS = 14
MEMORY_INTERVAL = 3
MAX_MEMORIES = 50

if not DISCORD_TOKEN:
    raise ValueError("DISCORD_TOKEN belum diatur!")

if not GEMINI_KEY:
    raise ValueError("GEMINI_KEY belum diatur!")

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

MEMORY_EXTRACTOR = """
Kamu adalah sistem pengelola ingatan jangka panjang AI Dev.

Tugas:
Identifikasi fakta penting tentang pengguna dari percakapan.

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

Jika tidak ada fakta penting baru, kembalikan [].

Balas HANYA JSON array dengan format:
[
  {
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
# 4. AUTO MODEL DETECTION
# ==========================================

def cari_model():

    print("\n🔍 Mencari model Gemini...")

    daftar = []

    try:
        for item in gemini.models.list():

            nama = getattr(item, "name", "") or ""
            actions = getattr(item, "supported_actions", None)

            nama = nama.split("/")[-1]

            if not nama.lower().startswith("gemini"):
                continue

            if actions:
                actions = [
                    str(a).lower().replace("_", "")
                    for a in actions
                ]

                if not any("generatecontent" in a for a in actions):
                    continue

            if "flash" in nama.lower():
                daftar.append(nama)

        daftar = list(dict.fromkeys(daftar))

        daftar.sort(key=lambda n: (
            0 if "flash-lite" in n.lower() else 1,
            1 if "preview" in n.lower() else 0
        ))

        if daftar:
            print("✅ Model ditemukan:")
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
model_diblokir = set()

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
# 6. DATABASE INITIALIZATION
# ==========================================

def init_database():

    restore_database()

    with sqlite3.connect(DB_PATH) as db:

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

    print("✅ DATABASE READY:", DB_PATH)

init_database()

# ==========================================
# 7. DATABASE FUNCTIONS
# ==========================================

def waktu_sekarang():

    return datetime.now(timezone.utc).isoformat()


def simpan_pesan(channel_id, author_id, role, content):

    with sqlite3.connect(DB_PATH) as db:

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


def ambil_history(channel_id):

    with sqlite3.connect(DB_PATH) as db:

        rows = db.execute("""
            SELECT role, content
            FROM conversations
            WHERE channel_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (
            str(channel_id),
            MAX_HISTORY
        )).fetchall()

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

    with sqlite3.connect(DB_PATH) as db:

        result = db.execute("""
            SELECT COUNT(*)
            FROM conversations
            WHERE author_id = ? AND role = 'user'
        """, (str(user_id),)).fetchone()

    return result[0]


def ambil_percakapan_user(user_id):

    with sqlite3.connect(DB_PATH) as db:

        rows = db.execute("""
            SELECT role, content
            FROM conversations
            WHERE author_id = ?
            ORDER BY id DESC
            LIMIT 8
        """, (str(user_id),)).fetchall()

    rows.reverse()

    return rows


def simpan_memory(user_id, fact, category, importance):

    if not fact or len(fact) > 500:
        return

    now = waktu_sekarang()

    with sqlite3.connect(DB_PATH) as db:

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
            fact.strip(),
            category,
            max(1, min(5, int(importance))),
            now,
            now
        ))

        # Batasi jumlah ingatan per pengguna.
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

        db.commit()


def ambil_memories(user_id):

    with sqlite3.connect(DB_PATH) as db:

        rows = db.execute("""
            SELECT fact, category, importance
            FROM memories
            WHERE user_id = ?
            ORDER BY importance DESC, updated_at DESC
            LIMIT ?
        """, (
            str(user_id),
            MAX_MEMORIES
        )).fetchall()

    return rows


def hapus_memories(user_id):

    with sqlite3.connect(DB_PATH) as db:

        db.execute("""
            DELETE FROM memories WHERE user_id = ?
        """, (str(user_id),))

        db.commit()


def format_memories(user_id):

    memories = ambil_memories(user_id)

    if not memories:
        return "Belum ada ingatan jangka panjang."

    hasil = []

    for fact, category, importance in memories:
        hasil.append(
            f"- [{category}] {fact}"
        )

    return "\n".join(hasil)

# ==========================================
# 8. AUTO MEMORY EXTRACTION
# ==========================================

async def ekstrak_memory(user_id):

    rows = ambil_percakapan_user(user_id)

    if not rows:
        return

    percakapan = "\n".join(
        f"{role}: {content}"
        for role, content in rows
    )

    prompt = f"""
Analisis percakapan berikut dan ambil fakta penting.

{percakapan}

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
        system_instruction=MEMORY_EXTRACTOR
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

        jumlah = 0

        for item in data:

            if not isinstance(item, dict):
                continue

            fact = str(item.get("fact", "")).strip()
            category = str(
                item.get("category", "profile")
            ).lower()

            if category not in (
                "profile", "preference", "relationship",
                "goal", "project", "experience"
            ):
                category = "profile"

            try:
                importance = int(item.get("importance", 3))
            except (ValueError, TypeError):
                importance = 3

            if fact:
                simpan_memory(
                    user_id,
                    fact,
                    category,
                    importance
                )
                jumlah += 1

        if jumlah:
            print(
                f"🧠 MEMORY UPDATED: {user_id} "
                f"| {jumlah} facts"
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

        source = sqlite3.connect(DB_PATH)
        target = sqlite3.connect(sementara)

        with source:
            source.backup(target)

        target.close()
        source.close()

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

        await asyncio.to_thread(buat_backup)


# ==========================================
# 10. FLASK SERVER
# ==========================================

app = Flask(__name__)


@app.route("/")
def home():

    return jsonify({
        "name": "DEV VODZYN",
        "status": "running",
        "service": "Discord AI Bot",
        "memory": "persistent",
        "backup": "enabled"
    }), 200


@app.route("/health")
def health():

    return jsonify({
        "status": "online",
        "bot_ready": bot.is_ready(),
        "bot_user": str(bot.user) if bot.user else None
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

history = {}
locks = {}

# ==========================================
# 12. GEMINI AUTO RETRY
# ==========================================

def status_error(e):

    status = getattr(e, "code", None)

    if status is None:

        response = getattr(e, "response", None)

        status = getattr(
            response,
            "status_code",
            None
        )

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
    system_instruction=PERSONA
):

    for model in MODELS:

        if model in model_diblokir:
            continue

        for percobaan in range(MAX_RETRY):

            try:

                print(
                    f"⚡ MODEL: {model} "
                    f"| RETRY: {percobaan + 1}"
                )

                response = await asyncio.wait_for(

                    gemini.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.7,
                            max_output_tokens=MAX_OUTPUT
                        )
                    ),

                    timeout=REQUEST_TIMEOUT
                )

                jawaban = response.text

                if jawaban and jawaban.strip():
                    return jawaban.strip()

                break

            except asyncio.TimeoutError:

                print(f"⏱️ TIMEOUT: {model}")

                if percobaan + 1 < MAX_RETRY:
                    await asyncio.sleep(3)

            except Exception as e:

                status = status_error(e)

                print(
                    f"❌ ERROR {status}: {model} "
                    f"| {type(e).__name__}: {e}"
                )

                if status in (400, 404):
                    model_diblokir.add(model)
                    break

                if status in (401, 403):
                    return None

                if status in (
                    408, 429, 500, 502, 503, 504
                ):

                    if percobaan + 1 < MAX_RETRY:
                        await asyncio.sleep(
                            3 * (percobaan + 1)
                        )
                        continue

                break

    return None

# ==========================================
# 13. MESSAGE UTILITIES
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


# ==========================================
# 14. DISCORD COMMANDS
# ==========================================

async def perintah_memory(msg):

    memories = ambil_memories(msg.author.id)

    if not memories:

        await msg.reply(
            "Gue belum punya ingatan jangka panjang "
            "tentang lo. Kita mulai dari sekarang ya 🧠"
        )
        return

    teks = format_memories(msg.author.id)

    await msg.reply(
        f"🧠 **INGATAN DEV TENTANG LO**\n\n{teks}",
        allowed_mentions=discord.AllowedMentions.none()
    )


async def perintah_backup(msg):

    async with msg.channel.typing():

        sukses = await asyncio.to_thread(buat_backup)

    if sukses:

        await msg.reply(
            "💾 Backup database berhasil dibuat!"
        )

    else:

        await msg.reply(
            "❌ Backup gagal. Cek log hosting ya."
        )


async def perintah_forget(msg):

    hapus_memories(msg.author.id)

    await msg.reply(
        "🧹 Ingatan jangka panjang tentang lo "
        "sudah dihapus dari database Dev."
    )


# ==========================================
# 15. BOT READY
# ==========================================

@bot.event
async def on_ready():

    print("\n" + "=" * 45)
    print(f"🔥 DEV ONLINE: {bot.user}")
    print(f"🆔 BOT ID: {bot.user.id}")
    print("🧠 DEEP MEMORY: ACTIVE")
    print("💾 SQLITE DATABASE: ACTIVE")
    print("♻️ AUTO RESTORE: ACTIVE")
    print("🛡️ AUTO BACKUP: ACTIVE")
    print(f"⚡ MODELS: {', '.join(MODELS)}")
    print("=" * 45)

    if not getattr(bot, "backup_task_started", False):

        bot.backup_task_started = True

        asyncio.create_task(backup_loop())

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

        if not teks:
            return

        # Commands
        command = teks.lower().strip()

        if command == "!memory":
            await perintah_memory(msg)
            return

        if command == "!backup":
            await perintah_backup(msg)
            return

        if command == "!forget":
            await perintah_forget(msg)
            return

        lock = locks.setdefault(
            msg.channel.id,
            asyncio.Lock()
        )

        async with lock:

            h = history.setdefault(
                msg.channel.id,
                ambil_history(msg.channel.id)
            )

            # Memory khusus pengguna yang sedang berbicara.
            memories = format_memories(msg.author.id)

            system_prompt = f"""
{PERSONA}

================================
INGATAN JANGKA PANJANG PENGGUNA
================================

{memories}

Gunakan ingatan di atas jika relevan.
Jangan mengarang fakta yang tidak ada.
Jika informasi baru bertentangan dengan ingatan lama,
tanyakan atau ikuti koreksi terbaru pengguna.
"""

            pesan_user = types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"Nama pengguna: {msg.author.display_name}\n"
                            f"Pesan: {teks}"
                        )
                    )
                ]
            )

            h.append(pesan_user)

            async with msg.channel.typing():

                jawab = await tanya_gemini(
                    h,
                    system_instruction=system_prompt
                )

            if jawab is None:

                h.pop()

                await msg.reply(
                    "Waduh, Gemini lagi bermasalah 😭 "
                    "Coba lagi sebentar ya!",
                    allowed_mentions=discord.AllowedMentions.none()
                )

                return

            h.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(text=jawab)
                    ]
                )
            )

            # Simpan permanen ke database.
            simpan_pesan(
                msg.channel.id,
                msg.author.id,
                "user",
                (
                    f"Nama pengguna: {msg.author.display_name}\n"
                    f"Pesan: {teks}"
                )
            )

            simpan_pesan(
                msg.channel.id,
                msg.author.id,
                "model",
                jawab
            )

            # Batasi konteks RAM, bukan arsip database.
            if len(h) > MAX_HISTORY:
                del h[:-MAX_HISTORY]

            # Kirim jawaban.
            bagian = potong(jawab)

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
            jumlah = hitung_pesan_user(msg.author.id)

            if jumlah % MEMORY_INTERVAL == 0:

                asyncio.create_task(
                    ekstrak_memory(msg.author.id)
                )

    except discord.Forbidden:

        print("❌ Bot tidak memiliki izin.")

    except Exception as e:

        print(
            f"❌ MESSAGE ERROR: "
            f"{type(e).__name__}: {e}"
        )


# ==========================================
# 17. START DISCORD
# ==========================================

async def jalankan_discord():

    try:

        print("\n🚀 MENGHUBUNGKAN DEV KE DISCORD...")

        await bot.start(DISCORD_TOKEN)

    except discord.LoginFailure:

        print("❌ TOKEN DISCORD SALAH!")

    except discord.PrivilegedIntentsRequired:

        print("❌ AKTIFKAN MESSAGE CONTENT INTENT!")

    except Exception as e:

        print(
            f"❌ BOT ERROR: "
            f"{type(e).__name__}: {e}"
        )

    finally:

        if not bot.is_closed():
            await bot.close()

        try:
            await gemini.aio.aclose()
        except Exception:
            pass


# ==========================================
# 18. MAIN
# ==========================================

if __name__ == "__main__":

    import threading

    threading.Thread(
        target=jalankan_flask,
        daemon=True,
        name="FlaskServer"
    ).start()

    try:

        asyncio.run(jalankan_discord())

    except KeyboardInterrupt:

        print("🛑 DEV DIHENTIKAN.")
