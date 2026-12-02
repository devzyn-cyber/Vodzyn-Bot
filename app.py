
import os
import re
import asyncio
import threading

import discord
from flask import Flask, jsonify
from google import genai
from google.genai import types

# ==========================================
# 1. KONFIGURASI
# ==========================================

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
GEMINI_KEY = os.getenv("GEMINI_KEY", "").strip()

CHANNEL_ID = int(
    os.getenv("CHANNEL_ID", "1577233177708199956")
)

PORT = int(os.getenv("PORT", "8080"))

MAX_HISTORY = 10
MAX_OUTPUT = 400
REQUEST_TIMEOUT = 60
MAX_RETRY = 2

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
"""

# ==========================================
# 3. KONEKSI GEMINI
# ==========================================

gemini = genai.Client(
    api_key=GEMINI_KEY
)

# ==========================================
# 4. CARI MODEL GEMINI OTOMATIS
# ==========================================

def cari_model():

    print("\n🔍 Mencari model Gemini...")

    daftar = []

    try:

        for item in gemini.models.list():

            nama = getattr(item, "name", "") or ""

            actions = getattr(
                item,
                "supported_actions",
                None
            )

            nama = nama.split("/")[-1]

            if not nama.lower().startswith("gemini"):
                continue

            if actions:

                actions = [
                    str(a).lower().replace("_", "")
                    for a in actions
                ]

                if not any(
                    "generatecontent" in a
                    for a in actions
                ):
                    continue

            if "flash" in nama.lower():
                daftar.append(nama)

        daftar = list(dict.fromkeys(daftar))

        daftar.sort(
            key=lambda n: (
                0 if "flash-lite" in n.lower() else 1,
                1 if "preview" in n.lower() else 0
            )
        )

        if daftar:

            pilihan = daftar[:5]

            print("✅ Model ditemukan:")

            for model in pilihan:
                print("⚡", model)

            return pilihan

        print("⚠️ Model Flash tidak ditemukan.")

    except Exception as e:

        print(
            f"⚠️ Gagal mencari model: "
            f"{type(e).__name__}: {e}"
        )

    # Model cadangan jika daftar model gagal diambil.
    pilihan = [
        "gemini-2.5-flash-lite",
        "gemini-3.1-flash-lite"
    ]

    print("🔄 Menggunakan model cadangan:", pilihan)

    return pilihan


MODELS = cari_model()

model_diblokir = set()

# ==========================================
# 5. FLASK SERVER
# ==========================================

app = Flask(__name__)


@app.route("/")
def home():

    return jsonify({
        "name": "DEV VODZYN",
        "status": "running",
        "service": "Discord AI Bot"
    }), 200


@app.route("/health")
def health():

    return jsonify({
        "status": "online",
        "bot_ready": bot.is_ready(),
        "bot_user": str(bot.user) if bot.user else None
    }), 200


def jalankan_flask():

    print(f"🌐 Flask berjalan di port {PORT}")

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,
        threaded=True
    )


# ==========================================
# 6. SETUP DISCORD
# ==========================================

intents = discord.Intents.default()

intents.message_content = True

bot = discord.Client(
    intents=intents
)

history = {}
locks = {}

# ==========================================
# 7. DETEKSI STATUS ERROR
# ==========================================

def status_error(e):

    status = getattr(e, "code", None)

    if status is None:

        response = getattr(
            e,
            "response",
            None
        )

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


# ==========================================
# 8. GEMINI AUTO RETRY + FALLBACK
# ==========================================

async def tanya_gemini(contents):

    for model in MODELS:

        if model in model_diblokir:
            continue

        for percobaan in range(MAX_RETRY):

            try:

                print(
                    f"\n⚡ MODEL: {model}"
                    f" | RETRY: {percobaan + 1}"
                )

                response = await asyncio.wait_for(

                    gemini.aio.models.generate_content(

                        model=model,

                        contents=contents,

                        config=types.GenerateContentConfig(

                            system_instruction=PERSONA,

                            temperature=0.7,

                            max_output_tokens=MAX_OUTPUT

                        )

                    ),

                    timeout=REQUEST_TIMEOUT

                )

                jawaban = response.text

                if jawaban and jawaban.strip():

                    print(f"✅ BERHASIL: {model}")

                    return jawaban.strip()

                print("⚠️ Jawaban kosong.")

                break

            except asyncio.TimeoutError:

                print(f"⏱️ TIMEOUT: {model}")

                if percobaan + 1 < MAX_RETRY:

                    await asyncio.sleep(3)

                    continue

                break

            except Exception as e:

                status = status_error(e)

                print(
                    f"❌ ERROR {status}: {model}\n"
                    f"{type(e).__name__}: {e}"
                )

                # Error request: lewati model
                if status == 400:

                    model_diblokir.add(model)

                    print("🚫 Model dilewati.")

                    break

                # API Key atau permission bermasalah
                if status in (401, 403):

                    print("🚫 Periksa API Key Gemini.")

                    return None

                # Model tidak ditemukan
                if status == 404:

                    model_diblokir.add(model)

                    break

                # Gangguan sementara
                if status in (
                    408, 429, 500, 502, 503, 504
                ):

                    if percobaan + 1 < MAX_RETRY:

                        jeda = 3 * (percobaan + 1)

                        print(
                            f"🔄 Retry dalam {jeda} detik..."
                        )

                        await asyncio.sleep(jeda)

                        continue

                    break

                break

    print("❌ Semua model Gemini gagal.")

    return None


# ==========================================
# 9. POTONG PESAN DISCORD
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


# ==========================================
# 10. BERSIHKAN MENTION
# ==========================================

def bersihkan_mention(teks):

    if bot.user:

        teks = re.sub(
            rf"<@!?{bot.user.id}>",
            "",
            teks
        )

    return teks.strip()


# ==========================================
# 11. DISCORD ONLINE
# ==========================================

@bot.event
async def on_ready():

    print("\n" + "=" * 45)

    print(f"🔥 DEV ONLINE: {bot.user}")

    print(f"🆔 BOT ID: {bot.user.id}")

    print("⚡ MODE: AUTO MODEL + AUTO RETRY")

    print("🛡️ ERROR HANDLER: ACTIVE")

    print(f"🧠 MODEL: {', '.join(MODELS)}")

    print("=" * 45)


# ==========================================
# 12. PESAN MASUK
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

            or isinstance(
                msg.channel,
                discord.DMChannel
            )

        )

        if not dipanggil:
            return

        teks = bersihkan_mention(msg.content)

        if not teks:
            return

        lock = locks.setdefault(
            msg.channel.id,
            asyncio.Lock()
        )

        async with lock:

            h = history.setdefault(
                msg.channel.id,
                []
            )

            pesan_user = types.Content(

                role="user",

                parts=[
                    types.Part.from_text(
                        text=(
                            f"Nama pengguna: "
                            f"{msg.author.display_name}\n"
                            f"Pesan: {teks}"
                        )
                    )
                ]

            )

            h.append(pesan_user)

            async with msg.channel.typing():

                jawab = await tanya_gemini(h)

            if jawab is None:

                if h and h[-1] is pesan_user:
                    h.pop()

                await msg.reply(

                    "Waduh, Gemini lagi bermasalah 😭 "
                    "Coba lagi sebentar ya!",

                    allowed_mentions=discord.AllowedMentions.none()

                )

                return

            # Simpan jawaban AI
            h.append(

                types.Content(

                    role="model",

                    parts=[
                        types.Part.from_text(
                            text=jawab
                        )
                    ]

                )

            )

            # Batasi riwayat secara berpasangan
            while len(h) > MAX_HISTORY:

                del h[:2]

            # Kirim jawaban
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

    except discord.Forbidden:

        print("❌ Bot tidak memiliki izin.")

    except Exception as e:

        print(
            f"❌ MESSAGE ERROR: "
            f"{type(e).__name__}: {e}"
        )


# ==========================================
# 13. JALANKAN BOT
# ==========================================

async def jalankan_discord():

    try:

        print("\n🚀 MENGHUBUNGKAN KE DISCORD...")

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
# 14. MAIN
# ==========================================

if __name__ == "__main__":

    # Jalankan Flask di background
    threading.Thread(

        target=jalankan_flask,

        daemon=True,

        name="FlaskServer"

    ).start()

    # Discord menjadi proses utama
    try:

        asyncio.run(
            jalankan_discord()
        )

    except KeyboardInterrupt:

        print("🛑 DEV dihentikan.")

