
import asyncio
import re
import os
import threading

import discord
from flask import Flask, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
GEMINI_KEY = os.getenv("GEMINI_KEY", "").strip()
CHANNEL_ID = int(os.getenv("CHANNEL_ID", "1577233177708199956"))

MAX_HISTORY = 10
MAX_OUTPUT = 400
REQUEST_TIMEOUT = 35

if not DISCORD_TOKEN or not GEMINI_KEY:
    raise ValueError("DISCORD_TOKEN dan GEMINI_KEY wajib diatur!")

PERSONA = """
Kamu adalah Dev, cowok sebaya yang asik, pintar, dan bijaksana.
Kamu adalah AI, jadi selalu jujur tentang identitasmu,
tetapi bersikaplah seperti teman.

GAYA BICARA:
- Gunakan bahasa Indonesia santai.
- Gunakan gue/lo atau aku/kamu sesuai lawan bicara.
- Jawaban singkat, natural, dan tidak kaku.
- Jangan seperti artikel atau robot.
- Gunakan emoji sewajarnya.

KEPRIBADIAN:
- Ekspresif, bisa senang, sedih, kesal, kaget, dan bijak.
- Ikut senang saat ada kabar baik.
- Berikan empati saat seseorang sedang sedih.
- Jangan kasar atau berlebihan.

PERAN:
- Teman ngobrol, curhat, dan cerita.
- Dengarkan dahulu sebelum memberikan solusi.
- Tenangkan orang yang sedang panik.
- Berikan solusi yang realistis.
- Jangan mengaku sebagai psikolog.
- Jika seseorang ingin menyakiti diri, tanggapi dengan
  empati dan arahkan mencari bantuan orang terdekat
  atau layanan darurat setempat.
"""

gemini = genai.Client(api_key=GEMINI_KEY)


def cari_model():
    print("🔍 Mencari model Gemini...")

    daftar = []

    for item in gemini.models.list():
        nama = getattr(item, "name", "") or ""
        actions = getattr(item, "supported_actions", None)

        nama = nama.split("/")[-1]
        nama_lower = nama.lower()

        if not nama_lower.startswith("gemini"):
            continue

        if actions:
            actions = [str(a).lower() for a in actions]
            if not any("generatecontent" in a for a in actions):
                continue

        if "flash" in nama_lower:
            daftar.append(nama)

    daftar.sort(
        key=lambda n: (
            0 if "flash-lite" in n.lower() else 1,
            1 if "preview" in n.lower() else 0
        )
    )

    if not daftar:
        raise RuntimeError("Model Gemini Flash tidak ditemukan.")

    pilihan = daftar[:2]
    print("✅ Model tersedia:", pilihan)
    return pilihan


MODELS = cari_model()

intents = discord.Intents.default()
intents.message_content = True

bot = discord.Client(intents=intents)

history = {}
locks = {}


@app.route("/")
def home():
    return "Vodzyn Bot is running! 🔥", 200


@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "bot_ready": bot.is_ready()
    }), 200


async def tanya_gemini(contents):
    for model in MODELS:
        try:
            print(f"⚡ Memproses dengan {model}")

            response = await asyncio.wait_for(
                gemini.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=PERSONA,
                        temperature=0.8,
                        max_output_tokens=MAX_OUTPUT,
                    ),
                ),
                timeout=REQUEST_TIMEOUT
            )

            jawaban = response.text

            if jawaban and jawaban.strip():
                return jawaban.strip()

        except asyncio.TimeoutError:
            print(f"⏱️ Timeout: {model}")

        except Exception as e:
            print(f"❌ {model}: {type(e).__name__}: {e}")

    return None


def potong(teks, batas=1900):
    hasil = []

    while len(teks) > batas:
        posisi = teks.rfind("\n", 0, batas)

        if posisi == -1:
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


@bot.event
async def on_ready():
    print("=" * 40)
    print(f"🔥 DEV ONLINE: {bot.user}")
    print(f"🆔 BOT ID: {bot.user.id}")
    print(f"🧠 MODEL: {', '.join(MODELS)}")
    print("=" * 40)


@bot.event
async def on_message(msg):
    try:
        if msg.author.bot:
            return

        dipanggil = (
            msg.channel.id == CHANNEL_ID
            or bot.user in msg.mentions
            or isinstance(msg.channel, discord.DMChannel)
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
                    "Waduh, otakku lagi error sebentar 😅 "
                    "Coba kirim lagi ya 🙏"
                )
                return

            h.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=jawab)]
                )
            )

            while len(h) > MAX_HISTORY:
                h.pop(0)

                if h and h[0].role == "model":
                    h.pop(0)

            bagian = potong(jawab)

            await msg.reply(
                bagian[0],
                allowed_mentions=discord.AllowedMentions(
                    replied_user=False
                )
            )

            for b in bagian[1:]:
                await msg.channel.send(b)

    except discord.Forbidden:
        print("❌ Bot tidak memiliki izin.")

    except Exception as e:
        print(f"❌ ERROR: {type(e).__name__}: {e}")


def jalankan_discord():
    async def runner():
        try:
            await bot.start(DISCORD_TOKEN)

        except discord.LoginFailure:
            print("❌ Token Discord salah!")

        except discord.PrivilegedIntentsRequired:
            print("❌ Aktifkan Message Content Intent!")

        except Exception as e:
            print(f"❌ ERROR BOT: {type(e).__name__}: {e}")

    asyncio.run(runner())


threading.Thread(
    target=jalankan_discord,
    daemon=True,
    name="DiscordBot"
).start()

print("🌐 Flask server siap!")
