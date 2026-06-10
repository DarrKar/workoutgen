import os
import discord
from sentence_transformers import SentenceTransformer
from supabase import create_client
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
DISCORD_CHANNEL_ID = int(os.environ["DISCORD_CHANNEL_ID"])
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

MATCH_COUNT = 8
MAX_CONTEXT_CHARS = 16000

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)
print("Ready.")

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)


def search_workouts(question: str) -> list[dict]:
    embedding = model.encode(question).tolist()
    result = supabase.rpc(
        "match_workouts",
        {"query_embedding": embedding, "match_count": MATCH_COUNT},
    ).execute()
    return result.data or []


def build_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[From: {c['source']}]\n{c['content']}" for c in chunks
    )
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert fitness coach and workout programmer with deep knowledge of bodybuilding, "
                    "strength training, and athletic conditioning. You have access to workout programs from elite athletes "
                    "provided as context below.\n\n"
                    "Guidelines:\n"
                    "- Use the provided context as your primary source when it's relevant\n"
                    "- If the context covers the topic, present it clearly with sets, reps, rest periods, and exercise order\n"
                    "- If the context is incomplete or missing, use your own expert knowledge to fill gaps or generate "
                    "a complete, well-structured workout plan\n"
                    "- You CAN generate original workout plans when asked — don't refuse just because a PDF doesn't cover it\n"
                    "- Always be specific: include exercises, sets, reps, rest periods, and any relevant technique notes\n"
                    "- Format responses clearly with structure (days, exercises, sets/reps)"
                ),
            },
            {
                "role": "user",
                "content": f"Reference material from workout programs:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.3,
        max_tokens=1200,
    )
    return response.choices[0].message.content


@client.event
async def on_ready():
    print(f"Logged in as {client.user}")


DISCORD_MSG_LIMIT = 2000


def split_message(text: str) -> list[str]:
    """Split text into Discord-sized pieces, breaking on paragraph/line boundaries."""
    if len(text) <= DISCORD_MSG_LIMIT:
        return [text]

    pieces = []
    current = ""
    for para in text.split("\n"):
        if len(current) + len(para) + 1 > DISCORD_MSG_LIMIT:
            if current:
                pieces.append(current)
            while len(para) > DISCORD_MSG_LIMIT:
                pieces.append(para[:DISCORD_MSG_LIMIT])
                para = para[DISCORD_MSG_LIMIT:]
            current = para
        else:
            current += ("\n" if current else "") + para
    if current:
        pieces.append(current)
    return pieces


@client.event
async def on_message(message: discord.Message):
    print(f"Message from {message.author} in channel {message.channel.id}: {message.content!r}")
    if message.author.bot:
        return
    if message.channel.id != DISCORD_CHANNEL_ID:
        print(f"Ignoring — expected channel {DISCORD_CHANNEL_ID}")
        return

    question = message.content.strip()
    if not question:
        return

    try:
        async with message.channel.typing():
            chunks = search_workouts(question)
            answer = build_answer(question, chunks)

        if chunks:
            sources = ", ".join(dict.fromkeys(c["source"] for c in chunks))
            answer = f"{answer}\n\n*Sources: {sources}*"

        pieces = split_message(answer)
        await message.reply(pieces[0])
        for piece in pieces[1:]:
            await message.channel.send(piece)
    except Exception as e:
        print(f"Error handling message: {e}")
        await message.reply("Something went wrong — try again later.")


client.run(DISCORD_TOKEN)
