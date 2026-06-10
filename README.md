# WorkoutGen — AI Workout Discord Bot

A Discord bot that answers fitness questions and generates workout plans using your personal collection of workout PDFs as its knowledge base. Ask it anything from "What's Dorian Yates' chest routine?" to "Build me a 5-day muscle-building split" and it replies with structured, specific answers — backed by your PDFs or generated from its own knowledge when the PDFs don't cover it.

---

## What It Does

- Parses your workout PDFs and stores their content in a cloud vector database (Supabase)
- When you ask a question in Discord, the bot finds the most relevant sections from your PDFs using semantic search
- Passes those sections as context to a large language model (Llama 3.3 70B via Groq) to generate a clear, complete answer
- If your PDFs don't cover the topic, the model falls back to its own training knowledge to generate a workout plan
- Long answers are automatically split across multiple Discord messages (Discord caps messages at 2,000 characters)

---

## Requirements

- Python 3.9+
- A [Supabase](https://supabase.com) account (free tier)
- A [Groq](https://console.groq.com) account (free tier)
- A [Discord Developer](https://discord.com/developers/applications) account with a bot created
- Your own workout PDFs (must be digital text PDFs, not scanned images — see [Adding Your PDFs](#adding-your-pdfs))

---

## Project Structure

```
workoutgen/
├── workoutPDF/          # Create this folder and add your own PDFs (not included in repo)
├── ingest.py            # One-time script: parse PDFs → embed → upload to Supabase
├── bot.py               # Discord bot — runs continuously
├── supabase_setup.sql   # Run once in Supabase SQL Editor to set up the database
├── requirements.txt     # Python dependencies
├── .env                 # Your API keys (not committed to git)
└── .env.example         # Template showing which keys are needed
```

---

## Setup

### 1. Supabase Database

Go to your Supabase project → **SQL Editor** → **New query**, paste the contents of `supabase_setup.sql`, and click **Run**.

This creates the `workout_chunks` table with a vector column and a similarity search function.

### 2. Environment Variables

Copy the example file and fill in your credentials:

```bash
cp .env.example .env
```

Open `.env` and set:

```
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-supabase-publishable-key

GROQ_API_KEY=your-groq-api-key

DISCORD_TOKEN=your-discord-bot-token
DISCORD_CHANNEL_ID=the-channel-id-the-bot-listens-to
```

**Where to find each value:**

| Key | Location |
|-----|----------|
| `SUPABASE_URL` | Supabase Dashboard → Project Settings → API → Project URL |
| `SUPABASE_KEY` | Supabase Dashboard → Project Settings → API → Publishable API Key |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → API Keys |
| `DISCORD_TOKEN` | Discord Developer Portal → your app → Bot → Token |
| `DISCORD_CHANNEL_ID` | Right-click the channel in Discord → Copy Channel ID (requires Developer Mode: User Settings → Advanced → Developer Mode) |

### 3. Discord Bot Permissions

In the Discord Developer Portal:
1. Go to your application → **Bot**
2. Scroll to **Privileged Gateway Intents**
3. Enable **Message Content Intent**
4. Click **Save Changes**

### 4. Install Dependencies

```bash
pip3 install -r requirements.txt
```

---

## Running

### Step 1 — Ingest your PDFs (run once)

This parses every PDF in `workoutPDF/`, creates embeddings, and uploads them to Supabase. Run it again any time you add new PDFs.

```bash
python3 ingest.py
```

You'll see output like:

```
Loading embedding model...
Clearing existing data from Supabase...
Found 14 PDFs

Parsing: Dorian Yates Workout.pdf
  → 14 chunks
...
Uploading 59 chunks to Supabase...
Done! Your workout data is ready in Supabase.
```

### Step 2 — Start the bot

```bash
python3 bot.py
```

When you see `Logged in as workoutBot#XXXX`, the bot is live. Go to your Discord channel and start asking questions.

**Keep this terminal open** — the bot runs as long as the process is running. If you close the terminal or shut down your Mac, the bot goes offline. Restart it with `python3 bot.py` when you're back.

---

## Example Questions

- `What's Dorian Yates' chest workout?`
- `Give me a full week muscle-building split`
- `How many sets does Hadi Choopan do for legs?`
- `Build me a push/pull/legs program`
- `What's a good back workout for hypertrophy?`

---

## Adding Your PDFs

The `workoutPDF/` folder is not included in this repo — you bring your own collection.

**First time setup:**
1. Create the folder: `mkdir workoutPDF`
2. Drop your workout PDFs inside it
3. PDFs must be **digital text** (created digitally, not scanned photos of paper). If you're unsure, try selecting and copying text from the PDF in Preview — if text is selectable, it'll work.

**Adding more PDFs later:**
1. Drop the new PDF into `workoutPDF/`
2. Stop the bot (`Ctrl+C`)
3. Run `python3 ingest.py` — it clears and rebuilds the entire database
4. Restart the bot: `python3 bot.py`

---

## Future Deployment (Render)

A `render.yaml` is included for when you're ready to host the bot 24/7 on [Render](https://render.com). Connect your GitHub repo in the Render dashboard, add the five environment variables, and deploy. The `worker` service type keeps the bot always running without spin-down.

---

## Technical Description

### Architecture Overview

WorkoutGen is a **Retrieval-Augmented Generation (RAG)** system built around three components: a PDF ingestion pipeline, a vector database, and an LLM-powered Discord bot.

### Ingestion Pipeline (`ingest.py`)

**Text extraction** uses `pdfplumber`, which parses the text layer of digital PDFs page by page. It handles complex layouts better than simpler parsers and supports tables alongside prose.

**Cleaning** strips content that would pollute the vector index: photo captions, photographer credits (detected via regex patterns like `/ YouTube` or `/ FirstName LastName`), lone page numbers, and excessive whitespace. This was necessary because workout PDFs frequently embed image credits inline with the exercise text.

**Chunking** is heading-aware rather than fixed-size. The pipeline detects ALL-CAPS section headings (e.g. `DAY 1: SHOULDERS`, `TRAPEZIUS`) and splits on those boundaries, so an entire muscle group's exercises stay in one chunk rather than being cut mid-exercise. Sub-sections are prefixed with their parent `DAY` heading so search results carry full context. Sections too large to fit in one chunk (1,800 character limit) fall back to paragraph-boundary splitting, and paragraphs too large for that are hard-split with 200-character overlap to preserve continuity.

**Embeddings** are generated with `sentence-transformers` using the `all-MiniLM-L6-v2` model — a 384-dimensional model that runs locally on CPU, requires no API key, and produces high-quality semantic embeddings for fitness text. Each chunk becomes a 384-float vector.

**Storage** uses Supabase (PostgreSQL + pgvector extension). Chunks are uploaded in batches of 50 rows, each containing the raw text, the source filename, and the embedding vector. An IVFFlat index on the vector column enables fast approximate nearest-neighbour search.

### Discord Bot (`bot.py`)

**On startup**, the bot loads the embedding model into memory (so it's warm for every request) and establishes connections to Supabase and Groq.

**On each message**, the pipeline is:

1. **Embed the question** — the user's message is encoded into a 384-dimensional vector using the same model used during ingestion
2. **Semantic search** — the vector is sent to Supabase via the `match_workouts` RPC function, which computes cosine similarity against all stored chunk embeddings and returns the top 8 most relevant chunks
3. **Context assembly** — the retrieved chunks (up to 16,000 characters) are concatenated with source attribution and passed as context to the LLM
4. **LLM generation** — Groq's API runs `llama-3.3-70b-versatile` (Llama 3.3 70B) with a system prompt instructing it to use the PDF context as primary source but fall back to its training knowledge for topics not covered. Temperature is set to 0.3 to keep answers grounded and consistent
5. **Message delivery** — the response is split into ≤2,000 character pieces at line boundaries (Discord's platform message limit) and sent as a reply chain

### Why These Tools

| Tool | Reason |
|------|--------|
| `pdfplumber` | Handles mixed layouts and tables; fully local, no data leaves machine during ingestion |
| `all-MiniLM-L6-v2` | Fast, small (80MB), runs on CPU, strong semantic quality for domain-specific text |
| Supabase pgvector | Generous free tier, managed Postgres, no separate vector DB infrastructure |
| Groq + Llama 3.3 70B | Free tier with fast inference; 70B model produces high-quality structured fitness content |
| `discord.py` | Standard async Discord library with full gateway intent support |
