-- Run this in your Supabase SQL Editor (Dashboard → SQL Editor → New query)

-- 1. Enable the pgvector extension
create extension if not exists vector;

-- 2. Create the table to store PDF chunks + embeddings
create table if not exists workout_chunks (
  id        bigserial primary key,
  content   text        not null,
  source    text        not null,
  embedding vector(384) not null
);

-- 3. Index for fast cosine similarity search
create index if not exists workout_chunks_embedding_idx
  on workout_chunks
  using ivfflat (embedding vector_cosine_ops)
  with (lists = 50);

-- 4. Similarity search function used by the bot
create or replace function match_workouts(
  query_embedding vector(384),
  match_count     int default 5
)
returns table (
  content    text,
  source     text,
  similarity float
)
language sql stable
as $$
  select
    content,
    source,
    1 - (embedding <=> query_embedding) as similarity
  from workout_chunks
  order by embedding <=> query_embedding
  limit match_count;
$$;
