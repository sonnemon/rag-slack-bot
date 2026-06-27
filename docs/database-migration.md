# Database Migration — Slack RAG storage

This project stores Slack threads as vector embeddings in **any Postgres database
with the [pgvector](https://github.com/pgvector/pgvector) extension** (Supabase,
Neon, AWS RDS, local Postgres, ...) and retrieves them by semantic similarity for
the RAG pipeline.

The app connects with a plain Postgres driver (`psycopg`) using a single
`DATABASE_URL` connection string — there is no vendor SDK or lock-in. To switch
providers, change `DATABASE_URL` and apply this same migration.

This document describes the one migration you must apply to a fresh database
before running the bot.

---

## What the migration creates

| Object | Type | Purpose |
|---|---|---|
| `vector` | extension | pgvector — adds the `vector` type and similarity operators. Installed in the `extensions` schema. |
| `public.slack_documents` | table | One row per indexed Slack thread/chunk + its embedding. |
| `slack_documents_channel_thread_idx` | btree index | Fast lookup / dedup by `(channel_id, thread_ts)`. |
| `slack_documents_embedding_idx` | HNSW index | Approximate nearest-neighbour search over `embedding` (cosine). |
| `public.match_documents(...)` | function | Similarity search used by the retrieval step. |
| RLS on `slack_documents` | policy state | Row Level Security enabled with **no policies** — backend-only access. |

### Table schema

| Column | Type | Notes |
|---|---|---|
| `id` | `bigint` | Identity primary key. |
| `channel_id` | `text` | Slack channel ID. |
| `thread_ts` | `text` | Slack thread root timestamp. |
| `content` | `text` | The thread text (or chunk) that gets embedded. |
| `metadata` | `jsonb` | Arbitrary extra data (permalink, author, …). Default `{}`. |
| `embedding` | `vector(1024)` | The embedding vector. |
| `created_at` | `timestamptz` | Insert timestamp. Default `now()`. |

> **Embedding dimension must match your embedding provider.** The column is
> `vector(1024)` because the default provider (`anthropic` → Voyage `voyage-3.5`)
> outputs 1024-dim vectors. If you change the model/dimension in the embeddings
> package, update this column (and the `match_documents` signature) to match.

---

## Prerequisites

- A Supabase project.
- The `vector` extension available (it is, on all Supabase projects).

---

## How to apply

Pick **one** of the following.

### Option A — Supabase SQL Editor (simplest)

1. Open your project → **SQL Editor**.
2. Paste the full SQL from [The migration SQL](#the-migration-sql) below.
3. Run it.

### Option B — Supabase CLI

```bash
# Save the SQL below as supabase/migrations/0001_create_slack_documents_rag.sql
supabase db push
```

### Option C — psql / any Postgres client

```bash
psql "$SUPABASE_DB_URL" -f 0001_create_slack_documents_rag.sql
```

---

## The migration SQL

```sql
-- pgvector extension (Supabase convention: install in the `extensions` schema)
create extension if not exists vector with schema extensions;

-- One row per indexed Slack thread/chunk
create table public.slack_documents (
    id          bigint generated always as identity primary key,
    channel_id  text        not null,
    thread_ts   text        not null,
    content     text        not null,
    metadata    jsonb       not null default '{}'::jsonb,
    embedding   extensions.vector(1024) not null,  -- matches voyage-3.5 output dim
    created_at  timestamptz not null default now()
);

-- Lookup/dedup by thread
create index slack_documents_channel_thread_idx
    on public.slack_documents (channel_id, thread_ts);

-- Approximate nearest-neighbour index for cosine similarity (HNSW)
create index slack_documents_embedding_idx
    on public.slack_documents
    using hnsw (embedding extensions.vector_cosine_ops);

-- Similarity search used by the RAG retrieval step
create or replace function public.match_documents(
    query_embedding extensions.vector(1024),
    match_count int default 5,
    filter jsonb default '{}'::jsonb
)
returns table (
    id         bigint,
    channel_id text,
    thread_ts  text,
    content    text,
    metadata   jsonb,
    similarity float
)
language plpgsql
stable
security invoker
set search_path = extensions, public
as $$
begin
    return query
    select
        d.id,
        d.channel_id,
        d.thread_ts,
        d.content,
        d.metadata,
        1 - (d.embedding <=> query_embedding) as similarity
    from public.slack_documents d
    where d.metadata @> filter
    order by d.embedding <=> query_embedding
    limit match_count;
end;
$$;

-- Backend-only table: enable RLS with no policies.
-- The service_role / secret key (used by the bot) bypasses RLS; anon gets nothing.
alter table public.slack_documents enable row level security;
```

---

## `match_documents` usage

`match_documents` returns the most similar rows, ordered by cosine similarity
(`1 - cosine_distance`, so higher is more similar).

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `query_embedding` | `vector(1024)` | — | The query vector to search with. |
| `match_count` | `int` | `5` | Max rows to return. |
| `filter` | `jsonb` | `{}` | Only match rows whose `metadata` contains this object (`@>`). |

Called from the app with `psycopg` (see `app/store.py`):

```python
from pgvector.psycopg import Vector

cur = conn.execute(
    "select id, content, metadata, similarity "
    "from match_documents(%s, %s, %s)",
    (Vector(query_vector), 5, Jsonb({"channel_id": "C123"})),  # filter is optional
)
```

> `query_vector` must be wrapped in `pgvector.psycopg.Vector(...)` — psycopg does
> not auto-adapt a plain Python list to the `vector` type.

---

## Required environment variables

See `.env.example`. For the database the bot needs a single variable:

| Variable | Notes |
|---|---|
| `DATABASE_URL` | Postgres connection string, e.g. `postgresql://user:password@host:5432/dbname`. Works with any pgvector-enabled Postgres. Keep it server-side only (it contains the DB password). |

Where to get it:

- **Supabase** — Project Settings → Database → Connection string (use the pooler for serverless/short-lived workloads).
- **Neon** — Dashboard → Connection string (ready to paste).
- **RDS / local** — your standard Postgres URL.

---

## Notes

- **Why RLS with no policies?** It's a defense-in-depth default for managed
  providers (like Supabase) that also expose a REST/anon API over the same
  database: with RLS on and no policies, that anon API can't read or write the
  table. When the bot connects directly via `DATABASE_URL` as the table owner,
  RLS is bypassed automatically, so it does not affect the backend. On a plain
  Postgres with no REST layer you can drop this line if you prefer.
- **Re-running is safe-ish.** `create extension if not exists` is idempotent, but
  `create table` / `create index` are not — drop the objects first if you need to
  re-apply, or wrap changes in a new migration.
- **Changing the embedding model** changes the vector dimension. If you switch
  away from `voyage-3.5` / 1024 dims, update both the `embedding` column type and
  the `match_documents` `query_embedding` parameter, then re-embed existing rows.
```
