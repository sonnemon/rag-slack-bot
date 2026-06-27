# slack-bot-rag

[![CI](https://github.com/sonnemon/rag-slack-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/sonnemon/rag-slack-bot/actions/workflows/ci.yml)

A Slack bot with Retrieval-Augmented Generation (RAG). Mention it in a thread and
it either **saves the thread** as knowledge or **answers questions** from what was
saved — grounded in your own conversations, with source citations.

Both the **AI provider** (embeddings + generation) and the **database** are
provider-agnostic: switch them with a single environment variable each.

---

## Features

- **Hybrid intent routing** — a keyword fast-path detects "save"; otherwise a fast
  LLM classifies the mention into `save` / `query` / `unclear`.
- **Save threads** — fetches the thread, cleans out noise (greetings, "thanks",
  joins) with a fast model, embeds it, and stores it in Postgres/pgvector.
- **Answer questions** — embeds the question, runs vector similarity search, and
  answers with the main LLM using only the retrieved context, citing the sources.
- **Provider-agnostic** — `PROVIDER=anthropic` (Claude + Voyage) or
  `PROVIDER=openai` (GPT + OpenAI embeddings).
- **Database-agnostic** — any Postgres with pgvector (Supabase, Neon, RDS, local);
  set `DATABASE_URL`, no vendor SDK.
- **Async-safe** — replies are computed in the background so Slack always gets its
  HTTP 200 within ~3s (no retries / duplicate replies).

---

## How it works

```
@bot ...
 ├─ empty (just @bot)         → help
 ├─ keyword (save/store/...)  → save thread            (no LLM)
 └─ otherwise → classify_intent (fast LLM):
       ├─ save    → save thread
       ├─ query   → "🔎 Searching…" then the answer
       └─ unclear → help

save:  thread → clean (fast LLM) → embed → Postgres/pgvector  (dedup by thread)
query: question → embed → vector search → main LLM + context → answer + sources
```

---

## Tech stack

- **FastAPI** + **Uvicorn** — HTTP server
- **Slack Bolt** (Events API) — Slack integration, mounted on FastAPI
- **Postgres + pgvector** via **psycopg** — vector storage
- **Claude** / **GPT** — generation; **Voyage** / **OpenAI** — embeddings

| Provider | Generation | Embeddings | Fast model (default) |
|---|---|---|---|
| `anthropic` | Claude (`claude-opus-4-8`) | Voyage (`voyage-3.5`, 1024d) | `claude-haiku-4-5` |
| `openai` | GPT (`gpt-4o`) | OpenAI (`text-embedding-3-small`, 1024d) | `gpt-4o-mini` |

> Anthropic has no native embeddings API, so the `anthropic` provider uses Voyage
> for embeddings (and therefore needs both `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`).

---

## Project structure

```
.
├── app/                     # application package
│   ├── main.py              # FastAPI + Bolt app, intent routing (async)
│   ├── config.py            # PROVIDER selection + startup validation + factories
│   ├── intent.py            # keyword + LLM intent detection
│   ├── ingest.py            # fetch thread → clean → embed → store
│   ├── rag.py               # retrieve + answer + source citations
│   ├── store.py             # VectorStore (Postgres/pgvector)
│   ├── embeddings/          # agnostic embedding providers (anthropic/voyage, openai)
│   └── llm/                 # agnostic LLM providers (anthropic/claude, openai/gpt)
├── docs/
│   ├── database-migration.md   # DB schema, index, match_documents
│   ├── slack-app-setup.md      # create the Slack app, scopes, Request URL
│   └── extending.md            # add a new embedding/LLM provider
├── .env.example
└── requirements.txt
```

## Documentation

- [docs/slack-app-setup.md](docs/slack-app-setup.md) — create the Slack app, scopes, tokens, Request URL
- [docs/database-migration.md](docs/database-migration.md) — database schema and migration
- [docs/extending.md](docs/extending.md) — add a new embedding/LLM provider

---

## Prerequisites

- Python 3.11+
- A Postgres database with the `pgvector` extension (Supabase, Neon, RDS, local)
- A Slack app (Events API)
- API keys for your chosen provider (see Configuration)

---

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then fill in .env
```

### 3. Apply the database migration

Run the migration that creates the `slack_documents` table, the HNSW index, and the
`match_documents` function. See **[docs/database-migration.md](docs/database-migration.md)**
for the full SQL and how to apply it (SQL Editor, Supabase CLI, or `psql`).

### 4. Create the Slack app

In <https://api.slack.com/apps> → create an app, then:

- **OAuth & Permissions → Bot Token Scopes**: `app_mentions:read`, `chat:write`,
  `channels:history` (add `groups:history` for private channels). Install the app.
- **Event Subscriptions**: set the Request URL to
  `https://YOUR_DOMAIN/slack/events` and subscribe to the `app_mention` bot event.

Full walkthrough (scopes, tokens, where the Request URL goes): see
**[docs/slack-app-setup.md](docs/slack-app-setup.md)**.

---

## Running locally

```bash
# Terminal 1 — the server
.venv/bin/uvicorn app.main:app --reload

# Terminal 2 — a public tunnel (Slack must reach your endpoint)
ngrok http 8000
```

Put `https://<ngrok-subdomain>/slack/events` as the Slack **Request URL**.

> The app fails fast at startup if the selected provider's keys are missing.

---

## Usage

Invite the bot to a channel, then mention it:

- **Save** — inside a thread: `@bot save` (also: store, remember, keep, archive…).
  The bot cleans the thread and stores it.
- **Ask** — `@bot how do we roll back a staging deploy?`
  The bot replies with "🔎 Searching…", then the answer plus source links.
- **Just `@bot`** → a help message.

---

## Development

Tests are fully mocked — no API keys, network, or database needed:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q
```

CI runs the same suite on every push and pull request
(`.github/workflows/ci.yml`).

---

## Configuration

All configuration is via environment variables (see `.env.example`).

| Variable | Required | Description |
|---|---|---|
| `SLACK_BOT_TOKEN` | yes | Bot User OAuth Token (`xoxb-…`) |
| `SLACK_SIGNING_SECRET` | yes | Slack app signing secret |
| `DATABASE_URL` | yes | Postgres connection string (pgvector enabled) |
| `PROVIDER` | yes | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | if `anthropic` | Claude key |
| `VOYAGE_API_KEY` | if `anthropic` | Voyage embeddings key |
| `OPENAI_API_KEY` | if `openai` | OpenAI key (generation + embeddings) |
| `FAST_MODEL` | no | Override the fast/utility model (intent, cleaning) |

> Supabase note: use the **pooler** connection string (host `…pooler.supabase.com`),
> not the direct connection — the direct host is IPv6-only.

---

## Notes & limitations

- Embedding dimension is fixed to **1024** in the DB; both providers are configured
  to output 1024 dims. Changing the model/dimension requires updating the migration.
- The vector store is backend-only; RLS is enabled with no policies (a defense-in-depth
  default on managed providers). A direct `DATABASE_URL` connection bypasses RLS.
- Re-saving a thread replaces its previous rows (idempotent), which also makes Slack's
  retry-on-timeout safe.
