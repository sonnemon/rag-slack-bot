"""Slack bot (Events API) mounted on FastAPI.

Flow:
    Slack ──POST /slack/events──► FastAPI ──► Bolt (handlers) ──► reply in the thread

Each mention is routed by intent (see intent.py):
  - empty mention (@bot alone)  → help
  - explicit save keywords      → save the thread (no LLM)
  - otherwise                   → the fast LLM classifies save / query / unclear

Slack requires an HTTP 200 within ~3s, but the LLM work (classify / clean / embed /
answer) can take longer. So any LLM-dependent work runs in a background thread: the
handler returns immediately (Slack gets its 200), and replies are posted with
chat.postMessage when ready. For "query" we post a friendly "searching" message
first, then a second message with the answer.
"""

import os
import threading

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from slack_bolt import App
from slack_bolt.adapter.fastapi import SlackRequestHandler

from .config import create_embedder, create_fast_llm, create_llm, validate_provider_config
from .ingest import save_thread
from .intent import classify_intent, clean_text, is_empty_mention, is_save_request
from .rag import answer_question, format_sources
from .store import VectorStore

load_dotenv()

# Fail fast: refuse to start if the selected AI provider is mis-configured.
validate_provider_config()

# Shared, long-lived dependencies (created once at startup).
embedder = create_embedder()
fast_llm = create_fast_llm()
main_llm = create_llm()
vector_store = VectorStore()

# --- Slack app (Bolt) ---
bolt_app = App(
    token=os.environ["SLACK_BOT_TOKEN"],
    signing_secret=os.environ["SLACK_SIGNING_SECRET"],
)

_HELP = "👋 How can I help? Mention me with *save* inside a thread to store it, or ask a question."
_SEARCHING = "🔎 Searching saved threads…"


def _post(client, channel_id: str, thread_ts: str, text: str) -> None:
    client.chat_postMessage(channel=channel_id, thread_ts=thread_ts, text=text)


def _do_save(client, logger, channel_id, thread_ts, msg_ts) -> None:
    """Fetch, clean, embed and store the thread the mention is in."""
    if not thread_ts:
        _post(client, channel_id, msg_ts, "Mention me *inside a thread* to save it. 🧵")
        return
    try:
        count = save_thread(client, vector_store, embedder, fast_llm, channel_id, thread_ts)
    except Exception:
        logger.exception("Failed to save thread")
        _post(client, channel_id, thread_ts,
              "I couldn't read the thread. Does the bot have the `channels:history` scope?")
        return
    text = (f"✅ Saved this thread ({count} messages)." if count
            else "I didn't find any messages to save in this thread.")
    _post(client, channel_id, thread_ts, text)


def _do_answer(client, logger, channel_id, reply_ts, question) -> None:
    """Answer a question from saved threads: 'searching' message, then the answer."""
    _post(client, channel_id, reply_ts, _SEARCHING)
    try:
        answer, results = answer_question(question, embedder, vector_store, main_llm)
        text = (answer + format_sources(client, results)) if answer \
            else "I don't have anything saved about that yet."
    except Exception:
        logger.exception("Failed to answer")
        text = "Sorry, I hit an error answering that."
    _post(client, channel_id, reply_ts, text)


def _route_with_llm(client, logger, text, channel_id, thread_ts, msg_ts, reply_ts) -> None:
    """Classify the mention with the fast LLM and act on the result."""
    intent = classify_intent(text, fast_llm)
    if intent == "save":
        _do_save(client, logger, channel_id, thread_ts, msg_ts)
    elif intent == "query":
        _do_answer(client, logger, channel_id, reply_ts, clean_text(text))
    else:
        _post(client, channel_id, reply_ts, _HELP)


def _run_async(fn, *args) -> None:
    threading.Thread(target=fn, args=args, daemon=True).start()


@bolt_app.event("app_mention")
def handle_app_mention(event, client, say, logger):
    """Route a mention by intent. LLM-dependent work runs in the background."""
    text = event.get("text", "")
    channel_id = event["channel"]
    msg_ts = event["ts"]
    thread_ts = event.get("thread_ts")  # present only when inside a thread
    reply_ts = thread_ts or msg_ts

    # 1) Just "@bot" with no content — instant reply.
    if is_empty_mention(text):
        say(text=_HELP, thread_ts=reply_ts)
        return

    # 2) Explicit save keywords — fast path, but the save work is still slow → async.
    if is_save_request(text):
        _run_async(_do_save, client, logger, channel_id, thread_ts, msg_ts)
        return

    # 3) Otherwise classify with the LLM and route — all async.
    _run_async(_route_with_llm, client, logger, text, channel_id, thread_ts, msg_ts, reply_ts)


@bolt_app.event("message")
def ignore_message_events(logger):
    """Ignore other messages to avoid warnings about unhandled events."""
    logger.debug("Ignored 'message' event")


# --- FastAPI: exposes the HTTP endpoint Slack calls ---
handler = SlackRequestHandler(bolt_app)
app = FastAPI()


@app.post("/slack/events")
async def slack_events(req: Request):
    """Request URL to configure in Slack: https://YOUR_DOMAIN/slack/events"""
    return await handler.handle(req)


@app.get("/")
def health():
    """Simple health check."""
    return {"status": "ok"}
