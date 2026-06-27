"""Fetch a Slack thread, clean it, and store it as an embedding for RAG."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .store import Document

if TYPE_CHECKING:
    from .embeddings.base import EmbeddingProvider
    from .llm.base import LLMProvider
    from .store import VectorStore

_CLEAN_SYSTEM = (
    "You clean a Slack thread for knowledge storage. Remove greetings, "
    "acknowledgements (thanks, ok, lol), off-topic chatter, and join/leave noise. "
    "Keep every substantive question, decision, and answer, preserving technical "
    "details verbatim. Do not add commentary. Return only the cleaned thread text."
)


def fetch_thread_text(client, channel_id: str, thread_ts: str) -> tuple[str, int]:
    """Fetch all replies in a thread; return (combined_text, message_count)."""
    resp = client.conversations_replies(channel=channel_id, ts=thread_ts, limit=1000)
    messages = resp.get("messages", [])
    lines = []
    for m in messages:
        text = (m.get("text") or "").strip()
        if text:
            who = m.get("user") or m.get("bot_id") or "unknown"
            lines.append(f"<@{who}>: {text}")
    return "\n".join(lines), len(messages)


def clean_thread(raw_text: str, llm: "LLMProvider") -> str:
    """Use the fast model to strip noise from a thread before embedding."""
    cleaned = llm.generate(system=_CLEAN_SYSTEM, user=raw_text, max_tokens=2000).strip()
    return cleaned or raw_text  # fall back to raw if the model returns nothing


def save_thread(
    client,
    store: "VectorStore",
    embedder: "EmbeddingProvider",
    cleaner: "LLMProvider",
    channel_id: str,
    thread_ts: str,
) -> int:
    """Fetch, clean, embed and store a thread. Returns the message count.

    Re-saving the same thread replaces the previous rows (idempotent), which also
    makes Slack's retry-on-timeout safe.
    """
    raw, count = fetch_thread_text(client, channel_id, thread_ts)
    if not raw:
        return 0

    cleaned = clean_thread(raw, cleaner)
    embedding = embedder.embed_documents([cleaned])[0]

    store.delete(channel_id=channel_id, thread_ts=thread_ts)
    store.add([
        Document(
            channel_id=channel_id,
            thread_ts=thread_ts,
            content=cleaned,
            embedding=embedding,
            metadata={"raw": raw, "messages": count},
        )
    ])
    return count
