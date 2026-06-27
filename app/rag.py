"""RAG answering: retrieve saved threads and answer with the main LLM."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embeddings.base import EmbeddingProvider
    from .llm.base import LLMProvider
    from .store import SearchResult, VectorStore

_SYSTEM = (
    "You answer questions using ONLY the provided context from saved Slack threads. "
    "If the context does not contain the answer, say you don't have that saved yet. "
    "Be concise and accurate, and never invent details. "
    "Answer in the same language as the question."
)


def answer_question(
    question: str,
    embedder: "EmbeddingProvider",
    store: "VectorStore",
    llm: "LLMProvider",
    k: int = 5,
) -> tuple[str, list["SearchResult"]]:
    """Retrieve the top-k saved threads and answer the question from them.

    Returns (answer, results). Answer is "" when nothing is stored yet.
    """
    results = store.search(embedder.embed_query(question), k=k)
    if not results:
        return "", []

    context = "\n\n---\n\n".join(r.content for r in results)
    user = f"Context from saved Slack threads:\n\n{context}\n\nQuestion: {question}"
    answer = llm.generate(system=_SYSTEM, user=user, max_tokens=1024)
    return answer, results


def format_sources(client, results: list["SearchResult"], *, min_similarity: float = 0.3, limit: int = 3) -> str:
    """Build a footer linking the saved threads used (dedup by thread, top matches)."""
    seen: set[tuple[str, str]] = set()
    links: list[str] = []
    for r in results:
        if r.similarity < min_similarity:
            continue
        key = (r.channel_id, r.thread_ts)
        if key in seen:
            continue
        seen.add(key)
        try:
            permalink = client.chat_getPermalink(
                channel=r.channel_id, message_ts=r.thread_ts
            )["permalink"]
        except Exception:
            continue
        links.append(f"<{permalink}|saved thread> ({r.similarity:.0%})")
        if len(links) >= limit:
            break

    return "\n\n_Sources: " + ", ".join(links) + "_" if links else ""
