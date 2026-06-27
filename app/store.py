"""Vector store backed by Postgres + pgvector.

Works with any Postgres provider that has the pgvector extension installed
(Supabase, Neon, RDS, local, ...). Configured solely by the DATABASE_URL
connection string — no vendor SDK required. To switch providers, change
DATABASE_URL; nothing else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from pgvector.psycopg import Vector, register_vector
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool


@dataclass
class Document:
    """A Slack thread (or chunk) to index."""

    channel_id: str
    thread_ts: str
    content: str
    embedding: list[float]
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    """A row returned by a similarity search (higher similarity = closer)."""

    id: int
    channel_id: str
    thread_ts: str
    content: str
    metadata: dict
    similarity: float


class VectorStore:
    """Stores and searches Slack thread embeddings in Postgres + pgvector."""

    def __init__(self, dsn: str | None = None) -> None:
        dsn = dsn or os.environ["DATABASE_URL"]
        # The pool reuses connections across requests. `configure` runs once per
        # new physical connection so pgvector values map to/from Python.
        self._pool = ConnectionPool(dsn, configure=register_vector, open=False)
        self._pool.open()

    def close(self) -> None:
        self._pool.close()

    def add(self, documents: list[Document]) -> None:
        """Insert documents with their embeddings."""
        rows = [
            (
                d.channel_id,
                d.thread_ts,
                d.content,
                Jsonb(d.metadata),
                Vector(d.embedding),  # plain lists aren't auto-adapted; wrap them
            )
            for d in documents
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                insert into slack_documents
                    (channel_id, thread_ts, content, metadata, embedding)
                values (%s, %s, %s, %s, %s)
                """,
                rows,
            )

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filter: dict | None = None,
    ) -> list[SearchResult]:
        """Return the k most similar documents to the query embedding.

        `filter` matches rows whose `metadata` contains it (jsonb @> filter).
        """
        with self._pool.connection() as conn:
            cur = conn.execute(
                """
                select id, channel_id, thread_ts, content, metadata, similarity
                from match_documents(%s, %s, %s)
                """,
                (Vector(query_embedding), k, Jsonb(filter or {})),
            )
            rows = cur.fetchall()
        return [
            SearchResult(
                id=r[0],
                channel_id=r[1],
                thread_ts=r[2],
                content=r[3],
                metadata=r[4],
                similarity=r[5],
            )
            for r in rows
        ]

    def delete(self, *, channel_id: str, thread_ts: str | None = None) -> int:
        """Delete documents by channel (and optionally a single thread).

        Returns the number of rows deleted.
        """
        with self._pool.connection() as conn:
            if thread_ts is None:
                cur = conn.execute(
                    "delete from slack_documents where channel_id = %s",
                    (channel_id,),
                )
            else:
                cur = conn.execute(
                    "delete from slack_documents where channel_id = %s and thread_ts = %s",
                    (channel_id, thread_ts),
                )
            return cur.rowcount
