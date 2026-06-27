"""Save pipeline — fetch → clean → embed → store, all faked (no Slack/LLM/DB)."""

from app.ingest import clean_thread, fetch_thread_text, save_thread
from app.store import Document


class FakeReplies:
    def __init__(self, messages):
        self._messages = messages

    def conversations_replies(self, channel, ts, limit=1000):
        return {"messages": self._messages}


class FakeEmbedder:
    def embed_documents(self, texts):
        self.last = texts
        return [[0.1] * 1024 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 1024


class FakeCleaner:
    def __init__(self, out="CLEANED"):
        self.out = out

    @property
    def model(self):
        return "fake"

    def generate(self, *, system, user, max_tokens=1024):
        return self.out


class FakeStore:
    def __init__(self):
        self.deleted = []
        self.added = []

    def add(self, docs):
        self.added.extend(docs)

    def delete(self, *, channel_id, thread_ts=None):
        self.deleted.append((channel_id, thread_ts))
        return 0


def test_fetch_thread_text_skips_empty_messages():
    client = FakeReplies([
        {"user": "U1", "text": "hello"},
        {"user": "U2", "text": ""},
        {"subtype": "channel_join", "user": "U3", "text": ""},
        {"user": "U2", "text": "world"},
    ])
    text, count = fetch_thread_text(client, "C1", "ts1")
    assert count == 4               # total messages
    assert "hello" in text and "world" in text
    assert text.count("\n") == 1    # only 2 non-empty lines


def test_clean_thread_falls_back_to_raw_when_empty():
    assert clean_thread("raw text", FakeCleaner(out="")) == "raw text"
    assert clean_thread("raw text", FakeCleaner(out="cleaned")) == "cleaned"


def test_save_thread_pipeline():
    client = FakeReplies([
        {"user": "U1", "text": "How do we deploy?"},
        {"user": "U2", "text": "run uvicorn"},
    ])
    embedder = FakeEmbedder()
    store = FakeStore()
    count = save_thread(client, store, embedder, FakeCleaner(out="CLEANED"), "C1", "ts1")

    assert count == 2
    assert embedder.last == ["CLEANED"]          # the cleaned text was embedded
    assert store.deleted == [("C1", "ts1")]      # dedup: delete before add
    assert len(store.added) == 1

    doc = store.added[0]
    assert isinstance(doc, Document)
    assert doc.content == "CLEANED"
    assert doc.channel_id == "C1" and doc.thread_ts == "ts1"
    assert doc.metadata["messages"] == 2
    assert "How do we deploy?" in doc.metadata["raw"]


def test_save_thread_empty_returns_zero():
    store = FakeStore()
    count = save_thread(FakeReplies([]), store, FakeEmbedder(), FakeCleaner(), "C1", "ts1")
    assert count == 0
    assert store.added == []
