"""RAG answering + source formatting, all faked (no embeddings/DB/LLM/Slack)."""

from dataclasses import dataclass

from app.rag import answer_question, format_sources


@dataclass
class FakeResult:
    content: str
    channel_id: str
    thread_ts: str
    similarity: float


class FakeEmbedder:
    def embed_query(self, text):
        return [0.1] * 1024

    def embed_documents(self, texts):
        return [[0.1] * 1024 for _ in texts]


class FakeStore:
    def __init__(self, results):
        self._results = results

    def search(self, embedding, k=5, filter=None):
        return list(self._results)


class FakeLLM:
    def __init__(self, reply="ANSWER"):
        self.reply = reply
        self.calls = []

    @property
    def model(self):
        return "fake"

    def generate(self, *, system, user, max_tokens=1024):
        self.calls.append(user)
        return self.reply


class FakePermalinkClient:
    def chat_getPermalink(self, channel, message_ts):
        return {"permalink": f"https://x/{channel}/{message_ts}"}


def test_answer_question_with_results():
    results = [FakeResult("context about deploy", "C1", "t1", 0.7)]
    llm = FakeLLM("Run uvicorn")
    answer, got = answer_question("how to deploy?", FakeEmbedder(), FakeStore(results), llm)
    assert answer == "Run uvicorn"
    assert got == results
    assert "context about deploy" in llm.calls[0]  # retrieved content fed as context


def test_answer_question_no_results():
    answer, got = answer_question("anything", FakeEmbedder(), FakeStore([]), FakeLLM())
    assert answer == ""
    assert got == []


def test_format_sources_dedup_threshold_limit():
    results = [
        FakeResult("a", "C1", "t1", 0.9),
        FakeResult("a", "C1", "t1", 0.8),  # duplicate thread → skipped
        FakeResult("b", "C1", "t2", 0.5),
        FakeResult("c", "C1", "t3", 0.1),  # below min_similarity → skipped
    ]
    footer = format_sources(FakePermalinkClient(), results)
    assert "t1" in footer and "t2" in footer
    assert "t3" not in footer
    assert footer.count("saved thread") == 2


def test_format_sources_empty_when_nothing_relevant():
    results = [FakeResult("c", "C1", "t3", 0.1)]
    assert format_sources(FakePermalinkClient(), results) == ""
