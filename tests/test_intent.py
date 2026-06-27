"""Intent detection — pure logic + LLM classification with a fake LLM."""

from app.intent import classify_intent, clean_text, is_empty_mention, is_save_request


class FakeLLM:
    """Minimal LLMProvider stand-in that returns a canned reply."""

    def __init__(self, reply: str) -> None:
        self._reply = reply

    @property
    def model(self) -> str:
        return "fake"

    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str:
        return self._reply


def test_clean_text_strips_mentions():
    assert clean_text("<@U123> hello") == "hello"
    assert clean_text("  <@U1> <@U2> hi ") == "hi"


def test_is_empty_mention():
    assert is_empty_mention("<@U1>")
    assert is_empty_mention("<@U1>   ")
    assert not is_empty_mention("<@U1> save")


def test_is_save_request_keywords():
    assert is_save_request("<@U1> save this thread")
    assert is_save_request("<@U1> please store this")
    assert is_save_request("<@U1> remember this")
    assert not is_save_request("<@U1> how do we deploy?")
    assert not is_save_request("<@U1> tell me a story")  # 'story' must not match 'store'


def test_classify_intent_parses_label():
    assert classify_intent("<@U1> x", FakeLLM("save")) == "save"
    assert classify_intent("<@U1> x", FakeLLM("query")) == "query"
    assert classify_intent("<@U1> x", FakeLLM("unclear")) == "unclear"


def test_classify_intent_defaults_to_unclear():
    assert classify_intent("<@U1> x", FakeLLM("???")) == "unclear"
