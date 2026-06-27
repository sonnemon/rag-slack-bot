"""Intent detection for bot mentions.

Hybrid approach: cheap keyword matching decides the "save" intent here. The
query-vs-unclear distinction (which needs an LLM) is added together with the RAG
retrieval step. An empty mention (just "@bot") is treated as "unclear".
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm.base import LLMProvider

_MENTION_RE = re.compile(r"<@[A-Z0-9]+>")
_WORD_RE = re.compile(r"[a-z]+")

# English keywords (with common inflections) that signal a "save this thread"
# request. Matched as whole words, so "story" won't trigger "store".
_SAVE_KEYWORDS = frozenset({
    "save", "saves", "saved", "saving",
    "store", "stores", "stored", "storing",
    "remember", "remembers", "remembered",
    "keep", "keeps", "kept",
    "archive", "archives", "archived",
    "bookmark", "bookmarks", "bookmarked",
    "memorize", "memorise", "memorized", "memorised",
    "persist", "persisted",
    "retain", "retained",
    "stash", "stashed",
    "capture", "captured",
    "record", "recorded",
    "index", "indexed",
})


def clean_text(text: str) -> str:
    """Strip user mentions (<@U...>) and surrounding whitespace from a message."""
    return _MENTION_RE.sub("", text or "").strip()


def is_empty_mention(text: str) -> bool:
    """True when the bot is mentioned with no other content (just '@bot')."""
    return clean_text(text) == ""


def is_save_request(text: str) -> bool:
    """True if the (mention-stripped) message asks to save/remember the thread."""
    words = set(_WORD_RE.findall(clean_text(text).lower()))
    return not words.isdisjoint(_SAVE_KEYWORDS)


_CLASSIFY_SYSTEM = (
    "You classify a Slack message addressed to a bot into exactly one category:\n"
    "- save: the user wants to save, store, or remember this thread/conversation.\n"
    "- query: the user is asking a question to be answered from saved knowledge.\n"
    "- unclear: a greeting, nonsense, or no actionable intent.\n"
    "Reply with exactly one word: save, query, or unclear."
)

_INTENTS = ("save", "query", "unclear")


def classify_intent(text: str, llm: "LLMProvider") -> str:
    """Classify a mention into 'save' | 'query' | 'unclear' using the LLM.

    Used as the fallback when the keyword fast-path (is_save_request) does not
    match. Defaults to 'unclear' if the answer can't be parsed.
    """
    answer = llm.generate(system=_CLASSIFY_SYSTEM, user=clean_text(text), max_tokens=5).lower()
    return next((label for label in _INTENTS if label in answer), "unclear")
