"""Context for calls full of details: never cut the caller, and never split an answer from its question.

An experiment, switched on with MANAGER=whole. The default manager (memory/context_manager.py) is unchanged.

A caller answering questions says things like "Two." or "No, the blue one", which mean nothing alone. So:
    system messages, the last few messages, tool calls and tool results    sent as they are
    everything the caller said                                             sent as it is
    older agent messages                                                   only the sentences worth keeping (below)
    short chats (up to SMALL_CHAT tokens, system prompt not counted)       sent untouched

An agent sentence is kept if it asks something, comes right before a question (it often holds the options), or has a
number, a day, a month or a name in it, such as a booking reference. The rest is mostly politeness and explanation.

No model and no embeddings, so it takes well under a millisecond. There is no hard ceiling on size: what the caller
says is never dropped, so a caller who talks a lot costs more.
"""
import os
import re

from memory.fact_classifier import split_sentences
from memory.scorer import text_of
from memory.tiers import count_tokens, message_tokens

SMALL_CHAT = int(os.environ.get("MEMORY_SMALL_CHAT", "1500"))
KEEP_LAST = 4
_DETAIL = re.compile(
    r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|half past"
    r"|quarter (?:past|to)|noon|midday|midnight|tomorrow|tonight|(?:mon|tues|wednes|thurs|fri|satur|sun)day"
    r"|january|february|april|june|july|august|september|october|november|december)\b", re.I)
_NAME = re.compile(r"(?<=[a-z,;:] )(?!I\b)[A-Z][A-Za-z]+")          # a capital letter in mid-sentence


def worth_keeping(text):
    """The sentences of an agent message that a later turn may depend on, in order."""
    sentences = split_sentences(text)
    keep = [("?" in s) or ("?" in after) or bool(_DETAIL.search(s) or _NAME.search(s))
            for s, after in zip(sentences, sentences[1:] + [""])]
    return " ".join(s for s, k in zip(sentences, keep) if k)


def build(messages, small_chat=None, keep_last=KEEP_LAST):
    """Same contract as ContextManager.build: (messages to send, one tier entry per original message)."""
    small_chat = SMALL_CHAT if small_chat is None else small_chat
    sizes = [message_tokens(m) for m in messages]
    small = sum(t for t, m in zip(sizes, messages) if m.get("role") != "system") <= small_chat
    kept, tiers = [], []
    for i, (m, size) in enumerate(zip(messages, sizes)):
        tier, tokens, new = "full", size, m
        if not small and m.get("role") == "assistant" and not m.get("tool_calls") and i < len(messages) - keep_last:
            text = text_of(m)
            short = worth_keeping(text)
            if not short:
                tier, tokens, new = "archived", 0, None
            elif count_tokens(short) < size:
                tier, tokens, new = "summary", count_tokens(short), {**m, "content": short}
        if new is not None:
            kept.append(new)
        tiers.append({"index": i, "role": m.get("role", "user"), "tier": tier, "score": 1.0 if tier == "full" else 0.5,
                      "tokens": tokens, "tokens_full": size, "pinned": False, "critical": False})
    return kept, tiers
