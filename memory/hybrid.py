"""Hybrid context: keep the whole chat, and repeat the pinned facts next to the current question.

Trimming changes the start of the prompt from turn to turn, so the provider's prompt cache rarely matches it. This
does the opposite: everything already sent stays byte for byte the same (cheap to resend when it is cached) and the
facts that must not be missed are repeated at the end, inside the newest user message.

They go in the user message, not in a new system message, because Gemini moves system messages to the front of the
prompt, which would change the start of it and lose the cache. The notes are rebuilt every turn and never become part
of the history, so the next turn still starts with the same text.

An experiment for bench/live_compare.py. The proxy does not use it.
"""
from memory.scorer import text_of

HEADER = "[Notes from earlier in this call. If two notes disagree, the later one is right.]"


def pinned_facts(cm, messages, budget=1500):
    """The pinned lane of the memory manager, as text, oldest first."""
    kept, tiers = cm.build(messages, budget)
    sent = [t for t in tiers if t["tier"] != "archived"]
    return [text_of(m) for m, t in zip(kept, sent) if t["pinned"]]


def build_hybrid(cm, messages, budget=1500):
    """Returns the full message list with the pinned facts added to the last user message. `messages` is unchanged."""
    facts = pinned_facts(cm, messages, budget)
    if not facts or messages[-1].get("role") != "user":
        return list(messages)
    notes = "\n".join([HEADER, *(f"- {f}" for f in facts)])
    return messages[:-1] + [{**messages[-1], "content": f"{notes}\n\n{text_of(messages[-1])}"}]
