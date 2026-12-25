"""Greedy fill: keep the highest scoring messages that fit the token budget."""
import json
import os
import re

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text):
        return len(_ENC.encode(text)) + 4              # +4 ~ per-message overhead
except Exception:                                      # tiktoken missing or no network for its files
    def count_tokens(text):
        return len(text) // 4 + 4                      # same rough guess main.py uses

from memory.scorer import text_of, importance, PIN_FLOOR, PIN_IMPORTANCE
from memory.fact_classifier import split_sentences

SUMMARY_MAX_TOKENS = 30
# Coverage first: give every candidate its cheapest form, then upgrade the best ones to full text with what
# is left. Without it the budget is spent on full text and the lower scoring messages jump straight to
# archived (no summaries or gists ever appear). Set MEMORY_COVERAGE=0 for the old full-first behaviour.
COVERAGE_FIRST = os.environ.get("MEMORY_COVERAGE", "1").strip().lower() not in ("0", "off", "false", "no")
GIST_WORDS = 8             # gist = the first few words, for messages a summary cannot shrink

# Dynamic budget: stated facts live in a pinned lane ON TOP of the base budget, so the effective budget is
#   base + pinned tokens   (never more than base + PIN_CAP)
# It grows with the number of facts the user states, not with how long the call runs.
PIN_CAP = int(os.environ.get("MEMORY_PIN_CAP", "500"))
PIN_FULL_MAX = 45          # a pinned message longer than this is cut down to the sentences that state a fact
PIN_SHORT_MAX = 90         # ...and those sentences together may take this many tokens
SUPERSEDE_SIM = 0.5        # an ordinary pin this similar (word overlap) to a later one is replaced by it
# Critical facts (health, allergy, safety) rank first in the lane, are never evicted by ordinary facts and are
# never merged. They qualify for the lane even when the scorer's importance misses them.
CRITICAL = re.compile(
    r"(\ballerg|\banaphyl|\bheart\b|\bcardiac|\bpacemaker|\bdiabet|\basthma|\bepilep|\bseizure"
    r"|\bpregnan|\bmedication|\bprescri|\bcancer|\bmigraine"
    r"|\bi (have|got|suffer from|am on|take)\b.{0,40}\b(disease|condition|disorder|syndrome|intoleran\w*))",
    re.I,
)
LAST_INFO = {}             # the last build's budget details, read by main.py for /debug/state


_FILLER = {"sure", "okay", "ok", "of course", "certainly", "absolutely", "great question",
           "got it", "noted", "alright", "right", "yes", "yeah", "no problem", "happy to help",
           "good question", "understood", "thanks", "thank you", "hello", "hi"}


def _is_filler(sentence):
    words = re.sub(r"[^\w\s']", "", sentence.lower()).split()
    return len(words) <= 2 or " ".join(words) in _FILLER


def first_sentence(text, max_tokens=SUMMARY_MAX_TOKENS):
    """Cheap summary: the first sentence that says something, capped in length. No LLM.

    Skips filler openers like "Sure." or "Great question!" so the summary keeps content.
    Falls back to the very first sentence if everything looks like filler.
    """
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
    if not sentences:
        return ""
    s = next((x for x in sentences if not _is_filler(x)), sentences[0])
    words = s.split()
    while len(words) > 3 and count_tokens(" ".join(words)) > max_tokens:
        words = words[: int(len(words) * 0.8)]
    return " ".join(words)


def gist(text, max_words=GIST_WORDS):
    """Last-resort shrink for a message the summary cannot shorten (typically one short sentence):
    keep the first few words and cut the rest. No LLM."""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def _words(text):
    out = {}
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        if len(w) > 2:
            out[w] = out.get(w, 0) + 1
    return out


def _wcos(a, b):
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _clip(text, max_tokens):
    words = text.split()
    while len(words) > 3 and count_tokens(" ".join(words)) > max_tokens:
        words = words[: int(len(words) * 0.8)]
    return " ".join(words)


def pin_text(text, fact_sentences=(), max_tokens=None):
    """Short form for a pinned fact: the whole message if it is short, otherwise every sentence in it that states
    a fact, in the order they were said.

    fact_sentences: the sentences the learned classifier flagged (the scorer passes them on). Choosing with the
    regex alone once kept "my rent is 900 a month" and cut "shellfish puts me in hospital" from the same message.
    When the facts do not all fit max_tokens, health facts go first, then the strongest regex matches."""
    if max_tokens is None:
        max_tokens = PIN_SHORT_MAX
    if count_tokens(text) <= PIN_FULL_MAX:
        return text
    sentences = split_sentences(text)
    flagged = set(fact_sentences)
    imp = [importance(x, "user") for x in sentences]
    facts = [k for k, x in enumerate(sentences) if x in flagged or CRITICAL.search(x) or imp[k] >= PIN_IMPORTANCE]
    order = sorted(facts or range(len(sentences)),
                   key=lambda k: (bool(CRITICAL.search(sentences[k])), sentences[k] in flagged, imp[k], -k), reverse=True)
    if not facts:
        order = order[:1]                                  # nothing stands out: the single most fact-like sentence
    chosen = {order[0]: _clip(sentences[order[0]], max_tokens)}
    for k in order[1:]:
        trial = {**chosen, k: sentences[k]}
        if count_tokens(" ".join(trial[j] for j in sorted(trial))) <= max_tokens:
            chosen = trial
    return " ".join(chosen[k] for k in sorted(chosen))


def tool_groups(messages):
    """Tool calls and their results, which must be sent or dropped together: a call without its result (or a result
    without its call) is rejected by some model APIs. Returns [(members, anchor), ...]: members are message indexes
    (the assistant message with tool_calls, then its results), anchor is the user message that led to the call, or
    None. A stray result with no matching call is a group of its own."""
    groups, by_id = [], {}
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i - 1
            while j >= 0 and (messages[j].get("role") == "tool" or messages[j].get("tool_calls")):
                j -= 1                                     # chained calls all lead back to the same user message
            anchor = j if j >= 0 and messages[j].get("role") == "user" else None
            g = ([i], anchor)
            groups.append(g)
            by_id.update({c.get("id"): g for c in m["tool_calls"]})
        elif m.get("role") == "tool":
            g = by_id.get(m.get("tool_call_id"))
            if g:
                g[0].append(i)
            else:
                groups.append(([i], None))
    return groups


def message_tokens(m):
    """Cost of one message, including the arguments of any tool calls."""
    calls = m.get("tool_calls")
    return count_tokens(text_of(m) + (json.dumps(calls) if calls else ""))


def fill_budget(messages, scores, budget, keep_last=4):
    """Returns (kept_messages_in_original_order, tiers).

    Protected (always sent in full): every system message and the last `keep_last` messages.
    Everything else competes by score:
      full text, else first-sentence summary, else a gist (first few words), else archived (dropped).
    With COVERAGE_FIRST (default) everyone gets their cheapest form first and the best are then upgraded.
    A tool call and its results are sent or archived as one unit (see tool_groups). Only the results can be shortened.
    """
    n = len(messages)
    texts = [text_of(m) for m in messages]
    full_tok = [message_tokens(m) for m in messages]

    protected = {i for i, m in enumerate(messages) if m.get("role") == "system"}
    protected |= set(range(max(0, n - keep_last), n))
    groups = tool_groups(messages)
    for members, anchor in groups:                         # the recent tail must not cut a tool exchange in half
        if protected & set(members):
            protected |= set(members) | ({anchor} if anchor is not None else set())
    groups = [g for g in groups if not protected & set(g[0])]
    in_group = {i for members, _ in groups for i in members}

    tier = {i: "full" for i in protected}
    used = sum(full_tok[i] for i in protected)
    sent_text = {i: texts[i] for i in protected}
    sent_tok = {i: full_tok[i] for i in protected}

    # ---- pinned lane (on top of the base budget) -------------------------------------------------
    global LAST_INFO
    pin_idx = [i for i in range(n) if i not in protected and messages[i].get("role") == "user"
               and texts[i].strip() and (CRITICAL.search(texts[i]) or scores[i]["importance"] >= PIN_IMPORTANCE)]
    crit = {i: bool(CRITICAL.search(texts[i])) for i in pin_idx}
    pwords = {i: _words(texts[i]) for i in pin_idx}
    overflow = set()
    for j in pin_idx:                                      # a repeated or updated ordinary fact replaces the old one
        for i in pin_idx:
            if i < j and not crit[i] and i not in overflow and _wcos(pwords[i], pwords[j]) >= SUPERSEDE_SIM:
                overflow.add(i)
    ranked = sorted((i for i in pin_idx if i not in overflow),
                    key=lambda i: (crit[i], scores[i]["importance"], i), reverse=True)
    pinned, pinned_used = {}, 0
    pin_short = {i: pin_text(texts[i], scores[i].get("fact_sentences", ())) for i in pin_idx}
    for i in ranked:
        short = pin_short[i]
        short_tok = full_tok[i] if short == texts[i] else count_tokens(short)
        g = gist(short)
        g_tok = count_tokens(g)
        if pinned_used + short_tok <= PIN_CAP:
            form = ("full" if short == texts[i] else "summary", short, short_tok)
        elif pinned_used + g_tok <= PIN_CAP:
            form = ("gist", g, g_tok)                      # compress before evicting
        else:
            overflow.add(i)                                # back to the working pool (can return on a match)
            continue
        pinned[i] = form
        pinned_used += form[2]
        tier[i], sent_text[i], sent_tok[i] = form
    LAST_INFO = {"base_budget": budget, "pin_cap": PIN_CAP, "pinned_tokens": pinned_used,
                 "pinned_count": len(pinned), "critical_count": sum(1 for i in pinned if crit[i]),
                 "pin_overflow": len(overflow), "effective_budget": budget + pinned_used}

    candidates = sorted((i for i in range(n) if i not in protected and i not in pinned and i not in in_group),
                        key=lambda i: scores[i]["score"], reverse=True)

    def forms(i):
        """The ways message i can be sent, biggest first: (tier, text, tokens)."""
        out = [("full", texts[i], full_tok[i])]
        short = pin_short[i] if i in pin_short else first_sentence(texts[i])   # a fact keeps its fact
        short_tok = count_tokens(short)
        if short and short_tok < full_tok[i]:
            out.append(("summary", short, short_tok))
        # Gists are chopped mid-sentence, so only the user's own messages get one. Showing the model many
        # truncated ASSISTANT turns invites it to imitate them (cut-off answers); those summarise or archive.
        if messages[i].get("role") == "user":
            g = gist(short if i in pin_short else texts[i])
            g_tok = count_tokens(g)
            if g and g_tok < out[-1][2]:
                out.append(("gist", g, g_tok))
        return out

    def take_biggest(i):
        for t, txt, tok in forms(i):                       # biggest form that fits
            if used_box[0] + tok <= budget:
                tier[i], sent_text[i], sent_tok[i] = t, txt, tok
                used_box[0] += tok
                return
        tier[i] = "archived"
        sent_tok[i] = 0

    short_result = {i: first_sentence(texts[i]) for g, _ in groups for i in g if messages[i].get("role") == "tool"}

    def place_group(members, anchor, shorten):
        """Send a tool exchange whole or not at all, along with the user message that led to it if that has no place
        yet. shorten: cut each result to its first sentence. The calls are never cut."""
        plan = {i: ("full", texts[i], full_tok[i]) for i in members}
        if shorten:
            for i in members:
                if i in short_result and count_tokens(short_result[i]) < full_tok[i]:
                    plan[i] = ("summary", short_result[i], count_tokens(short_result[i]))
        if anchor is not None and anchor not in tier:
            plan[anchor] = forms(anchor)[-1]
        cost = sum(tok - sent_tok.get(i, 0) for i, (_, _, tok) in plan.items())
        if used_box[0] + cost <= budget and (anchor is None or tier.get(anchor) != "archived"):
            for i, (t, txt, tok) in plan.items():
                tier[i], sent_text[i], sent_tok[i] = t, txt, tok
            used_box[0] += cost
        elif members[0] not in tier:
            for i in members:
                tier[i], sent_tok[i] = "archived", 0

    def group_score(g):
        return max(scores[i]["score"] for i in g[0])

    used_box = [used]
    if COVERAGE_FIRST:
        # Facts and strongly relevant messages (score >= PIN_FLOOR) keep full-first treatment: shrinking a
        # stated fact to a gist would throw the fact away. Everything else gets coverage first.
        priority = [i for i in candidates if scores[i]["score"] >= PIN_FLOOR]
        rest = [i for i in candidates if scores[i]["score"] < PIN_FLOOR]
        for i in priority:
            take_biggest(i)
        # Pass 1: the rest, best score first, in their cheapest form while the budget lasts.
        # Tool exchanges take their turn by score too, then get their full results back before anything else grows.
        opts = {i: forms(i) for i in rest}
        units = [(scores[i]["score"], i, None) for i in rest] + [(group_score(g), g[0][0], g) for g in groups]
        for _, i, g in sorted(units, key=lambda u: -u[0]):
            if g:
                place_group(*g, shorten=True)
            elif i not in tier:                            # a tool exchange may already have brought this one in
                t, txt, tok = opts[i][-1]
                if used_box[0] + tok <= budget:
                    tier[i], sent_text[i], sent_tok[i] = t, txt, tok
                    used_box[0] += tok
                else:
                    tier[i] = "archived"
                    sent_tok[i] = 0
        for g in sorted(groups, key=group_score, reverse=True):
            if tier[g[0][0]] != "archived":
                place_group(*g, shorten=False)
        used = used_box[0]
        # Pass 2: best score first, upgrade to the biggest form that still fits.
        for i in rest:
            if tier[i] == "archived":
                continue
            for t, txt, tok in opts[i]:                    # biggest first
                if tok <= sent_tok[i]:
                    break                                  # nothing bigger left
                if used - sent_tok[i] + tok <= budget:
                    used += tok - sent_tok[i]
                    tier[i], sent_text[i], sent_tok[i] = t, txt, tok
                    break
    else:
        for i in candidates:
            take_biggest(i)
        for g in sorted(groups, key=group_score, reverse=True):
            place_group(*g, shorten=False)

    kept, tiers = [], []
    for i, m in enumerate(messages):
        if tier[i] != "archived":
            new = dict(m)
            if tier[i] in ("summary", "gist"):
                new["content"] = sent_text[i]
            kept.append(new)
        tiers.append({
            "index": i,
            "role": m.get("role", "user"),
            "tier": tier[i],
            "score": round(scores[i]["score"], 3),
            "tokens": sent_tok[i],            # tokens actually sent (0 if archived)
            "tokens_full": full_tok[i],       # tokens in the original message
            "pinned": i in pinned,            # stored in the pinned-facts lane (on top of the base budget)
            "critical": bool(i in pinned and crit.get(i)),
        })
    return kept, tiers
