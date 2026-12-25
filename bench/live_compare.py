"""Live test: is trimming worth it once the provider caches prompts? Real model, real cost, real delay.

Three ways of sending the same conversation, turn by turn:
    full     everything, every turn. The start of the prompt never changes, so the provider can cache it.
    trimmed  the memory manager, as the proxy runs it. Far fewer tokens, but the start keeps changing.
    hybrid   everything, plus the pinned facts repeated next to the current question (memory/hybrid.py).

Setup: put your key in a file called .env in the repo root (git ignores it):
    GEMINI_API_KEY=your_key

    python -m bench.live_compare --check     # a few requests: does the key work, and does caching show up?
    python -m bench.live_compare --quick     # one 30-turn conversation, to see it all work
    python -m bench.live_compare             # the real run: 2 conversations of 70 turns
    python -m bench.live_compare --resume    # carry on with the last run after a daily limit, a crash or Ctrl+C
    python -m bench.live_compare --summary   # mark the last run again and print it, no requests
    python -m bench.live_compare --fake      # no key and no cost: made-up replies and a simulated cache

The real run is sized for a free key, reported to allow 15 requests a minute and 500 a day. It slows itself down to
stay under the first. If it meets the second it stops, and --resume carries on the next day.

How it is kept fair
- All three get the same history. The agent's replies in it are the ones the `full` run produced.
- Each run starts its system message with its own random tag, so no way of sending can use another one's cache.
- Every turn asks all three, in random order, so a slow spell at the provider hits them equally.
- It calls the model directly with no racing or hedging. The manager's own time is measured and added to the delay.
- Cost comes from the token counts the provider reports, cached tokens included, at the paid prices. On a free key you
  are not charged, and the numbers say what the same calls would cost.
- The system prompt is the size a real agent has, and the agent gives full answers, so calls grow past the caching
  minimum. In short calls with short answers there is little to trim and nothing to cache, so all three cost the same.
- The proxy's 1500-token budget assumes a system prompt of about 700 tokens. This one is longer, so the budget is raised
  by the difference and trimming keeps the same room for the conversation.

Each run writes bench/live_runs/<time>/: meta.json, requests.jsonl (one line per request, with the reply),
conversation_<k>.json and summary.md. Your key is never written.
"""
import argparse
import collections
import glob
import json
import os
import random
import statistics as st
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import httpx

from bench.accuracy import wilson
from bench.conversation import REFUSAL_PHRASES
from bench.live_conversation import FACT_SETS, N_TURNS, SYSTEM, build, known_by, mentions

ARMS = ("full", "trimmed", "hybrid")
API = "https://generativelanguage.googleapis.com/v1beta/models"
PROXY_SYSTEM_TOKENS = 700      # what the proxy's default budget allows for the system prompt
RETRY = (429, 500, 502, 503, 504)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_key():
    """GEMINI_API_KEY from the environment, else from .env in the repo root."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    path = os.path.join(ROOT, ".env")
    if not key and os.path.exists(path):
        with open(path, encoding="utf-8-sig") as fh:
            for line in fh:
                name, _, value = line.partition("=")
                if name.strip() == "GEMINI_API_KEY":
                    key = value.strip().strip("\"'")
    return key


# ---- the model --------------------------------------------------------------------------------------
class Stop(Exception):
    """The run cannot go on now. Everything so far is saved, and --resume carries on from there."""


class Throttle:
    """Keeps under the requests and tokens allowed per minute. Waits before a request, so delay figures are unaffected."""
    def __init__(self, rpm, tpm, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep, self.sent = rpm, tpm, clock, sleep, collections.deque()

    def wait(self, tokens):
        while True:
            now = self.clock()
            while self.sent and now - self.sent[0][0] >= 60:
                self.sent.popleft()
            if not self.sent or (len(self.sent) < self.rpm and sum(t for _, t in self.sent) + tokens <= self.tpm):
                self.sent.append((now, tokens))
                return
            self.sleep(max(0.05, 60 - (now - self.sent[0][0])))


def quota(error_text):
    """From a 429 body: (is it a daily limit, seconds the provider asks us to wait)."""
    try:
        body = json.loads(error_text)
        details = (body[0] if isinstance(body, list) else body)["error"].get("details", [])
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False, 0.0
    daily = any("PerDay" in v.get("quotaId", "") for d in details for v in d.get("violations", []))
    waits = [str(d["retryDelay"]).rstrip("s") for d in details if "retryDelay" in d]
    return daily, max((float(w) for w in waits if w.replace(".", "", 1).isdigit()), default=0.0)


class Gemini:
    """Gemini's own API rather than the OpenAI-compatible one, because it documents a count of cached tokens."""
    def __init__(self, key, model, thinking, max_output, throttle):
        self.throttle = throttle
        self.model, self.thinking, self.max_output = model, thinking, max_output
        self.http = httpx.Client(timeout=httpx.Timeout(60, connect=10), headers={"x-goog-api-key": key})

    def body(self, messages):
        config = {"maxOutputTokens": self.max_output}
        if self.thinking:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking}
        return {"systemInstruction": {"parts": [{"text": m["content"]} for m in messages if m["role"] == "system"]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                             for m in messages if m["role"] != "system"],
                "generationConfig": config}

    def ask(self, arm, messages):
        body, err, wait = self.body(messages), None, 0.0
        size = sum(len(m["content"]) for m in messages) // 4
        for attempt in range(7):
            if attempt:
                time.sleep(max(wait, min(60, 2 ** attempt)) + random.random())
            self.throttle.wait(size)
            wait = 0.0
            t0, ttft, text, usage, finish = time.perf_counter(), None, [], {}, None
            try:
                with self.http.stream("POST", f"{API}/{self.model}:streamGenerateContent?alt=sse", json=body) as r:
                    if r.status_code != 200:
                        text = r.read().decode(errors="replace")
                        err = f"HTTP {r.status_code}: {text[:300]}"
                        if r.status_code == 429:
                            daily, wait = quota(text)
                            if daily:
                                raise Stop("the key's daily limit is used up. It resets at midnight Pacific time, 8 am in the UK. "
                                           "Carry on after that with --resume")
                        if r.status_code in RETRY:
                            continue
                        break
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        chunk = json.loads(line[5:])
                        usage = chunk.get("usageMetadata") or usage
                        for c in chunk.get("candidates") or []:
                            finish = c.get("finishReason") or finish
                            new = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts") or []
                                          if not p.get("thought"))
                            if new and ttft is None:
                                ttft = (time.perf_counter() - t0) * 1000
                            text.append(new)
            except (httpx.HTTPError, ValueError) as e:
                err = repr(e)[:300]
                continue
            if ttft is None or "promptTokenCount" not in usage:
                err = f"no text or no token counts (finish reason: {finish})"
                continue
            return dict(reply="".join(text).strip(), ttft_ms=round(ttft, 1), attempts=attempt + 1, finish=finish, error=None,
                        total_ms=round((time.perf_counter() - t0) * 1000, 1), prompt_tokens=usage["promptTokenCount"],
                        cached_tokens=usage.get("cachedContentTokenCount", 0),
                        output_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0))
        return dict(reply="", attempts=attempt + 1, error=err)


class Fake:
    """No network. Caches like the docs describe (same start as an earlier prompt, above a minimum) and always hits, so
    it flatters caching. It answers a recall question if the answer is in the prompt. It measures no real delay."""
    MIN_CACHE = 4096

    def __init__(self, count):
        self.count, self.last = count, {}

    def ask(self, arm, messages):
        same = 0
        for a, b in zip(self.last.get(arm, []), messages):
            if a != b:
                break
            same += self.count(b["content"])
        self.last[arm] = messages
        seen = " ".join(m["content"] for m in messages)
        fact = next((f for f in self.facts if messages[-1]["content"].endswith(f["ask"])), None)
        if fact:
            hit = next((k for k in fact["keys"] if mentions(seen, [k])), None)
            reply = f"You told me it was {hit}." if hit else "I don't know, sorry."
        else:
            reply = "Good question. " + " ".join(random.Random(len(messages)).choices(
                "the main idea here is simple and most people get one small part of it wrong at first".split(), k=110))
        return dict(reply=reply, ttft_ms=0.0, total_ms=0.0, attempts=1, finish="STOP", error=None,
                    prompt_tokens=sum(self.count(m["content"]) for m in messages),
                    cached_tokens=same if same >= self.MIN_CACHE else 0, output_tokens=self.count(reply))


# ---- one conversation ---------------------------------------------------------------------------------
def usd(r, a, cached=True):
    c = r["cached_tokens"] if cached else 0
    return ((r["prompt_tokens"] - c) * a.price_in + c * a.price_cached) / 1e6


def correct(reply, keys):
    low = reply.lower().replace("\u2019", "'")
    return mentions(reply, keys) and not any(p in low for p in REFUSAL_PHRASES)


def request_key(r):
    return r["conversation"], r["turn"], r["kind"], r.get("fact"), r["arm"]


class Run:
    """Sends the conversations. A request that already succeeded in `rows` is not sent again, which is all --resume needs."""
    def __init__(self, a, model, cm, out, tags=None, rows=()):
        from memory.tiers import count_tokens
        self.a, self.model, self.cm, self.out, self.tags = a, model, cm, out, tags if tags is not None else {}
        self.rows = list(rows)
        self.done = {request_key(r): r for r in self.rows if r["error"] is None}
        self.spent = sum(r.get("input_usd", 0) + r.get("output_usd", 0) for r in self.rows)
        self.rng = random.Random(len(self.rows))
        self.budget = a.budget + max(0, count_tokens(SYSTEM) - PROXY_SYSTEM_TOKENS)

    def context(self, arm, messages):
        from memory.hybrid import build_hybrid
        t0 = time.perf_counter()
        if arm == "trimmed":
            sent = self.cm.build(messages, self.budget)[0]
        elif arm == "hybrid":
            sent = build_hybrid(self.cm, messages, self.budget)
        else:
            sent = messages
        return sent, round((time.perf_counter() - t0) * 1000, 1)

    def send(self, k, arm, turn, history, kind, fact=None):
        key = (k, turn, kind, fact and fact["id"], arm)
        if key in self.done:
            return self.done[key]
        messages = [{"role": "system", "content": f"[{self.tags[f'{k}-{arm}']}] {SYSTEM}"}] + history
        sent, manager_ms = self.context(arm, messages)
        r = self.model.ask(arm, sent)
        row = dict(conversation=k, turn=turn, kind=kind, arm=arm, messages_sent=len(sent), manager_ms=manager_ms, **r)
        if fact:
            row.update(fact=fact["id"], in_prompt=mentions(" ".join(m["content"] for m in sent if m["role"] != "system"), fact["keys"]))
        if r["error"] is None:
            row["input_usd"] = usd(r, self.a)
            row["output_usd"] = r["output_tokens"] * self.a.price_out / 1e6
            self.spent += row["input_usd"] + row["output_usd"]
            self.done[key] = row
        self.rows.append(row)
        with open(os.path.join(self.out, "requests.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if self.spent > self.a.max_usd:
            raise Stop(f"the estimated cost reached ${self.spent:.2f} and the limit is ${self.a.max_usd:.2f}. "
                       "Carry on with --resume and a higher --max-usd")
        return row

    def conversation(self, k):
        texts, fixed, facts = build(k, self.a.turns)
        self.model.facts = facts
        for arm in ARMS:
            self.tags.setdefault(f"{k}-{arm}", uuid.uuid4().hex[:12])
        save_meta(self.out, self.a, self.tags)
        history, sent_before = [], len(self.done)
        cold = any(r["conversation"] == k and r["kind"] == "turn" for r in self.done.values())
        try:
            for turn, text in enumerate(texts):
                new = any((k, turn, "turn", None, arm) not in self.done for arm in ARMS)
                if new and cold and turn:
                    # Resuming: the cache has gone cold, which would not have happened mid-call. Repeat the last turn first
                    # to warm it. These rows count towards the spend but not towards the comparison.
                    self.warm(k, turn - 1, history[:-1])
                    cold = False
                t0 = time.perf_counter()
                history.append({"role": "user", "content": text})
                got = {arm: self.send(k, arm, turn, history, "turn") for arm in self.rng.sample(ARMS, len(ARMS))}
                if got["full"]["error"]:
                    raise Stop(f"turn {turn + 1} kept failing: {got['full']['error']}. Try again later with --resume")
                history.append({"role": "assistant", "content": fixed.get(turn) or got["full"]["reply"]})
                if new and (turn + 1) % 5 == 0:
                    print(f"  conversation {k + 1}, turn {turn + 1}/{self.a.turns}, about ${self.spent:.3f} so far at paid prices", flush=True)
                if new and not self.a.fake:
                    time.sleep(max(0.0, self.a.pace - (time.perf_counter() - t0)))
            for f in known_by(facts, self.a.turns - 1):    # each question gets its own copy of the finished call
                for arm in self.rng.sample(ARMS, len(ARMS)):
                    self.send(k, arm, self.a.turns - 1, history + [{"role": "user", "content": f["ask"]}], "recall", f)
        finally:
            if len(self.done) > sent_before:
                with open(os.path.join(self.out, f"conversation_{k}.json"), "w", encoding="utf-8") as fh:
                    json.dump(history, fh, indent=1)

    def warm(self, k, turn, history):
        for arm in ARMS:
            self.done.pop((k, turn, "warmup", None, arm), None)
            self.send(k, arm, turn, history, "warmup")


def save_meta(out, a, tags):
    path, old = os.path.join(out, "meta.json"), {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
    now = datetime.now(timezone.utc).isoformat()
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({**vars(a), "commit": old.get("commit", commit), "started_utc": old.get("started_utc", now), "saved_utc": now,
                   "tags": tags, "system": SYSTEM}, fh, indent=1)


def read_rows(out):
    with open(os.path.join(out, "requests.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    old = os.path.join(out, "recall.jsonl")                # the first version kept the fact questions in their own file
    if os.path.exists(old):
        with open(old, encoding="utf-8") as fh:
            recall = [json.loads(line) for line in fh if line.strip()]
        for r, x in zip([r for r in rows if r["kind"] == "recall"], recall):
            r.update(fact=x["fact"], in_prompt=x["in_prompt"])
    return rows


# ---- the summary ---------------------------------------------------------------------------------------
def bootstrap_median(xs, n=2000):
    rng = random.Random(0)
    meds = sorted(st.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def mark(rows):
    """The fact questions, marked now rather than when they were asked, so better marking applies to old runs too."""
    facts = {(k, f["id"]): f for k, group in enumerate(FACT_SETS) for f in group}
    out = []
    for r in rows:
        if r["kind"] == "recall" and r["error"] is None:
            f = facts[r["conversation"] % len(FACT_SETS), r["fact"]]
            out.append({**r, "about": f["kind"], "ask": f["ask"], "keys": f["keys"], "correct": correct(r["reply"], f["keys"])})
    return out


def summarise(rows, a, note=""):
    recall = mark(rows)
    ok = [r for r in rows if r["kind"] == "turn" and r["error"] is None]
    # Only turns where all three answered, so the totals compare like with like.
    by = {}
    for r in ok:
        by.setdefault((r["conversation"], r["turn"]), {})[r["arm"]] = r
    full_sets = {key: v for key, v in by.items() if len(v) == len(ARMS)}
    L = ["# Live comparison: full chat with caching, trimming, and the hybrid", ""]
    if a.fake:
        L += ["**DRY RUN. Made-up replies, a simulated cache that always hits, no real delay. Not a result.**", ""]
    elif a.price_in:
        L += ["Costs are what these calls would be at the paid prices below. A free key is not charged.", ""]
    if note:
        L += [f"**Incomplete run:** {note}", ""]
    L += [f"Model {a.model}, {len({c for c, _ in full_sets})} conversation(s), {len(full_sets)} turns where all three answered. "
          f"Prices per million tokens: input ${a.price_in}, cached input ${a.price_cached}, output ${a.price_out}.", ""]
    if not full_sets:
        return "\n".join(L + ["No complete turns, so nothing to compare."]) + "\n"
    sel = {arm: [v[arm] for v in full_sets.values()] for arm in ARMS}
    base = sum(r["input_usd"] for r in sel["full"])

    L += ["## Input cost", "", "| | input tokens | served from cache | input cost | vs full | cost if nothing were cached |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        p, c = sum(r["prompt_tokens"] for r in sel[arm]), sum(r["cached_tokens"] for r in sel[arm])
        cost = sum(r["input_usd"] for r in sel[arm])
        L.append(f"| {arm} | {p:,} | {100 * c / p:.0f}% | ${cost:.4f} | {100 * (cost / base - 1) if base else 0:+.0f}% | ${sum(usd(r, a, False) for r in sel[arm]):.4f} |")
    L += ["", "Input cost by stage of the call (this shows where the cheapest way changes):", "",
          "| turns | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for lo in range(0, a.turns, 10):
        part = [v for (_, t), v in full_sets.items() if lo <= t < lo + 10]
        if part:
            L.append(f"| {lo + 1} to {min(lo + 10, a.turns)} | " + " | ".join(f"${sum(v[arm]['input_usd'] for v in part):.4f}" for arm in ARMS) + " |")

    L += ["", "## Delay before the first words", "", "Time to the first text from the model, plus the memory manager's own time.", "",
          "| | median | slowest 10% start at | manager's share (median) | median difference from full (95% interval) |", "|---|---|---|---|---|"]
    delay = lambda r: r["ttft_ms"] + r["manager_ms"]
    for arm in ARMS:
        d = sorted(delay(r) for r in sel[arm])
        diffs = [delay(v[arm]) - delay(v["full"]) for v in full_sets.values()]
        lo, hi = bootstrap_median(diffs)
        L.append(f"| {arm} | {st.median(d):.0f} ms | {d[int(0.9 * (len(d) - 1))]:.0f} ms | {st.median(r['manager_ms'] for r in sel[arm]):.0f} ms | "
                 + ("" if arm == "full" else f"{st.median(diffs):+.0f} ms ({lo:+.0f} to {hi:+.0f})") + " |")

    if recall:
        L += ["", "## Facts recalled", "", "`in prompt` = the fact was sent. `right` = the model then answered correctly.", "",
              "| after turn | | right | 95% interval | in prompt |", "|---|---|---|---|---|"]
        good = recall
        for turn in sorted({r["turn"] for r in good}):
            for arm in ARMS:
                s = [r for r in good if r["turn"] == turn and r["arm"] == arm]
                if s:
                    n, c = len(s), sum(r["correct"] for r in s)
                    lo, hi = wilson(c, n)
                    L.append(f"| {turn + 1} | {arm} | {c}/{n} | {100 * lo:.0f}% to {100 * hi:.0f}% | {sum(r['in_prompt'] for r in s)}/{n} |")
        L += ["", "By kind of fact:", "", "| kind | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
        for kind in dict.fromkeys(r["about"] for r in good):
            cells = [[r["correct"] for r in good if r["about"] == kind and r["arm"] == arm] for arm in ARMS]
            L.append(f"| {kind} | " + " | ".join(f"{sum(c)}/{len(c)}" for c in cells) + " |")
        misses = [r for r in good if not r["correct"]]
        L += ["", "Answers are marked by keyword, so read the misses before quoting a number:" if misses else "No misses.", ""]
        L += [f"- {r['arm']}, conversation {r['conversation'] + 1}, \"{r['ask']}\" wanted {r['keys'][0]}, "
              f"{'which was in the prompt' if r['in_prompt'] else 'which was NOT in the prompt'}. Reply: \"{r['reply'][:200]}\"" for r in misses]

    failed = sum(r["error"] is not None for r in rows)
    L += ["", "## Check before trusting this", "",
          f"- Failed requests: {failed} of {len(rows)}. Retried: {sum(r['attempts'] > 1 for r in rows)}. "
          "Delay is measured on the attempt that worked.",
          "- Caching is up to the provider. If `full` shows little served from cache, the test says nothing about caching.",
          "- Turns within one conversation are alike, so the delay intervals are narrower than they should be.",
          "- Typed questions and a scripted caller, not real calls."]
    total = sum(r.get("input_usd", 0) + r.get("output_usd", 0) for r in rows)
    L += ["", f"Whole run, fact questions and output included: about ${total:.2f}."]
    return "\n".join(L) + "\n"


# ---- commands ------------------------------------------------------------------------------------------
def check(a, model):
    """Same long prompt start several times: is a cached count reported, and from what size?"""
    line = "The visitor centre opens at nine, the garden closes at dusk and the last boat back leaves at half past five. "
    print(f"Checking {a.model}. Each size is sent 3 times, 3 seconds apart.")
    works = False
    for repeats in (60, 120, 200, 320):
        tag, seen = uuid.uuid4().hex, []
        for i in range(3):
            r = model.ask("check", [{"role": "system", "content": f"[{tag}] {SYSTEM}"}, {"role": "user", "content": line * repeats},
                                    {"role": "assistant", "content": "Thanks, noted."}, {"role": "user", "content": f"What time does it open? ({i + 1})"}])
            if r["error"]:
                sys.exit(f"The request failed: {r['error']}")
            seen.append(r["cached_tokens"])
            time.sleep(3)
        works |= max(seen[1:]) > 0
        print(f"  {r['prompt_tokens']:6,} token prompt: cached tokens reported {seen}, first words after {r['ttft_ms']:.0f} ms")
    print("The key works and caching shows up. Next: python -m bench.live_compare --quick" if works else
          "The key works, but no cached tokens were reported at any size. Do not start the full run: without caching it "
          "cannot answer the question. Check that billing is on for this key, or try another model with --model.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="test the key and whether caching shows up, then stop")
    ap.add_argument("--quick", action="store_true", help="one 30-turn conversation")
    ap.add_argument("--resume", action="store_true", help="carry on with the last run (add --conversations 3 to extend it)")
    ap.add_argument("--summary", nargs="?", const="", metavar="FOLDER", help="mark a run again and print it, the last one by default")
    ap.add_argument("--fake", action="store_true", help="no key, no network, no cost")
    ap.add_argument("--conversations", type=int, default=2)
    ap.add_argument("--turns", type=int, default=70, help=f"up to {N_TURNS}")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--thinking", default="minimal", help='thinking level ("" = leave it to the model)')
    ap.add_argument("--max-output", type=int, default=500)
    ap.add_argument("--budget", type=int, default=1500, help="the memory manager's base token budget, as set on the proxy")
    ap.add_argument("--rpm", type=int, default=13, help="most requests a minute (a free key is reported to allow 15)")
    ap.add_argument("--tpm", type=int, default=220_000, help="most input tokens a minute (reported free limit: 250,000)")
    ap.add_argument("--scale", default="sqrt", help="the memory manager's MEMORY_SCALE (sqrt is the proxy's default)")
    ap.add_argument("--pace", type=float, default=6.0, help="shortest time per turn in seconds, like a real call")
    ap.add_argument("--max-usd", type=float, default=2.0, help="stop when the estimated spend passes this")
    ap.add_argument("--price-in", type=float, default=0.30, help="USD per million input tokens")
    ap.add_argument("--price-cached", type=float, default=0.03, help="USD per million cached input tokens")
    ap.add_argument("--price-out", type=float, default=2.50, help="USD per million output tokens")
    given = {x.split("=")[0].lstrip("-").replace("-", "_") for x in sys.argv[1:] if x.startswith("--")}
    a = ap.parse_args()
    out, rows, tags = None, [], {}
    if a.resume or a.summary is not None:
        out = a.summary or last_run()
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        for name, value in meta.items():                   # the run's own settings, unless given again now
            if hasattr(a, name) and name not in given | {"resume", "summary"}:
                setattr(a, name, value)
        rows, tags = read_rows(out), meta.get("tags")
        if a.summary is not None:
            print(summarise(rows, a))
            return
        if tags is None:
            sys.exit("The last run was made by an older version of this test and cannot be resumed. Start a new one.")
        if meta["system"] != SYSTEM:
            sys.exit("The system prompt has changed since that run, so the halves would not match. Start a new one.")
        print(f"Carrying on with {os.path.relpath(out, ROOT)}")
    elif a.quick:
        a.conversations, a.turns = 1, 30
    if not 2 <= a.turns <= N_TURNS:
        ap.error(f"--turns must be 2 to {N_TURNS}")
    if a.rpm < 1:
        ap.error("--rpm must be at least 1")

    if a.fake:
        from memory.tiers import count_tokens
        model = Fake(count_tokens)
    else:
        key = load_key()
        if not key:
            sys.exit("No key found. Put GEMINI_API_KEY=your_key in a file called .env in the repo root.")
        model = Gemini(key, a.model, a.thinking, a.max_output, Throttle(a.rpm, a.tpm))
    if a.check:
        if a.fake:
            ap.error("--check needs the real model")
        try:
            return check(a, model)
        except Stop as e:
            sys.exit(f"Stopped: {e}")

    os.environ["MEMORY_SCALE"] = a.scale
    from memory.context_manager import ContextManager
    cm = ContextManager()
    if cm.fact_clf is None:
        sys.exit("The fact classifier did not load, so this would not test the real memory manager. "
                 "Is memory/fact_clf.npz there, and is FACT_CLF unset?")
    cm.build([{"role": "user", "content": "Warm up."}], a.budget)      # load MiniLM before anything is timed

    if out is None:
        out = os.path.join(ROOT, "bench", "live_runs", datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + ("-fake" if a.fake else ""))
        os.makedirs(out)
    total = sum(len(ARMS) * (a.turns + len(known_by(build(k, a.turns)[2], a.turns))) for k in range(a.conversations))
    run, note = Run(a, model, cm, out, tags, rows), ""
    left = total - sum(key[2] != "warmup" for key in run.done)
    print(f"{left} requests to send" + ("" if a.fake else f", about {max(left / a.rpm, left / len(ARMS) * a.pace / 60):.0f} minutes at best. "
                                        "Ctrl+C is safe: --resume carries on."), flush=True)
    try:
        for k in range(a.conversations):
            run.conversation(k)
    except Stop as e:
        note = str(e)
    except KeyboardInterrupt:
        note = "stopped by hand. Carry on with --resume"
    text = summarise(run.rows, a, note)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text + f"\nSaved in {os.path.relpath(out, ROOT)}")
    if note:
        sys.exit(f"\nNot finished: {note}.")


def last_run():
    runs = sorted(d for d in glob.glob(os.path.join(ROOT, "bench", "live_runs", "*")) if os.path.exists(os.path.join(d, "requests.jsonl")))
    if not runs:
        sys.exit("There is no earlier run in bench/live_runs.")
    return runs[-1]


if __name__ == "__main__":
    main()
