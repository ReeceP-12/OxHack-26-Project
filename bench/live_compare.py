"""Live test: is trimming worth it once the provider caches prompts? Real model, real cost, real delay.

Three ways of sending the same conversation, turn by turn:
    full     everything, every turn. The start of the prompt never changes, so the provider can cache it.
    trimmed  the memory manager, as the proxy runs it. Far fewer tokens, but the start keeps changing.
    hybrid   everything, plus the pinned facts repeated next to the current question (memory/hybrid.py).

Setup: put your key in a file called .env in the repo root (git ignores it):
    GEMINI_API_KEY=your_key

    python -m bench.live_compare --check     # a few requests: does the key work, and does caching show up?
    python -m bench.live_compare --quick     # one 30-turn conversation, to see it all work
    python -m bench.live_compare             # the real run: 3 conversations of 100 turns
    python -m bench.live_compare --fake      # no key and no cost: made-up replies and a simulated cache

How it is kept fair
- All three get the same history. The agent's replies in it are the ones the `full` run produced.
- Each run starts its system message with its own random tag, so no way of sending can use another one's cache.
- Every turn asks all three, in random order, so a slow spell at the provider hits them equally.
- It calls the model directly with no racing or hedging. The manager's own time is measured and added to the delay.
- Cost comes from the token counts the provider reports, cached tokens included.

Each run writes bench/live_runs/<time>/: meta.json, requests.jsonl (one line per request, with the reply),
recall.jsonl, conversation_<k>.json and summary.md. Your key is never written.
"""
import argparse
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
from bench.live_conversation import N_TURNS, build, known_by

ARMS = ("full", "trimmed", "hybrid")
API = "https://generativelanguage.googleapis.com/v1beta/models"
SYSTEM = ("You are a calm, friendly voice assistant on a phone call. Answer in two or three short spoken sentences. "
          "No lists and no formatting.")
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
class Gemini:
    """Gemini's own API rather than the OpenAI-compatible one, because it documents a count of cached tokens."""
    def __init__(self, key, model, thinking, max_output):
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
        body, err = self.body(messages), None
        for attempt in range(6):
            if attempt:
                time.sleep(min(60, 2 ** attempt + random.random()))
            t0, ttft, text, usage, finish = time.perf_counter(), None, [], {}, None
            try:
                with self.http.stream("POST", f"{API}/{self.model}:streamGenerateContent?alt=sse", json=body) as r:
                    if r.status_code != 200:
                        err = f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}"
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
        seen = " ".join(m["content"] for m in messages[:-1]).lower() + " " + messages[-1]["content"].lower()
        fact = next((f for f in self.facts if messages[-1]["content"].endswith(f["ask"])), None)
        if fact:
            hit = next((k for k in fact["keys"] if k in seen), None)
            reply = f"You told me it was {hit}." if hit else "I don't know, sorry."
        else:
            reply = "Good question. " + " ".join(random.Random(len(messages)).choices(
                "the main idea here is simple and most people get one small part of it wrong at first".split(), k=45))
        return dict(reply=reply, ttft_ms=0.0, total_ms=0.0, attempts=1, finish="STOP", error=None,
                    prompt_tokens=sum(self.count(m["content"]) for m in messages),
                    cached_tokens=same if same >= self.MIN_CACHE else 0, output_tokens=self.count(reply))


# ---- one conversation ---------------------------------------------------------------------------------
class OverBudget(Exception):
    pass


def usd(r, a, cached=True):
    c = r["cached_tokens"] if cached else 0
    return ((r["prompt_tokens"] - c) * a.price_in + c * a.price_cached) / 1e6


def correct(reply, keys):
    low = reply.lower().replace("\u2019", "'")
    return any(k in low for k in keys) and not any(p in low for p in REFUSAL_PHRASES)


class Run:
    def __init__(self, a, model, cm, out):
        self.a, self.model, self.cm, self.out = a, model, cm, out
        self.rows, self.recall, self.spent = [], [], 0.0
        self.rng = random.Random(0)

    def context(self, arm, messages):
        from memory.hybrid import build_hybrid
        t0 = time.perf_counter()
        if arm == "trimmed":
            sent = self.cm.build(messages, self.a.budget)[0]
        elif arm == "hybrid":
            sent = build_hybrid(self.cm, messages, self.a.budget)
        else:
            sent = messages
        return sent, round((time.perf_counter() - t0) * 1000, 1)

    def send(self, k, arm, turn, tag, history, kind):
        messages = [{"role": "system", "content": f"[{tag}] {SYSTEM}"}] + history
        sent, manager_ms = self.context(arm, messages)
        r = self.model.ask(arm, sent)
        row = dict(conversation=k, turn=turn, kind=kind, arm=arm, messages_sent=len(sent), manager_ms=manager_ms, **r)
        if r["error"] is None:
            row["input_usd"] = usd(r, self.a)
            row["output_usd"] = r["output_tokens"] * self.a.price_out / 1e6
            self.spent += row["input_usd"] + row["output_usd"]
        self.rows.append(row)
        self.save("requests.jsonl", row)
        if self.spent > self.a.max_usd:
            raise OverBudget(f"stopped: spent about ${self.spent:.2f}, the limit is ${self.a.max_usd:.2f} (--max-usd)")
        return row, sent

    def save(self, name, row):
        with open(os.path.join(self.out, name), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def conversation(self, k):
        texts, fixed, facts = build(k, self.a.turns)
        self.model.facts = facts
        tags = {arm: uuid.UUID(int=self.rng.getrandbits(128)).hex[:12] if self.a.fake else uuid.uuid4().hex[:12] for arm in ARMS}
        history, checkpoints = [], {self.a.turns // 2 - 1, self.a.turns - 1}
        try:
            for turn, text in enumerate(texts):
                t0 = time.perf_counter()
                history.append({"role": "user", "content": text})
                got = {arm: self.send(k, arm, turn, tags[arm], history, "turn")[0] for arm in self.rng.sample(ARMS, len(ARMS))}
                if got["full"]["error"]:
                    raise RuntimeError(f"turn {turn + 1} failed for `full`: {got['full']['error']}")
                history.append({"role": "assistant", "content": fixed.get(turn) or got["full"]["reply"]})
                if turn in checkpoints:
                    self.ask_facts(k, turn, tags, history, known_by(facts, turn))
                if (turn + 1) % 10 == 0:
                    print(f"  conversation {k + 1}, turn {turn + 1}/{self.a.turns}, about ${self.spent:.3f} so far", flush=True)
                if not self.a.fake:
                    time.sleep(max(0.0, self.a.pace - (time.perf_counter() - t0)))
        finally:
            with open(os.path.join(self.out, f"conversation_{k}.json"), "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=1)

    def ask_facts(self, k, turn, tags, history, facts):
        """Each question is asked on its own copy of the history, so asking changes nothing later."""
        for f in facts:
            for arm in self.rng.sample(ARMS, len(ARMS)):
                r, sent = self.send(k, arm, turn, tags[arm], history + [{"role": "user", "content": f["ask"]}], "recall")
                body = " ".join(m["content"] for m in sent if m["role"] != "system").lower()
                row = dict(conversation=k, turn=turn, arm=arm, fact=f["id"], kind=f["kind"], error=r["error"],
                           in_prompt=any(key in body for key in f["keys"]),
                           correct=r["error"] is None and correct(r["reply"], f["keys"]), reply=r["reply"])
                self.recall.append(row)
                self.save("recall.jsonl", row)


# ---- the summary ---------------------------------------------------------------------------------------
def bootstrap_median(xs, n=2000):
    rng = random.Random(0)
    meds = sorted(st.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def summarise(rows, recall, a, note=""):
    ok = [r for r in rows if r["kind"] == "turn" and r["error"] is None]
    # Only turns where all three answered, so the totals compare like with like.
    by = {}
    for r in ok:
        by.setdefault((r["conversation"], r["turn"]), {})[r["arm"]] = r
    full_sets = {key: v for key, v in by.items() if len(v) == len(ARMS)}
    L = ["# Live comparison: full chat with caching, trimming, and the hybrid", ""]
    if a.fake:
        L += ["**DRY RUN. Made-up replies, a simulated cache that always hits, no real delay. Not a result.**", ""]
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
        L.append(f"| {arm} | {p:,} | {100 * c / p:.0f}% | ${cost:.4f} | {100 * (cost / base - 1):+.0f}% | ${sum(usd(r, a, False) for r in sel[arm]):.4f} |")
    L += ["", "Input cost by stage of the call (this shows where the cheapest way changes):", "",
          "| turns | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for lo in range(0, a.turns, 25):
        part = [v for (_, t), v in full_sets.items() if lo <= t < lo + 25]
        if part:
            L.append(f"| {lo + 1} to {min(lo + 25, a.turns)} | " + " | ".join(f"${sum(v[arm]['input_usd'] for v in part):.4f}" for arm in ARMS) + " |")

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
        good = [r for r in recall if r["error"] is None]
        for turn in sorted({r["turn"] for r in good}):
            for arm in ARMS:
                s = [r for r in good if r["turn"] == turn and r["arm"] == arm]
                if s:
                    n, c = len(s), sum(r["correct"] for r in s)
                    lo, hi = wilson(c, n)
                    L.append(f"| {turn + 1} | {arm} | {c}/{n} | {100 * lo:.0f}% to {100 * hi:.0f}% | {sum(r['in_prompt'] for r in s)}/{n} |")
        L += ["", "By kind of fact, all checkpoints together:", "", "| kind | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
        for kind in dict.fromkeys(r["kind"] for r in good):
            cells = [[r["correct"] for r in good if r["kind"] == kind and r["arm"] == arm] for arm in ARMS]
            L.append(f"| {kind} | " + " | ".join(f"{sum(c)}/{len(c)}" for c in cells) + " |")
        L += ["", "Answers are marked by keyword. Read the misses in recall.jsonl before quoting a number."]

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
    ap.add_argument("--fake", action="store_true", help="no key, no network, no cost")
    ap.add_argument("--conversations", type=int, default=3)
    ap.add_argument("--turns", type=int, default=N_TURNS, help=f"up to {N_TURNS}")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--thinking", default="minimal", help='thinking level ("" = leave it to the model)')
    ap.add_argument("--max-output", type=int, default=200)
    ap.add_argument("--budget", type=int, default=1500, help="the memory manager's base token budget")
    ap.add_argument("--scale", default="sqrt", help="the memory manager's MEMORY_SCALE (sqrt is the proxy's default)")
    ap.add_argument("--pace", type=float, default=6.0, help="shortest time per turn in seconds, like a real call")
    ap.add_argument("--max-usd", type=float, default=2.0, help="stop when the estimated spend passes this")
    ap.add_argument("--price-in", type=float, default=0.30, help="USD per million input tokens")
    ap.add_argument("--price-cached", type=float, default=0.03, help="USD per million cached input tokens")
    ap.add_argument("--price-out", type=float, default=2.50, help="USD per million output tokens")
    a = ap.parse_args()
    if a.quick:
        a.conversations, a.turns = 1, 30
    if not 2 <= a.turns <= N_TURNS:
        ap.error(f"--turns must be 2 to {N_TURNS}")

    if a.fake:
        from memory.tiers import count_tokens
        model = Fake(count_tokens)
    else:
        key = load_key()
        if not key:
            sys.exit("No key found. Put GEMINI_API_KEY=your_key in a file called .env in the repo root.")
        model = Gemini(key, a.model, a.thinking, a.max_output)
    if a.check:
        if a.fake:
            ap.error("--check needs the real model")
        return check(a, model)

    os.environ["MEMORY_SCALE"] = a.scale
    from memory.context_manager import ContextManager
    cm = ContextManager()
    if cm.fact_clf is None:
        sys.exit("The fact classifier did not load, so this would not test the real memory manager. "
                 "Is memory/fact_clf.npz there, and is FACT_CLF unset?")
    cm.build([{"role": "user", "content": "Warm up."}], a.budget)      # load MiniLM before anything is timed

    out = os.path.join(ROOT, "bench", "live_runs", datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + ("-fake" if a.fake else ""))
    os.makedirs(out)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({**vars(a), "commit": commit, "system": SYSTEM, "started_utc": datetime.now(timezone.utc).isoformat()}, fh, indent=1)

    run, note = Run(a, model, cm, out), ""
    try:
        for k in range(a.conversations):
            run.conversation(k)
    except (OverBudget, RuntimeError) as e:
        note = str(e)
    except KeyboardInterrupt:
        note = "stopped by hand"
    text = summarise(run.rows, run.recall, a, note)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text + f"\nSaved in {os.path.relpath(out, ROOT)}")
    if note:
        sys.exit(1)


if __name__ == "__main__":
    main()
