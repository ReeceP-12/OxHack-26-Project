"""Do the details of a claim call survive? 20 scripted insurance calls (bench/claim_calls.py), three ways of sending each.

    full      the whole chat
    current   the memory manager as the proxy runs it by default
    whole     memory/whole_answers.py: the caller is never cut and answers keep their questions

    python -m bench.claim_compare                    # offline, no key: what would reach the model?
    python -m bench.claim_compare --live             # ask a real model 8 questions about each call and mark the answers
    python -m bench.claim_compare --live --resume    # carry on after a daily limit or Ctrl+C
    python -m bench.claim_compare --live --model X   # the same on another model

"Reached the model" is strict: an answer such as "Two." only counts if its question was sent too. It says nothing about whether the
model then answers correctly, which is what --live is for. When two ways send exactly the same prompt it is asked once and the
reply counts for both, so a difference between them is never just luck.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from datetime import datetime, timezone

from bench.accuracy import wilson
from bench.claim_calls import N_CALLS, STYLES, SYSTEM, build
from bench.live_compare import ROOT, Gemini, Stop, Throttle, correct, load_key

ARMS = ("full", "current", "whole")


def contexts(cm, messages, budget=1500):
    """{arm: (messages to send, tiers or None)}"""
    from memory.whole_answers import build as whole
    return {"full": (messages, None), "current": cm.build(messages, budget), "whole": whole(messages)}


def reached(fact, sent, tiers):
    """Were all the pieces this fact needs sent? `needs` counts messages without the system prompt, hence the + 1."""
    if tiers is None:
        return True
    texts = iter(sent)
    by_index = {t["index"]: next(texts)["content"] for t in tiers if t["tier"] != "archived"}
    return all(piece in by_index.get(i + 1, "") for i, piece in fact["needs"])


def offline(cm, talk, system=SYSTEM, budget=1500):
    from memory.tiers import count_tokens
    rows = []
    for k in range(N_CALLS):
        call = build(k, talk)
        messages = [{"role": "system", "content": system}] + call["messages"]
        for arm, (sent, tiers) in contexts(cm, messages, budget).items():
            tokens = sum(count_tokens(m["content"]) for m in sent)
            for f in call["facts"]:
                rows.append(dict(call=k, style=call["style"], kind=f["kind"], fact=f["id"], arm=arm, ok=reached(f, sent, tiers), tokens=tokens))
    return rows


def table(rows, by, title):
    """Share of facts that are ok, split by `by` (None for the total)."""
    L = [f"| {title} | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for group in ([None] if by is None else dict.fromkeys(r[by] for r in rows)):
        cells = []
        for arm in ARMS:
            s = [r["ok"] for r in rows if r["arm"] == arm and (by is None or r[by] == group)]
            cells.append(f"{100 * sum(s) / len(s):.0f}% ({sum(s)}/{len(s)})" if s else "")
        L.append(f"| {group or 'all'} | " + " | ".join(cells) + " |")
    return L


def token_table(rows):
    per = {(r["call"], r["arm"]): r["tokens"] for r in rows}
    mean = {arm: sum(t for (_, a), t in per.items() if a == arm) / len({c for c, _ in per}) for arm in ARMS}
    return ["| tokens in the last prompt (average) | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS),
            "| system prompt included | " + " | ".join(f"{mean[a]:,.0f} ({100 * (mean[a] / mean['full'] - 1):+.0f}%)" for a in ARMS) + " |"]


def live(a, cm):
    out, rows = None, []
    folder = os.path.join(ROOT, "bench", "live_runs")
    if a.resume:
        runs = sorted(glob.glob(os.path.join(folder, "claims-*")))
        if not runs:
            sys.exit("There is no earlier claim run in bench/live_runs.")
        out = runs[-1]
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        a.model, a.talk, a.calls = meta["model"], meta["talk"], meta["calls"]
        path = os.path.join(out, "requests.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                rows = [json.loads(x) for x in fh if x.strip()]
    key = load_key()
    if not key:
        sys.exit("No key found. Put GEMINI_API_KEY=your_key in a file called .env in the repo root.")
    if out is None:
        out = os.path.join(folder, "claims-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
        os.makedirs(out)
        with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(model=a.model, talk=a.talk, calls=a.calls), fh)
    model = Gemini(key, a.model, a.thinking, 200, Throttle(a.rpm, a.tpm))
    done = {(r["call"], r["fact"], tuple(r["arms"])) for r in rows if r["error"] is None}
    jobs = []
    for k in range(a.calls):
        call = build(k, a.talk)
        for f in call["facts"]:
            for arms, sent in prompts(cm, call, f):
                if (k, f["id"], arms) not in done:
                    jobs.append((k, call, f, arms, sent))
    random.Random(1).shuffle(jobs)                         # so a slow or bad spell does not land on one way of sending
    print(f"{len(jobs)} requests to send, about {len(jobs) / a.rpm:.0f} minutes at best. Ctrl+C is safe: --resume carries on.", flush=True)
    note = ""
    try:
        for n, (k, call, f, arms, sent) in enumerate(jobs, 1):
            r = model.ask("claim", sent)
            row = dict(call=k, style=call["style"], fact=f["id"], kind=f["kind"], arms=arms, ask=f["ask"], **r)
            rows.append(row)
            with open(os.path.join(out, "requests.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    except Stop as e:
        note = f"Incomplete run: {e}"
    except KeyboardInterrupt:
        note = "Incomplete run: stopped by hand. Carry on with --live --resume"
    text = summarise(rows, a, note)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text + f"\nSaved in {os.path.relpath(out, ROOT)}")


def prompts(cm, call, fact):
    """[(arms that send exactly this, messages)]"""
    messages = [{"role": "system", "content": SYSTEM}] + call["messages"] + [{"role": "user", "content": fact["ask"]}]
    groups = []
    for arm, (sent, _) in contexts(cm, messages).items():
        same = next((g for g in groups if g[1] == sent), None)
        if same:
            same[0].append(arm)
        else:
            groups.append(([arm], sent))
    return [(tuple(arms), sent) for arms, sent in groups]


def summarise(rows, a, note=""):
    facts = {(k, f["id"]): f for k in range(N_CALLS) for f in build(k, a.talk)["facts"]}
    marked = [{**r, "arm": arm, "ok": correct_claim(r["reply"], facts[r["call"], r["fact"]])}
              for r in rows if r["error"] is None for arm in r["arms"]]
    # Only questions every way of sending has answered, so the shares compare like with like.
    seen = {}
    for r in marked:
        seen.setdefault((r["call"], r["fact"]), set()).add(r["arm"])
    marked = [r for r in marked if len(seen[r["call"], r["fact"]]) == len(ARMS)]
    L = [f"# Claim calls, answered by {a.model}", ""] + ([f"**{note}**", ""] if note else [])
    if not marked:
        return "\n".join(L + ["Nothing to compare yet."]) + "\n"
    L += table(marked, None, "answered correctly")
    for arm in ARMS:
        s = [r["ok"] for r in marked if r["arm"] == arm]
        lo, hi = wilson(sum(s), len(s))
        L.append(f"\n{arm}: 95% interval {100 * lo:.0f}% to {100 * hi:.0f}%")
    L += ["", *table(marked, "kind", "by kind of detail"), "", *table(marked, "style", "by way of talking"), "",
          "Marked by keyword, so read the misses before quoting a number:", ""]
    L += [f"- {r['arm']}, call {r['call'] + 1}, \"{r['ask']}\" wanted {facts[r['call'], r['fact']]['keys'][0]}. Reply: \"{r['reply'][:160]}\""
          for r in marked if not r["ok"]]
    L += ["", f"Failed requests: {sum(r['error'] is not None for r in rows)} of {len(rows)}. Scripted calls and typed text, not real phone calls."]
    return "\n".join(L) + "\n"


def spoken(n):
    """The ways an agent might say an amount: 1150 -> one thousand one hundred and fifty, eleven hundred and fifty."""
    ones = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
            "eighteen nineteen").split()
    tens = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()

    def small(x):
        return ones[x] if x < 20 else tens[x // 10] + (" " + ones[x % 10] if x % 10 else "")

    def join(high, rest):
        return high + (f" and {small(rest)}" if rest else "")
    if n < 1000:
        return [join(f"{small(n // 100)} hundred", n % 100)]
    thousand, rest = f"{small(n // 1000)} thousand", n % 1000
    long = join(thousand, rest) if rest < 100 else f"{thousand} {join(small(rest // 100) + ' hundred', rest % 100)}"
    return [long, join(f"{small(n // 100)} hundred", n % 100)]


def correct_claim(reply, fact):
    """Yes/no questions are marked on the first word. Short answers ("6", "own") must stand alone, so that "16" and "known" do not
    count. Everything else is marked as in the live comparison."""
    if fact["keys"][0] in ("yes", "no"):
        return re.findall(r"[a-z]+", reply.lower())[:1] == [fact["keys"][0]]
    short = [k for k in fact["keys"] if len(k) <= 5 and not k[2:].isdigit()]
    if any(re.search(rf"(?<![a-z0-9]){re.escape(k.lower())}(?!\d|[a-z]{{3}})", reply.lower()) for k in short):
        return correct(reply + " " + fact["keys"][0], fact["keys"])      # still not if the reply is "I don't know"
    long = [k for k in fact["keys"] if k not in short]
    long += [way for k in long if k.isdigit() and len(k) in (3, 4) for way in spoken(int(k))]
    return bool(long) and correct(reply, long)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--thinking", default="minimal", help='thinking level ("" = leave it to the model)')
    ap.add_argument("--calls", type=int, default=N_CALLS)
    ap.add_argument("--talk", type=int, default=2, choices=(1, 2), help="how much the agent says around each question")
    ap.add_argument("--rpm", type=int, default=13)
    ap.add_argument("--tpm", type=int, default=220_000)
    a = ap.parse_args()
    from memory.context_manager import ContextManager
    cm = ContextManager()
    if cm.fact_clf is None:
        sys.exit("The fact classifier did not load, so this would not test the real memory manager.")
    if a.live:
        return live(a, cm)
    for talk in (1, 2):
        rows = offline(cm, talk)
        print("\n".join([f"\n## Agent talks {'a little' if talk == 1 else 'a normal amount'}", "", *table(rows, None, "details that reached the model"), "",
                         *table(rows, "kind", "by kind"), "", *table(rows, "style", "by way of talking"), "", *token_table(rows)]))


if __name__ == "__main__":
    main()
