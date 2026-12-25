"""Run with:  python tests/test_live_compare.py   (or pytest). No key, no network, no model download."""
import sys, os, json, tempfile, argparse, contextlib, io
os.environ['MEMORY_SCALE'] = 'off'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import httpx
import bench.live_compare as L
from bench.live_conversation import FACT_SETS, QUESTIONS, SYSTEM, build, known_by, mentions
from memory.context_manager import ContextManager
from memory.hybrid import build_hybrid, HEADER
from memory.tiers import count_tokens
import memory.context_manager as CM
from test_memory import FakeEmbedder, _chat

ARGS = argparse.Namespace(price_in=0.30, price_cached=0.03, price_out=2.50, budget=1500, turns=30, pace=0, max_usd=5,
                          fake=True, model="test-model")


def _gemini(handler):
    g = L.Gemini("SECRET-KEY", "test-model", "minimal", 50, L.Throttle(1000, 10 ** 9))
    g.http = httpx.Client(transport=httpx.MockTransport(handler), headers=g.http.headers)
    return g


def _sse(*chunks):
    return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks))


def _part(text, **kw):
    return {"candidates": [{"content": {"parts": [{"text": text, **kw}]}}]}


def test_conversations_do_not_leak_or_repeat():
    assert len(set(QUESTIONS)) == len(QUESTIONS)
    for k in range(len(FACT_SETS)):
        texts, replies, facts = build(k)
        assert len(texts) == 100 == len(set(texts)) and len(facts) == 7
        for f in facts:
            assert not mentions(f["ask"], f["keys"]) and not mentions(SYSTEM, f["keys"]), f["id"]
            where = [t for t, x in enumerate(texts) if mentions(x, f["keys"])]
            assert where == ([] if "reply" in f else [max(f["turns"])]), (f["id"], where)
            if "reply" in f:
                assert mentions(f["reply"], f["keys"])
        assert len(known_by(facts, 49)) == 6 and len(known_by(facts, 69)) == 7


def test_gemini_request_and_reply_are_read_correctly():
    seen = []
    def handler(req):
        seen.append(req)
        return _sse(_part("hmm", thought=True), _part("Hello "), {**_part("there."), "usageMetadata": {
            "promptTokenCount": 5000, "cachedContentTokenCount": 4100, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}})
    r = _gemini(handler).ask("full", [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                                      {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
    assert (r["reply"], r["prompt_tokens"], r["cached_tokens"], r["output_tokens"], r["error"]) == ("Hello there.", 5000, 4100, 5, None)
    body = json.loads(seen[0].content)
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["systemInstruction"]["parts"] == [{"text": "S"}]
    assert "SECRET" not in str(seen[0].url) and seen[0].headers["x-goog-api-key"] == "SECRET-KEY"
    assert abs(L.usd(r, ARGS) - (900 * 0.30 + 4100 * 0.03) / 1e6) < 1e-12


def test_overload_is_retried_and_a_bad_request_is_not():
    old, L.time.sleep = L.time.sleep, lambda s: None
    try:
        replies = [httpx.Response(503, text="busy"), _sse({**_part("ok"), "usageMetadata": {"promptTokenCount": 9}})]
        r = _gemini(lambda req: replies.pop(0)).ask("full", [{"role": "user", "content": "a"}])
        assert r["error"] is None and r["attempts"] == 2 and r["cached_tokens"] == 0
        r = _gemini(lambda req: httpx.Response(400, text="bad key")).ask("full", [{"role": "user", "content": "a"}])
        assert r["attempts"] == 1 and "bad key" in r["error"]
    finally:
        L.time.sleep = old


def test_hybrid_keeps_the_start_identical_and_repeats_the_fact_at_the_end():
    cm = ContextManager(FakeEmbedder())
    m = _chat("I'm severely allergic to peanuts.", 20)
    before = json.dumps(m)
    sent = build_hybrid(cm, m)
    assert sent[:-1] == m[:-1] and json.dumps(m) == before
    last = sent[-1]["content"]
    assert last.startswith(HEADER) and "peanuts" in last and last.endswith(m[-1]["content"])
    assert build_hybrid(cm, _chat(None, 5))[-1] == _chat(None, 5)[-1], "no facts, so nothing is added"


def test_whole_run_with_the_fake_model():
    with tempfile.TemporaryDirectory() as out:
        run = L.Run(ARGS, L.Fake(count_tokens), ContextManager(FakeEmbedder()), out)
        run.conversation(0)
        text = L.summarise(run.rows, ARGS)
        assert "DRY RUN" in text and "| hybrid |" in text and "Facts recalled" in text
        assert len(json.load(open(os.path.join(out, "conversation_0.json")))) == 60
        assert sum(1 for _ in open(os.path.join(out, "requests.jsonl"))) == len(run.rows)
        assert all(r["correct"] for r in L.mark(run.rows) if r["arm"] == "full"), "full always has every fact"


def test_spending_limit_stops_the_run_and_the_data_survives():
    a = argparse.Namespace(**{**vars(ARGS), "max_usd": 0.0005})
    with tempfile.TemporaryDirectory() as out:
        run = L.Run(a, L.Fake(count_tokens), ContextManager(FakeEmbedder()), out)
        try:
            run.conversation(0)
            assert False, "should have stopped"
        except L.Stop:
            pass
        assert os.path.getsize(os.path.join(out, "requests.jsonl")) > 0
        assert os.path.exists(os.path.join(out, "conversation_0.json"))


def test_spoken_answers_are_marked_right():
    """25 Dec, first real run: "the fourteenth of March" was marked wrong because the key was "14th"."""
    keys = {f["id"]: f["keys"] for group in FACT_SETS for f in group}
    for fact, reply in [
            ("deadline", "Your essay is due on the fourteenth of March. You have a bit of time."), ("deadline", "It's due March 14th."),
            ("lease", "Your lease runs out on the twenty-first of August."), ("locker", "It's nine zero two three."),
            ("locker", "Your code is 9-0-2-3."), ("booking", "The reference is Q X seven seven four one."),
            ("booking", "It's Q, X, double seven, four, one."), ("parcel", "T K five five eight oh."), ("flight", "You're on B A six one seven."),
            ("flight", "BA six seventeen now."), ("budget", "One thousand, two hundred pounds."), ("budget", "\u00a31,200 in total."),
            ("room", "Room five oh eight."), ("repair", "H B three zero nine six."), ("epilepsy", "You told me you have epilepsy.")]:
        assert L.correct(reply, keys[fact]), (fact, reply)
    for fact, reply in [("deadline", "It's due on the fifteenth of March."), ("locker", "Four four one seven."), ("room", "Room 212."),
                        ("flight", "BA two four nine."), ("deadline", "I'm not sure, was it the fourteenth?")]:
        assert not L.correct(reply, keys[fact]), (fact, reply)


def test_throttle_keeps_under_both_limits():
    now, sent = [0.0], []
    def sleep(s): now[0] += s
    t = L.Throttle(5, 1000, clock=lambda: now[0], sleep=sleep)
    for size in [10] * 12 + [600] * 4 + [5000]:            # the last is over the limit by itself and must not hang
        t.wait(size)
        sent.append((now[0], size))
    for start, _ in sent[:-1]:
        window = [s for at, s in sent[:-1] if start <= at < start + 60]
        assert len(window) <= 5 and sum(window) <= 1000, (start, window)


def test_daily_limit_stops_at_once_and_a_minute_limit_waits():
    def body(quota_id, delay):
        return httpx.Response(429, json={"error": {"code": 429, "details": [{"violations": [{"quotaId": quota_id}]}, {"retryDelay": delay}]}})
    waits, old = [], L.time.sleep
    L.time.sleep = waits.append
    try:
        replies = [body("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "37s"),
                   _sse({**_part("ok"), "usageMetadata": {"promptTokenCount": 9}})]
        r = _gemini(lambda req: replies.pop(0)).ask("full", [{"role": "user", "content": "a"}])
        assert r["error"] is None and waits[0] >= 37
        calls = []
        def daily(req):
            calls.append(1); return body("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "1s")
        try:
            _gemini(daily).ask("full", [{"role": "user", "content": "a"}]); assert False, "should have stopped"
        except L.Stop as e:
            assert "--resume" in str(e) and len(calls) == 1
    finally:
        L.time.sleep = old
    assert L.quota("not json") == (False, 0.0) and L.quota('{"error": "x"}') == (False, 0.0)


def _main(*argv):
    out, old = io.StringIO(), sys.argv
    sys.argv = ["live_compare", *argv]
    try:
        with contextlib.redirect_stdout(out):
            L.main()
        return out.getvalue(), None
    except SystemExit as e:
        return out.getvalue(), str(e.code)
    finally:
        sys.argv = old


def test_resume_sends_only_what_is_missing():
    """Stop part of the way through a turn, then carry on. Nothing is sent twice and every comparison is complete."""
    class Clf:
        threshold = 0.4
        def sentence_probs(self, texts, embedder): return [[(t, 0.0)] for t in texts]
    class Limited(L.Fake):
        left = 47
        def ask(self, arm, messages):
            if Limited.left == 0:
                raise L.Stop("daily limit")
            Limited.left -= 1
            return super().ask(arm, messages)
    olds = CM.ContextManager, L.Fake, L.ROOT
    try:
        with tempfile.TemporaryDirectory() as root:
            L.ROOT, L.Fake = root, Limited
            CM.ContextManager = lambda: olds[0](FakeEmbedder(), fact_clf=Clf())
            text, code = _main("--fake", "--turns", "30", "--conversations", "1")
            assert "daily limit" in code and "Incomplete run" in text
            Limited.left = 10 ** 6
            text, code = _main("--resume")
            assert code is None and "Incomplete" not in text and "30 turns where all three answered" in text, (code, text)
            rows = L.read_rows(L.last_run())
            real = [L.request_key(r) for r in rows if r["kind"] != "warmup"]
            assert len(real) == len(set(real)) == 3 * (30 + 5)
            assert sum(r["kind"] == "warmup" for r in rows) == 3
            text, _ = _main("--resume", "--conversations", "2")
            assert "102 requests to send" in text and "60 turns where all three answered" in text, text
            assert "60 turns" in _main("--summary")[0]
    finally:
        CM.ContextManager, L.Fake, L.ROOT = olds


def test_summary_reads_and_re_marks_a_run_from_the_first_version():
    with tempfile.TemporaryDirectory() as out:
        base = dict(conversation=0, arm="full", error=None, attempts=1, prompt_tokens=100, cached_tokens=0, output_tokens=5,
                    ttft_ms=1.0, manager_ms=0.0, input_usd=0.0, output_usd=0.0)
        reply = "Your essay is due on the fourteenth of March."
        rows = [{**base, "arm": arm, "turn": 29, "kind": kind, "reply": reply} for kind in ("turn", "recall") for arm in L.ARMS]
        for name, data in (("requests.jsonl", rows), ("recall.jsonl", [{"fact": "deadline", "in_prompt": True, "correct": False}] * 3)):
            with open(os.path.join(out, name), "w") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in data))
        with open(os.path.join(out, "meta.json"), "w") as fh:
            json.dump({"turns": 30, "model": "m"}, fh)
        text, _ = _main("--summary", out)
        assert "| 30 | full | 1/1 |" in text and "No misses." in text, text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
