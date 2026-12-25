"""Run with:  python tests/test_live_compare.py   (or pytest). No key, no network, no model download."""
import sys, os, json, tempfile, argparse
os.environ['MEMORY_SCALE'] = 'off'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import httpx
import bench.live_compare as L
from bench.live_conversation import FACT_SETS, QUESTIONS, build, known_by
from memory.context_manager import ContextManager
from memory.hybrid import build_hybrid, HEADER
from memory.tiers import count_tokens
from test_memory import FakeEmbedder, _chat

ARGS = argparse.Namespace(price_in=0.30, price_cached=0.03, price_out=2.50, budget=1500, turns=30, pace=0, max_usd=5,
                          fake=True, model="test-model")


def _gemini(handler):
    g = L.Gemini("SECRET-KEY", "test-model", "minimal", 50)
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
            assert not any(key in f["ask"].lower() for key in f["keys"]), f["id"]
            where = [t for t, x in enumerate(texts) if any(key in x.lower() for key in f["keys"])]
            assert where == ([] if "reply" in f else [max(f["turns"])]), (f["id"], where)
            if "reply" in f:
                assert any(key in f["reply"].lower() for key in f["keys"])
        assert len(known_by(facts, 49)) == 6 and len(known_by(facts, 99)) == 7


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
        text = L.summarise(run.rows, run.recall, ARGS)
        assert "DRY RUN" in text and "| hybrid |" in text and "Facts recalled" in text
        assert len(json.load(open(os.path.join(out, "conversation_0.json")))) == 60
        assert sum(1 for _ in open(os.path.join(out, "requests.jsonl"))) == len(run.rows)
        assert all(r["correct"] for r in run.recall if r["arm"] == "full"), "full always has every fact"


def test_spending_limit_stops_the_run_and_the_data_survives():
    a = argparse.Namespace(**{**vars(ARGS), "max_usd": 0.0005})
    with tempfile.TemporaryDirectory() as out:
        run = L.Run(a, L.Fake(count_tokens), ContextManager(FakeEmbedder()), out)
        try:
            run.conversation(0)
            assert False, "should have stopped"
        except L.OverBudget:
            pass
        assert os.path.getsize(os.path.join(out, "requests.jsonl")) > 0
        assert os.path.exists(os.path.join(out, "conversation_0.json"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
