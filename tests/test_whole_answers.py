"""Run with:  python -m pytest tests/test_whole_answers.py   No key, no network, no model download."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main
import bench.claim_compare as C
from bench.claim_calls import N_CALLS, SYSTEM, build
from memory import whole_answers as W


def _call(n=30, talk="Thanks for that. I'm adding it to the notes now, so bear with me while the page loads. "):
    m = [{"role": "system", "content": "S"}]
    for i in range(n):
        m += [{"role": "assistant", "content": talk * 3 + f"What about item {'abcdefghij'[i % 10]}?"}, {"role": "user", "content": "No."}]
    return m


def test_small_chats_are_untouched_whatever_the_system_prompt_size():
    m = _call(5)
    m[0]["content"] = "rules " * 5000
    kept, tiers = W.build(m)
    assert kept == m and all(t["tier"] == "full" for t in tiers)


def test_long_chats_keep_the_caller_and_every_question():
    m = _call(60)
    m[5]["content"] = "Thank you. Your reference is CL 88213. What about the next one?"
    before = [dict(x) for x in m]
    kept, tiers = W.build(m)
    assert m == before
    assert [x for x in kept if x["role"] == "user"] == [x for x in m if x["role"] == "user"]
    assert sum(x["content"].endswith("?") for x in kept) == 60
    assert any("CL 88213" in x["content"] for x in kept) and kept[-4:] == m[-4:]
    assert sum(t["tokens"] for t in tiers) < 0.5 * sum(t["tokens_full"] for t in tiers)
    assert [t["index"] for t in tiers] == list(range(len(m)))


def test_which_agent_sentences_are_kept():
    keep = W.worth_keeping
    assert keep("Lovely. I can post a cheque or use your bank. Which suits you? I'm just typing.") == "I can post a cheque or use your bank. Which suits you?"
    assert keep("I see. Someone called Priya will ring you. Bye now.") == "Someone called Priya will ring you."
    assert keep("It comes at half past seven. Take care.") == "It comes at half past seven."
    assert keep("I'm sorry to hear that. I know it's hard.") == ""


def test_tool_calls_and_results_are_never_cut():
    m = _call(60)
    m[3:3] = [{"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "a", "content": '{"excess": 350, ' + '"note": "x", ' * 60 + '"cover": "third party"}'}]
    kept, _ = W.build(m)
    assert m[3] in kept and m[4] in kept


def test_the_proxy_uses_it_only_when_asked(monkeypatch):
    monkeypatch.delenv("MANAGER", raising=False)
    monkeypatch.delenv("STANDIN", raising=False)
    assert main._manager_name() == "memory"
    monkeypatch.setenv("MANAGER", "whole")
    m = _call(60)
    assert main.manager_build(m, 8000)[0] == W.build(m)[0]


def test_claim_calls_are_well_formed():
    for k in range(N_CALLS):
        for talk in (1, 2):
            call = build(k, talk)
            assert call == build(k, talk) and len(call["facts"]) == 8
            m = call["messages"]
            assert [x["role"] for x in m] == ["assistant", "user"] * (len(m) // 2)
            for f in call["facts"]:
                assert all(piece in m[i]["content"] for i, piece in f["needs"]), (k, f)
                if f["keys"][0] not in ("yes", "no"):
                    said = " ".join(piece for _, piece in f["needs"][:2])
                    assert f["id"] in ("money", "pay", "laptops", "people") or C.correct_claim(said, f), (k, f)
                    assert not C.correct_claim(f["ask"], f) or f["id"] in ("money", "own", "plain"), (k, f)


def test_reached_needs_the_question_as_well_as_the_answer():
    f = {"needs": [(1, "Two."), (0, "How many cars?")]}
    tiers = [{"index": 0, "tier": "full"}, {"index": 1, "tier": "archived"}, {"index": 2, "tier": "full"}]
    sent = [{"content": SYSTEM}, {"content": "Two."}]
    assert not C.reached(f, sent, tiers)
    tiers[1]["tier"] = "summary"
    assert C.reached(f, [sent[0], {"content": "How many cars?"}, sent[1]], tiers)


def test_marking():
    ok = lambda reply, *keys: C.correct_claim(reply, {"keys": list(keys)})
    assert ok("Two other vehicles.", "two", "2") and ok("There were 2.", "two", "2") and not ok("There were 12.", "two", "2")
    assert ok("You rent it.", "rent") and not ok("It's a different one.", "rent") and not ok("Not known.", "own")
    assert ok("No, you said nobody was hurt.", "no") and not ok("Not sure, sorry.", "no") and not ok("Yes.", "no")
    assert ok("It's C L eight eight two one three.", "CL88213") and ok("By 7pm.", "seven", "7")
    assert ok("One thousand, one hundred and fifty pounds.", "1150") and ok("Four hundred and eighty pounds.", "480")
    assert ok("Two thousand and fifty pounds.", "2050") and not ok("Nine hundred pounds.", "1150")
    assert not ok("I don't know if it was two.", "two", "2")


def test_live_run_asks_identical_prompts_once():
    class CM:
        def build(self, messages, budget): return messages[:1] + messages[-3:], []
    call = build(0)                                          # a brief call, so `whole` sends exactly what `full` does
    groups = C.prompts(CM(), call, call["facts"][0])
    assert [arms for arms, _ in groups] == [("full", "whole"), ("current",)]
