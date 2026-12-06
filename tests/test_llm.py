"""LookWriter: provider fallback, validation + retry, cache, budget. No network: providers are fakes."""

import json
from pathlib import Path

import pytest

from hci import config
from hci.agent import llm

LOOKS = config.load().study["looks"]
GOOD = {"blocks": [{"type": "heading", "text": "Binary search"}, {"type": "paragraph", "text": "Halve the list each time."}]}


class Fake(llm.Provider):
    def __init__(self, name, replies, key="k"):
        super().__init__({"model": f"{name}-model", "price_in": 1.0, "price_out": 2.0}, 1)
        self.name, self.replies, self._key, self.calls = name, list(replies), key, []

    def key(self):
        return self._key

    def complete(self, system, user):
        self.calls.append((system, user))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, 1000, 500


def writer(tmp_path, *providers, limit=2.0):
    w = llm.LookWriter(LOOKS, budget=llm.Budget(limit, tmp_path / "usage.json"))
    w.providers = list(providers)
    return w


def test_first_provider_answers(tmp_path):
    a = Fake("openai", [json.dumps(GOOD)])
    res = writer(tmp_path, a, Fake("gemini", [])).write("How does binary search work?", "text")
    assert res.provider == "openai" and res.blocks[0]["text"] == "Binary search"
    assert res.cost_usd == pytest.approx((1000 * 1.0 + 500 * 2.0) / 1e6)


def test_falls_back_when_openai_fails(tmp_path):
    a = Fake("openai", [llm.LLMUnavailable("429 quota")])
    b = Fake("gemini", [json.dumps(GOOD)])
    res = writer(tmp_path, a, b).write("q", "steps")
    assert res.provider == "gemini" and "429" in res.attempts[0]


def test_skips_provider_without_key(tmp_path):
    a = Fake("openai", [], key="")
    b = Fake("gemini", [json.dumps(GOOD)])
    assert writer(tmp_path, a, b).write("q", "text").provider == "gemini" and not a.calls


def test_invalid_reply_is_retried_with_the_errors(tmp_path):
    bad = json.dumps({"blocks": [{"type": "nonsense"}]})
    a = Fake("openai", [bad, json.dumps(GOOD)])
    res = writer(tmp_path, a).write("q", "text")
    assert len(a.calls) == 2 and "invalid" in a.calls[1][1] and res.blocks == GOOD["blocks"]


def test_cache_and_reason_in_prompt(tmp_path):
    a = Fake("openai", [json.dumps(GOOD)])
    w = writer(tmp_path, a)
    w.write("Q", "visual", reason="the student looked confused", reference=GOOD["blocks"])
    w.write("q ", "visual")
    assert len(a.calls) == 1
    system, user = a.calls[0]
    assert "visual" in system and "looked confused" in user and "Binary search" in user


def test_budget_stops_paid_calls(tmp_path):
    a = Fake("openai", [json.dumps(GOOD)])
    w = writer(tmp_path, a, limit=0.0)
    with pytest.raises(llm.LLMUnavailable):
        w.write("q", "text")


def test_offline_provider_serves_study_answers(tmp_path):
    w = llm.LookWriter(LOOKS, providers=["offline"], budget=llm.Budget(1, tmp_path / "u.json"))
    for look in LOOKS:
        res = w.write("Which machine learning model should I choose?", look)
        assert res.provider == "offline" and not llm.errors(res.blocks, look)


def test_parse_blocks_handles_fences_and_arrays():
    assert llm.parse_blocks("```json\n" + json.dumps(GOOD) + "\n```") == GOOD["blocks"]
    assert llm.parse_blocks(json.dumps(GOOD["blocks"])) == GOOD["blocks"]


@pytest.mark.skipif(not Path("dataset/interactions.csv").exists(), reason="dataset/ is shared on request")
def test_llm_judge_with_a_fake_model(tmp_path):
    from hci.analysis import llm_judge
    a = Fake("openai", ['{"look": "steps", "ranking": ["steps"]}'] * 6)
    w = writer(tmp_path, a)
    s = llm_judge.run(variants=["signals"], limit=3, out=tmp_path, log=lambda *x: None, writer=w)
    assert s["signals"]["sets"] == 3 and len(a.calls) == 3 and "calm face" in a.calls[0][1]
    s2 = llm_judge.run(variants=["signals"], limit=3, out=tmp_path, log=lambda *x: None, writer=w)
    assert len(a.calls) == 3 and s2["signals"]["top1"] == s["signals"]["top1"]           # cached


def test_step_numbers_are_dropped():
    from hci.agent.llm import parse_blocks
    blocks = parse_blocks('{"blocks": [{"type": "steps", "items": [{"title": "1. Count the work", "text": "a"},'
                          ' {"title": "Step 2: Sum", "text": "b"}, {"title": "3) Simplify", "text": "c"}]},'
                          ' {"type": "example", "title": "t", "setup": "s", "steps": ["1. one", "two"], "result": "r"}]}')
    assert [i["title"] for i in blocks[0]["items"]] == ["Count the work", "Sum", "Simplify"]
    assert blocks[1]["steps"] == ["one", "two"]
