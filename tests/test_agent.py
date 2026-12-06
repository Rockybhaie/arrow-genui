import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hci import config
from hci.agent import dataset, features, model, policy, synthetic
from hci.agent.runtime import AgentRuntime
from hci.agent.server import create_agent_app
from hci.storage import SNAPSHOT


@pytest.fixture(scope="module")
def cfg():
    return config.load()


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    synthetic.make(root, n=12, seed=1)
    return root


@pytest.fixture(scope="module")
def trained(synth, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "policy.joblib"
    meta = model.train(dataset.build([synth]), path, source="synthetic")
    return path, meta


def _neg_state(qtype, current="text"):
    s = synthetic._snapshot(__import__("random").Random(0), negative=True)
    return {**s, "query_type": qtype, "current": current, "switches": 0}


# ------------------------------------------------------------------ features and dataset
def test_feature_vector_has_a_fixed_length_and_handles_missing_emotion():
    n = len(features.names())
    assert features.vector({}, "text").shape == (n,)
    assert features.vector({"valence": "", "query_type": "nonsense"}, "visual").shape == (n,)


def test_dataset_reads_the_study_files(synth):
    df = dataset.build([synth])
    assert set(df["kind"]) >= {"change", "preferred"}
    assert df["reward"].between(0, 1).all()
    assert df["group"].nunique() == 12
    assert {"valence", "current", "query_type"} <= set(df.iloc[0]["state"])


def test_a_go_back_also_teaches_that_staying_was_better(tmp_path):
    folder = tmp_path / "P01"
    folder.mkdir()
    snap = {f"before_{k}": "" for k in SNAPSHOT}
    pd.DataFrame([{"participant": "P01", "query_id": "q1", "query_type": "comparison", "attempt": 1, "t": 1.0,
                   "trigger": "auto", "from_look": "text", "to_look": "visual", "response": "back",
                   "time_on_new_look_s": 2.0, **snap}]).to_csv(folder / "adaptations.csv", index=False)
    df = dataset.build([tmp_path])
    change = df[df.kind == "change"].iloc[0]
    stay = df[df.kind == "back-stay"].iloc[0]
    assert change.candidate == "visual" and change.reward == 0.0
    assert stay.candidate == "text" and stay.reward == 1.0


# ------------------------------------------------------------------ model
def test_model_recovers_the_hidden_preference_and_beats_baselines(trained):
    path, meta = trained
    m = meta["metrics"]
    assert m["log_loss_model"] < m["log_loss_constant"]
    assert m["top1_preferred_model"] > m["top1_preferred_random_look"]
    scorer = model.LookScorer(path)
    for qtype, best in synthetic.HELPS_WHEN_NEGATIVE.items():
        scores = scorer.score(_neg_state(qtype), features.LOOKS)
        assert max(scores, key=scores.get) == best, (qtype, scores)


def test_saved_metadata_is_written_next_to_the_model(trained):
    path, _ = trained
    assert path.with_suffix(".json").exists()


# ------------------------------------------------------------------ policy
def test_learned_policy_switches_to_the_best_look_or_holds(cfg, trained):
    path, _ = trained
    p = policy.LearnedPolicy(cfg.adaptation, model.LookScorer(path), margin=0.05, explore=0.0)
    a = policy.new_adapter(cfg.adaptation, cfg.looks, "text")
    d = p.choose(_neg_state("calculation"), a, "calculation", proposed="simple")
    assert d.switch and d.to == "example" and d.scores["example"] > d.scores["text"]
    a2 = policy.new_adapter(cfg.adaptation, cfg.looks, "example")
    d2 = p.choose(_neg_state("calculation", current="example"), a2, "calculation", proposed="simple")
    assert not d2.switch and d2.reason.startswith("model")


def test_auto_falls_back_to_the_rule_without_a_model(cfg, tmp_path):
    p, note = policy.load(cfg.adaptation, {"model": str(tmp_path / "missing.joblib")}, "auto")
    assert isinstance(p, policy.RulePolicy) and not isinstance(p, policy.LearnedPolicy) and "rule" in note
    with pytest.raises(FileNotFoundError):
        policy.load(cfg.adaptation, {"model": str(tmp_path / "missing.joblib")}, "model")


# ------------------------------------------------------------------ the live agent over HTTP
def test_agent_api_end_to_end_with_simulated_face(cfg, trained, monkeypatch, tmp_path):
    path, _ = trained
    monkeypatch.setitem(cfg.study, "agent", {**cfg.study.get("agent", {}), "model": str(path), "explore": 0.0})
    monkeypatch.setattr("hci.agent.runtime.LIVE", tmp_path)
    rt = AgentRuntime(cfg, sensors="mock", policy="model", seed=3).start()
    try:
        c = TestClient(create_agent_app(rt))
        st = c.get("/agent/status").json()
        assert st["ok"] and st["policy"]["policy"] == "model" and len(st["looks"]) == 6
        q5 = c.get("/agent/content/q5").json()
        assert "answer" not in q5["quiz"] and len(q5["looks"]) == 6
        assert c.get("/agent/content/nope").status_code == 404

        r = c.post("/agent/register", json={"content_id": "q5", "query_type": "calculation",
                                            "looks": list(q5["looks"]), "start_look": "text"}).json()
        cid = r["cid"]
        assert c.post("/agent/decide", json={"cid": cid}).json()["switch"] is False      # calm face
        assert c.post("/agent/frown").json()["ok"]
        d, deadline = None, time.time() + 12
        while time.time() < deadline:
            time.sleep(0.3)
            d = c.post("/agent/decide", json={"cid": cid}).json()
            if d["switch"]:
                break
        assert d["switch"] and d["from"] == "text" and d["to"] == "example" and d["scores"]
        assert c.post("/agent/resolve", json={"cid": cid, "id": d["id"], "response": "keep"}).json()["ok"]
        ranked = c.post("/agent/rank", json={"cid": cid}).json()["scores"]
        assert "example" not in ranked and len(ranked) == 5
        m = c.post("/agent/manual", json={"cid": cid, "to": "summary"}).json()
        assert m["ok"]
        assert c.post("/agent/end", content=f'{{"cid": "{cid}"}}', headers={"Content-Type": "text/plain"}).json()["ok"]
    finally:
        rt.stop()

    decisions = pd.read_csv(rt.folder / "decisions.csv")
    assert list(decisions.trigger) == ["auto", "manual"]
    assert decisions.iloc[0].response == "keep" and decisions.iloc[0].policy == "model"
    assert decisions.iloc[0].before_negative_fraction >= cfg.adaptation["min_fraction"]
    # live logs have the study's columns, so they can be trained on
    live = dataset.build([tmp_path], include_live=True)
    assert len(live[live.kind == "change"]) == 2


def test_other_websites_need_to_be_allowed(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr("hci.agent.runtime.LIVE", tmp_path)
    rt = AgentRuntime(cfg, sensors="off", policy="rule").start()
    try:
        c = TestClient(create_agent_app(rt))
        ok = c.get("/agent/status", headers={"Origin": "http://localhost:5500"})
        bad = c.get("/agent/status", headers={"Origin": "https://evil.example"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5500"
        assert "access-control-allow-origin" not in bad.headers
    finally:
        rt.stop()


def test_generate_without_credentials_fails_cleanly(cfg, monkeypatch, tmp_path):
    from hci.agent import generate
    monkeypatch.setattr("hci.agent.runtime.LIVE", tmp_path)

    def unavailable(self, question, looks, subject="", source_text=""):
        raise generate.GeneratorUnavailable("no credentials")
    monkeypatch.setattr(generate.Generator, "generate", unavailable)
    rt = AgentRuntime(cfg, sensors="off", policy="rule").start()
    try:
        r = TestClient(create_agent_app(rt)).post("/agent/generate", json={"question": "What is overfitting?"})
        assert r.status_code == 503 and "credentials" in r.json()["error"]
    finally:
        rt.stop()


def test_generated_blocks_are_validated():
    from hci.agent.generate import Generator
    assert Generator._errors("text", [{"type": "heading", "text": "Hi"}]) == []
    assert Generator._errors("text", [{"type": "table", "columns": ["a"], "rows": [["1", "2"]]}])
    assert Generator._errors("text", [])
    assert Generator._parse('```json\n{"text": []}\n```') == {"text": []}


def test_gemini_provider_parses_answers_retries_and_reports_refusals(monkeypatch):
    import httpx
    from hci.agent import generate
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(generate.time, "sleep", lambda s: None)
    replies = []

    def fake_post(url, json, headers, timeout):
        assert url.endswith("/models/gemini-4-hydrogen:generateContent") and headers["x-goog-api-key"] == "test-key"
        assert "key=" not in url                                  # key goes in a header, never in the URL
        return replies.pop(0)
    monkeypatch.setattr(httpx, "post", fake_post)
    ok = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": '{"text": []}'}]}}]}
    replies[:] = [httpx.Response(503, json={"error": {"message": "high demand"}}), httpx.Response(200, json=ok)]
    g = generate.Generator({}, "gemini", "gemini-4-hydrogen")
    assert g._ask("sys", "user") == '{"text": []}'
    replies[:] = [httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})]
    with pytest.raises(generate.GeneratorUnavailable, match="declined"):
        g._ask("sys", "user")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(generate, "secret", lambda name: None)
    with pytest.raises(generate.GeneratorUnavailable, match="GEMINI_API_KEY"):
        g._ask("sys", "user")
