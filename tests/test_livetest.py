"""Live comparative test: counterbalancing, static vs adaptive behaviour, a whole session, the report."""

import json
import random
import shutil
import time
from collections import Counter

import pytest
import yaml
from fastapi.testclient import TestClient

from hci import adapt, config, content, counterbalance, livetest
from hci.clock import now
from hci.sensing import Sensing, planned
from hci.server import create_app
from hci.session import Session

QUERIES = ["l1", "l2", "l3", "l4"]


@pytest.fixture()
def lt_content(tmp_path, monkeypatch):
    """Placeholder live-test questions (copies of study questions) in a temp folder."""
    folder = tmp_path / "content"
    folder.mkdir()
    for src, dst in zip(["q1", "q2", "q3", "q4"], QUERIES):
        q = yaml.safe_load((content.CONTENT / f"{src}.yaml").read_text(encoding="utf-8"))
        q["id"] = dst
        (folder / f"{dst}.yaml").write_text(yaml.safe_dump(q, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(content, "CONTENT", folder)
    return folder


def test_conditions_are_balanced():
    count = Counter()
    for n in range(1, 9):
        c = counterbalance.conditions(f"P{n:02d}", QUERIES)
        assert sorted(c.values()) == ["adaptive", "adaptive", "static", "static"]
        count.update(q for q, v in c.items() if v == "adaptive")
    assert set(count.values()) == {4}


def test_static_never_switches_and_chooser_picks(lt_content):
    cfg = config.load()
    neg = [{"t": 100 + i / 10, "face": 1, "valence": -0.6, **{f"p_{c}": 0.3 for c in ("anger", "sad")}} for i in range(46)]
    static = adapt.QueryAdapter({**cfg.adaptation, "static": True}, cfg.looks, "text", random.Random(0))
    assert static.should_switch(neg, 104.5)[0] is None
    picked = adapt.QueryAdapter(cfg.adaptation, cfg.looks, "text", random.Random(0), chooser=lambda a, s: "summary")
    assert picked.should_switch(neg, 104.5)[0] == "summary"


def test_livetest_session_and_report(tmp_path, lt_content):
    cfg = config.load()
    s = Session(cfg, "P02", fast=True, pilot=True, data_root=tmp_path / "lt",
                sensor_plan=planned(cfg.devices, mode="mock"), livetest=True)
    assert s.cfg.queries == QUERIES and sorted(s.conditions.values()) == ["adaptive"] * 2 + ["static"] * 2
    sensing = Sensing(s.store, mode="mock", devices=cfg.devices)
    sensing.start()
    s.attach_sensing(sensing)
    client = TestClient(create_app(s))
    info = client.get("/api/session").json()
    auto = {}
    for st in info["steps"]:
        i, kind, p = st["index"], st["type"], st["params"]
        client.post("/api/step/start", json={"index": i, "t": now()})
        if kind == "end":
            break
        data = {}
        if kind == "consent":
            data = {"agreed": True}
        elif kind == "rest":
            time.sleep(p["duration"] + 0.3)
        elif kind == "query":
            q = p["query"]["id"]
            client.post("/api/query/look", json={"query_id": q, "look": p["start_look"], "reason": "initial", "t": now()})
            client.post("/api/pilot/frown")
            sw, deadline = None, time.time() + 7
            while sw is None and time.time() < deadline:
                time.sleep(0.3)
                sw = client.post("/api/adapt/poll", json={"query_id": q}).json()["switch"]
            auto[q] = sw is not None
            if sw:
                client.post("/api/query/look", json={"query_id": q, "look": sw["to"], "reason": "auto",
                                                     "adaptation_id": sw["id"], "t": now()})
                client.post("/api/adapt/resolve", json={"id": sw["id"], "response": "keep", "t": now()})
            data = {"ratings": {"satisfaction": 5}, "quiz_answer": content.load_query(q)["quiz"]["answer"], "t_done": now()}
        elif kind == "debrief":
            data = {"retain_data": "yes"}
        client.post("/api/step/complete", json={"index": i, "t": now(), "data": data})
    assert s.done.wait(15)
    for q, cond in s.conditions.items():
        assert auto[q] == (cond == "adaptive"), (q, cond)
    lt = json.loads((tmp_path / "lt" / "P02" / "livetest.json").read_text())
    assert lt["conditions"] == s.conditions and lt["baseline"] and lt["baseline"]["samples"] >= 20
    summary = livetest.report(tmp_path / "lt", out=tmp_path / "res")
    assert summary["participants"] == 1 and summary["measures"]["n_auto"]["adaptive"] == 1.0
    assert summary["measures"]["n_auto"]["static"] == 0.0
    shutil.rmtree(tmp_path / "lt", ignore_errors=True)
