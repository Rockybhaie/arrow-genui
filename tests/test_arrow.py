"""The live Arrow API end to end (offline answers, simulated face, no network, nothing logged)."""

import pytest
from fastapi.testclient import TestClient

from hci import config
from hci.agent.arrow import ArrowService
from hci.agent.llm import Budget, LookWriter
from hci.agent.runtime import AgentRuntime
from hci.agent.server import create_agent_app


@pytest.fixture()
def client(tmp_path):
    cfg = config.load()
    rt = AgentRuntime(cfg, sensors="off", policy="rule", log=False)
    w = LookWriter(cfg.study["looks"], providers=["offline"], budget=Budget(1, tmp_path / "u.json"))
    with TestClient(create_agent_app(rt, ArrowService(rt, w))) as c:
        yield c


def test_page_and_config(client):
    assert client.get("/arrow/").status_code == 200
    c = client.get("/arrow/config").json()
    assert len(c["looks"]) == 6 and c["llm"]["providers"][0]["name"] == "offline" and c["calibrate_s"] > 0


def test_ask_then_change_look(client):
    r = client.post("/arrow/ask", json={"question": "How do I choose a machine learning model?"}).json()
    assert r["blocks"] and r["look"] in {l["id"] for l in client.get("/arrow/config").json()["looks"]}
    other = "summary" if r["look"] != "summary" else "text"
    r2 = client.post("/arrow/look", json={"cid": r["cid"], "look": other, "why": "manual"}).json()
    assert r2["look"] == other and r2["blocks"] and "asked" in r2["reason"]
    assert client.post("/arrow/back", json={"cid": r["cid"], "look": r["look"]}).json()["ok"]


def test_bad_requests(client):
    assert client.post("/arrow/ask", json={"question": "   "}).status_code == 400
    assert client.post("/arrow/look", json={"cid": "nope", "look": "text"}).status_code == 404


def test_auto_reason_mentions_the_feeling_and_the_new_look(client):
    r = client.post("/arrow/ask", json={"question": "binary search"}).json()
    r2 = client.post("/arrow/look", json={"cid": r["cid"], "look": "visual", "emotion": {"dominant": "sad"}}).json()
    assert "discouraged" in r2["reason"] and "Visual" in r2["reason"]
