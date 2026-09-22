"""API tests. They run against the real case files with a FAKE graph, so they need no TigerGraph connection."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.backend import Backend            # noqa: E402
from api.main import app, set_backend      # noqa: E402


class FakeConn:
    """Just enough of pyTigerGraph for the approval path."""

    def __init__(self):
        self.vertices = {}

    def getVerticesById(self, vtype, vid):
        # pyTigerGraph takes one id or a list of them; the queue reads all 20 cases in one call
        ids = vid if isinstance(vid, (list, tuple, set)) else [vid]
        return [{"v_id": i, "v_type": vtype, "attributes": self.vertices[(vtype, i)]}
                for i in ids if (vtype, i) in self.vertices]

    def runInterpretedQuery(self, query, params=None):
        """Only the approvals query is interpreted: return every InvestigationCase, as the real one does."""
        assert "InvestigationCase" in query
        return [{"R": [{"v_id": vid, "v_type": vt,
                        "attributes": {f"R.{k}": v for k, v in attrs.items()}}
                       for (vt, vid), attrs in self.vertices.items() if vt == "InvestigationCase"]}]

    def upsertVertex(self, vtype, vid, attrs):
        self.vertices.setdefault((vtype, vid), {}).update(attrs)
        return 1


class FakeTools:
    """A graph that answers the few calls the API makes, from the real case files' own data."""
    graph = "FraudGraph"

    def __init__(self):
        self.conn = FakeConn()
        self.calls = []

    def reset(self):
        self.calls = []

    @property
    def tool_calls(self):
        return len(self.calls)

    def get_transaction(self, txn_id):
        self.calls.append(("get_transaction", {"id": txn_id}, 0.0))
        return {"id": str(txn_id), "ts": "2016-11-21 20:30:00", "amount": 482.12, "channel": "online",
                "product_cd": "C", "model_score": 0.1278, "addr1": "264.0", "risk_score": 0.25}

    def card_window(self, card_id, center, hours, cutoff):
        self.calls.append(("card_window", {"card": card_id}, 0.0))
        return [{"id": "3476602", "ts": "2016-11-21 20:00:00", "amount": 478.95, "channel": "online",
                 "product_cd": "C", "model_score": 0.12}]

    def device_ring(self, txn_id, cutoff, window_days=14, baseline_days=30):
        self.calls.append(("device_ring", {"txn": txn_id}, 0.0))
        return {"window_uses": {"SM-G935F Build/NRD90M | Android 7.0 | chrome 62.0 for android | 1920x1080": [
            {"txn_id": "3478561", "card_id": "C13487-K1", "customer_id": "C13487", "ts": "2016-11-22 16:11:00",
             "amount": 74.96, "product_cd": "C", "proxy_type": "IP_PROXY:ANONYMOUS", "device_status": "New",
             "model_score": 0.37}]}}


@pytest.fixture(scope="module")
def client():
    set_backend(Backend(tools=FakeTools(), connect_graph=False))
    return TestClient(app)


# ---------------------------------------------------------------- queue
def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["cases"] == 20


def test_case_list_shape(client):
    rows = client.get("/api/cases").json()
    assert len(rows) == 20
    by_id = {r["case_id"] for r in rows}
    assert "HHG-001" in by_id and "HHG-020" in by_id
    for r in rows:
        assert r["verdict"] in ("fraud", "legitimate", "uncertain")
        assert 0 <= r["fraud_probability"] <= 1
        assert isinstance(r["sar"], bool) and r["tool_calls"] > 0
        assert r["approval_status"] in ("pending", "partially_approved", "approved", "rejected")
        for a in r["needs_approval"]:
            assert a["route"] in ("L1", "L2")


def test_queue_matches_the_case_files(client):
    rows = {r["case_id"]: r for r in client.get("/api/cases").json()}
    for path in sorted((ROOT / "cases").glob("HHG-*.json")):
        ans = json.loads(path.read_text(encoding="utf-8"))
        row = rows[ans["case_id"]]
        assert row["verdict"] == ans["case"]["verdict"]          # the UI shows what the agent decided
        assert row["fraud_probability"] == ans["case"]["fraud_probability"]
        assert row["sar"] == ans["sar"]["file"]


# ---------------------------------------------------------------- detail
def test_case_detail(client):
    d = client.get("/api/cases/HHG-006").json()
    assert d["case"]["pattern"] == "undocumented" and d["sar"]["file"] is True
    assert d["findings"]["structuring"]["fired"] is True
    assert d["pack"]["trigger_type"] == "customer_report" and d["pack"]["trigger_text"]
    assert all(c["ref"].startswith("rag:") for c in d["citations"])
    assert d["approval"]["required"], "HHG-006 has L1/L2 actions to approve"


def test_unknown_case_is_404(client):
    assert client.get("/api/cases/HHG-999").status_code == 404
    assert client.get("/api/cases/HHG-999/graph").status_code == 404


def test_similar_cases_come_from_history(client):
    rows = client.get("/api/cases/HHG-006/similar").json()
    ids = [r["case_id"] for r in rows]
    assert {"CC-3748", "CC-3841", "CC-3907", "CC-4086", "CC-4124"} <= set(ids)
    for r in rows:
        assert r["outcome"] in ("confirmed_fraud", "cleared") and r["notes"]


# ---------------------------------------------------------------- graph views
def node_kinds(g):
    return {e["data"]["kind"] for e in g["elements"] if "source" not in e["data"]}


def test_neighbourhood_has_card_txns_and_ring(client):
    g = client.get("/api/cases/HHG-014/graph").json()
    kinds = node_kinds(g)
    assert {"card", "txn", "device"} <= kinds and g["ring"] is True
    cards = [e for e in g["elements"] if e["data"].get("kind") == "card"]
    assert len(cards) == 20                                   # the flagged card plus 19 ring cards
    assert g["time_range"] and g["ring_profiles"]


def test_neighbourhood_without_ring(client):
    g = client.get("/api/cases/HHG-006/graph").json()
    assert g["ring"] is False
    assert node_kinds(g) == {"card", "txn"}       # no device node when no ring fired


def test_memory_links_cases_by_pattern(client):
    m = client.get("/api/memory").json()
    nodes = {e["data"]["id"]: e["data"] for e in m["elements"] if "source" not in e["data"]}
    edges = [e["data"] for e in m["elements"] if "source" in e["data"]]
    assert nodes["HHG-006"]["kind"] == "investigation"
    linked = {e["target"] for e in edges if e["source"] == "HHG-006"}
    assert {"CC-3748", "CC-3841", "CC-3907", "CC-4086", "CC-4124"} <= linked
    assert any(e["same_pattern"] for e in edges if e["source"] == "HHG-006")


# ---------------------------------------------------------------- approvals
def test_approval_roundtrip_writes_to_the_graph(client):
    before = client.get("/api/cases/HHG-006/approval").json()
    assert before["approval_status"] == "pending"
    required = [a["action"] for a in before["required"]]
    assert "BLOCK_CARD" in required and "FILE_REPORT" in required

    r1 = client.post("/api/cases/HHG-006/approval",
                     json={"action": "BLOCK_CARD", "decision": "approved", "approver": "lead@bank"}).json()
    assert r1["approval_status"] == "partially_approved" and r1["written_to_graph"] is True
    r2 = client.post("/api/cases/HHG-006/approval",
                     json={"action": "FILE_REPORT", "decision": "approved", "approver": "manager@bank"}).json()
    assert r2["approval_status"] == "approved"
    assert {e["action"] for e in r2["approvals"]} == {"BLOCK_CARD", "FILE_REPORT"}
    assert client.get("/api/cases/HHG-006/approval").json()["approval_status"] == "approved"


def test_rejection_marks_the_case_rejected(client):
    body = {"action": "BLOCK_CARD", "decision": "rejected", "approver": "lead@bank", "note": "customer called back"}
    out = client.post("/api/cases/HHG-008/approval", json=body).json()
    assert out["approval_status"] == "rejected" and out["approvals"][0]["note"] == "customer called back"


@pytest.mark.parametrize("body,expected", [
    ({"action": "CREATE_CASE", "decision": "approved"}, 400),      # auto route needs no approval
    ({"action": "BLOCK_CARD", "decision": "maybe"}, 400),          # not a decision
    ({"action": "BLOCK_ALL_CARDS", "decision": "approved"}, 400),  # not an action of this case
])
def test_approval_rejects_bad_input(client, body, expected):
    assert client.post("/api/cases/HHG-006/approval", json=body).status_code == expected


def test_approval_on_a_legitimate_case_has_nothing_to_approve(client):
    state = client.get("/api/cases/HHG-012/approval").json()
    assert state["required"] == []


# ---------------------------------------------------------------- streaming
def test_stream_emits_steps_and_a_decision(client, monkeypatch):
    """The SSE endpoint streams whatever run_investigation emits, ending with `end`."""
    def fake_run(case_id, emit):
        emit({"type": "start", "case_id": case_id})
        emit({"type": "step_end", "step": "investigate", "seconds": 1.2, "tool_calls": 12})
        emit({"type": "llm_tool", "tool": "device_ring", "params": {"window_days": 60}, "reason": "wider window"})
        emit({"type": "decision", "verdict": "fraud", "fraud_probability": 0.97})
        emit({"type": "done", "seconds": 2.0, "tool_calls": 12, "tokens": 900})

    from api import main
    monkeypatch.setattr(main.get_backend(), "run_investigation", fake_run)
    with client.stream("GET", "/api/cases/HHG-006/stream") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        payloads, ended = [], False
        for line in resp.iter_lines():
            if line.startswith("event: end"):
                ended = True                       # its own "data: {}" line follows; not an event
            elif line.startswith("data: ") and not ended:
                payloads.append(json.loads(line[6:]))
    types = [p.get("type") for p in payloads]
    assert types[0] == "start" and "decision" in types and types[-1] == "done" and ended
    assert any(p.get("type") == "llm_tool" and p["reason"] for p in payloads)


def test_stream_unknown_case_is_404(client):
    assert client.get("/api/cases/HHG-999/stream").status_code == 404


# ---------------------------------------------------------------- recorded runs (demo replay)
def test_run_is_recorded_and_replays_without_the_graph(client, tmp_path, monkeypatch):
    """A live run writes derived/runs/<case>.json; replay streams it back with no graph and no LLM."""
    from api import backend as backend_mod
    monkeypatch.setattr(backend_mod, "RUNS", tmp_path)
    b = backend_mod.Backend(tools=FakeTools(), connect_graph=False)

    events = []
    emit = b._recording("HHG-006", events.append)
    emit({"type": "start", "case_id": "HHG-006"})
    emit({"type": "step_end", "step": "investigate", "seconds": 1.0})
    emit({"type": "decision", "verdict": "fraud", "fraud_probability": 0.97})
    emit({"type": "done", "seconds": 2.0, "tool_calls": 16, "tokens": 6029})

    saved = json.loads((tmp_path / "HHG-006.json").read_text(encoding="utf-8"))
    assert [e["event"]["type"] for e in saved["events"]] == ["start", "step_end", "decision", "done"]
    assert saved["tokens"] == 6029 and saved["recorded_at"]
    assert b.recorded_runs()["HHG-006"]["events"] == 4

    back = []
    b.replay_investigation("HHG-006", back.append, speed=1000)
    assert back[0]["type"] == "replay"
    replayed = [e for e in back if e.get("replayed")]
    assert [e["type"] for e in replayed] == ["start", "step_end", "decision", "done"]
    assert replayed[2]["verdict"] == "fraud"          # the recorded decision, not a recomputed one


def test_replay_without_a_recording_says_so(client, tmp_path, monkeypatch):
    from api import backend as backend_mod
    monkeypatch.setattr(backend_mod, "RUNS", tmp_path)
    b = backend_mod.Backend(tools=FakeTools(), connect_graph=False)
    out = []
    b.replay_investigation("HHG-001", out.append)
    assert out[0]["type"] == "error" and "no saved run" in out[0]["message"]


def test_stream_mode_replay_never_runs_the_workflow(client, monkeypatch):
    from api import main
    b = main.get_backend()
    monkeypatch.setattr(b, "run_investigation",
                        lambda *a, **k: pytest.fail("replay must not run the workflow"))
    monkeypatch.setattr(b, "replay_investigation",
                        lambda cid, emit, speed=1.0: emit({"type": "done", "replayed": True, "case_id": cid}))
    with client.stream("GET", "/api/cases/HHG-006/stream?mode=replay") as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert '"replayed": true' in body and "event: end" in body


def test_stream_rejects_an_unknown_mode(client):
    assert client.get("/api/cases/HHG-006/stream?mode=sideways").status_code == 400
