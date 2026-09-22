"""
api/backend.py - everything the API needs that is not HTTP: the case files, the graph (through the TigerGraph MCP
server) and the LangGraph workflow.

The UI never recomputes a decision. Verdicts, probabilities, actions, routes and the SAR decision are read from
cases/HHG-0xx.json (written by run_cases.py) and from the InvestigationCase vertices in the graph. The only thing
the API computes is the approval status, which is the analyst's own input.
"""
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "cases"
DERIVED = ROOT / "derived"
APPROVABLE = {"L1", "L2"}
GRAPH_RETRY_S = 20               # after a graph failure, serve from the case files for this long
APPROVAL_CACHE_S = 3             # the queue reads all 20 cases' approvals in one call, briefly cached
LOCK_WAIT_S = 0.5                # how long a read waits for the graph lock before serving cached data
APPROVALS_QUERY = ("INTERPRET QUERY () FOR GRAPH {graph} {{ S = {{InvestigationCase.*}}; R = SELECT s FROM S:s; "
                   "PRINT R[R.approval_status, R.approvals, R.approved_at]; }}")
RUNS = DERIVED / "runs"          # recorded SSE runs, replayed by the live screen without spending tokens
REPLAY_MAX_GAP_S = 6             # a replay never makes the demo wait longer than this between events


def _load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default if default is not None else {}


class Backend:
    """Holds the case files, one MCP graph session and the workflow. Graph calls are serialised with a lock
    because a single MCP stdio session is shared by all requests."""

    def __init__(self, tools=None, connect_graph=True):
        self.lock = threading.Lock()
        self.tools = tools
        self._connect_graph = connect_graph
        self._workflow = None
        self._writer = None
        self._rag = None
        self._graph_down_until = 0.0     # circuit breaker: stop retrying a dead graph on every request
        self._approvals, self._approvals_until = None, 0.0
        self.reload()

    # ------------------------------------------------------------------ case files
    def reload(self):
        self.cases = {p.stem: _load_json(p) for p in sorted(CASES.glob("HHG-*.json"))}
        # the findings from the run that produced cases/*.json; fall back to the phase-4 dump
        self.findings = _load_json(DERIVED / "case_findings.json") or _load_json(DERIVED / "phase4_findings.json")
        self.run_summary = _load_json(DERIVED / "run_summary.json")
        self.pack = {}
        import csv
        with open(ROOT / "case_pack.csv", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                self.pack[row["case_id"]] = row
        return len(self.cases)

    def graph_ok(self):
        return time.time() >= self._graph_down_until

    def graph_down(self, error):
        self._graph_down_until = time.time() + GRAPH_RETRY_S
        return str(error)[:200]

    def graph(self):
        if self.tools is None and self._connect_graph:
            from agent.mcp_tools import MCPGraphTools
            self.tools = MCPGraphTools()
        return self.tools

    # ------------------------------------------------------------------ queue + detail
    def case_list(self):
        out = []
        for cid, ans in sorted(self.cases.items()):
            case, pack = ans["case"], self.pack.get(cid, {})
            approval = self.approval_state(cid)
            out.append({
                "case_id": cid, "opened_at": pack.get("opened_at", ""),
                "trigger_type": pack.get("trigger_type", ""), "trigger_text": pack.get("trigger_text", ""),
                "card_id": pack.get("card_id", ""), "customer_id": pack.get("customer_id", ""),
                "bank_risk_score": float(pack["risk_score"]) if pack.get("risk_score") else None,
                "verdict": case["verdict"], "fraud_probability": case["fraud_probability"],
                "pattern": case["pattern"], "exposure_usd": case["exposure_usd"],
                "status": case["status"], "sar": ans["sar"]["file"],
                "n_affected": len(case["affected_txn_ids"]), "n_connected": len(case["connected_card_ids"]),
                "tool_calls": ans["tool_calls"], "tokens": ans["tokens"], "latency_s": ans["latency_s"],
                "graph_case_id": case["graph_case_id"],
                "needs_approval": [a for a in ans["next_best_actions"]["final"] if a["route"] in APPROVABLE],
                "approval_status": approval["approval_status"], "approvals": approval["approvals"]})
        return out

    def case_detail(self, case_id):
        ans = self.cases.get(case_id)
        if not ans:
            return None
        findings = (self.findings.get(case_id) or {}).get("findings", {})
        extras = ((self.findings.get(case_id) or {}).get("extras")
                  or (self.run_summary.get(case_id) or {}).get("extra_tools", []))
        evidence = ans["case"]["evidence"]
        return {
            **ans,
            "pack": self.pack.get(case_id, {}),
            "findings": {k: {"detector": k, "fired": v.get("fired"), "summary": v.get("summary"),
                             "txn_ids": v.get("txn_ids", []), "card_ids": v.get("card_ids", []),
                             "device_profiles": v.get("device_profiles", []), "details": v.get("details", {})}
                         for k, v in findings.items()},
            "llm_tools": extras,
            "citations": [e for e in evidence if str(e.get("ref", "")).startswith("rag:")],
            "retrieved": (self.findings.get(case_id) or {}).get("rag", {}),
            "graph_evidence": [e for e in evidence if e.get("source") == "graph"],
            "approval": self.approval_state(case_id),
            "episode": (findings.get("episode") or {}).get("details", {}).get("members", []),
        }

    # ------------------------------------------------------------------ graph reads
    def neighbourhood(self, case_id):
        """Cytoscape elements for the case: card, its episode transactions, devices, and for a ring case every
        other card on that device profile. Timestamps let the UI animate a time slider."""
        ans = self.cases.get(case_id)
        if not ans:
            return None
        findings = (self.findings.get(case_id) or {}).get("findings", {})
        ring = findings.get("ring", {})
        pack = self.pack.get(case_id, {})
        nodes, edges = {}, {}

        def node(nid, kind, label, **data):
            nodes.setdefault(nid, {"data": {"id": nid, "kind": kind, "label": label, **data}})

        def edge(src, dst, kind, **data):
            edges.setdefault(f"{src}->{dst}:{kind}", {"data": {"id": f"{src}->{dst}:{kind}", "source": src,
                                                               "target": dst, "kind": kind, **data}})

        card = pack.get("card_id", "")
        node(card, "card", card, focus=True, customer=pack.get("customer_id", ""))
        for m in (findings.get("episode") or {}).get("details", {}).get("members", []):
            node(m["id"], "txn", f"${abs(m['amount']):,.2f}", ts=m["ts"], amount=abs(m["amount"]),
                 channel=m.get("channel", ""), product=m.get("product_cd", ""))
            edge(card, m["id"], "MADE", ts=m["ts"])
        for profile in ring.get("device_profiles", []) if ring.get("fired") else []:
            node(profile, "device", profile.split(" | ")[0] or "device", profile=profile)
            edge(card, profile, "USED_DEVICE")
        # every other card on the ring device, with its uses in the window
        if ring.get("fired"):
            by_card = ring.get("details", {}).get("txns_by_card", {})
            uses = {c: len(v) for c, v in by_card.items()}
            for other in ring.get("card_ids", []):
                node(other, "card", other, uses=uses.get(other, 0))
                for profile in ring["device_profiles"]:
                    edge(other, profile, "USED_DEVICE", uses=uses.get(other, 0))
        timestamps = sorted(n["data"]["ts"] for n in nodes.values() if n["data"].get("ts"))
        return {"case_id": case_id, "elements": list(nodes.values()) + list(edges.values()),
                "ring": bool(ring.get("fired")), "time_range": [timestamps[0], timestamps[-1]] if timestamps else [],
                "ring_profiles": ring.get("device_profiles", []) if ring.get("fired") else []}

    def ring_timeline(self, case_id):
        """Every use of the case's ring device profile in the window (all cards), for the time slider."""
        findings = (self.findings.get(case_id) or {}).get("findings", {})
        ring = findings.get("ring", {})
        if not ring.get("fired"):
            return {"case_id": case_id, "uses": []}
        tools = self.graph() if self.graph_ok() else None
        if tools is None:
            return {"case_id": case_id, "uses": [], "graph_error": "graph unavailable"}
        try:
            with self.lock:
                data = tools.device_ring(self.pack[case_id]["flagged_txn_id"], self.pack[case_id]["opened_at"], 14, 30)
        except Exception as e:                    # workspace stopped / MCP down: the view degrades, the API does not
            return {"case_id": case_id, "uses": [], "graph_error": self.graph_down(e)}
        uses = []
        for profile, rows in (data.get("window_uses") or {}).items():
            if profile in ring.get("device_profiles", []):
                uses += [{"txn_id": u["txn_id"], "card_id": u["card_id"], "customer_id": u["customer_id"],
                          "ts": u["ts"], "amount": u["amount"], "proxy": u["proxy_type"],
                          "status": u["device_status"]} for u in rows]
        return {"case_id": case_id, "profile": ring["device_profiles"][0] if ring.get("device_profiles") else "",
                "uses": sorted(uses, key=lambda u: u["ts"])}

    def burst_timeline(self, case_id):
        """The card's transactions around the flagged one: amounts over time for the burst chart."""
        pack = self.pack.get(case_id)
        ans = self.cases.get(case_id)
        if not pack or not ans:
            return None
        tools = self.graph() if self.graph_ok() else None
        findings = (self.findings.get(case_id) or {}).get("findings", {})
        members = {m["id"] for m in (findings.get("episode") or {}).get("details", {}).get("members", [])}
        flagged_ts = ((findings.get("episode") or {}).get("details", {}).get("members") or [{}])[0].get("ts")
        rows, graph_error = [], None
        if tools is not None:
            try:
                with self.lock:
                    flagged = tools.get_transaction(pack["flagged_txn_id"])
                    window = tools.card_window(pack["card_id"], flagged["ts"], 48.0, pack["opened_at"])
                rows = [{"txn_id": t["id"], "ts": t["ts"], "amount": abs(t["amount"]), "channel": t["channel"],
                         "product": t["product_cd"], "model_score": t["model_score"],
                         "in_episode": t["id"] in members, "flagged": t["id"] == pack["flagged_txn_id"]}
                        for t in window]
            except Exception as e:
                graph_error = self.graph_down(e)
        if not rows:                              # fall back to the episode the policy already recorded
            rows = [{"txn_id": m["id"], "ts": m["ts"], "amount": abs(m["amount"]), "channel": m.get("channel", ""),
                     "product": m.get("product_cd", ""), "model_score": None, "in_episode": True,
                     "flagged": m["id"] == pack["flagged_txn_id"]}
                    for m in (findings.get("episode") or {}).get("details", {}).get("members", [])]
        return {"case_id": case_id, "card_id": pack["card_id"], "flagged_ts": flagged_ts,
                "rows": sorted(rows, key=lambda r: r["ts"]), "graph_error": graph_error}

    def similar(self, case_id):
        """The closed cases this investigation cited, with their own record from the history file."""
        import csv
        ans = self.cases.get(case_id)
        if not ans:
            return None
        wanted = set(ans["case"]["similar_prior_cases"])
        findings = (self.findings.get(case_id) or {}).get("findings", {})
        sig = {c["case_id"]: c for c in (findings.get("signature_cases") or {}).get("details", {}).get("cases", [])}
        rel = {}
        for c in (findings.get("similar_cases") or {}).get("details", {}).get("cases", []):
            rel[c["case_id"]] = c.get("via", "")
        rows = []
        with open(ROOT / "closed_cases_history.csv", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["case_id"] in wanted:
                    rows.append({"case_id": r["case_id"], "opened_at": r["opened_at"], "outcome": r["outcome"],
                                 "pattern": r["pattern"], "n_txns": int(r["n_txns"]),
                                 "exposure_usd": float(r["exposure_usd"]), "report_filed": r["report_filed"],
                                 "actions_taken": r["actions_taken"], "notes": r["analyst_notes"],
                                 "card_id": r["card_id"], "customer_id": r["customer_id"],
                                 "via": "signature" if r["case_id"] in sig else rel.get(r["case_id"], "graph"),
                                 "coverage": sig.get(r["case_id"], {}).get("coverage")})
        order = {cid: i for i, cid in enumerate(ans["case"]["similar_prior_cases"])}
        return sorted(rows, key=lambda r: order.get(r["case_id"], 99))

    def memory(self):
        """The case-memory view: this run's cases and the closed cases they cite, linked by pattern."""
        import csv
        nodes, edges = {}, []
        history = {}
        with open(ROOT / "closed_cases_history.csv", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                history[r["case_id"]] = r
        for cid, ans in sorted(self.cases.items()):
            case = ans["case"]
            nodes[cid] = {"data": {"id": cid, "kind": "investigation", "label": cid, "verdict": case["verdict"],
                                   "pattern": case["pattern"], "probability": case["fraud_probability"],
                                   "exposure": case["exposure_usd"], "sar": ans["sar"]["file"],
                                   "graph_case_id": case["graph_case_id"]}}
            for prior in case["similar_prior_cases"]:
                h = history.get(prior, {})
                nodes.setdefault(prior, {"data": {"id": prior, "kind": "closed", "label": prior,
                                                  "pattern": h.get("pattern", ""), "outcome": h.get("outcome", ""),
                                                  "exposure": float(h.get("exposure_usd", 0) or 0),
                                                  "notes": h.get("analyst_notes", "")}})
                edges.append({"data": {"id": f"{cid}->{prior}", "source": cid, "target": prior, "kind": "SIMILAR_TO",
                                       "same_pattern": h.get("pattern") == case["pattern"]}})
        return {"elements": list(nodes.values()) + edges}

    # ------------------------------------------------------------------ approvals
    def all_approvals(self, force=False):
        """Every InvestigationCase's approval attributes in ONE graph call, cached for a moment.

        The queue asks for 20 cases at once; one vertex read each made /api/cases take ~8 s.
        """
        if not force and time.time() < self._approvals_until and self._approvals is not None:
            return self._approvals
        rows = {}
        tools = self.graph() if self.graph_ok() else None
        if tools is not None:
            # A live investigation holds the lock for its whole run. The queue must not freeze behind it:
            # serve the last known approvals instead of waiting, and refresh on the next request.
            if not self.lock.acquire(timeout=LOCK_WAIT_S):
                return self._approvals if self._approvals is not None else {}
            try:
                # one interpreted query, not 20 vertex reads: getVerticesById loops per id (5.7 s for 20)
                got = tools.conn.runInterpretedQuery(APPROVALS_QUERY.format(graph=tools.graph))[0]["R"]
                rows = {v["v_id"]: {k.split(".", 1)[-1]: val for k, val in v["attributes"].items()} for v in got}
            except Exception as e:
                self.graph_down(e)
                rows = {}
            finally:
                self.lock.release()
        self._approvals, self._approvals_until = rows, time.time() + APPROVAL_CACHE_S
        return rows

    def approval_state(self, case_id, fresh=False):
        ans = self.cases.get(case_id, {})
        graph_id = ans.get("case", {}).get("graph_case_id")
        stored = {"approval_status": "pending", "approvals": []}
        attrs = self.all_approvals(force=fresh).get(graph_id) if graph_id else None
        if attrs:
            stored = {"approval_status": attrs.get("approval_status") or "pending",
                      "approvals": _load_json_str(attrs.get("approvals"))}
        required = [a for a in ans.get("next_best_actions", {}).get("final", []) if a["route"] in APPROVABLE]
        stored["required"] = required
        return stored

    def record_approval(self, case_id, action, decision, approver, note=""):
        """Write the analyst's decision on one L1/L2 action back to the InvestigationCase in the graph."""
        ans = self.cases.get(case_id)
        if not ans:
            raise KeyError(case_id)
        finals = {a["action"]: a for a in ans["next_best_actions"]["final"]}
        if action not in finals:
            raise ValueError(f"{action} is not a final action of {case_id}")
        if finals[action]["route"] not in APPROVABLE:
            raise ValueError(f"{action} is route {finals[action]['route']}: it needs no approval")
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be approved or rejected")
        state = self.approval_state(case_id, fresh=True)
        entries = [e for e in state["approvals"] if e.get("action") != action]
        entries.append({"action": action, "route": finals[action]["route"], "decision": decision,
                        "approver": approver or "analyst", "note": note,
                        "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")})
        required = {a["action"] for a in state["required"]}
        done = {e["action"]: e["decision"] for e in entries if e["action"] in required}
        if any(d == "rejected" for d in done.values()):
            status = "rejected"
        elif required and set(done) == required:
            status = "approved"
        elif done:
            status = "partially_approved"
        else:
            status = "pending"
        graph_id = ans["case"]["graph_case_id"]
        tools = self.graph()
        attrs = {"approval_status": status, "approvals": json.dumps(entries),
                 "approved_at": entries[-1]["at"]}
        if tools is not None and graph_id:
            with self.lock:
                call = getattr(tools, "_call_tool", None)
                if call:
                    call("tigergraph__add_node", {"graph_name": tools.graph, "vertex_type": "InvestigationCase",
                                                  "vertex_id": graph_id, "attributes": attrs})
                else:
                    tools.conn.upsertVertex("InvestigationCase", graph_id, attrs)
        self._approvals_until = 0.0            # the cached queue view is now stale
        return {"case_id": case_id, "graph_case_id": graph_id, "approval_status": status, "approvals": entries,
                "required": state["required"], "written_to_graph": bool(tools and graph_id)}

    # ------------------------------------------------------------------ live investigation
    # ------------------------------------------------------------------ recorded runs (demo replay)
    def recorded_runs(self):
        """Which cases have a saved run that can be replayed without touching the graph or the LLM."""
        out = {}
        for p in sorted(RUNS.glob("HHG-*.json")):
            rec = _load_json(p, {})
            if rec.get("events"):
                out[p.stem] = {"recorded_at": rec.get("recorded_at", ""), "events": len(rec["events"]),
                               "seconds": rec.get("seconds", 0), "tokens": rec.get("tokens", 0)}
        return out

    def replay_investigation(self, case_id, emit, speed=1.0):
        """Stream a previously recorded run, with its original pacing, spending no tokens and no graph calls.

        The events are exactly what the live run emitted, so the demo shows the same steps, tool calls, LLM tool
        choices and decision; only the waiting is simulated.
        """
        rec = _load_json(RUNS / f"{case_id}.json", {})
        events = rec.get("events") or []
        if not events:
            emit({"type": "error", "message": f"no saved run for {case_id}; run it live once to record one"})
            return
        speed = max(float(speed or 1.0), 0.1)
        emit({"type": "replay", "case_id": case_id, "recorded_at": rec.get("recorded_at", ""),
              "events": len(events), "speed": speed})
        started = time.time()
        for item in events:
            wait = item.get("at", 0) / speed - (time.time() - started)
            if wait > 0:
                time.sleep(min(wait, REPLAY_MAX_GAP_S))
            event = dict(item.get("event") or {})
            event["replayed"] = True
            emit(event)

    def _recording(self, case_id, emit):
        """Wrap an emitter so the run is also written to derived/runs/<case>.json, with each event's offset."""
        started, kept = time.time(), []

        def wrapped(event):
            kept.append({"at": round(time.time() - started, 2), "event": event})
            if event.get("type") in ("done", "error"):
                RUNS.mkdir(parents=True, exist_ok=True)
                (RUNS / f"{case_id}.json").write_text(json.dumps(
                    {"case_id": case_id, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "seconds": event.get("seconds", 0), "tokens": event.get("tokens", 0),
                     "tool_calls": event.get("tool_calls", 0), "events": kept},
                    indent=1, default=str), encoding="utf-8")
            emit(event)

        return wrapped

    def run_investigation(self, case_id, emit, record=True):
        """Run one case through the LangGraph workflow, emitting every step, tool call, LLM choice and the policy
        decision as it happens. The decision still comes from agent/policy.py; nothing here re-decides.

        Every event is also saved to derived/runs/<case>.json so the same run can be replayed for free.
        """
        from agent.detectors import load_case_pack
        from agent.graph_workflow import build_workflow
        from agent.llm import get_writer
        from agent.policy import Calibration
        from agent.rag import RagIndex

        ctx = next((c for c in load_case_pack() if c.case_id == case_id), None)
        if ctx is None:
            emit({"type": "error", "message": f"unknown case {case_id}"})
            return
        if record:
            emit = self._recording(case_id, emit)
        tools = self.graph()
        with self.lock:
            if self._writer is None:
                self._writer = get_writer()
                self._rag = RagIndex(tools)
            writer = self._writer
            seen = {"calls": 0}
            t0 = time.time()
            emit({"type": "start", "case_id": case_id, "trigger_type": ctx.trigger_type,
                  "trigger_text": ctx.trigger_text, "card_id": ctx.card_id, "writer": writer.provider})

            def on_event(event):
                if event.get("type") == "step_end":
                    for name, params, secs in tools.calls[seen["calls"]:]:
                        emit({"type": "tool_call", "step": event["step"], "tool": name,
                              "params": {k: str(v)[:80] for k, v in (params or {}).items()}, "seconds": secs})
                    seen["calls"] = len(tools.calls)
                emit(event)

            tools.reset()
            tokens0 = writer.tokens
            app = build_workflow(tools, Calibration(), writer, self._rag, verbose=False, on_event=on_event)
            state = app.invoke({"ctx": ctx})
            d = state["decision"]
            emit({"type": "decision", "verdict": d.verdict, "fraud_probability": d.fraud_probability,
                  "probability_before_evidence": d.probability_before_evidence, "pattern": d.pattern,
                  "branch": d.branch, "exposure_usd": d.exposure_usd, "affected": d.affected_txn_ids,
                  "connected_cards": d.connected_card_ids, "rules": d.rules, "stop_reason": d.stop_reason,
                  "sar": d.sar_file, "contributions": [{"name": n, "delta": delta, "text": text}
                                                        for n, delta, text in d.contributions],
                  "initial": [a.__dict__ for a in d.initial], "final": [a.__dict__ for a in d.final],
                  "what_changed": d.what_changed})
            for r in d.evidence_requests:
                # r has its own "type" (customer_validation...), so name it request_type or it would overwrite ours
                emit({"type": "evidence_request", "request_type": r["type"],
                      "asked_after_step": r["asked_after_step"], "assumed_response": r["assumed_response"]})
            emit({"type": "done", "seconds": round(time.time() - t0, 1), "tool_calls": tools.tool_calls,
                  "tokens": writer.tokens - tokens0, "summary": state.get("summary", ""),
                  "uncertainty": state.get("uncertainty", ""), "graph_case_id": state.get("graph_case_id", "")})


def _load_json_str(value):
    if not value:
        return []
    try:
        out = json.loads(value)
        return out if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []
