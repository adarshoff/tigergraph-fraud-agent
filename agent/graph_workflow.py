"""
agent/graph_workflow.py - the LangGraph investigation, one run per case.

  trigger -> investigate -> extra_tools -> assess -> request_evidence -> re_decide -> explain -> write_case
  -> memory

  trigger          read the alert, fetch the flagged transaction (MCP)
  investigate      run the detectors; every graph call goes through the TigerGraph MCP server
  extra_tools      the LLM reviews the evidence and may request up to 3 more detector runs from an allow-list,
                   with clamped parameters and a reason each (agent/llm.py choose_tools)
  assess           agent/policy.py decides: probability, verdict, pattern, initial and final actions, SAR, stop
  request_evidence record the evidence requests and the simulated replies the policy chose by rule
  re_decide        record the final recommendation and what changed (the policy computed both in one pass, so this
                   node reports the transition rather than re-running it: the decision stays deterministic)
  explain          GraphRAG: retrieve policy/pattern/regulatory text and past case notes, then the LLM (or the
                   template writer) writes the summary and the SAR narrative. No decision changes here.
  write_case       write the InvestigationCase into the graph with edges to its alert, card, transactions,
                   connected cards, device profiles and the closed cases it cites
  memory           add the case summary to the vector store so later investigations retrieve it

State is a plain dict; nodes are pure functions of it.
"""
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent.detectors import Detectors
from agent.policy import Calibration, decide


def _step_note(name, out):
    """A one-line human note per step for the live view."""
    if name == "investigate":
        fired = [k for k, v in out.get("findings", {}).items() if v.get("fired")]
        return "detectors fired: " + (", ".join(fired) if fired else "none")
    if name == "extra_tools":
        extras = out.get("extras", [])
        return f"{len(extras)} extra tool run(s) requested by the LLM" if extras else "LLM requested no extra tools"
    if name == "explain":
        return "summary and citations written from the retrieved context"
    if name == "write_case":
        return "InvestigationCase written to the graph"
    if name == "memory":
        return "case summary added to the vector store"
    return ""


def payload_of(ctx):
    """The plain-dict view of a case the policy, the RAG index and the writer all take."""
    return {"case_id": ctx.case_id, "trigger_type": ctx.trigger_type, "trigger_text": ctx.trigger_text,
            "card_id": ctx.card_id, "customer_id": ctx.customer_id, "flagged_txn_id": ctx.flagged_txn_id,
            "flagged": ctx.flagged}


class CaseState(TypedDict, total=False):
    ctx: Any                 # CaseContext
    objs: dict               # name -> Finding (kept so extra tool runs can rebuild dependent findings)
    extras: list             # the LLM's extra tool requests: tool, params, reason, result
    uncertainty: str
    llm_evidence: list
    findings: dict
    decision: Any
    rag: dict
    summary: str
    narrative: str
    graph_case_id: str
    trace: list
    started: float


def build_workflow(tools, cal=None, writer=None, rag=None, verbose=True, on_event=None):
    """on_event(dict) is called for every step boundary and every LLM tool choice, so a UI can stream the run."""
    cal = cal or Calibration()
    det = Detectors(tools)
    emit = on_event or (lambda event: None)

    def step(name, fn):
        def wrapped(state: CaseState):
            t0 = time.time()
            emit({"type": "step_start", "step": name})
            out = fn(state) or {}
            seconds = round(time.time() - t0, 2)
            trace = state.get("trace", []) + [{"step": name, "seconds": seconds, "tool_calls": tools.tool_calls}]
            emit({"type": "step_end", "step": name, "seconds": seconds, "tool_calls": tools.tool_calls,
                  "note": _step_note(name, out)})
            if verbose:
                print(f"    {name:16} {seconds:5.1f}s  tool_calls={tools.tool_calls}", flush=True)
            return {**out, "trace": trace}
        return wrapped

    def trigger(state):
        ctx = state["ctx"]
        det.prepare(ctx)                       # fetches the flagged transaction and the 48 h card window (MCP)
        return {"started": time.time()}

    def investigate(state):
        ctx = state["ctx"]
        findings = {}
        for name in ("ring", "structuring", "card_testing", "burst", "profile_fit", "new_device", "recurring",
                     "region"):
            findings[name] = getattr(det, name)(ctx)
        findings["similar_cases"] = det.similar_cases(ctx, findings["ring"])
        findings["signature_cases"] = det.signature_cases(ctx, findings)
        findings["episode"] = det.episode(ctx, findings)
        return {"objs": findings, "findings": {k: v.to_dict() for k, v in findings.items()}}

    def extra_tools(state):
        """The LLM may request up to MAX_EXTRA_TOOLS more detector runs from the allow-list. It picks WHICH
        evidence to gather; the detectors and the policy are unchanged, so the decision stays deterministic given
        the findings. Every request, its clamped parameters, its reason and its result are recorded."""
        ctx, objs = state["ctx"], dict(state["objs"])
        requests = writer.choose_tools(payload_of(ctx), None, state["findings"], Detectors.EXTRA_TOOLS)
        extras, changed_pattern = [], False
        for r in requests:
            try:
                name, finding, used = det.run_extra_tool(ctx, r["tool"], r["params"], objs)
                before = bool(objs.get(name).fired) if objs.get(name) else False
                objs[name] = finding
                changed = bool(finding.fired) != before
                changed_pattern |= changed and name in ("ring", "structuring", "card_testing")
                extras.append({**r, "detector": name, "used_params": used, "result": finding.summary,
                               "changed_the_finding": changed})
                emit({"type": "llm_tool", "tool": r["tool"], "params": used, "reason": r["reason"],
                      "result": finding.summary, "changed_the_finding": changed})
                if verbose:
                    print(f"      LLM asked {r['tool']}({used}) - {r['reason'][:70]} -> {finding.summary[:60]}",
                          flush=True)
            except Exception as e:                       # a bad request never breaks the investigation
                extras.append({**r, "detector": None, "used_params": {}, "result": f"not run: {e}",
                               "changed_the_finding": False})
        if extras:                                       # rebuild what depends on the changed findings
            if changed_pattern:
                objs["signature_cases"] = det.signature_cases(ctx, objs)
            objs["episode"] = det.episode(ctx, objs)
        return {"objs": objs, "findings": {k: v.to_dict() for k, v in objs.items()}, "extras": extras}

    def assess(state):
        return {"decision": decide(payload_of(state["ctx"]), state["findings"], cal)}

    def request_evidence(state):
        d = state["decision"]
        if verbose and d.evidence_requests:
            for r in d.evidence_requests:
                print(f"      asked {r['type']} -> {r['assumed_response'][:80]}", flush=True)
        return {}

    def re_decide(state):
        return {}

    def explain(state):
        ctx, d = state["ctx"], state["decision"]
        payload = payload_of(ctx)
        context = rag.for_case(payload, state["findings"], d) if rag else {"policy": [], "cases": []}
        texts = writer.write_case_text(payload, d, state["findings"], context, state.get("extras", []))
        summary = texts["summary"]
        narrative = ""
        if d.sar_file:
            members = state["findings"]["episode"]["details"].get("members", [])
            if not members:                      # fall back to the 48 h window if the episode carried no attributes
                members = [t for t in det._window if t["id"] in d.affected_txn_ids]
            narrative = writer.sar_narrative(payload, d, state["findings"], context,
                                             sorted(members, key=lambda t: t["ts"]))
        return {"rag": context, "summary": summary, "narrative": narrative,
                "uncertainty": texts.get("uncertainty", ""), "llm_evidence": texts.get("evidence", [])}

    def write_case(state):
        ctx, d = state["ctx"], state["decision"]
        case_id = f"CASE-2016-{ctx.case_id.split('-')[1]}"
        attrs = {"alert_id": ctx.case_id, "created_at": ctx.opened_at, "status": d.status, "verdict": d.verdict,
                 "fraud_probability": d.fraud_probability, "pattern": d.pattern,
                 "pattern_description": d.pattern_description[:4000], "exposure_usd": d.exposure_usd,
                 "sar_filed": d.sar_file, "final_actions": "|".join(a.action for a in d.final),
                 "summary": state["summary"][:4000]}
        edges = [("INVESTIGATES", "Alert", [(case_id, ctx.case_id, {})]),
                 ("CASE_TXN", "Transaction", [(case_id, t, {}) for t in d.affected_txn_ids]),
                 ("CASE_CARD", "BankCard", [(case_id, ctx.card_id, {"role": "primary"})]
                  + [(case_id, c, {"role": "connected"}) for c in d.connected_card_ids]),
                 ("CASE_DEVICE", "DeviceProfile", [(case_id, p, {}) for p in d.connected_device_profiles]),
                 ("SIMILAR_TO", "ClosedCase", [(case_id, c, {"score": 1.0}) for c in d.similar_prior_cases])]
        write_investigation_case(tools, case_id, attrs, edges)
        return {"graph_case_id": case_id}

    def memory(state):
        """The case memory the next investigation retrieves: the InvestigationCase is in the graph; its summary
        also goes into the vector store as a DocChunk."""
        ctx, d = state["ctx"], state["decision"]
        if rag:
            text = (f"{state['graph_case_id']} (alert {ctx.case_id}): verdict {d.verdict}, pattern {d.pattern}, "
                    f"probability {d.fraud_probability:.2f}, exposure ${d.exposure_usd:,.2f}, actions "
                    f"{'|'.join(a.action for a in d.final)}. {state['summary']}")
            upsert_memory_chunk(tools, rag, state["graph_case_id"], ctx, text)
        return {}

    g = StateGraph(CaseState)
    names = [("trigger", trigger), ("investigate", investigate), ("extra_tools", extra_tools), ("assess", assess),
             ("request_evidence", request_evidence), ("re_decide", re_decide), ("explain", explain),
             ("write_case", write_case), ("memory", memory)]
    for name, fn in names:
        g.add_node(name, step(name, fn))
    g.add_edge(START, names[0][0])
    for (a, _), (b, _) in zip(names, names[1:]):
        g.add_edge(a, b)
    g.add_edge(names[-1][0], END)
    return g.compile()


# ---------------------------------------------------------------- graph writes (MCP when available)
def write_investigation_case(tools, case_id, attrs, edges):
    call = getattr(tools, "_call_tool", None)
    if call:                                   # through the TigerGraph MCP server
        call("tigergraph__add_node", {"graph_name": tools.graph, "vertex_type": "InvestigationCase",
                                      "vertex_id": case_id, "attributes": attrs})
        for edge_type, target_type, rows in edges:
            if rows:
                # each edge is one flat dict: source_id/target_id plus the edge attributes as extra keys
                call("tigergraph__add_edges", {
                    "graph_name": tools.graph, "edge_type": edge_type,
                    "edges": [{"source_type": "InvestigationCase", "source_id": s,
                               "target_type": target_type, "target_id": t, **a} for s, t, a in rows]})
        return
    tools.conn.upsertVertex("InvestigationCase", case_id, attrs)
    for edge_type, target_type, rows in edges:
        if rows:
            tools.conn.upsertEdges("InvestigationCase", edge_type, target_type, rows)


def upsert_memory_chunk(tools, rag, case_id, ctx, text):
    attrs = {"doc_type": "investigation", "source": "agent", "title": f"{case_id} {ctx.case_id}", "ref": ctx.case_id,
             "text": text[:4000], "emb": rag.embed(text)}
    call = getattr(tools, "_call_tool", None)
    if call:
        call("tigergraph__add_node", {"graph_name": tools.graph, "vertex_type": "DocChunk",
                                      "vertex_id": f"investigation:{case_id}", "attributes": attrs})
    else:
        tools.conn.upsertVertex("DocChunk", f"investigation:{case_id}", attrs)
