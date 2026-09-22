"""
run_cases.py - run the agent on all 20 exam cases, in opened_at order, and write cases/HHG-0xx.json.

    python run_cases.py                 # all 20 through the TigerGraph MCP server
    python run_cases.py --only HHG-006,HHG-014
    python run_cases.py --direct        # bypass MCP (pyTigerGraph REST), for debugging

Each case: LangGraph workflow (agent/graph_workflow.py) -> deterministic policy (agent/policy.py) -> answer file
(agent/answer_writer.py), with the real tool_calls, tokens and wall-clock latency recorded. Every file is validated
against the README format and every id it cites is checked against the dataset before the run is called done.
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.answer_writer import Dataset, build_answer, validate, write_answer


def merge_json(path, new_rows):
    """A partial run (--only) must not wipe the cases it did not run: merge into what is already there."""
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = {}
    old.update(new_rows)
    path.write_text(json.dumps(old, indent=2, default=str), encoding="utf-8")
    return len(old)
from agent.detectors import load_case_pack
from agent.graph_workflow import build_workflow
from agent.llm import get_writer
from agent.policy import Calibration
from agent.rag import RagIndex


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--direct", action="store_true", help="use pyTigerGraph directly instead of the MCP server")
    ap.add_argument("--findings-only", action="store_true",
                    help="rebuild derived/case_findings.json and run_summary.json from the graph without "
                         "rewriting the answer files or calling the LLM")
    args = ap.parse_args()

    if args.direct:
        from agent.tools import GraphTools
        tools = GraphTools()
        transport = "pyTigerGraph REST (direct)"
    else:
        from agent.mcp_tools import MCPGraphTools
        tools = MCPGraphTools()
        transport = f"TigerGraph MCP ({len(tools.tool_names)} tools)"

    if args.findings_only:
        # the findings are deterministic graph work; the LLM only writes prose, so leave it out entirely
        from agent.llm import TemplateWriter
        writer = TemplateWriter()
    else:
        writer = get_writer()
    rag = RagIndex(tools)
    app = build_workflow(tools, Calibration(), writer, rag)
    cases = sorted(load_case_pack(), key=lambda c: c.opened_at)        # process in opened_at order
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.case_id in wanted]
    print(f"transport: {transport} | writer: {writer.provider} | {len(cases)} cases in opened_at order\n")

    data, results, problems = Dataset(), {}, {}
    for ctx in cases:
        print(f"{ctx.case_id} ({ctx.opened_at}, {ctx.trigger_type})")
        tools.reset()
        tokens0, fallbacks0 = writer.tokens, getattr(writer, "fallbacks", 0)
        t0 = time.time()
        state = app.invoke({"ctx": ctx})
        d = state["decision"]
        payload = {"case_id": ctx.case_id, "trigger_type": ctx.trigger_type, "trigger_text": ctx.trigger_text,
                   "card_id": ctx.card_id, "customer_id": ctx.customer_id, "flagged_txn_id": ctx.flagged_txn_id,
                   "flagged": ctx.flagged}
        stats = {"tool_calls": tools.tool_calls, "tokens": writer.tokens - tokens0,
                 "latency_s": round(time.time() - t0, 1),
                 "llm_fallbacks": getattr(writer, "fallbacks", 0) - fallbacks0}
        ans = build_answer(payload, d, state["findings"], state["summary"], state["narrative"],
                           state["graph_case_id"], stats, state.get("uncertainty", ""),
                           state.get("llm_evidence", []), state.get("extras", []))
        if args.findings_only:
            # the answer file on disk stays as the real run wrote it; keep its recorded stats too
            on_disk = json.loads((ROOT / "cases" / f"{ctx.case_id}.json").read_text(encoding="utf-8"))
            stats = {k: on_disk[k] for k in ("tool_calls", "tokens", "latency_s")} | {"llm_fallbacks": 0}
            ans = on_disk
        problems[ctx.case_id] = validate(ans, data)
        if not args.findings_only:
            write_answer(ans)
        results[ctx.case_id] = {"decision": d, "stats": stats, "problems": problems[ctx.case_id],
                                "extras": state.get("extras", []), "findings": state["findings"],
                                "rag": state.get("rag", {})}
        print(f"  -> {d.verdict} p={d.fraud_probability:.2f} {d.pattern} | "
              f"{stats['tool_calls']} tool calls, {stats['tokens']} tokens, {stats['latency_s']}s"
              f"{', ' + str(stats['llm_fallbacks']) + ' template fallback(s)' if stats['llm_fallbacks'] else ''} | "
              f"{'VALID' if not problems[ctx.case_id] else 'INVALID: ' + '; '.join(problems[ctx.case_id][:3])}\n",
              flush=True)

    print("\n| Case | Verdict | P | Pattern | Exposure | Txns | SAR | Tool calls | Tokens | Latency | Valid |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for cid in sorted(results):
        r = results[cid]
        d, s = r["decision"], r["stats"]
        print(f"| {cid} | {d.verdict} | {d.fraud_probability:.2f} | {d.pattern} | ${d.exposure_usd:,.2f} | "
              f"{len(d.affected_txn_ids)} | {'yes' if d.sar_file else 'no'} | {s['tool_calls']} | {s['tokens']} | "
              f"{s['latency_s']}s | {'ok' if not r['problems'] else 'NO'} |")
    bad = {k: v for k, v in problems.items() if v}
    print(f"\n{len(results)} answer files in cases/  |  valid: {len(results) - len(bad)}/{len(results)}")
    for cid, probs in bad.items():
        print(f"  {cid}: " + "; ".join(probs))
    # the findings behind these case files, for the UI (api/ reads them; it never recomputes a decision)
    if args.findings_only:
        # a findings-only pass never asks the LLM for extra tools, so keep the extras the real run recorded
        old = json.loads((ROOT / "derived" / "case_findings.json").read_text(encoding="utf-8")) \
            if (ROOT / "derived" / "case_findings.json").exists() else {}
        for cid, v in results.items():
            v["extras"] = old.get(cid, {}).get("extras", [])
    n_findings = merge_json(ROOT / "derived" / "case_findings.json",
                            {k: {"findings": v["findings"], "extras": v["extras"],
                                 "rag": {kind: [{kk: h[kk] for kk in ("chunk_id", "doc_type", "title", "text",
                                                                      "distance")}
                                                for h in v["rag"].get(kind, [])] for kind in ("policy", "cases")}}
                             for k, v in results.items()})
    n_summary = merge_json(ROOT / "derived" / "run_summary.json",
                           {k: {"stats": v["stats"], "problems": v["problems"], "verdict": v["decision"].verdict,
                                "probability": v["decision"].fraud_probability, "extra_tools": v["extras"]}
                            for k, v in results.items()})
    print(f"derived/case_findings.json: {n_findings} cases | derived/run_summary.json: {n_summary} cases")
    if hasattr(tools, "close"):
        tools.close()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
