"""
phase4_decisions.py - run the detectors and the deterministic policy on all 20 cases; print the decision table.

    python scripts/phase4_decisions.py                 # live: detectors on TigerGraph, then agent/policy.py
    python scripts/phase4_decisions.py --provisional   # policy on the saved Phase 3 findings (no graph needed);
                                                       # lacks profile_fit / signature_cases, episode made card-level
Writes derived/phase4_decisions.json (live) or derived/phase4_decisions_provisional.json.
No answer files are written.
"""
import argparse, csv, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.policy import Calibration, decide

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "derived"


def live():
    from agent.tools import GraphTools
    from agent.detectors import Detectors, load_case_pack
    tools = GraphTools()
    det = Detectors(tools)
    out = {}
    for ctx in load_case_pack():
        tools.reset()
        t0 = time.time()
        findings = det.run_all(ctx)
        out[ctx.case_id] = {"ctx": {"case_id": ctx.case_id, "trigger_type": ctx.trigger_type, "flagged": ctx.flagged,
                                    "opened_at": ctx.opened_at, "card_id": ctx.card_id},
                            "findings": {k: v.to_dict() for k, v in findings.items()},
                            "stats": {"tool_calls": tools.tool_calls, "latency_s": round(time.time() - t0, 1)}}
        print(f"{ctx.case_id}: {tools.tool_calls} tool calls, {out[ctx.case_id]['stats']['latency_s']}s", flush=True)
    (D / "phase4_findings.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def provisional():
    """Saved Phase 3 findings + flagged-txn attributes from the CSVs. Episode restricted to the flagged card."""
    import pandas as pd
    saved = json.loads((D / "phase3_findings.json").read_text())
    with open(ROOT / "case_pack.csv", encoding="utf-8", newline="") as fh:
        pack = {r["case_id"]: r for r in csv.DictReader(fh)}
    ids = {int(r["flagged_txn_id"]) for r in pack.values()}
    tx = pd.concat(c[c.TransactionID.isin(ids)] for c in pd.read_csv(
        ROOT / "transactions.csv", chunksize=100_000,
        usecols=["TransactionID", "ts", "TransactionAmt", "ProductCD", "channel", "addr1", "P_emaildomain", "risk_score"],
        dtype={"addr1": str}))
    scores = pd.read_csv(ROOT / "model_scores_nov_dec.csv.gz")
    tx = tx.merge(scores, on="TransactionID").set_index("TransactionID")
    card_of = pd.read_csv(D / "txn_card.csv", usecols=["TransactionID", "card_id"]).set_index("TransactionID").card_id
    out = {}
    for cid, r in pack.items():
        t = tx.loc[int(r["flagged_txn_id"])]
        flagged = {"model_score": float(t.model_score), "channel": t.channel, "amount": float(t.TransactionAmt),
                   "product_cd": t.ProductCD, "addr1": t.addr1 if isinstance(t.addr1, str) else "", "ts": t.ts,
                   "risk_score": float(t.risk_score)}
        f = saved[cid]["findings"]
        ep = f["episode"]
        keep = [x for x in ep["txn_ids"] if card_of.get(int(x)) == r["card_id"]]
        if keep != ep["txn_ids"]:                      # card-level convention (CC-2649), offline equivalent
            ring = f["ring"]
            amt = tx_amounts(keep)
            ep.update(txn_ids=keep, exposure=amt, card_ids=ring["card_ids"] if ring["fired"] else [])
            ep["details"]["first_suspicious_txn_id"] = keep[0] if keep else ""
        out[cid] = {"ctx": {"case_id": cid, "trigger_type": r["trigger_type"], "flagged": flagged},
                    "findings": f, "stats": saved[cid]["stats"]}
    return out


def tx_amounts(ids):
    import pandas as pd
    want = {int(i) for i in ids}
    amt = 0.0
    for c in pd.read_csv(ROOT / "transactions.csv", chunksize=100_000, usecols=["TransactionID", "TransactionAmt"]):
        amt += c[c.TransactionID.isin(want)].TransactionAmt.abs().sum()
    return round(float(amt), 2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--provisional", action="store_true")
    p.add_argument("--from-findings", action="store_true",
                   help="reuse the live detector findings in derived/phase4_findings.json (policy-only changes)")
    args = p.parse_args()
    cal = Calibration()
    if args.from_findings:
        data = json.loads((D / "phase4_findings.json").read_text())
    else:
        data = provisional() if args.provisional else live()
    decisions = {cid: decide(v["ctx"], v["findings"], cal) for cid, v in sorted(data.items())}
    name = "phase4_decisions_provisional.json" if args.provisional else "phase4_decisions.json"
    (D / name).write_text(json.dumps({k: v.to_dict() for k, v in decisions.items()}, indent=2, default=str))

    fmt = lambda lst: ", ".join(f"{a.action}({a.route})" for a in lst)
    print("\n| Case | Trigger | Verdict | P (before → final) | Pattern | Initial actions | Simulated response | "
          "Final actions | SAR | Rules |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cid, d in decisions.items():
        resp = "; ".join(r["assumed_response"].split(" (rule")[0] for r in d.evidence_requests) or "— (none requested)"
        print(f"| {cid} | {data[cid]['ctx']['trigger_type']} | **{d.verdict}** | {d.probability_before_evidence:.2f} → "
              f"{d.fraud_probability:.2f} | {d.pattern} | {fmt(d.initial)} | {resp} | {fmt(d.final)} | "
              f"{'yes' if d.sar_file else 'no'} | {', '.join(d.rules)} |")
    for cid, d in decisions.items():
        for e in d.explanation:
            print(f"\n{cid} explanation: {e}")
    print("\nbranch / exposure / signals:")
    for cid, d in decisions.items():
        print(f"  {cid}: {d.branch:28} ${d.exposure_usd:>9,.2f}  {len(d.affected_txn_ids)} txns  "
              f"fraud={[n for n, _ in d.fraud_signals]}  legit={[n for n, _ in d.legit_signals]}")


if __name__ == "__main__":
    main()
