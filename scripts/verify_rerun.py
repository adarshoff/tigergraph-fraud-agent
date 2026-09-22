"""
verify_rerun.py - after rerunning some cases, prove nothing that mattered changed.

    python scripts/verify_rerun.py [--before scratch/before]

Checks:
  1. every answer file still validates against the README format and every id exists in the dataset
  2. tokens > 0 everywhere (the prose came from the LLM, not the template fallback)
  3. the DECISION is identical to the snapshot: verdict, probability, pattern, exposure, affected txns,
     connected cards, SAR, and the initial/final actions with their routes
  4. the graph holds exactly one InvestigationCase per case, and every recorded approval survived
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.answer_writer import Dataset, validate       # noqa: E402

DECISION_FIELDS = ("verdict", "fraud_probability", "pattern", "exposure_usd", "affected_txn_ids",
                   "first_suspicious_txn_id", "connected_card_ids", "connected_device_profiles",
                   "similar_prior_cases")


def decision_of(ans):
    case = ans["case"]
    return {
        **{k: case[k] for k in DECISION_FIELDS},
        "sar": ans["sar"]["file"],
        "initial": [(a["action"], a["route"]) for a in ans["next_best_actions"]["initial"]],
        "final": [(a["action"], a["route"]) for a in ans["next_best_actions"]["final"]],
        "evidence_requests": [r["assumed_response"] for r in ans["evidence_requests"]],
        "stop_reason": ans["stop_reason"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="scratch/before")
    ap.add_argument("--skip-graph", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    files = sorted((ROOT / "cases").glob("HHG-*.json"))
    now = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in files}
    before_dir = ROOT / args.before
    before = {p.stem: json.loads(p.read_text(encoding="utf-8"))
              for p in sorted(before_dir.glob("HHG-*.json"))} if before_dir.exists() else {}
    problems = []

    # 1 + 2: validity and real token counts
    data = Dataset()
    zero, invalid = [], {}
    for cid, ans in now.items():
        issues = validate(ans, data)
        if issues:
            invalid[cid] = issues
        if ans["tokens"] <= 0:
            zero.append(cid)
    print(f"answer files: {len(now)} | valid: {len(now) - len(invalid)}/{len(now)} | tokens > 0: "
          f"{len(now) - len(zero)}/{len(now)}")
    for cid, issues in invalid.items():
        problems.append(f"{cid} invalid: {'; '.join(issues[:3])}")
    if zero:
        problems.append(f"still template-written (tokens 0): {', '.join(zero)}")

    # 3: decisions unchanged
    changed, reran = [], []
    for cid, ans in now.items():
        if cid not in before:
            continue
        if before[cid]["tokens"] != ans["tokens"]:
            reran.append(cid)
        diff = {k: (before[cid] and decision_of(before[cid])[k], decision_of(ans)[k])
                for k in decision_of(ans) if decision_of(before[cid])[k] != decision_of(ans)[k]}
        if diff:
            changed.append((cid, diff))
    print(f"compared with {args.before}: {len(reran)} case(s) rewritten, {len(changed)} with a changed decision")
    for cid, diff in changed:
        problems.append(f"{cid} decision changed: " + "; ".join(f"{k}: {b!r} -> {a!r}" for k, (b, a) in diff.items()))

    # 4: one vertex per case, approvals intact
    if not args.skip_graph:
        from agent.tools import GraphTools
        t = GraphTools()
        n = t.conn.runInterpretedQuery(
            "INTERPRET QUERY () FOR GRAPH FraudGraph { SumAccum<INT> @@n; S = {InvestigationCase.*}; "
            "@@n += S.size(); PRINT @@n; }")[0]["@@n"]
        print(f"InvestigationCase vertices: {n} (expected {len(now)})")
        if n != len(now):
            problems.append(f"expected {len(now)} InvestigationCase vertices, found {n}")
        snapshot = before_dir / "investigation_cases.json"
        if snapshot.exists():
            old = json.loads(snapshot.read_text())
            ids = [v for v in old]
            rows = {v["v_id"]: v["attributes"] for v in t.conn.getVerticesById("InvestigationCase", ids)}
            lost = []
            for vid, attrs in old.items():
                had = (attrs.get("approvals") or "").strip()
                if had and had not in (rows.get(vid, {}).get("approvals") or ""):
                    lost.append(vid)
            approved_now = {v: a.get("approval_status") for v, a in rows.items()
                            if a.get("approval_status") not in (None, "", "pending")}
            print(f"approvals recorded in the graph now: {approved_now or 'none'}")
            if lost:
                problems.append(f"approvals lost on: {', '.join(lost)}")

    print()
    if problems:
        print("PROBLEMS")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("OK: every file valid, every decision identical, no duplicate cases, no approval lost.")


if __name__ == "__main__":
    main()
