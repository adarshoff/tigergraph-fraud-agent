"""
phase3_run.py - acceptance tests for the detectors, then every detector on all 20 cases.

    python scripts/phase3_run.py              # acceptance tests, then all 20 cases (stops if a test fails)
    python scripts/phase3_run.py --only HHG-006,HHG-014

Acceptance (must pass):
  HHG-014: ring on the SM-G935F / anonymous-proxy profile, ~20 cards, ~$3,738, all before opened_at
  HHG-006: structuring = 3476602, 3476633, 3476665, 3476682, total $1,906.07
Writes derived/phase3_findings.json (all findings per case) and prints one summary table.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.tools import GraphTools, parse_ts, ROOT
from agent.detectors import Detectors, load_case_pack

RING_PROFILE = "SM-G935F Build/NRD90M | Android 7.0 | chrome 62.0 for android | 1920x1080"
STRUCT_TXNS = {"3476602", "3476633", "3476665", "3476682"}


def check(cond, msg):
    print(("  PASS " if cond else "  FAIL ") + msg)
    return bool(cond)


def acceptance(results, cases):
    ok = True
    f, ctx = results["HHG-014"]["ring"], cases["HHG-014"]
    print("HHG-014 ring:", f.summary)
    ok &= check(f.fired, "ring detector fired")
    ok &= check(RING_PROFILE in f.device_profiles, f"ring profile is {RING_PROFILE}")
    n_cards = len(set(f.card_ids) | {ctx.card_id})
    ok &= check(18 <= n_cards <= 22, f"~20 cards (got {n_cards})")
    ok &= check(abs(f.exposure - 3738) / 3738 <= 0.03, f"~$3,738 (got ${f.exposure:,.2f}, tolerance 3%)")
    prof = next(p for p in f.details["profiles"] if p["profile"] == RING_PROFILE)
    ok &= check(prof["anon_share"] == 1.0, f"all uses behind an anonymous proxy (share {prof['anon_share']})")
    ok &= check(prof["last_ts"] < ctx.opened_at, f"last ring use {prof['last_ts']} is before opened_at {ctx.opened_at}")

    f, ctx = results["HHG-006"]["structuring"], cases["HHG-006"]
    print("HHG-006 structuring:", f.summary)
    ok &= check(f.fired, "structuring detector fired")
    ok &= check(set(f.txn_ids) == STRUCT_TXNS, f"transactions {sorted(f.txn_ids)}")
    ok &= check(abs(f.exposure - 1906.07) < 0.005, f"total ${f.exposure:,.2f} == $1,906.07")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only")
    args = p.parse_args()
    tools = GraphTools()
    det = Detectors(tools)
    cases = {c.case_id: c for c in load_case_pack()}
    order = ["HHG-014", "HHG-006"] + [c for c in cases if c not in ("HHG-014", "HHG-006")]
    if args.only:
        order = [c for c in order if c in args.only.split(",")]

    results, stats = {}, {}
    for cid in order:
        tools.reset()
        t0 = time.time()
        results[cid] = det.run_all(cases[cid])
        stats[cid] = {"tool_calls": tools.tool_calls, "latency_s": round(time.time() - t0, 1)}
        print(f"{cid}: {stats[cid]['tool_calls']} tool calls, {stats[cid]['latency_s']}s", flush=True)
        if cid == "HHG-006" and "HHG-014" in results:
            print("\n== acceptance tests")
            if not acceptance(results, cases):
                sys.exit("STOP: acceptance tests failed")
            print("== acceptance tests passed\n")

    out = {cid: {"stats": stats[cid], "findings": {k: v.to_dict() for k, v in res.items()}}
           for cid, res in results.items()}
    (ROOT / "derived" / "phase3_findings.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n| Case | Trigger | Detectors fired | Episode txns | Exposure | Similar cases |")
    print("|---|---|---|---|---|---|")
    for cid in sorted(results):
        r, ctx = results[cid], cases[cid]
        fired = [f"{k}" for k, f in r.items() if f.fired and k not in ("episode", "similar_cases")]
        ep = r["episode"]
        ids = ep.txn_ids
        shown = ", ".join(ids[:4]) + (f" … (+{len(ids) - 4})" if len(ids) > 4 else "")
        sim = [c["case_id"] + ("*" if c["via"] == "same_card" else "") for c in r["similar_cases"].details["cases"][:4]]
        n_sim = sum(r["similar_cases"].details["counts"].values())
        print(f"| {cid} | {ctx.trigger_type} | {', '.join(fired) or '—'} | {len(ids)}: {shown} | "
              f"${ep.exposure:,.2f} | {', '.join(sim) or '—'}{f' (of {n_sim})' if n_sim > len(sim) else ''} |")


if __name__ == "__main__":
    main()
