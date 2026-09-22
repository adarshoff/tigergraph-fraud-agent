"""
reset_approvals.py - clear every InvestigationCase's approval back to `pending`.

    python scripts/reset_approvals.py            # show what is set, ask for nothing, change nothing
    python scripts/reset_approvals.py --apply    # actually clear them
    python scripts/reset_approvals.py --apply --keep CASE-2016-006

Approvals are the analyst's own input, so tests and rehearsals must not leave any behind: before a submission or
a demo every case starts pending, and only what is approved deliberately on the day shows as approved.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.tools import GraphTools                                    # noqa: E402
from api.backend import APPROVALS_QUERY                               # noqa: E402

CLEARED = {"approval_status": "pending", "approvals": "", "approved_at": "1970-01-01 00:00:00"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the reset; without it this only reports")
    ap.add_argument("--keep", default="", help="comma-separated InvestigationCase ids to leave untouched")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    keep = {k.strip() for k in args.keep.split(",") if k.strip()}
    t = GraphTools()
    rows = t.conn.runInterpretedQuery(APPROVALS_QUERY.format(graph=t.graph))[0]["R"]
    state = {r["v_id"]: {k.split(".", 1)[-1]: v for k, v in r["attributes"].items()} for r in rows}

    dirty = {vid: a for vid, a in sorted(state.items())
             if (a.get("approval_status") or "pending") != "pending" or (a.get("approvals") or "").strip()}
    print(f"{len(state)} InvestigationCase vertices | {len(dirty)} carry an approval")
    for vid, a in dirty.items():
        mark = " (kept)" if vid in keep else ""
        print(f"  {vid}: {a.get('approval_status')!r} {a.get('approvals', '')[:90]}{mark}")
    targets = [vid for vid in dirty if vid not in keep]
    if not targets:
        print("\nnothing to clear: every case already starts pending")
        return
    if not args.apply:
        print(f"\ndry run: {len(targets)} would be cleared. Rerun with --apply.")
        return
    for vid in targets:
        t.conn.upsertVertex("InvestigationCase", vid, dict(CLEARED))
    rows = t.conn.runInterpretedQuery(APPROVALS_QUERY.format(graph=t.graph))[0]["R"]
    left = [r["v_id"] for r in rows
            if (r["attributes"].get("R.approval_status") or "pending") != "pending"
            or (r["attributes"].get("R.approvals") or "").strip()]
    print(f"\ncleared {len(targets)}; still carrying an approval: {left or 'none'}")
    if set(left) - keep:
        sys.exit(1)


if __name__ == "__main__":
    main()
