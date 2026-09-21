"""
phase4_live.py - the live Phase 4 sequence, in order, stopping at the first failure:
  1. create + install case_signatures (new) and card_window (now returns DeviceType)
  2. check that HHG-006's signature retrieval finds CC-3748, CC-3841, CC-3907, CC-4086, CC-4124
  3. run scripts/phase4_decisions.py live (all detectors + policy on the 20 cases)
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import load_data as L

EXPECTED = {"CC-3748", "CC-3841", "CC-3907", "CC-4086", "CC-4124"}


def install():
    conn = L.connect(None, with_token=False)
    for name in ("case_signatures", "card_window"):
        text = L.strip_comments((L.GSQL / "queries" / f"{name}.gsql").read_text(encoding="utf-8"))
        L.run_gsql(conn, f"USE GRAPH {L.graph_name()}\n{text}", f"create {name}")
    L.run_gsql(conn, f"USE GRAPH {L.graph_name()}\nINSTALL QUERY case_signatures, card_window", "install")


def check_hhg006():
    from agent.tools import GraphTools
    from agent.detectors import Detectors, load_case_pack
    ctx = next(c for c in load_case_pack() if c.case_id == "HHG-006")
    det = Detectors(GraphTools())
    det.prepare(ctx)
    struct = det.structuring(ctx)
    sig = det.signature_cases(ctx, {"structuring": struct})
    found = {c["case_id"] for c in sig.details.get("cases", [])}
    print(f"HHG-006 structuring fired={struct.fired}; signature cases found: {sorted(found)}")
    for c in sig.details.get("cases", []):
        print(f"  {c['case_id']} {c['opened_at']} {c['pattern']:13} ${c['exposure_usd']:,.2f}  {c['notes'][:110]}")
    missing = EXPECTED - found
    if missing:
        sys.exit(f"STOP: HHG-006 did not retrieve {sorted(missing)}")
    print(f"PASS: all of {sorted(EXPECTED)} retrieved" + (f" (+{sorted(found - EXPECTED)})" if found - EXPECTED else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    install()
    check_hhg006()
    sys.exit(subprocess.call([sys.executable, "-u", str(ROOT / "scripts" / "phase4_decisions.py")]))
