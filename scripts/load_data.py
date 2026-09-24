"""
load_data.py - build FraudGraph in TigerGraph.

TigerGraph loading jobs (gsql/loading_jobs.gsql) parse the CSVs themselves. Python never loads the 708 MB
transactions file into memory: it only reads a few columns to derive the card map, and streams raw bytes.

Steps (run in order, or `all`):
    python scripts/load_data.py prepare    # local only: derive card_id / NEXT / model-score files + expected counts
    python scripts/load_data.py schema     # create vertex/edge types and the graph (skipped if the graph exists)
    python scripts/load_data.py jobs       # (re)create the loading jobs
    python scripts/load_data.py load       # run the loading jobs
    python scripts/load_data.py verify     # compare vertex/edge counts with derived/expected_counts.json

Loading modes:
    default            stream each file in line-aligned chunks to the /ddl endpoint (works on Savanna)
    --server-dir DIR   files already sit on the TigerGraph server under DIR (Community Edition with this folder
                       mounted, e.g. docker -v F:/tigergraph-fraud-agent:/data -> --server-dir /data)
    --dry-run          (load) split the files into chunks and report, without contacting TigerGraph

Connection settings come from .env (see .env.example): TG_HOST, TG_USERNAME, TG_PASSWORD, TG_GRAPH, TG_SECRET.
"""
import argparse, csv, gzip, json, os, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "derived"
GSQL = ROOT / "gsql"

TX, ID, CC, CP = "transactions.csv", "identity.csv", "closed_cases_history.csv", "case_pack.csv"
SCORES_GZ = "model_scores_nov_dec.csv.gz"

# card_id rule (docs/DESIGN.md finding 1): dense rank of the customer's distinct card6 values in this order
CARD6_ORDER = {"": 0, "credit": 1, "debit": 2, "charge card": 3, "debit or credit": 4}

# job name -> (file relative to ROOT, header names the positional $N columns in loading_jobs.gsql rely on)
JOBS = [
    ("load_transactions", TX, {0: "TransactionID", 1: "TransactionDT", 2: "TransactionAmt", 3: "ProductCD",
                               5: "card2", 9: "card6", 10: "addr1", 11: "addr2", 14: "P_emaildomain",
                               15: "R_emaildomain", 16: "C1", 29: "C14", 30: "D1", 44: "D15", 45: "M1", 53: "M9",
                               393: "customer_id", 394: "ts", 395: "channel", 396: "risk_score"}),
    ("load_identity", ID, {0: "TransactionID", 15: "id_15", 23: "id_23", 30: "id_30", 31: "id_31", 33: "id_33",
                           34: "id_34", 39: "DeviceType", 40: "DeviceInfo"}),
    ("load_card_map", "derived/txn_card.csv", {0: "TransactionID", 1: "customer_id", 2: "card_id", 3: "card_type"}),
    ("load_next", "derived/txn_next.csv", {0: "from_txn", 1: "to_txn", 2: "gap_s"}),
    ("load_model_scores", "derived/model_scores.csv", {0: "TransactionID", 1: "model_score"}),
    ("load_closed_cases", CC, {0: "case_id", 2: "card_id", 8: "txn_ids", 11: "connected_card_ids",
                               14: "analyst_notes"}),
    ("load_case_pack", CP, {0: "case_id", 1: "opened_at", 4: "flagged_txn_id", 5: "card_id", 7: "risk_score"}),
]
QUOTED = {CC, CP}   # files with quoted fields; all files are checked to have no newlines inside quotes


# ---------------------------------------------------------------- prepare (local, low memory)
def prepare(args):
    import pandas as pd
    DERIVED.mkdir(exist_ok=True)
    t0 = time.time()
    cols = ["TransactionID", "customer_id", "card6", "ts", "addr1", "P_emaildomain", "R_emaildomain"]
    # Only "" is missing, as in TigerGraph (pandas would otherwise also treat "NA", "None", "null" as missing).
    t = pd.read_csv(ROOT / TX, usecols=cols, keep_default_na=False, na_values=[""],
                    dtype={"card6": str, "customer_id": str, "addr1": str, "P_emaildomain": str, "R_emaildomain": str})
    print(f"read {len(t):,} transactions ({len(cols)} columns) in {time.time() - t0:.0f}s")
    assert t.TransactionID.is_unique, "duplicate TransactionID"
    assert t.customer_id.notna().all(), "missing customer_id"

    # --- card_id rule
    t["card_type"] = t.card6.fillna("")
    unknown = set(t.card_type) - set(CARD6_ORDER)
    assert not unknown, f"card6 values not in the card_id rule: {unknown}"
    pairs = t[["customer_id", "card_type"]].drop_duplicates()
    pairs["rank"] = pairs.card_type.map(CARD6_ORDER)
    pairs["n"] = pairs.groupby("customer_id")["rank"].rank(method="dense").astype(int)
    pairs["card_id"] = pairs.customer_id + "-K" + pairs.n.astype(str)
    t = t.merge(pairs[["customer_id", "card_type", "card_id"]], on=["customer_id", "card_type"], how="left")
    card_of = dict(zip(t.TransactionID, t.card_id))

    # --- validate the rule and referential integrity against closed cases and the case pack
    cc = pd.read_csv(ROOT / CC, dtype={"first_fraud_txn_id": "Int64"})
    cc_pairs = [(r.case_id, r.card_id, int(x)) for r in cc.itertuples() for x in str(r.txn_ids).split("|")]
    missing_tx = sorted({x for _, _, x in cc_pairs if x not in card_of})
    match = sum(card_of.get(x) == card for _, card, x in cc_pairs)
    first = cc.dropna(subset=["first_fraud_txn_id"])
    match_first = sum(card_of.get(int(x)) == c for x, c in zip(first.first_fraud_txn_id, first.card_id))
    print(f"card_id rule vs closed cases: {match:,}/{len(cc_pairs):,} case txns, "
          f"{match_first:,}/{len(first):,} first-fraud txns; case txn ids missing from transactions: {len(missing_tx)}")
    conn_cards = {c for s in cc.connected_card_ids.dropna() for c in s.split("|")}
    all_cards = set(pairs.card_id)
    print(f"connected_card_ids: {len(conn_cards)} distinct, missing from card map: {sorted(conn_cards - all_cards)}")

    cp = pd.read_csv(ROOT / CP)
    cp_bad = [(r.case_id, r.card_id, card_of.get(r.flagged_txn_id)) for r in cp.itertuples()
              if card_of.get(r.flagged_txn_id) != r.card_id]
    print(f"card_id rule vs case pack: {len(cp) - len(cp_bad)}/{len(cp)} flagged txns match")
    if cp_bad or missing_tx or conn_cards - all_cards:
        sys.exit(f"STOP: card_id rule or referential integrity failed: {cp_bad[:5]} {missing_tx[:5]}")

    # --- derived files (LF line endings; header row is skipped by the loading jobs)
    t[["TransactionID", "customer_id", "card_id", "card_type"]].to_csv(
        DERIVED / "txn_card.csv", index=False, lineterminator="\n")

    t["ts"] = pd.to_datetime(t.ts)
    s = t.sort_values(["card_id", "ts", "TransactionID"])[["card_id", "ts", "TransactionID"]]
    same = s.card_id.values[1:] == s.card_id.values[:-1]
    secs = s.ts.values.astype("datetime64[s]").astype("int64")
    nxt = pd.DataFrame({"from_txn": s.TransactionID.values[:-1][same], "to_txn": s.TransactionID.values[1:][same],
                        "gap_s": (secs[1:] - secs[:-1])[same]})
    nxt.to_csv(DERIVED / "txn_next.csv", index=False, lineterminator="\n")

    sc = pd.read_csv(ROOT / SCORES_GZ)
    assert sc.TransactionID.isin(card_of.keys()).all(), "model score for unknown TransactionID"
    sc.to_csv(DERIVED / "model_scores.csv", index=False, lineterminator="\n")

    # --- expected counts for `verify`
    ident = pd.read_csv(ROOT / ID, usecols=["TransactionID", "DeviceInfo", "id_30", "id_31", "id_33"], dtype=str,
                        keep_default_na=False, na_values=[""])
    assert ident.TransactionID.astype(int).isin(card_of.keys()).all(), "identity row for unknown TransactionID"
    f = ident[["DeviceInfo", "id_30", "id_31", "id_33"]].fillna("")
    has_dev = (f != "").any(axis=1)
    profiles = (f.DeviceInfo + " | " + f.id_30 + " | " + f.id_31 + " | " + f.id_33)[has_dev]
    emails = set(t.P_emaildomain.dropna()) | set(t.R_emaildomain.dropna())
    expected = {
        "vertices": {
            "Transaction": len(t), "Customer": t.customer_id.nunique(), "BankCard": len(pairs),
            "DeviceProfile": profiles.nunique(), "EmailDomain": len(emails),
            "BillingRegion": t.addr1.dropna().nunique(), "ClosedCase": len(cc), "Alert": len(cp),
            "InvestigationCase": 0},
        "edges": {
            "OWNS": len(pairs), "MADE": len(t), "NEXT": len(nxt), "FROM_DEVICE": int(has_dev.sum()),
            "PURCHASER_EMAIL": int(t.P_emaildomain.notna().sum()), "RECIPIENT_EMAIL": int(t.R_emaildomain.notna().sum()),
            "BILLED_IN": int(t.addr1.notna().sum()), "INVOLVES": len({(c, x) for c, _, x in cc_pairs}),
            "ON_CARD": len(cc), "CONNECTED_TO": sum(len(set(s.split("|"))) for s in cc.connected_card_ids.dropna()),
            "FLAGS": len(cp), "ALERT_ON_CARD": len(cp)},
        "model_scored_txns": len(sc),
    }
    (DERIVED / "expected_counts.json").write_text(json.dumps(expected, indent=2))
    print(json.dumps(expected, indent=2))
    print(f"prepare done in {time.time() - t0:.0f}s -> {DERIVED}")


# ---------------------------------------------------------------- TigerGraph connection
def connect(args, with_token=True):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    import pyTigerGraph as tg
    host = os.environ["TG_HOST"]
    secret = os.environ.get("TG_SECRET", "").strip()
    if secret:   # GSQL calls authenticate as __GSQL__secret; REST tokens come from the same secret
        conn = tg.TigerGraphConnection(host=host, graphname=graph_name(), gsqlSecret=secret, tgCloud="tgcloud" in host)
    else:
        conn = tg.TigerGraphConnection(host=host, graphname=graph_name(), password=os.environ["TG_PASSWORD"],
                                       username=os.environ.get("TG_USERNAME", "tigergraph"), tgCloud="tgcloud" in host)
    print(f"auth: {'TG_SECRET' if secret else 'user ' + conn.username}")
    if with_token:
        try:
            conn.getToken(secret) if secret else conn.getToken()
        except Exception as e:   # RESTPP authentication may be disabled on Community Edition
            print(f"note: no REST token ({e}); continuing without one")
    return conn


def graph_name():
    return os.environ.get("TG_GRAPH", "FraudGraph")


def strip_comments(text):
    """Remove # comments outside double-quoted strings. Needed because pyTigerGraph's gsql() scans the query text
    for phrases like "RUN LOADING JOB" and raises unless the matching success message appears in the output."""
    lines = []
    for line in text.splitlines():
        in_str = False
        for i, ch in enumerate(line):
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                in_str = not in_str
            elif ch == "#" and not in_str:
                line = line[:i]
                break
        if line.strip():
            lines.append(line.rstrip())
    return "\n".join(lines)


def gsql_file(name):
    return strip_comments((GSQL / name).read_text(encoding="utf-8")).replace("FraudGraph", graph_name())


def run_gsql(conn, text, what):
    from pyTigerGraph.common.exception import TigerGraphException
    try:
        out = conn.gsql(text)
    except TigerGraphException as e:   # pyTigerGraph raises on some failures instead of returning the output
        sys.exit(f"STOP: {what} failed:\n{e}")
    print(out)
    # GSQL failure markers (not a bare "error": warnings say things like "compare with an error margin";
    # and install summaries say "failed: 0" on success)
    low = re.sub(r"failed: 0\b", "", str(out).lower())
    bad = [w for w in ("check error", "check fails", "failed", "does not exist", "encountered", "was expecting",
                       "syntax error", "permission", "reserved keyword", "saved as draft", "exception") if w in low]
    if bad:
        sys.exit(f"STOP: {what} reported {bad}")


def schema(args):
    conn = connect(args, with_token=False)
    if graph_name() in str(conn.gsql("LS")):
        print(f"graph {graph_name()} already exists; schema step skipped (drop it in GSQL to recreate)")
        return
    run_gsql(conn, gsql_file("schema.gsql"), "schema")


def jobs(args):
    conn = connect(args, with_token=False)
    existing = str(conn.gsql(f"USE GRAPH {graph_name()}\nLS"))
    drops = "\n".join(f"DROP JOB {j}" for j, _, _ in JOBS if j in existing)
    if drops:
        run_gsql(conn, f"USE GRAPH {graph_name()}\n{drops}", "drop old jobs")   # job definitions only, no data
    run_gsql(conn, gsql_file("loading_jobs.gsql"), "loading jobs")


# ---------------------------------------------------------------- load
def check_header(path, expected):
    with open(path, encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    wrong = {i: (name, header[i] if i < len(header) else None) for i, name in expected.items()
             if i >= len(header) or header[i] != name}
    if wrong:
        sys.exit(f"STOP: {path.name} header does not match the positions in loading_jobs.gsql: {wrong}")


def chunks(path, chunk_bytes):
    """Yield line-aligned text chunks without the header line. Safe because no file has a newline inside a
    quoted field (checked in prepare / by the quote-balance check below)."""
    quoted = path.name in QUOTED
    with open(path, "rb") as fh:
        fh.readline()                                   # header
        rest = b""
        while True:
            block = fh.read(chunk_bytes)
            if not block:
                if rest.strip():
                    yield rest.decode("utf-8")
                return
            block = rest + block
            cut = block.rfind(b"\n") + 1
            if cut == 0:
                rest = block
                continue
            body, rest = block[:cut], block[cut:]
            if quoted:
                assert all(line.count(b'"') % 2 == 0 for line in body.split(b"\n")), f"newline inside quotes in {path}"
            yield body.decode("utf-8")


def sum_stats(obj, acc, prefix=""):
    """Add up every number in a loading-job response, keyed by <typeName>.<field> (the response shape differs
    between TigerGraph versions, so no fixed schema is assumed)."""
    if isinstance(obj, list):
        for v in obj:
            sum_stats(v, acc, prefix)
    elif isinstance(obj, dict):
        if "typeName" in obj:
            prefix = f"{prefix}{obj['typeName']}."
        for k, v in obj.items():
            if k != "typeName":
                sum_stats(v, acc, prefix if isinstance(v, (dict, list)) else prefix + k)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc[prefix] = acc.get(prefix, 0) + obj


def load(args):
    only = set(args.only.split(",")) if args.only else None
    conn = None if args.dry_run else connect(args)
    for job, rel, header in JOBS:
        if only and job not in only:
            continue
        path = ROOT / rel
        if not path.exists():
            sys.exit(f"STOP: {rel} missing (run `prepare` first)")
        check_header(path, header)
        t0 = time.time()
        if args.server_dir:
            server_path = f"{args.server_dir.rstrip('/')}/{rel}"
            print(f"{job}: RUN LOADING JOB using {server_path}")
            if not args.dry_run:
                run_gsql(conn, f'USE GRAPH {graph_name()}\nRUN LOADING JOB {job} USING f="{server_path}"', job)
            continue
        acc, n = {}, 0
        for n, data in enumerate(chunks(path, args.chunk_mb * 2**20), 1):
            lines = data.count("\n")
            if args.dry_run:
                acc["lines"] = acc.get("lines", 0) + lines
                continue
            res = conn.runLoadingJobWithData(data, "f", job, sep=",", eol="\n",
                                             timeout=args.timeout_s * 1000, sizeLimit=(args.chunk_mb + 8) * 2**20)
            sum_stats(res, acc)
            print(f"  {job} chunk {n}: {lines:,} lines, {time.time() - t0:.0f}s", flush=True)
        interesting = {k: v for k, v in acc.items() if v and any(w in k.lower() for w in
                       ("valid", "reject", "invalid", "notenough", "failed", "oversize", "lines"))}
        print(f"{job}: {n} chunk(s) in {time.time() - t0:.0f}s {json.dumps(interesting)}")


# ---------------------------------------------------------------- verify
def live_count(conn, body):
    """Run an interpreted query that PRINTs @@n and return it. Live data, unlike getVertexCount/getEdgeCount, which
    read cached per-type statistics that lag behind right after a load."""
    res = conn.runInterpretedQuery(
        f"INTERPRET QUERY () FOR GRAPH {graph_name()} {{ SumAccum<INT> @@n; {body} PRINT @@n; }}")
    return res[0]["@@n"]


def edge_sources():
    """edge type -> (FROM vertex type, directed?) parsed from schema.gsql, so verify can't drift from the schema."""
    text = strip_comments((GSQL / "schema.gsql").read_text(encoding="utf-8"))
    return {m.group(2): (m.group(3), m.group(1) == "DIRECTED")
            for m in re.finditer(r"CREATE (UNDIRECTED|DIRECTED) EDGE (\w+) \(FROM (\w+)", text)}


def verify(args):
    exp = json.loads((DERIVED / "expected_counts.json").read_text())
    conn = connect(args)
    ok = True

    def report(label, want, got):
        nonlocal ok
        ok &= got == want
        print(f"{label:28} expected {want:>9,}  got {got:>9,}  {'ok' if got == want else 'MISMATCH'}")

    for vtype, want in exp["vertices"].items():
        report(f"vertex {vtype}", want, live_count(conn, f"S = {{{vtype}.*}}; @@n += S.size();"))
    src = edge_sources()
    for etype, want in exp["edges"].items():   # traverse from the FROM side so each edge is counted once
        vtype, directed = src[etype]
        pattern = f"-({etype}>:e)-" if directed else f"-({etype}:e)-"
        report(f"edge   {etype}", want, live_count(conn, f"S = SELECT t FROM {vtype}:s {pattern} :t ACCUM @@n += 1;"))
    report("Transaction with model_score", exp["model_scored_txns"],
           live_count(conn, "S = SELECT t FROM Transaction:t WHERE t.model_score >= 0 ACCUM @@n += 1;"))
    # phantoms: vertices created only as an edge endpoint have default (empty) attributes
    for vtype, attr in (("Transaction", "customer_id"), ("Transaction", "card_id"), ("BankCard", "customer_id"),
                        ("ClosedCase", "outcome"), ("Alert", "trigger_type")):
        report(f"{vtype} with empty {attr}", 0,
               live_count(conn, f'S = SELECT v FROM {vtype}:v WHERE v.{attr} == "" ACCUM @@n += 1;'))
    ok &= spot_checks(conn)
    sys.exit(0 if ok else "verify: live counts or spot checks differ (see MISMATCH / FAIL lines)")


def spot_checks(conn):
    """Direct lookups: every alert links to its flagged txn and card; closed case CC-2649 has all its txns."""
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("ok   " if cond else "FAIL ") + msg)

    def linked(vtype, vid, etype):
        return {e["to_id"] for e in conn.getEdges(vtype, vid, etype)}

    def real_txn(tid):   # exists and carries loaded attributes (not a phantom endpoint)
        v = conn.getVerticesById("Transaction", tid)
        return bool(v) and v[0]["attributes"]["customer_id"] != "" and v[0]["attributes"]["amount"] > 0

    with open(ROOT / CP, encoding="utf-8", newline="") as fh:
        alerts = list(csv.DictReader(fh))
    for a in alerts:
        aid, tid, card = a["case_id"], a["flagged_txn_id"], a["card_id"]
        v = conn.getVerticesById("Alert", aid)
        flags, cards = linked("Alert", aid, "FLAGS"), linked("Alert", aid, "ALERT_ON_CARD")
        check(bool(v) and flags == {tid} and cards == {card} and real_txn(tid) and linked("BankCard", card, "MADE") >= {tid},
              f"{aid}: exists={bool(v)} FLAGS={sorted(flags)} ALERT_ON_CARD={sorted(cards)} (want {tid}, {card}; "
              f"txn is loaded and MADE by that card)")

    with open(ROOT / CC, encoding="utf-8", newline="") as fh:
        case = next(r for r in csv.DictReader(fh) if r["case_id"] == "CC-2649")
    want = set(case["txn_ids"].split("|"))
    v = conn.getVerticesById("ClosedCase", "CC-2649")
    got = linked("ClosedCase", "CC-2649", "INVOLVES")
    check(bool(v) and v[0]["attributes"]["pattern"] == case["pattern"] and got == want and all(real_txn(t) for t in got),
          f"CC-2649: exists={bool(v)} pattern={v[0]['attributes']['pattern'] if v else None} "
          f"INVOLVES {len(got)}/{len(want)} txns, all loaded")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "schema", "jobs", "load", "verify", "all"])
    p.add_argument("--server-dir", help="path of this folder on the TigerGraph server (server-side loading)")
    p.add_argument("--dry-run", action="store_true", help="load: chunk files and report, do not contact TigerGraph")
    p.add_argument("--only", help="load: comma-separated job names")
    p.add_argument("--chunk-mb", type=int, default=32)
    p.add_argument("--timeout-s", type=int, default=600)
    args = p.parse_args()
    steps = {"prepare": prepare, "schema": schema, "jobs": jobs, "load": load, "verify": verify}
    for name in (["prepare", "schema", "jobs", "load", "verify"] if args.step == "all" else [args.step]):
        print(f"==== {name}")
        steps[name](args)


if __name__ == "__main__":
    main()
