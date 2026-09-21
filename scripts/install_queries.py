"""
install_queries.py - Phase 3: schema addition, GSQL queries, graph-algorithm package.

    python scripts/install_queries.py            # schema addition (if needed) + create + install all queries
    python scripts/install_queries.py --create   # create only (fast compile check, no install)

Queries live in gsql/queries/*.gsql (one or more CREATE OR REPLACE QUERY per file).
"""
import argparse, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_data as L   # connect(), gsql_file(), strip_comments(), run_gsql(), graph_name()

QUERIES = L.GSQL / "queries"


def query_names(text):
    return re.findall(r"CREATE OR REPLACE QUERY (\w+)\s*\(", text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true", help="create queries only, do not install")
    args = p.parse_args()
    conn = L.connect(args, with_token=False)
    g = L.graph_name()

    if "USED_DEVICE" not in str(conn.gsql("USE GLOBAL\nLS")):
        print("== schema addition: USED_DEVICE")
        L.run_gsql(conn, L.gsql_file("schema_phase3.gsql"), "schema_phase3")

    names = []
    for f in sorted(QUERIES.glob("*.gsql")):
        text = L.strip_comments(f.read_text(encoding="utf-8")).replace("FraudGraph", g)
        print(f"== create {f.name}: {query_names(text)}")
        L.run_gsql(conn, f"USE GRAPH {g}\n{text}", f.name)
        names += query_names(text)

    if not args.create:
        print(f"== install {len(names)} queries (takes a few minutes on Savanna)")
        t0 = time.time()
        L.run_gsql(conn, f"USE GRAPH {g}\nINSTALL QUERY {', '.join(names)}", "install")
        print(f"installed in {time.time() - t0:.0f}s")

    out = str(conn.gsql(f"USE GRAPH {g}\nIMPORT PACKAGE GDBMS_ALGO"))
    print("== import GDBMS_ALGO:", out.strip().splitlines()[-1] if out.strip() else "(no output)")


if __name__ == "__main__":
    main()
