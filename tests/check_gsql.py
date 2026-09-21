"""Offline checks of gsql/schema.gsql + gsql/loading_jobs.gsql (no TigerGraph needed)."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
strip = lambda s: re.sub(r"#[^\n]*", "", s)
schema = strip((ROOT / "gsql/schema.gsql").read_text())
jobs = strip((ROOT / "gsql/loading_jobs.gsql").read_text())


def body(s, start):
    i = s.index("(", start); d = 0
    for j in range(i, len(s)):
        d += s[j] == "("; d -= s[j] == ")"
        if d == 0:
            return s[i + 1:j]


def split_top(s):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch == "," and d == 0:
            out.append(cur); cur = ""; continue
        d += ch == "("; d -= ch == ")"; cur += ch
    return [x.strip() for x in out + [cur] if x.strip()]


ok = True
def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + msg)


# 1. attribute types of Transaction
tx = {p.split()[0] if not p.startswith("PRIMARY_ID") else p.split()[1]: p.split()[-1] if "DEFAULT" not in p else p.split()[1]
      for p in split_top(body(schema, schema.index("CREATE VERTEX Transaction")))}
for attr, typ in {"amount": "DOUBLE", "risk_score": "DOUBLE", "model_score": "DOUBLE", "ts": "DATETIME", "dt": "INT"}.items():
    check(tx.get(attr) == typ, f"Transaction.{attr} is {tx.get(attr)} (want {typ})")

# 2. no V/C/D/M attributes anywhere in the schema, and no $16..$392 used by any loading job
vcdm = [a for a in tx if re.fullmatch(r"[vcdm]\d+", a, re.I)]
check(not vcdm, f"no V/C/D/M attributes on Transaction (found {vcdm})")
job_tx = jobs[jobs.index("CREATE LOADING JOB load_transactions"):jobs.index("CREATE LOADING JOB load_identity")]
used = sorted({int(n) for n in re.findall(r"\$(\d+)", job_tx)})
check(not [n for n in used if 16 <= n <= 392], f"load_transactions uses columns {used} (C/D/M/V are $16-$392)")

# 3. VALUES arity per target type
arity = {}
for m in re.finditer(r"CREATE (VERTEX|UNDIRECTED EDGE|DIRECTED EDGE) (\w+)", schema):
    parts = split_top(body(schema, m.end()))
    arity[m.group(2)] = len(parts) if m.group(1) == "VERTEX" else 2 + sum(not p.startswith(("FROM", "TO")) for p in parts)
for m in re.finditer(r"TO (VERTEX|EDGE) (\w+) VALUES", jobs):
    n = len(split_top(body(jobs, m.end())))
    check(n == arity[m.group(2)], f"{m.group(2)} VALUES has {n} entries (schema needs {arity[m.group(2)]})")

# 4. partial-update jobs set exactly the intended Transaction attribute
names = list(tx)
for job, want in {"load_card_map": {"card_id": "$2"}, "load_model_scores": {"model_score": "$1"}}.items():
    blk = jobs[jobs.index(f"CREATE LOADING JOB {job}"):]
    vals = split_top(body(blk, blk.index("TO VERTEX Transaction VALUES") + len("TO VERTEX Transaction VALUES")))
    got = {names[i]: v for i, v in enumerate(vals) if v != "_" and i > 0}
    check(got == want, f"{job} sets {got}")

# 5. every TO target of a file LOAD has its own WHERE (WHERE binds to one target, not the whole statement)
for m in re.finditer(r"TO (VERTEX|EDGE) (\w+) VALUES", jobs):
    if jobs[:m.start()].rstrip().endswith(("TEMP_TABLE cc_txn", "TEMP_TABLE cc_conn")):
        continue
    rest = jobs[m.end():]
    after = rest[rest.index("(") + len(body(rest, 0)) + 2:].lstrip()
    check(after.startswith("WHERE"), f"{m.group(2)} target has its own WHERE")

sys.exit(0 if ok else "GSQL checks failed")
