"""
agent/tools.py - Python wrappers for the installed GSQL queries in gsql/queries/ (plus the WCC graph algorithm).

Every wrapper takes the case's cutoff (its opened_at) and the queries only read data before it. Each call is
recorded in GraphTools.calls (name, params, seconds) so the answer files can report real tool_calls / latency.
Datetimes are passed and returned as "YYYY-MM-DD HH:MM:SS" strings.
"""
import json, os, re, time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TS_FMT = "%Y-%m-%d %H:%M:%S"
NO_MATCH = "__none__"   # placeholder for an empty SET<STRING> query parameter


def connect():
    from dotenv import load_dotenv
    import pyTigerGraph as tg
    load_dotenv(ROOT / ".env")
    host, graph = os.environ["TG_HOST"], os.environ.get("TG_GRAPH", "FraudGraph")
    secret = os.environ.get("TG_SECRET", "").strip()
    if secret:
        conn = tg.TigerGraphConnection(host=host, graphname=graph, gsqlSecret=secret, tgCloud="tgcloud" in host)
        conn.getToken(secret)
    else:
        conn = tg.TigerGraphConnection(host=host, graphname=graph, username=os.environ.get("TG_USERNAME", "tigergraph"),
                                       password=os.environ["TG_PASSWORD"], tgCloud="tgcloud" in host)
        conn.getToken()
    return conn


def ts(value):
    """datetime or string -> 'YYYY-MM-DD HH:MM:SS'"""
    return value.strftime(TS_FMT) if isinstance(value, datetime) else str(value)[:19]


def parse_ts(value):
    return datetime.strptime(str(value)[:19], TS_FMT)


def shift(value, **delta):
    return ts(parse_ts(value) + timedelta(**delta))


def _vertices(result, key):
    """Flatten a PRINTed vertex set into dicts: attributes (incl. @accumulators) + 'id'."""
    for block in result:
        if key in block:
            return [{"id": v["v_id"], **v["attributes"]} for v in block[key]]
    return []


def _first(result):
    merged = {}
    for block in result:
        merged.update(block)
    return merged


class GraphTools:
    def __init__(self, conn=None):
        self.conn = conn or connect()
        self.graph = self.conn.graphname
        self.calls = []

    # ------------------------------------------------------------------ plumbing
    @property
    def tool_calls(self):
        return len(self.calls)

    def reset(self):
        self.calls = []

    def _run(self, query, params):
        t0 = time.time()
        res = self.conn.runInstalledQuery(query, params, timeout=300_000)
        self.calls.append((query, params, round(time.time() - t0, 2)))
        return res

    # ------------------------------------------------------------------ lookups
    def get_transaction(self, txn_id):
        t0 = time.time()
        v = self.conn.getVerticesById("Transaction", str(txn_id))
        self.calls.append(("getVerticesById:Transaction", {"id": txn_id}, round(time.time() - t0, 2)))
        return {"id": v[0]["v_id"], **v[0]["attributes"]} if v else None

    # ------------------------------------------------------------------ installed queries
    def card_profile(self, card_id, cutoff):
        return _first(self._run("card_profile", {"card": (card_id,), "cutoff": ts(cutoff)}))

    def card_window(self, card_id, center, hours, cutoff):
        res = self._run("card_window", {"card": (card_id,), "center": ts(center), "hours": hours, "cutoff": ts(cutoff)})
        return sorted(_vertices(res, "T"), key=lambda t: (t["ts"], t["id"]))

    def device_ring(self, txn_id, cutoff, window_days=14, baseline_days=30):
        return _first(self._run("device_ring", {"txn": (str(txn_id),), "cutoff": ts(cutoff),
                                                "window_days": window_days, "baseline_days": baseline_days}))

    def structuring(self, card_id, since, cutoff, lo=400.0, hi=500.0, window_min=60, min_n=3):
        res = self._run("structuring", {"card": (card_id,), "since": ts(since), "cutoff": ts(cutoff), "lo": lo, "hi": hi,
                                        "window_min": window_min, "min_n": min_n})
        return {"candidates": _vertices(res, "C"), "groups": _vertices(res, "G")}

    def card_testing(self, card_id, since, cutoff, small_max=5.0, window_min=60, min_n=3, follow_hours=24):
        res = self._run("card_testing", {"card": (card_id,), "since": ts(since), "cutoff": ts(cutoff),
                                         "small_max": small_max, "window_min": window_min, "min_n": min_n,
                                         "follow_hours": follow_hours})
        return {"candidates": _vertices(res, "C"), "groups": _vertices(res, "G")}

    def recurring_check(self, txn_id, cutoff, abs_tol=1.0, rel_tol=0.02):
        res = self._run("recurring_check", {"txn": (str(txn_id),), "cutoff": ts(cutoff), "abs_tol": abs_tol,
                                            "rel_tol": rel_tol})
        seed = _vertices(res, "Seed")
        return {"flagged": seed[0] if seed else None,
                "matches": sorted(_vertices(res, "Q"), key=lambda t: t["ts"])}

    def region_check(self, txn_id, cutoff, hours=2.0, trip_days=3):
        res = _first(self._run("region_check", {"txn": (str(txn_id),), "cutoff": ts(cutoff), "hours": hours,
                                                "trip_days": trip_days}))
        res["Seed"] = [{"id": v["v_id"], **v["attributes"]} for v in res.get("Seed", [])]
        return res

    def similar_cases(self, txn_id, cutoff, max_per_relation=10):
        return _first(self._run("similar_cases", {"txn": (str(txn_id),), "cutoff": ts(cutoff),
                                                  "max_per_relation": max_per_relation}))

    def episode(self, txn_id, cutoff, prior_r, hours=48.0, min_prob=0.30, ring_profiles=(), seed_txns=()):
        params = {"txn": (str(txn_id),), "cutoff": ts(cutoff), "hours": hours, "prior_r": prior_r, "min_prob": min_prob}
        # an omitted SET<STRING> parameter arrives as NULL (runtime error), so empty sets get a placeholder
        params["ring_profiles"] = sorted(ring_profiles) or [NO_MATCH]
        params["seed_txns"] = sorted(str(t) for t in seed_txns) or [NO_MATCH]
        res = self._run("episode", params)
        out = _first(res)
        return {"members": sorted(_vertices(res, "E"), key=lambda t: (t["ts"], t["id"])),
                "exposure": round(out.get("exposure", 0.0), 2), "first_ts": out.get("first_ts")}

    def case_signatures(self, cutoff, min_txns=3):
        """Confirmed closed cases (closed before cutoff) with >= min_txns txns, their txns and device uses."""
        res = _first(self._run("case_signatures", {"cutoff": ts(cutoff), "min_txns": min_txns}))
        cases = {c["v_id"]: c["attributes"] for c in res.get("Cases", [])}
        return {"cases": cases, "txns": res.get("txns", []), "devices": res.get("devices", [])}

    # ------------------------------------------------------------------ graph algorithm: WCC over card-device links
    def device_clusters(self, start, cutoff, min_cards=2, max_cards=30, anon_only=True):
        """Rebuild the USED_DEVICE projection for [start, cutoff) (by default only card-device links used behind an
        anonymous/hidden proxy), run GDBMS_ALGO.community.wcc on it, and return
        per-component stats (cards, profiles, txns, amount, anonymous-proxy uses) keyed by component id, plus
        card_id -> component id."""
        self._run("clear_card_device", {})
        built = _first(self._run("build_card_device", {"start": ts(start), "cutoff": ts(cutoff),
                                                       "min_cards": min_cards, "max_cards": max_cards,
                                                       "anon_only": anon_only}))
        comp_of = self._parse_wcc(self._run_wcc())
        edges = _first(self._run("card_device_edges", {})).get("edges", [])
        comps = {}
        for e in edges:
            cid = comp_of.get(e["card_id"])
            c = comps.setdefault(cid, {"component": cid, "cards": set(), "profiles": set(), "n_txns": 0,
                                       "amount": 0.0, "anon_n": 0, "first_ts": e["first_ts"], "last_ts": e["last_ts"]})
            c["cards"].add(e["card_id"]); c["profiles"].add(e["profile"])
            c["n_txns"] += e["n_txns"]; c["amount"] += e["amount"]; c["anon_n"] += e["anon_n"]
            c["first_ts"] = min(c["first_ts"], e["first_ts"]); c["last_ts"] = max(c["last_ts"], e["last_ts"])
        for c in comps.values():
            c["cards"], c["profiles"] = sorted(c["cards"]), sorted(c["profiles"])
            c["amount"] = round(c["amount"], 2)
        return {"projection": built, "components": comps, "card_component": {k: v for k, v in comp_of.items()
                                                                              if k in {e["card_id"] for e in edges}}}

    def _run_wcc(self):
        """Run the generated WCC query (overridden by the MCP transport)."""
        t0 = time.time()
        res = self.conn.runInstalledQuery(self._wcc_query(), {"print_limit": 1_000_000, "print_results": True,
                                                              "result_attribute": "", "file_path": ""}, timeout=300_000)
        self.calls.append(("GDBMS_ALGO.community.wcc", {"v": ["BankCard", "DeviceProfile"], "e": ["USED_DEVICE"]},
                           round(time.time() - t0, 2)))
        return res

    def _wcc_query(self):
        """`CALL GDBMS_ALGO.community.wcc(...)` generates and installs a query named GDBMS_ALGO_community_wcc_<hash>
        (about a minute, once). Later runs call that installed query over REST (seconds)."""
        if getattr(self, "_wcc_name", None):
            return self._wcc_name
        find = lambda: sorted(set(re.findall(r"GDBMS_ALGO_community_wcc_\d+",
                                             str(self.conn.gsql(f"USE GRAPH {self.graph}\nSHOW QUERY GDBMS_ALGO*")))))
        names = find()
        if not names:
            self.conn.gsql(f'USE GRAPH {self.graph}\nCALL GDBMS_ALGO.community.wcc(["BankCard", "DeviceProfile"], '
                           f'["USED_DEVICE"], 1, false, "", "")')
            names = find()
        self._wcc_name = names[0]
        return self._wcc_name

    @staticmethod
    def _parse_wcc(data):
        """vertex id -> component id from wcc's printed JSON ({"v_id", "attributes": {"Start.@min_cc_id"}}). The
        shape differs between library versions, so every (id, *cc_id/cid/component*) pair found is collected."""
        if isinstance(data, str):
            data = json.loads(data[min([i for i in (data.find("["), data.find("{")) if i >= 0] or [0]):])
        out = {}

        def walk(o):
            if isinstance(o, dict):
                vid = o.get("v_id", o.get("id"))
                comp = next((o[k] for k in o if re.search(r"(cc_id|cid|component)", k, re.I)), None)
                if comp is None and isinstance(o.get("attributes"), dict):
                    comp = next((v for k, v in o["attributes"].items() if re.search(r"(cc_id|cid|component)", k, re.I)),
                                None)
                if vid is not None and comp is not None:
                    out[str(vid)] = comp
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(data)
        return out
