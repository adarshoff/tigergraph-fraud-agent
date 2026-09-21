"""
agent/answer_writer.py - build and validate the answer file for one case, in the exact README format.

build_answer() turns the policy Decision plus the detector findings and the written text into the JSON structure
from the README "Answer Format" section. validate() checks every field, type and enum, that the parts agree
(sar.file vs FILE_REPORT, legitimate => no transactions/exposure/report), and that every ID it cites exists in the
dataset (transaction, card, closed case, alert and device-profile ids come from the CSVs, not from the model).
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = {"card_testing", "card_not_present_fraud", "card_not_present_new_device", "out_of_region_use",
            "account_takeover", "undocumented", "none"}
STATUSES = {"open", "closed_fraud", "closed_legitimate", "escalated"}
VERDICTS = {"fraud", "legitimate", "uncertain"}
SOURCES = {"graph", "document", "customer", "external"}
REQUEST_TYPES = {"customer_validation", "step_up_auth", "analyst_info"}
ROUTES = {"auto", "L1", "L2"}
ACTIONS = {"ALLOW_TRANSACTION", "DECLINE_TRANSACTION", "MONITOR_CARD", "MONITOR_CONNECTED_CARDS", "WARN_CUSTOMER",
           "VERIFY_WITH_CUSTOMER", "STEP_UP_AUTH", "BLOCK_CARD", "BLOCK_ALL_CARDS", "GENERATE_REPORT", "CREATE_CASE",
           "FILE_REPORT", "ESCALATE_TO_ANALYST", "CLOSE_NO_FRAUD"}


# ---------------------------------------------------------------- known ids (from the dataset, not the graph)
class Dataset:
    def __init__(self):
        import pandas as pd
        card = pd.read_csv(ROOT / "derived" / "txn_card.csv", usecols=["TransactionID", "card_id"])
        self.txn_ids = set(card.TransactionID.astype(str))
        self.card_ids = set(card.card_id)
        cc = pd.read_csv(ROOT / "closed_cases_history.csv", usecols=["case_id"])
        self.case_ids = set(cc.case_id)
        with open(ROOT / "case_pack.csv", encoding="utf-8", newline="") as fh:
            self.alert_ids = {r["case_id"] for r in csv.DictReader(fh)}
        idn = pd.read_csv(ROOT / "identity.csv", usecols=["DeviceInfo", "id_30", "id_31", "id_33"], dtype=str,
                          keep_default_na=False, na_values=[""]).fillna("")
        self.device_profiles = set(idn.DeviceInfo + " | " + idn.id_30 + " | " + idn.id_31 + " | " + idn.id_33)


# ---------------------------------------------------------------- build
def build_answer(ctx, decision, findings, summary, narrative, graph_case_id, stats, uncertainty="",
                 llm_evidence=(), extras=()):
    d = decision
    evidence = []
    for name in ("ring", "structuring", "card_testing", "burst", "profile_fit", "new_device", "recurring", "region",
                 "similar_cases", "signature_cases", "episode"):
        f = findings.get(name) or {}
        if f.get("fired") or name in ("episode", "similar_cases"):
            evidence += f.get("evidence", [])
    for r in d.evidence_requests:
        evidence.append({"claim": r["assumed_response"], "source": "customer",
                         "ref": f"evidence_request:{r['type']}", "entity_ids": []})
    for note in d.explanation:
        evidence.append({"claim": note, "source": "document", "ref": "closed_cases_history + calibration",
                         "entity_ids": []})
    # what the LLM chose to look at beyond the standard investigation, and why
    for e in extras:
        evidence.append({"claim": f"Extra check requested by the agent: {e['tool']}({e.get('used_params') or {}}) "
                                  f"because {e['reason']} Result: {e['result']}"
                                  + (" This changed the finding." if e.get("changed_the_finding") else
                                     " This did not change the finding."),
                         "source": "graph", "ref": f"llm_tool:{e['tool']}", "entity_ids": []})
    for e in llm_evidence:                       # grounded in a retrieved chunk (rag)
        evidence.append({"claim": e["claim"], "source": "document", "ref": f"rag:{e['ref']}", "entity_ids": []})

    sar = {"file": bool(d.sar_file), "reason": d.sar_reason, "narrative": narrative if d.sar_file else "",
           "subjects": ([ctx["customer_id"], ctx["card_id"], *d.connected_card_ids[:20], *d.connected_device_profiles]
                        if d.sar_file else []),
           "total_amount_usd": round(d.exposure_usd, 2) if d.sar_file else 0,
           "activity_dates": ([findings["episode"]["details"].get("first_ts", "")[:10] or str(ctx["flagged"]["ts"])[:10],
                               str(ctx["flagged"]["ts"])[:10]] if d.sar_file else [])}
    return {
        "case_id": ctx["case_id"],
        "case": {
            "status": d.status, "verdict": d.verdict, "fraud_probability": d.fraud_probability,
            "pattern": d.pattern, "pattern_description": d.pattern_description,
            "affected_txn_ids": list(d.affected_txn_ids), "first_suspicious_txn_id": d.first_suspicious_txn_id,
            "connected_card_ids": list(d.connected_card_ids),
            "connected_device_profiles": list(d.connected_device_profiles),
            "exposure_usd": round(d.exposure_usd, 2), "evidence": evidence,
            "similar_prior_cases": list(d.similar_prior_cases),
            "summary": (summary + (f" Uncertainty: {uncertainty}" if uncertainty else "")).strip(),
            "written_to_graph": bool(graph_case_id), "graph_case_id": graph_case_id or ""},
        "evidence_requests": d.evidence_requests,
        "next_best_actions": {
            "initial": [{"action": a.action, "route": a.route, "reason": a.reason} for a in d.initial],
            "final": [{"action": a.action, "route": a.route, "reason": a.reason} for a in d.final],
            "what_changed": d.what_changed},
        "sar": sar,
        "stop_reason": d.stop_reason,
        "tool_calls": int(stats["tool_calls"]), "tokens": int(stats["tokens"]),
        "latency_s": round(float(stats["latency_s"]), 1)}


# ---------------------------------------------------------------- validate
def validate(ans, data: Dataset):
    """Returns a list of problems; empty means the file matches the README format and every id exists."""
    p = []

    def need(cond, msg):
        if not cond:
            p.append(msg)

    need(ans.get("case_id") in data.alert_ids, f"case_id {ans.get('case_id')} is not in case_pack.csv")
    for key, typ in (("case", dict), ("evidence_requests", list), ("next_best_actions", dict), ("sar", dict),
                     ("stop_reason", str), ("tool_calls", int), ("tokens", int), ("latency_s", (int, float))):
        need(isinstance(ans.get(key), typ), f"{key} missing or not {typ}")
    if p:
        return p

    c = ans["case"]
    for key, typ in (("status", str), ("verdict", str), ("fraud_probability", (int, float)), ("pattern", str),
                     ("pattern_description", str), ("affected_txn_ids", list), ("first_suspicious_txn_id", str),
                     ("connected_card_ids", list), ("connected_device_profiles", list), ("exposure_usd", (int, float)),
                     ("evidence", list), ("similar_prior_cases", list), ("summary", str),
                     ("written_to_graph", bool), ("graph_case_id", str)):
        need(isinstance(c.get(key), typ), f"case.{key} missing or not {typ}")
    need(c["status"] in STATUSES, f"case.status {c['status']}")
    need(c["verdict"] in VERDICTS, f"case.verdict {c['verdict']}")
    need(c["pattern"] in PATTERNS, f"case.pattern {c['pattern']}")
    need(0 <= c["fraud_probability"] <= 1, "case.fraud_probability out of [0,1]")
    need(bool(c["pattern_description"]) == (c["pattern"] == "undocumented"),
         "pattern_description is required exactly when pattern is undocumented")
    need(len(c["summary"].split(".")) >= 2, "case.summary should be two or more sentences")

    for t in c["affected_txn_ids"]:
        need(t in data.txn_ids, f"affected txn {t} is not in the dataset")
    need(not c["first_suspicious_txn_id"] or c["first_suspicious_txn_id"] in data.txn_ids,
         f"first_suspicious_txn_id {c['first_suspicious_txn_id']} is not in the dataset")
    need(not c["affected_txn_ids"] or c["first_suspicious_txn_id"] in c["affected_txn_ids"],
         "first_suspicious_txn_id must be one of affected_txn_ids")
    for cd in c["connected_card_ids"]:
        need(cd in data.card_ids, f"connected card {cd} is not in the dataset")
    for dp in c["connected_device_profiles"]:
        need(dp in data.device_profiles, f"device profile {dp!r} is not in identity.csv")
    for s in c["similar_prior_cases"]:
        need(s in data.case_ids, f"similar prior case {s} is not in closed_cases_history.csv")
    exp = round(c["exposure_usd"], 2)
    need(exp >= 0, "exposure_usd negative")

    for e in c["evidence"]:
        need(set(e) >= {"claim", "source", "ref", "entity_ids"}, f"evidence item missing fields: {e}")
        need(e.get("source") in SOURCES, f"evidence.source {e.get('source')}")
        for i in e.get("entity_ids", []):
            need(i in data.txn_ids or i in data.card_ids or i in data.case_ids or i in data.device_profiles
                 or i in data.alert_ids, f"evidence entity id {i!r} is not in the dataset")

    for r in ans["evidence_requests"]:
        need(r.get("type") in REQUEST_TYPES, f"evidence_request.type {r.get('type')}")
        need(isinstance(r.get("asked_after_step"), int), "evidence_request.asked_after_step must be int")
        need(bool(r.get("assumed_response")), "evidence_request.assumed_response is empty")

    nba = ans["next_best_actions"]
    need(isinstance(nba.get("what_changed"), str) and nba["what_changed"], "next_best_actions.what_changed missing")
    for phase in ("initial", "final"):
        need(isinstance(nba.get(phase), list) and nba[phase], f"next_best_actions.{phase} missing or empty")
        for a in nba.get(phase, []):
            need(a.get("action") in ACTIONS, f"{phase} action {a.get('action')}")
            need(a.get("route") in ROUTES, f"{phase} route {a.get('route')}")
            need(bool(a.get("reason")), f"{phase} {a.get('action')} has no reason")
    finals = [a["action"] for a in nba.get("final", [])]
    need(("FILE_REPORT" in finals) == bool(ans["sar"]["file"]), "sar.file must agree with FILE_REPORT in final")
    need(not ans["evidence_requests"] or nba["what_changed"] != "nothing",
         "what_changed must describe the change when evidence was requested")

    s = ans["sar"]
    for key, typ in (("file", bool), ("reason", str), ("narrative", str), ("subjects", list),
                     ("total_amount_usd", (int, float)), ("activity_dates", list)):
        need(isinstance(s.get(key), typ), f"sar.{key} missing or not {typ}")
    if s["file"]:
        n = len([x for x in s["narrative"].split(". ") if x.strip()])
        need(6 <= n <= 14, f"sar.narrative should be six to twelve sentences (got {n})")
        need(len(s["subjects"]) > 0 and s["total_amount_usd"] > 0, "sar subjects/total missing")
        need(len(s["activity_dates"]) == 2, "sar.activity_dates needs two dates")
        for sub in s["subjects"]:
            need(sub in data.card_ids or sub in data.device_profiles or sub.startswith("C"),
                 f"sar subject {sub!r} is not a dataset id")
    else:
        need(s["narrative"] == "" and s["subjects"] == [] and s["total_amount_usd"] == 0
             and s["activity_dates"] == [], "sar must be empty when file is false")

    if c["verdict"] == "legitimate":
        need(c["affected_txn_ids"] == [] and exp == 0 and not s["file"],
             "a legitimate verdict needs no transactions, zero exposure and no report")
    need(ans["tool_calls"] > 0 and ans["latency_s"] > 0, "tool_calls and latency_s must be real")
    return p


def write_answer(ans, folder=ROOT / "cases"):
    folder.mkdir(exist_ok=True)
    path = folder / f"{ans['case_id']}.json"
    path.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    return path
