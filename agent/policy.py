"""
agent/policy.py - deterministic engine for the Fraud Policy v1.0 (README "Fraud Policy"). No LLM, no randomness.

decide(ctx, findings, calibration) -> Decision with: fraud_probability, verdict, pattern (+ description), status,
affected txns / exposure, initial and final next-best actions (action, route, reason with rule), the evidence
requests and the SIMULATED responses (chosen by rule from the evidence, never per case), the SAR decision and the
stop reason. The LLM later writes summaries and narratives on top of this; it never changes a decision.

How the probability is built (log-odds, every term listed in Decision.contributions):
  1. model:  calibrated case-memory score of the flagged txn. Raw score -> prior correction for negative sampling
             (r = 0.199) -> isotonic calibration fitted on out-of-fold Jul-Oct scores (scripts/tune_episode.py).
             Calibration holds within bank-score >= 0.7, < 0.7, in-person and online subgroups, so a risk-score
             trigger needs no extra prior: the model already knows the bank score.
  2. trigger: a customer denial moves the odds from the traffic base rate to CUSTOMER_REPORT_PRIOR. History:
             4,665 of 4,665 customer-reported cases were confirmed fraud; capped at 0.85 because the policy knows
             disputed-but-legitimate charges (R7) and the README says about half the exam cases are legitimate.
  3. evidence: fixed log-odds weights per detector (DETECTOR_WEIGHTS), sized by how specific the evidence is.
  4. simulated responses are bounded evidence: a simulated denial adds REPLY_DENY_DELTA, a confirmation subtracts
     CONFIRM_DELTA (moderate log-odds), and every reported probability is clamped to [PROB_FLOOR, PROB_CEIL]:
     nothing this engine assumes is ever treated as certainty.
"""
import json, math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- policy constants (README Fraud Policy)
AUTO = {"ALLOW_TRANSACTION", "MONITOR_CARD", "MONITOR_CONNECTED_CARDS", "WARN_CUSTOMER", "VERIFY_WITH_CUSTOMER",
        "STEP_UP_AUTH", "GENERATE_REPORT", "CREATE_CASE", "ESCALATE_TO_ANALYST", "CLOSE_NO_FRAUD"}
BLOCK_L1_MAX = 2500.0                 # BLOCK_CARD: L1 if exposure <= $2,500, else L2
SAR_EXPOSURE = 1000.0                 # 3a / R2
R4_ESCALATE_EXPOSURE = R8_EXPOSURE = 500.0
R1_BLOCK_MIN_PROB = 0.70              # below this, a single signal never justifies a block
STOP_HIGH, STOP_LOW = 0.85, 0.15      # section 6: stop with >= 2 independent pieces of evidence
CASE_MIN_PROB = 0.30                  # 3a: open a case at 0.30
# order in which actions happen (README: "Order them by what happens first")
ACTION_ORDER = ["DECLINE_TRANSACTION", "BLOCK_CARD", "BLOCK_ALL_CARDS", "STEP_UP_AUTH", "VERIFY_WITH_CUSTOMER",
                "CREATE_CASE", "FILE_REPORT", "MONITOR_CARD", "MONITOR_CONNECTED_CARDS", "WARN_CUSTOMER",
                "ESCALATE_TO_ANALYST", "GENERATE_REPORT", "ALLOW_TRANSACTION", "CLOSE_NO_FRAUD"]

# ---------------------------------------------------------------- probability model constants
CUSTOMER_REPORT_PRIOR = 0.85
REPLY_DENY_DELTA = 2.0                # SIMULATED denial after VERIFY: odds x e^2 (~7x); bounded, not certainty
CONFIRM_DELTA = 2.5                   # SIMULATED confirmation: odds / e^2.5 (~12x)
PROB_FLOOR, PROB_CEIL = 0.03, 0.97    # reported fraud_probability bounds
SIMULATED_DENIAL_CAP = 0.85           # a bank-score alert whose fraud verdict rests on OUR assumed denial never
                                      # reports more than this: the reply is an assumption, not evidence received
DETECTOR_WEIGHTS = {                  # log-odds added when the evidence is present
    "ring": 3.0,                      # coordinated ring on one device (R6); every same-signature closed case = fraud
    "structuring": 3.0,               # undocumented pattern with confirmed history (CC-3748 ...)
    "card_testing": 3.0,              # R5 sequence "confirmed by the sequence itself"
    "burst": 1.0,                     # other high-score online txns on the card within 48 h
    "region_clone": 1.5,              # card-present in a new region while active elsewhere within 2 h
    "anon_proxy": 0.5,                # anonymous/hidden proxy (partly known to the model already)
    "profile_misfit": 0.5,            # product or amount band < 5% of the card's history
    "region_trip": -1.0,              # several days in one new region = a trip (pattern 4 text)
    "region_known": -0.5,             # card-present in a region the card used before
    "device_known": -0.5,             # device profile used on this card before, not New
    "prior_cleared": -1.0,            # this card/customer was cleared before for the same reason (e.g. travel)
    "recurring": -2.0,                # R7 monthly pattern
    "signature_history": 1.0,         # confirmed closed cases with the same pattern signature (case memory)
}
DENY_ASSUME_MIN, CONFIRM_ASSUME_MAX = 0.60, 0.35   # simulated reply to VERIFY: deny / confirm / no reply
LEGIT_MODEL_MAX = 0.05                # calibrated model probability that counts as a legitimate signal
MODEL_ELEVATED_MIN = 0.10             # calibrated probability ~3x the traffic base rate: corroborates a denial
FRAUD_MODEL_MIN_CORRECTED = 0.30      # docs/DESIGN.md branch A threshold (prior-corrected score)
STRONG_LEGIT_MIN = 3                  # branch C: >= 3 legitimate signals incl. the exact device -> customer recognises
BRANCH_C_RANGE = (0.25, 0.40)         # docs/DESIGN.md branch C fraud_probability range
ASKED_AFTER_STEP = 3                  # workflow: 1 trigger, 2 investigate (graph), 3 assess -> evidence request


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def bounded(p):
    return min(max(p, PROB_FLOOR), PROB_CEIL)


class Calibration:
    """raw model score -> prior-corrected -> isotonic-calibrated probability (derived/calibration.json)."""

    def __init__(self, path=ROOT / "derived" / "calibration.json"):
        c = json.loads(Path(path).read_text())
        self.x, self.y, self.r, self.base_rate = np.array(c["x"]), np.array(c["y"]), c["prior_r"], c["base_rate"]
        self.bank_subgroup = c.get("bank_ge_0_7")

    def corrected(self, raw):
        if raw is None or raw < 0:
            return None
        return self.r * raw / (1 - raw + self.r * raw) if raw < 1 else 1.0

    def calibrated(self, raw):
        pc = self.corrected(raw)
        return None if pc is None else float(np.interp(pc, self.x, self.y))


@dataclass
class Action:
    action: str
    route: str
    reason: str


@dataclass
class Decision:
    case_id: str
    verdict: str                      # fraud | legitimate | uncertain
    fraud_probability: float
    probability_before_evidence: float
    pattern: str
    pattern_description: str
    status: str
    branch: str                       # which policy path produced the decision
    affected_txn_ids: list
    first_suspicious_txn_id: str
    exposure_usd: float
    connected_card_ids: list
    connected_device_profiles: list
    similar_prior_cases: list
    initial: list
    final: list
    what_changed: str
    evidence_requests: list
    sar_file: bool
    sar_reason: str
    stop_reason: str
    rules: list
    explanation: list = field(default_factory=list)   # extra reasoning the case file must state
    fraud_signals: list = field(default_factory=list)
    legit_signals: list = field(default_factory=list)
    contributions: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- helpers
def route(action, exposure):
    if action in AUTO:
        return "auto"
    if action == "BLOCK_CARD":
        return "L1" if exposure <= BLOCK_L1_MAX else "L2"
    if action == "DECLINE_TRANSACTION":
        return "L1"
    return "L2"                       # BLOCK_ALL_CARDS, FILE_REPORT


def make_actions(items, exposure):
    """items: {action: reason}. Returns ordered Action list with routes."""
    return [Action(a, route(a, exposure), items[a]) for a in ACTION_ORDER if a in items]


def _f(findings, name):
    f = findings.get(name)
    if f is None:
        return {"fired": False, "details": {}, "txn_ids": [], "card_ids": [], "device_profiles": [], "exposure": 0.0,
                "evidence": [], "summary": ""}
    return f if isinstance(f, dict) else f.to_dict()


def sar_required(verdict, exposure, ring, undocumented):
    """3a: fraud confirmed/strongly suspected AND (exposure > $1,000 OR shared device/ring OR undocumented)."""
    if verdict != "fraud":
        return False, "3a: no confirmed or strongly suspected fraud, so no report"
    why = [w for w, ok in ((f"exposure ${exposure:,.2f} > $1,000", exposure > SAR_EXPOSURE),
                           ("activity connects to a shared device profile used by other cards (R6)", ring),
                           ("coordinated or undocumented pattern (R9)", undocumented)) if ok]
    if why:
        return True, "3a: fraud and " + "; ".join(why)
    return False, f"3a: fraud, but exposure ${exposure:,.2f} <= $1,000, no shared device or other customer, known pattern"


# ---------------------------------------------------------------- signals
def collect_signals(ctx, F, cal):
    """Independent fraud / legitimate signals + log-odds contributions. Each signal: (name, text)."""
    flagged = ctx["flagged"]
    fraud, legit, contrib = [], [], []
    raw = flagged.get("model_score")
    p_model = cal.calibrated(raw)
    pc = cal.corrected(raw)
    if p_model is None:                                   # unscored (should not happen in Nov-Dec)
        p_model = cal.base_rate
    contrib.append(("model", logit(p_model), f"case-memory model: raw {raw:.3f} -> corrected {pc:.3f} -> "
                                               f"calibrated {p_model:.3f}"))
    if pc is not None and pc >= FRAUD_MODEL_MIN_CORRECTED:
        fraud.append(("model_high", f"model probability {p_model:.2f} (corrected score {pc:.2f} >= 0.30)"))
    elif p_model >= MODEL_ELEVATED_MIN:
        fraud.append(("model_elevated", f"model probability {p_model:.2f}, {p_model / cal.base_rate:.0f}x the "
                                        f"base rate {cal.base_rate:.3f}"))

    ring, struct, test = _f(F, "ring"), _f(F, "structuring"), _f(F, "card_testing")
    pattern_hit = ring["fired"] or struct["fired"] or test["fired"]
    for name, f in (("ring", ring), ("structuring", struct), ("card_testing", test)):
        if f["fired"]:
            fraud.append((name, f["summary"]))
            contrib.append((name, DETECTOR_WEIGHTS[name], f["summary"]))
    sig = _f(F, "signature_cases")
    if sig["fired"]:
        ids = [c["case_id"] for c in sig["details"]["cases"]]
        fraud.append(("signature_history", f"same signature as confirmed cases {', '.join(ids[:5])}"))
        contrib.append(("signature_history", DETECTOR_WEIGHTS["signature_history"], f"{len(ids)} confirmed cases"))
    burst = _f(F, "burst")
    if burst["fired"]:
        fraud.append(("burst", burst["summary"]))
        contrib.append(("burst", DETECTOR_WEIGHTS["burst"], burst["summary"]))

    nd = _f(F, "new_device")
    nd_d = nd.get("details", {})
    status, proxy = nd_d.get("status", []), nd_d.get("proxy", [])
    prior_uses = nd_d.get("prior_uses_on_card", {})
    if "New" in status:
        fraud.append(("new_device", "identity record marks the device New for this account"))
    anon = any(p in ("IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN") for p in proxy)
    if anon:
        fraud.append(("anon_proxy", f"behind {', '.join(p for p in proxy if p)}"))
        contrib.append(("anon_proxy", DETECTOR_WEIGHTS["anon_proxy"], "anonymous/hidden proxy"))
    if prior_uses and any(n > 0 for n in prior_uses.values()) and "New" not in status and not anon:
        legit.append(("device_known", f"device profile used {sum(prior_uses.values())} times on this card before"))
        contrib.append(("device_known", DETECTOR_WEIGHTS["device_known"], "device used on the card before"))

    fit = _f(F, "profile_fit")
    fit_d = fit.get("details", {})
    if fit["fired"]:
        fraud.append(("profile_misfit", fit["summary"]))
        contrib.append(("profile_misfit", DETECTOR_WEIGHTS["profile_misfit"], fit["summary"]))
    elif fit_d.get("fits"):
        legit.append(("profile_fits", "product and amount band are normal for this card"))

    reg = _f(F, "region")
    verdict = reg.get("details", {}).get("verdict")
    if verdict == "clone":
        fraud.append(("region_clone", reg["summary"]))
        contrib.append(("region_clone", DETECTOR_WEIGHTS["region_clone"], reg["summary"]))
    elif verdict == "trip":
        legit.append(("region_trip", reg["summary"]))
        contrib.append(("region_trip", DETECTOR_WEIGHTS["region_trip"], reg["summary"]))
    elif verdict == "known_region":
        legit.append(("region_known", reg["summary"]))
        contrib.append(("region_known", DETECTOR_WEIGHTS["region_known"], reg["summary"]))

    # prior cleared case on the same card/customer whose reason fits the current situation
    reasons = {"in_person": ("travel",), "online": ("new phone", "confirmed the purchase")}[flagged.get("channel", "online")]
    cleared = [c for c in _f(F, "similar_cases").get("details", {}).get("cases", [])
               if c.get("outcome") == "cleared" and c.get("via") in ("same_card", "same_customer")
               and any(r in (c.get("notes") or "").lower() for r in reasons)]
    if cleared:
        legit.append(("prior_cleared", f"{cleared[0]['case_id']} cleared this {cleared[0]['via'].replace('_', ' ')} "
                                       f"before: {cleared[0]['notes'][:90]}"))
        contrib.append(("prior_cleared", DETECTOR_WEIGHTS["prior_cleared"], f"previously cleared ({cleared[0]['case_id']})"))

    rec = _f(F, "recurring")
    if rec["fired"]:
        legit.append(("recurring", rec["summary"]))
        contrib.append(("recurring", DETECTOR_WEIGHTS["recurring"], rec["summary"]))

    if p_model <= LEGIT_MODEL_MAX and not pattern_hit:    # low score counts only after the graph checks pass
        legit.append(("model_low", f"model probability {p_model:.3f}"))
    return fraud, legit, contrib, p_model, pattern_hit


def classify_pattern(ctx, F, fraud_names):
    """History: in-person fraud = out_of_region_use (region new to the card) or account_takeover (region known);
    online fraud = card_not_present_new_device (id_15 New) or card_not_present_fraud."""
    if "ring" in fraud_names or "structuring" in fraud_names:
        return "undocumented"
    if "card_testing" in fraud_names:
        return "card_testing"
    if ctx["flagged"].get("channel") == "in_person":
        reg = _f(F, "region").get("details", {})
        return "out_of_region_use" if reg.get("region_prior_n", 1) == 0 else "account_takeover"
    return "card_not_present_new_device" if "new_device" in fraud_names else "card_not_present_fraud"


def describe_pattern(F, similar_ids):
    ring, struct = _f(F, "ring"), _f(F, "structuring")
    hist = f" The same signature appears in confirmed closed cases {', '.join(similar_ids[:5])}." if similar_ids else ""
    if ring["fired"]:
        p = next((x for x in ring["details"]["profiles"] if x["profile"] in ring["device_profiles"]), {})
        return (f"Device ring: one device profile ({p.get('profile')}) was used behind an anonymous proxy by "
                f"{p.get('n_cards')} cards of {p.get('n_customers')} customers between {str(p.get('first_ts'))[:10]} and "
                f"{str(p.get('last_ts'))[:10]}, ${p.get('amount', 0):,.2f} in total, marked New every time. It fits no "
                f"single-card pattern: one actor is spending across many cardholders. Found by following the flagged "
                f"transaction's device to every card that used it, corroborated by connected components over "
                f"anonymous-proxy card-device links.{hist}")
    if struct["fired"]:
        c = next((c for c in struct["details"]["clusters"] if c["txn_ids"] == struct["txn_ids"]),
                 struct["details"]["clusters"][0])
        mins = round((np.datetime64(c["last_ts"]) - np.datetime64(c["first_ts"])) / np.timedelta64(1, "m"))
        return (f"Structuring: {len(struct['txn_ids'])} online purchases on one card within {mins} minutes, each just "
                f"under $500 ({', '.join(f'${a:,.2f}' for a in c['amounts'])}), total ${struct['exposure']:,.2f}, "
                f"splitting spend to stay below a $500 review threshold. Found by scanning the card's online purchases "
                f"between $400 and $500 within 60 minutes.{hist}")
    return ""


# ---------------------------------------------------------------- decision
def decide(ctx, findings, cal):
    """ctx: dict with case_id, trigger_type, flagged (txn attributes); findings: name -> Finding or dict."""
    F = findings
    fraud, legit, contrib, p_model, pattern_hit = collect_signals(ctx, F, cal)
    fraud_names = {n for n, _ in fraud}
    trigger = ctx["trigger_type"]
    lo = sum(c[1] for c in contrib)
    if trigger == "customer_report":
        denial = logit(CUSTOMER_REPORT_PRIOR) - logit(cal.base_rate)
        contrib.append(("customer_denial", denial, "customer denies the charge (history: 4,665/4,665 reported cases "
                                                   "confirmed; prior capped at 0.85)"))
        lo += denial
        fraud.append(("customer_denial", "customer says they did not make the purchase"))
    p0 = sigmoid(lo)

    ep = _f(F, "episode")
    ring = _f(F, "ring")
    sig = _f(F, "signature_cases")
    sig_ids = [c["case_id"] for c in sorted(sig.get("details", {}).get("cases", []), key=_signature_rank)]
    sim_ids = [c["case_id"] for c in _f(F, "similar_cases").get("details", {}).get("cases", [])]
    similar = list(dict.fromkeys(sig_ids[:6] + sim_ids[:4]))
    exposure = round(ep.get("exposure", 0.0), 2)
    rules, reqs = [], []
    initial, final = {}, {}
    what_changed = "nothing"
    n_fraud = len(fraud)
    n_legit = len(legit)

    def pack(verdict, p, status, branch, stop_reason, pattern=None):
        undocumented = pattern == "undocumented"
        affected = ep.get("txn_ids", []) if verdict != "legitimate" else []
        exp = exposure if verdict != "legitimate" else 0.0
        file, reason = sar_required(verdict, exp, ring["fired"], undocumented)
        if file and "FILE_REPORT" not in final:
            final["FILE_REPORT"] = reason
        if not file:
            final.pop("FILE_REPORT", None)
        if not reqs:                      # nothing was requested: the final recommendation is the initial one
            initial.clear()
            initial.update(final)
        ini_actions, fin_actions = make_actions(initial, exp), make_actions(final, exp)
        used = sorted({r for a in ini_actions + fin_actions for r in _rules_in(a.reason)} | set(rules))
        pat = pattern if verdict != "legitimate" else "none"
        return Decision(
            case_id=ctx["case_id"], verdict=verdict, fraud_probability=round(bounded(p), 3),
            probability_before_evidence=round(bounded(p0), 3), pattern=pat,
            pattern_description=describe_pattern(F, sig_ids) if pat == "undocumented" else "",
            status=status, branch=branch, affected_txn_ids=affected,
            first_suspicious_txn_id=(ep.get("details", {}).get("first_suspicious_txn_id", "") if affected else ""),
            exposure_usd=exp, connected_card_ids=ep.get("card_ids", []) if verdict != "legitimate" else [],
            connected_device_profiles=ring["device_profiles"] if ring["fired"] and verdict != "legitimate" else [],
            similar_prior_cases=similar, initial=ini_actions, final=fin_actions, what_changed=what_changed,
            evidence_requests=reqs, sar_file=file, sar_reason=reason, stop_reason=stop_reason, rules=used,
            explanation=bank_alert_note(ctx, cal, verdict, p_model, fraud, simulated=bool(reqs)),
            fraud_signals=fraud, legit_signals=legit, contributions=[(n, round(d, 2), t) for n, d, t in contrib])

    # ------------------------------------------------ 1. documented or undocumented PATTERN detected
    if pattern_hit:
        pattern = classify_pattern(ctx, F, fraud_names)
        items = {"CREATE_CASE": "3a: fraud probability above 0.30; case written to the graph"}
        if ring["fired"]:
            items["MONITOR_CONNECTED_CARDS"] = (f"R6: device profile shared by {len(ring['card_ids']) + 1} cards; monitor "
                                                f"the other {len(ring['card_ids'])}")
            items["ESCALATE_TO_ANALYST"] = "R9: coordinated abuse across customers that fits no known pattern"
            rules += ["R6", "R9"]
        if pattern == "undocumented" and not ring["fired"]:
            items["ESCALATE_TO_ANALYST"] = "R9: repeated abuse that fits no documented pattern"
            rules.append("R9")
        if pattern == "card_testing":
            test = _f(F, "card_testing")
            items["DECLINE_TRANSACTION"] = "R5: card-testing sequence, decline pending authorizations"
            items["STEP_UP_AUTH"] = "R5: require a one-time passcode before further activity"
            if test.get("details", {}).get("purchase_over_100_cleared"):
                items["BLOCK_CARD"] = "R5: a purchase over $100 already cleared after the testing sequence"
            rules.append("R5")
        # Bank precedent: every confirmed-fraud closed case blocked the card (4,665/4,665), including the four
        # device-ring cases CC-2649/2971/2985/3035 (CREATE_CASE|BLOCK_CARD|FILE_REPORT) where the cardholder was
        # one victim among many. A confirmed pattern therefore blocks this card too.
        items["BLOCK_CARD"] = ((f"R2: customer denies; " if trigger == "customer_report" else
                                f"R6/R9 and bank precedent (CC-2649 and every confirmed-fraud case blocked the card): ")
                               + f"exposure ${exposure:,.2f} {'<=' if exposure <= BLOCK_L1_MAX else '>'} $2,500")
        if trigger == "customer_report":
            rules.append("R2")
        initial.update(items)
        final.update(items)
        p = sigmoid(lo)
        found = ", ".join(n for n in ("ring", "structuring", "card_testing") if n in fraud_names)
        stop = (f"Stopped: {found} found in the graph with {n_fraud - 1} further independent signal(s); probability "
                f"{bounded(p):.2f} " + ("is at or above 0.85 (section 6)." if p >= STOP_HIGH else
                               "and a customer or step-up reply would not change the pattern-driven actions (section 6)."))
        if p >= STOP_HIGH:
            rules.append("§6")
        return pack("fraud", p, "escalated" if "ESCALATE_TO_ANALYST" in final else "closed_fraud", "pattern", stop,
                    pattern)

    # ------------------------------------------------ 2. CUSTOMER DENIAL: branches A / B / C (docs/DESIGN.md design)
    if trigger == "customer_report":
        recurring = _f(F, "recurring")["fired"]
        a_signals = [n for n in fraud_names if n != "customer_denial"]
        if recurring and a_signals:                                      # A and B conflict
            initial.update({"CREATE_CASE": "3a: customer disputes a charge",
                            "VERIFY_WITH_CUSTOMER": "R7: charge matches the card's recurring pattern; confirm",
                            "WARN_CUSTOMER": "R7: recurring-charge reminder",
                            "ESCALATE_TO_ANALYST": "R8: evidence conflicts (recurring pattern vs fraud signals)"})
            rules += ["R7", "R8"]
            return _no_reply(ctx, initial, final, reqs, pack, p0, exposure, "A+B conflict", rules)
        if recurring:                                                    # branch B
            initial.update({"CREATE_CASE": "3a: customer disputes a charge",
                            "VERIFY_WITH_CUSTOMER": "R7: charge matches the card's own recurring pattern",
                            "WARN_CUSTOMER": "R7: send a recurring-charge reminder; do not block"})
            reqs.append({"type": "customer_validation", "asked_after_step": ASKED_AFTER_STEP,
                         "assumed_response": "Shown the earlier identical charges, the customer recognises the "
                                             "recurring charge (rule: branch B, regular monthly pattern)."})
            final.update({"CREATE_CASE": "3a: case closed as legitimate", "WARN_CUSTOMER": "R7: recurring-charge reminder",
                          "CLOSE_NO_FRAUD": "R3: customer recognises the charge"})
            rules += ["R7", "R3"]
            p = sigmoid(logit(p0) - CONFIRM_DELTA)
            what_changed = (f"The customer recognised the recurring charge; probability {bounded(p0):.2f} -> "
                            f"{bounded(p):.2f}, closed (R3).")
            return _pack_with(pack, what_changed, "legitimate", p, "closed_legitimate", "B: recurring (R7)",
                              "A verification response settled the question (section 6): the customer recognised it.")
        if a_signals and p0 >= R1_BLOCK_MIN_PROB:                        # branch A
            initial.update({"BLOCK_CARD": f"R2: customer denies, corroborated by {', '.join(sorted(a_signals))}; "
                                          f"exposure ${exposure:,.2f} {'<=' if exposure <= BLOCK_L1_MAX else '>'} $2,500",
                            "CREATE_CASE": "R2: open the fraud case and write it to the graph"})
            final.update(initial)
            rules.append("R2")
            pattern = classify_pattern(ctx, F, fraud_names)
            return pack("fraud", p0, "closed_fraud", "A: denial corroborated", (
                f"Stopped: the customer's denial is corroborated by independent graph/model evidence "
                f"({', '.join(sorted(a_signals))}); probability {p0:.2f}. Further steps would not change the R2 actions."),
                pattern)
        if not a_signals and n_legit >= 2:                               # branch C
            lo_c, hi_c = BRANCH_C_RANGE
            pc = p0 = min(max(p0, lo_c), hi_c)          # docs/DESIGN.md branch C range, before and after
            initial.update({"VERIFY_WITH_CUSTOMER": "R1: the denial is the only fraud signal and probability "
                                                    f"{pc:.2f} < 0.70; verify with merchant, date and device details",
                            "CREATE_CASE": "3a: customer disputes a charge",
                            "MONITOR_CARD": "R1: raise monitoring while verification is pending",
                            "ESCALATE_TO_ANALYST": f"R8: evidence conflicts ({len(legit)} legitimate signals vs the denial)"})
            rules += ["R1", "R8"]
            strong = n_legit >= STRONG_LEGIT_MIN and any(n == "device_known" for n, _ in legit)
            if strong:
                reqs.append({"type": "customer_validation", "asked_after_step": ASKED_AFTER_STEP,
                             "assumed_response": "Shown the merchant, date and the device (used on this card before), "
                                                 "the customer recognises the purchase (household member or forgotten "
                                                 f"purchase). Rule: branch C with {n_legit} legitimate signals "
                                                 "including the exact device."})
                final.update({"CREATE_CASE": "3a: case closed as legitimate",
                              "CLOSE_NO_FRAUD": "R3: customer recognises the purchase after verification"})
                rules.append("R3")
                p = sigmoid(logit(pc) - CONFIRM_DELTA)
                what_changed = (f"The customer recognised the purchase; probability {bounded(pc):.2f} -> "
                            f"{bounded(p):.2f}, closed (R3).")
                return _pack_with(pack, what_changed, "legitimate", p, "closed_legitimate", "C: denial contradicted",
                                  "A verification response settled the question (section 6).")
            return _no_reply(ctx, initial, final, reqs, pack, pc, exposure, "C: denial contradicted", rules,
                             note=f"branch C with {n_legit} legitimate signals but no prior use of the exact device")
        # denial with weak or no corroboration and too little legitimate evidence
        initial.update({"VERIFY_WITH_CUSTOMER": f"R1: probability {p0:.2f} < 0.70 on weak evidence; verify before blocking",
                        "CREATE_CASE": "3a: customer disputes a charge",
                        "ESCALATE_TO_ANALYST": "R8: verdict uncertain; evidence conflicts"})
        rules += ["R1", "R8"]
        return _no_reply(ctx, initial, final, reqs, pack, p0, exposure, "denial, weak evidence", rules)

    # ------------------------------------------------ 3. RISK SCORE / ANALYST trigger, no pattern
    # A bank-score alert (>= 0.7) is always verified before any block: in history every one of the 900 such alerts
    # was verified with the customer and cleared, so graph/model evidence alone never skips the customer here.
    bank = ctx["flagged"].get("risk_score")
    bank_alert = trigger == "risk_score" and bank is not None and bank >= BANK_ALERT_MIN
    if p0 >= STOP_HIGH and n_fraud >= 2 and not bank_alert:
        initial.update({"BLOCK_CARD": f"R1 satisfied: {n_fraud} independent signals and probability {p0:.2f} >= 0.70",
                        "CREATE_CASE": "3a: fraud probability above 0.30"})
        final.update(initial)
        return pack("fraud", p0, "closed_fraud", "risk: strong fraud", (
            f"Stopped: probability {bounded(p0):.2f} >= 0.85 with {n_fraud} independent pieces of evidence "
            f"(section 6)."),
            classify_pattern(ctx, F, fraud_names))
    if p0 <= STOP_LOW and n_legit >= 2 and not fraud:
        initial.update({"CLOSE_NO_FRAUD": f"Section 6: probability {p0:.2f} <= 0.15 with {n_legit} independent "
                                          f"legitimate signals ({', '.join(n for n, _ in legit)})"})
        final.update(initial)
        return pack("legitimate", p0, "closed_legitimate", "risk: strong legitimate", (
            f"Stopped: probability {bounded(p0):.2f} <= 0.15 supported by {n_legit} independent pieces of evidence "
            f"(section 6); contacting the customer would not change the decision."))
    # middle: R1 verification, simulated reply chosen by rule from the pre-reply probability
    initial.update({"VERIFY_WITH_CUSTOMER": f"R1: probability {p0:.2f} < 0.70 on "
                                            f"{'a single signal' if n_fraud <= 1 else 'weak signals'}; verify before any block",
                    "CREATE_CASE": "3a: evidence requested" + (" and probability >= 0.30" if p0 >= CASE_MIN_PROB else "")})
    rules.append("R1")
    if p0 >= DENY_ASSUME_MIN:
        reqs.append({"type": "customer_validation", "asked_after_step": ASKED_AFTER_STEP,
                     "assumed_response": f"The customer says they did not make the purchase and still has the card "
                                         f"(rule: pre-reply probability {p0:.2f} >= {DENY_ASSUME_MIN})."})
        p = min(sigmoid(logit(p0) + REPLY_DENY_DELTA), SIMULATED_DENIAL_CAP)
        final.update({"BLOCK_CARD": f"R2: customer denied; exposure ${exposure:,.2f} "
                                    f"{'<=' if exposure <= BLOCK_L1_MAX else '>'} $2,500",
                      "CREATE_CASE": "R2: fraud case written to the graph"})
        rules.append("R2")
        what_changed = (f"The customer denied the purchase; probability {bounded(p0):.2f} -> {bounded(p):.2f}, "
                        f"so block and case (R2).")
        return _pack_with(pack, what_changed, "fraud", p, "closed_fraud", "risk: verified -> denied",
                          "A verification response settled the question (section 6): the customer denied it.",
                          classify_pattern(ctx, F, fraud_names))
    if p0 <= CONFIRM_ASSUME_MAX:
        reason = _confirm_reason(ctx, F, fraud_names)
        reqs.append({"type": "customer_validation", "asked_after_step": ASKED_AFTER_STEP,
                     "assumed_response": f"{reason} (rule: pre-reply probability {p0:.2f} <= {CONFIRM_ASSUME_MAX})."})
        p = sigmoid(logit(p0) - CONFIRM_DELTA)
        final.update({"CREATE_CASE": "3a: case closed as legitimate",
                      "CLOSE_NO_FRAUD": "R3: customer confirms the transaction"})
        rules.append("R3")
        what_changed = (f"The customer confirmed the purchase; probability {bounded(p0):.2f} -> {bounded(p):.2f}, "
                        f"closed as legitimate (R3).")
        return _pack_with(pack, what_changed, "legitimate", p, "closed_legitimate", "risk: verified -> confirmed",
                          "A verification response settled the question (section 6): the customer confirmed it.")
    return _no_reply(ctx, initial, final, reqs, pack, p0, exposure, "risk: verified -> no reply", rules)


BANK_ALERT_MIN = 0.70                 # README: "Above 0.7, most flagged transactions turn out to be legitimate"


def bank_alert_note(ctx, cal, verdict, p_model, fraud, simulated=True):
    """A bank-score alert called fraud must say why that goes against the bank's history."""
    bank = ctx["flagged"].get("risk_score")
    if ctx["trigger_type"] != "risk_score" or verdict != "fraud" or bank is None or bank < BANK_ALERT_MIN:
        return []
    sub_ = getattr(cal, "bank_subgroup", None) or {}
    band = next((b for b in sub_.get("bins", []) if b["lo"] <= p_model < b["hi"]), None)
    check = (f" Within the {sub_['n']:,} Jul-Oct transactions the bank scored >= 0.7, {sub_['fraud_rate']:.1%} were in "
             f"fact fraud, and the model's calibration holds there: in its {band['lo']:.1f}-{band['hi']:.1f} band it "
             f"predicted {band['predicted']:.0%} and {band['observed']:.0%} were fraud." if band else "")
    others = [t for n, t in fraud if n not in ("model_high", "model_elevated")]
    return [f"History: all 900 closed cases that began as a bank-score alert (scores 0.81-0.9x) were cleared as false "
            f"alarms (716 travel, 158 new phone, 26 confirmed purchases), and the README warns most alerts above 0.7 "
            f"are legitimate. Here the bank scored {bank:.2f}. The case-memory model outweighs that history because it "
            f"was trained with those 900 cleared alerts as negatives and with the bank score as a feature, so it "
            f"already discounts the bank's false alarms, and it still gives this transaction a calibrated "
            f"{p_model:.2f}.{check}"
            + (f" Further evidence: {'; '.join(others)}." if others else "")
            + (" The fraud verdict rests on the (simulated) customer denial under R2, not on the bank score; because "
               f"that reply is our own assumption, the reported probability is capped at {SIMULATED_DENIAL_CAP:.2f}."
               if simulated else " The fraud verdict rests on the graph and model evidence above, not on the bank score.")]


def _pack_with(pack, what_changed, verdict, p, status, branch, stop, pattern=None):
    d = pack(verdict, p, status, branch, stop, pattern)
    d.what_changed = what_changed
    return d


def _no_reply(ctx, initial, final, reqs, pack, p, exposure, branch, rules, note=""):
    """R4: no reply within 24 h -> monitor, decline pending authorizations, escalate if exposure > $500 (or R8)."""
    reqs.append({"type": "customer_validation", "asked_after_step": ASKED_AFTER_STEP,
                 "assumed_response": "No reply within 24 hours (rule: the evidence is between the deny and confirm "
                                     f"thresholds{'; ' + note if note else ''})."})
    if ctx["trigger_type"] == "risk_score":     # a real-time alert: the authorization may still be pending
        final["DECLINE_TRANSACTION"] = "R4: no reply within 24 h; decline pending authorizations"
    final.update({"MONITOR_CARD": "R4: raise monitoring for 72 hours" + (
                      "; the disputed charge has already cleared, so there is no pending authorization to decline"
                      if ctx["trigger_type"] == "customer_report" else ""),
                  "CREATE_CASE": "3a: case stays open with the evidence attached"})
    if exposure > R4_ESCALATE_EXPOSURE or "ESCALATE_TO_ANALYST" in initial:
        final["ESCALATE_TO_ANALYST"] = (f"R4/R8: verdict uncertain" +
                                        (f" and exposure ${exposure:,.2f} > $500" if exposure > R8_EXPOSURE else
                                         "; evidence conflicts"))
    rules += ["R4"] + (["R8"] if "ESCALATE_TO_ANALYST" in final else [])
    what = ("No reply within 24 h: " + ("pending authorizations declined and " if "DECLINE_TRANSACTION" in final
                                          else "") + "the card monitored (R4)"
            + ("; handed to an analyst (R8)." if "ESCALATE_TO_ANALYST" in final else "."))
    return _pack_with(pack, what, "uncertain", p, "escalated" if "ESCALATE_TO_ANALYST" in final else "open", branch,
                      "Further steps are unlikely to change the decision before the customer or an analyst responds; "
                      "the case stays open under R4" + (" and is escalated (R8)." if "ESCALATE_TO_ANALYST" in final else "."),
                      "none")


def device_word(F):
    """Device type the case shows: identity DeviceType (mobile/desktop), 'tablet' for iPads. Falls back to the
    profile's OS when DeviceType is missing. Vesta's 'desktop' covers laptops, so it is not narrowed further."""
    d = _f(F, "new_device").get("details", {})
    kinds = [k.lower() for k in d.get("device_type", []) if k]
    profile = " ".join(_f(F, "new_device").get("device_profiles", [])).lower()
    if "ipad" in profile:
        return "tablet"
    if kinds:
        return "phone" if "mobile" in kinds else "desktop computer"
    if any(k in profile for k in ("ios", "android", "build/", "iphone")):
        return "phone"
    if any(k in profile for k in ("windows", "mac os", "macos", "linux", "trident", "rv:")):
        return "desktop computer"
    return "device"


def _confirm_reason(ctx, F, fraud_names):
    """Wording of the simulated confirmation, consistent with the evidence (history: travel / new phone / purchase):
    travel only for a card-present purchase in a region NEW to the card; a new device only when the identity record
    marks it New, named by its actual type; otherwise the customer simply recognises the purchase."""
    region = _f(F, "region").get("details", {})
    if ctx["flagged"].get("channel") == "in_person" and region.get("region_prior_n", 1) == 0:
        return "The customer recognises the purchase and says they were travelling in that billing region"
    if "new_device" in fraud_names:
        return f"The customer recognises the purchase, made from a new {device_word(F)}"
    return "The customer recognises the purchase"


def _signature_rank(c):
    """Most-explained first; among equals, cases the analysts recorded as undocumented (the same new pattern)."""
    return (-c.get("coverage", 1.0), c.get("pattern") != "undocumented", c.get("opened_at", ""))


def _rules_in(text):
    """Rule labels cited in a reason: R1-R10, 3a (case vs report), §6 (stopping)."""
    import re
    out = re.findall(r"\bR\d+\b", text)
    if re.search(r"\b3a\b", text):
        out.append("3a")
    if re.search(r"[Ss]ection 6", text):
        out.append("§6")
    return out
