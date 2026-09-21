"""Unit tests for agent/policy.py (deterministic Fraud Policy engine). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import policy as P


class StubCal:
    """Identity calibration after the prior correction, so scenarios control their probabilities exactly."""
    base_rate, r = 0.034, 0.2

    def corrected(self, raw):
        return None if raw is None or raw < 0 else (self.r * raw / (1 - raw + self.r * raw) if raw < 1 else 1.0)

    def calibrated(self, raw):
        return self.corrected(raw)


CAL = StubCal()


def F(fired=False, summary="", **kw):
    d = {"fired": fired, "summary": summary, "txn_ids": [], "card_ids": [], "device_profiles": [], "exposure": 0.0,
         "evidence": [], "details": {}}
    d.update(kw)
    return d


def ctx(trigger="risk_score", raw=0.5, channel="online", case_id="T-1", bank=0.75):
    return {"case_id": case_id, "trigger_type": trigger,
            "flagged": {"model_score": raw, "channel": channel, "amount": 100.0, "product_cd": "C", "addr1": "299.0",
                        "risk_score": bank}}


def episode(ids=("1",), exposure=100.0, cards=()):
    return F(len(ids) > 1, txn_ids=list(ids), exposure=exposure, card_ids=list(cards),
             details={"first_suspicious_txn_id": ids[0]})


def acts(actions):
    return [a.action for a in actions]


def all_scenarios():
    """(name, ctx, findings) covering every branch; used by the invariant tests."""
    ring = F(True, "ring: 20 cards", card_ids=[f"C{i:05d}-K1" for i in range(19)], device_profiles=["SM-G935F | x"],
             details={"profiles": [{"profile": "SM-G935F | x", "n_cards": 20, "n_customers": 20, "amount": 3778.14,
                                    "first_ts": "2016-11-14", "last_ts": "2016-11-22"}]})
    struct = F(True, "structuring", txn_ids=["a", "b", "c", "d"], exposure=1906.07,
               details={"clusters": [{"txn_ids": ["a", "b", "c", "d"], "first_ts": "2016-11-21 20:00:00",
                                      "last_ts": "2016-11-21 20:30:00", "amounts": [478.95, 456.96, 488.04, 482.12]}]})
    testing = F(True, "card testing", details={"purchase_over_100_cleared": True})
    known_dev = F(True, "known device", details={"status": ["Found"], "proxy": [""], "prior_uses_on_card": {"d": 4}})
    fits = F(False, "fits", details={"fits": True})
    return [
        ("ring", ctx("analyst_request", 0.3), {"ring": ring, "episode": episode(("x", "y"), 150.0, ring["card_ids"])}),
        ("structuring", ctx("customer_report", 0.13), {"structuring": struct, "episode": episode(("a", "b", "c", "d"), 1906.07)}),
        ("card_testing", ctx("risk_score", 0.4), {"card_testing": testing, "episode": episode(("t1", "t2", "t3", "t4"), 260.0)}),
        ("branch_A", ctx("customer_report", 0.97), {"episode": episode()}),
        ("branch_B", ctx("customer_report", 0.02), {"recurring": F(True, "monthly"), "episode": episode()}),
        ("branch_C_strong", ctx("customer_report", 0.01), {"new_device": known_dev, "profile_fit": fits, "episode": episode()}),
        ("stop_low", ctx("risk_score", 0.005, "in_person"),
         {"region": F(False, "known", details={"verdict": "known_region"}), "profile_fit": fits, "episode": episode()}),
        ("risk_deny", ctx("risk_score", 0.9), {"episode": episode()}),
        ("risk_confirm", ctx("risk_score", 0.4), {"episode": episode()}),
        ("risk_no_reply", ctx("risk_score", 0.8), {"episode": episode(exposure=600.0)}),
        ("denial_weak", ctx("customer_report", 0.01),
         {"new_device": F(True, "new device", details={"status": ["New"], "proxy": [""], "prior_uses_on_card": {}}),
          "episode": episode()}),
        ("denial_model_elevated", ctx("customer_report", 0.45, "in_person"),
         {"region": F(False, "known", details={"verdict": "known_region", "region_prior_n": 12}), "episode": episode()}),
    ]


def decide(name):
    s = {n: (c, f) for n, c, f in all_scenarios()}[name]
    return P.decide(s[0], s[1], CAL)


# ---------------------------------------------------------------- routes and SAR rule
def test_routes():
    assert P.route("BLOCK_CARD", 2500.0) == "L1"
    assert P.route("BLOCK_CARD", 2500.01) == "L2"
    assert P.route("DECLINE_TRANSACTION", 10) == "L1"
    assert P.route("FILE_REPORT", 10) == "L2"
    assert P.route("BLOCK_ALL_CARDS", 10) == "L2"
    for a in ("CREATE_CASE", "VERIFY_WITH_CUSTOMER", "MONITOR_CONNECTED_CARDS", "ESCALATE_TO_ANALYST", "CLOSE_NO_FRAUD"):
        assert P.route(a, 10_000) == "auto"


@pytest.mark.parametrize("verdict,exp,ring,undoc,want", [
    ("legitimate", 5000, True, True, False), ("uncertain", 5000, True, True, False),
    ("fraud", 999.99, False, False, False), ("fraud", 1000.0, False, False, False), ("fraud", 1000.01, False, False, True),
    ("fraud", 50, True, False, True), ("fraud", 50, False, True, True)])
def test_sar_rule(verdict, exp, ring, undoc, want):
    assert P.sar_required(verdict, exp, ring, undoc)[0] is want


# ---------------------------------------------------------------- rules
def test_R1_no_block_on_weak_single_signal():
    d = decide("risk_confirm")
    assert "BLOCK_CARD" not in acts(d.initial) and "VERIFY_WITH_CUSTOMER" in acts(d.initial)
    assert d.probability_before_evidence < P.R1_BLOCK_MIN_PROB


def test_R6_R9_ring_without_denial():
    d = decide("ring")
    assert d.verdict == "fraud" and d.pattern == "undocumented" and d.pattern_description
    assert {"CREATE_CASE", "FILE_REPORT", "MONITOR_CONNECTED_CARDS", "ESCALATE_TO_ANALYST"} <= set(acts(d.final))
    # CC-2649 precedent: the ring cases blocked the victim's card too (CREATE_CASE|BLOCK_CARD|FILE_REPORT)
    assert "BLOCK_CARD" in acts(d.final) and {a.route for a in d.final if a.action == "BLOCK_CARD"} == {"L1"}
    assert d.sar_file and len(d.connected_card_ids) == 19 and d.connected_device_profiles == ["SM-G935F | x"]
    assert acts(d.initial) == acts(d.final) and d.evidence_requests == [] and d.what_changed == "nothing"


def test_R9_R2_structuring_with_denial():
    d = decide("structuring")
    assert d.verdict == "fraud" and d.pattern == "undocumented" and d.exposure_usd == 1906.07
    route = {a.action: a.route for a in d.final}
    assert route["BLOCK_CARD"] == "L1" and route["FILE_REPORT"] == "L2" and "ESCALATE_TO_ANALYST" in route
    assert "Structuring" in d.pattern_description and d.sar_file


def test_R5_card_testing_blocks_after_cleared_purchase():
    d = decide("card_testing")
    assert d.pattern == "card_testing"
    assert {"DECLINE_TRANSACTION", "STEP_UP_AUTH", "BLOCK_CARD"} <= set(acts(d.final))


def test_branch_A_denial_corroborated():
    d = decide("branch_A")
    assert d.verdict == "fraud" and d.branch.startswith("A")
    assert acts(d.final)[:2] == ["BLOCK_CARD", "CREATE_CASE"]


def test_branch_B_R7_never_blocks():
    d = decide("branch_B")
    for a in d.initial + d.final:
        assert a.action not in ("BLOCK_CARD", "BLOCK_ALL_CARDS", "DECLINE_TRANSACTION")
    assert {"CREATE_CASE", "VERIFY_WITH_CUSTOMER", "WARN_CUSTOMER"} <= set(acts(d.initial))
    assert d.verdict == "legitimate" and "CLOSE_NO_FRAUD" in acts(d.final)


def test_branch_C_verifies_then_closes():
    d = decide("branch_C_strong")
    assert "BLOCK_CARD" not in acts(d.initial) + acts(d.final)
    lo, hi = P.BRANCH_C_RANGE
    assert {"VERIFY_WITH_CUSTOMER", "CREATE_CASE", "MONITOR_CARD", "ESCALATE_TO_ANALYST"} <= set(acts(d.initial))
    assert d.verdict == "legitimate" and d.fraud_probability < lo
    assert any("recognises" in r["assumed_response"] for r in d.evidence_requests)


def test_denial_with_weak_evidence_is_uncertain_and_not_blocked():
    d = decide("denial_weak")          # denial + new device, but model probability tiny: p0 < 0.70
    assert d.verdict == "uncertain" and d.probability_before_evidence < P.R1_BLOCK_MIN_PROB
    assert "BLOCK_CARD" not in acts(d.initial) + acts(d.final)
    assert "MONITOR_CARD" in acts(d.final)                                   # R4 after no reply ...
    assert "DECLINE_TRANSACTION" not in acts(d.initial) + acts(d.final)       # ... but the disputed charge already cleared


def test_denial_corroborated_by_elevated_model_is_branch_A():
    d = decide("denial_model_elevated")   # in-person, known region, model ~0.14 (>= 0.10): account takeover
    assert d.branch.startswith("A") and d.verdict == "fraud" and d.pattern == "account_takeover"
    assert any(n == "model_elevated" for n, _ in d.fraud_signals)


def test_stop_rule_low_closes_without_contact():
    d = decide("stop_low")
    assert d.verdict == "legitimate" and acts(d.final) == ["CLOSE_NO_FRAUD"] and d.evidence_requests == []
    assert d.fraud_probability <= P.STOP_LOW and "§6" in d.rules


def test_simulated_responses_by_threshold():
    deny, confirm, none = decide("risk_deny"), decide("risk_confirm"), decide("risk_no_reply")
    assert deny.probability_before_evidence >= P.DENY_ASSUME_MIN and deny.verdict == "fraud"
    assert "BLOCK_CARD" in acts(deny.final) and "BLOCK_CARD" not in acts(deny.initial)
    assert confirm.probability_before_evidence <= P.CONFIRM_ASSUME_MAX and confirm.verdict == "legitimate"
    assert none.verdict == "uncertain" and {"DECLINE_TRANSACTION", "MONITOR_CARD"} <= set(acts(none.final))
    assert "ESCALATE_TO_ANALYST" in acts(none.final)          # R4: exposure $600 > $500


# ---------------------------------------------------------------- invariants over every scenario
@pytest.mark.parametrize("name", [s[0] for s in all_scenarios()])
def test_invariants(name):
    d = decide(name)
    order = P.ACTION_ORDER
    for lst in (d.initial, d.final):
        assert lst, "initial and final must never be empty"
        assert [order.index(a) for a in acts(lst)] == sorted(order.index(a) for a in acts(lst))
        for a in lst:
            assert a.route == P.route(a.action, d.exposure_usd)
            assert a.reason and (P._rules_in(a.reason) or "3a" in a.reason or "Section 6" in a.reason), a.reason
            assert a.action != "BLOCK_ALL_CARDS"                # R10: never without two confirmed cards
    assert ("FILE_REPORT" in acts(d.final)) == d.sar_file
    assert d.verdict in ("fraud", "legitimate", "uncertain") and 0 <= d.fraud_probability <= 1
    if d.verdict == "legitimate":
        assert d.affected_txn_ids == [] and d.exposure_usd == 0 and not d.sar_file and d.pattern == "none"
    if d.evidence_requests:
        assert d.what_changed != "nothing"
        for r in d.evidence_requests:
            assert r["type"] in ("customer_validation", "step_up_auth", "analyst_info") and r["assumed_response"]
    else:
        assert acts(d.initial) == acts(d.final)
    if "VERIFY_WITH_CUSTOMER" in acts(d.initial) or d.fraud_probability >= P.CASE_MIN_PROB:
        assert "CREATE_CASE" in acts(d.initial) + acts(d.final)   # 3a
    assert d.stop_reason


def test_deterministic():
    for name, c, f in all_scenarios():
        assert P.decide(c, f, CAL).to_dict() == P.decide(c, f, CAL).to_dict()


# ---------------------------------------------------------------- bounds, reply wording, bank-alert explanation
@pytest.mark.parametrize("name", [s[0] for s in all_scenarios()])
def test_probabilities_bounded(name):
    d = decide(name)
    for p in (d.fraud_probability, d.probability_before_evidence):
        assert P.PROB_FLOOR <= p <= P.PROB_CEIL


def test_simulated_denial_is_bounded_evidence():
    d = decide("risk_deny")
    gain = P.logit(d.fraud_probability) - P.logit(d.probability_before_evidence)
    assert gain <= P.REPLY_DENY_DELTA + 1e-6 and d.fraud_probability < P.PROB_CEIL + 1e-9


def _confirm(channel="online", region=None, device=None):
    f = {"episode": episode()}
    if region is not None:
        f["region"] = F(False, "r", details={"verdict": "known_region" if region else "new_region_single",
                                             "region_prior_n": region})
    if device is not None:
        f["new_device"] = F(True, "new", device_profiles=[device[0]],
                            details={"status": ["New"], "proxy": [""], "prior_uses_on_card": {}, "device_type": [device[1]]})
    d = P.decide(ctx("risk_score", 0.4, channel), f, CAL)
    return d.evidence_requests[0]["assumed_response"]


def test_confirm_reply_mentions_travel_only_for_new_region():
    assert "travelling" in _confirm("in_person", region=0)
    assert "travelling" not in _confirm("in_person", region=21)
    assert _confirm("in_person", region=21).startswith("The customer recognises the purchase (")


def test_confirm_reply_names_the_actual_device_type():
    assert "new phone" in _confirm(device=("SAMSUNG SM-G892A Build/NRD90M | Android 7.0 | x | y", "mobile"))
    assert "new desktop computer" in _confirm(device=("Windows | Windows 10 | chrome 63.0 | 1920x1080", "desktop"))
    assert "new tablet" in _confirm(device=("iPad | iOS 11.2 | safari | 2048x1536", "mobile"))
    assert "new" not in _confirm().replace("recognises", "")


def test_bank_alert_fraud_explains_history():
    d = decide("risk_deny")                      # bank 0.75, called fraud after a simulated denial
    assert d.verdict == "fraud" and d.explanation and "900" in d.explanation[0] and "R2" in d.explanation[0]
    low_bank = P.decide(ctx("risk_score", 0.9, bank=0.52), {"episode": episode()}, CAL)
    assert low_bank.explanation == []
    assert decide("risk_confirm").explanation == []            # not called fraud


def test_simulated_denial_on_bank_alert_is_capped():
    for raw in (0.9, 0.97, 0.999):            # however strong the pre-reply evidence
        d = P.decide(ctx("risk_score", raw), {"episode": episode()}, CAL)
        if d.branch == "risk: verified -> denied":
            assert d.verdict == "fraud" and d.fraud_probability <= P.SIMULATED_DENIAL_CAP
            assert f"capped at {P.SIMULATED_DENIAL_CAP:.2f}" in d.explanation[0]
    real = decide("branch_A")                 # a REAL denial (customer report) is not capped
    assert real.fraud_probability > P.SIMULATED_DENIAL_CAP


def test_bank_alert_is_verified_even_with_strong_evidence():
    strong = {"episode": episode(), "profile_fit": F(True, "outside card history (amount_band)",
                                                     details={"misfit": ["amount_band"], "fits": False})}
    d = P.decide(ctx("risk_score", 0.97, bank=0.79), strong, CAL)          # p0 >= 0.85 with 2 fraud signals
    assert "VERIFY_WITH_CUSTOMER" in acts(d.initial) and "BLOCK_CARD" not in acts(d.initial)
    assert d.verdict == "fraud" and d.fraud_probability <= P.SIMULATED_DENIAL_CAP
    not_alert = P.decide(ctx("risk_score", 0.97, bank=0.52), strong, CAL)  # below 0.7: stop rule may act directly
    assert "BLOCK_CARD" in acts(not_alert.initial) and not not_alert.explanation
