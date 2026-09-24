"""
agent/detectors.py - fraud-pattern detectors on top of agent/tools.py.

Each detector returns a Finding (fired or not, with the transactions, cards, devices and evidence it rests on).
Detectors only describe what the graph shows; verdicts and actions are decided later by agent/policy.py.
All queries are cut off at the case's opened_at.

Detectors: ring (R6/R9, + WCC device cluster), structuring (undocumented pattern 4b), card_testing (R5),
burst (CNP burst), profile_fit, new_device, recurring (R7), region (trip vs clone), similar_cases (case memory by
card/customer/device), signature_cases (case memory by pattern signature), episode (card-level).
"""
import csv, json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from agent.tools import GraphTools, parse_ts, shift, ROOT

ANON_PROXIES = {"IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN"}

# Parameters. Where a number comes from the closed cases or the policy, it says so.
RING_WINDOW_DAYS = 14          # analyst: "several cards this month"; ring waves last ~1-2 weeks (CC-2649.. Aug)
RING_BASELINE_DAYS = 30
RING_MIN_CARDS = 5             # R6 "several cards"
RING_MIN_ANON_SHARE = 0.5      # ring uses sit behind anonymous/hidden proxies; generic profiles rarely do
SPECIFIC_PROFILE_MAX_CARDS = 30  # a profile shared by more cards in the window is generic (iOS/Windows builds)
STRUCT_LO, STRUCT_HI, STRUCT_WINDOW_MIN, STRUCT_MIN_N = 400.0, 500.0, 60, 3   # history: ~4 buys just under $500
TEST_SMALL, TEST_WINDOW_MIN, TEST_MIN_N, TEST_FOLLOW_H = 5.0, 60, 3, 24      # R5
LOOKBACK_DAYS = 7              # structuring / card-testing search window before the cutoff
NEAR_FLAG_H = 48               # a pattern must be within 48 h of the flagged txn to belong to this alert
EPISODE_HOURS = 48             # README: CNP bursts of 2-4 within 48 h; closed-case CNP span median 1.5 h
EPISODE_MIN_PROB = 0.30        # prior-corrected score threshold (same as docs/DESIGN.md branch A)
REGION_NEAR_H, TRIP_DAYS = 2.0, 3
AGGREGATE_CARD_REGIONS = 10    # a "card" billed in more regions than this is an issuer-group aggregate
FIT_MIN_SHARE = 0.05           # a product / amount band in < 5% of the card's history is outside its pattern
SIGNATURE_MIN_COVERAGE = 0.5   # a closed case matches a signature only if the signature explains >= half its txns


@dataclass
class Finding:
    detector: str
    fired: bool
    summary: str
    txn_ids: list = field(default_factory=list)
    card_ids: list = field(default_factory=list)
    device_profiles: list = field(default_factory=list)
    exposure: float = 0.0
    evidence: list = field(default_factory=list)     # {claim, source, ref, entity_ids} as in the answer format
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class CaseContext:
    case_id: str
    opened_at: str
    trigger_type: str
    trigger_text: str
    flagged_txn_id: str
    card_id: str
    customer_id: str
    risk_score: str
    flagged: dict = field(default_factory=dict)   # the flagged Transaction's attributes

    @property
    def cutoff(self):
        return self.opened_at


def load_case_pack(path=ROOT / "case_pack.csv"):
    with open(path, encoding="utf-8", newline="") as fh:
        return [CaseContext(**{k: r[k] for k in ("case_id", "opened_at", "trigger_type", "trigger_text",
                                                 "flagged_txn_id", "card_id", "customer_id", "risk_score")})
                for r in csv.DictReader(fh)]


def load_prior_r():
    return json.loads((ROOT / "derived" / "model_prior.json").read_text())["r"]


def corrected(p, r):
    """Prior correction for the model's negative downsampling (docs/DESIGN.md). -1 (unscored) -> None."""
    if p is None or p < 0:
        return None
    return r * p / (1 - p + r * p) if p < 1 else 1.0


def _hours_apart(a, b):
    return abs((parse_ts(a) - parse_ts(b)).total_seconds()) / 3600


def _burst(rows, pred, min_n, window_min):
    """First run of >= min_n rows satisfying pred within window_min minutes (rows sorted by ts), else []."""
    hits = [r for r in rows if pred(r)]
    for i in range(len(hits)):
        start = parse_ts(hits[i]["ts"])
        run = [h for h in hits[i:] if (parse_ts(h["ts"]) - start).total_seconds() <= window_min * 60]
        if len(run) >= min_n:
            return run
    return []


def _merge_groups(groups):
    """Union overlapping txn-id groups (each group = ids within the window of one start txn)."""
    clusters = []
    for g in groups:
        ids = set(g["@group"])
        overlapping = [c for c in clusters if c & ids]
        for c in overlapping:
            ids |= c
            clusters.remove(c)
        clusters.append(ids)
    return clusters


class Detectors:
    def __init__(self, tools: GraphTools, prior_r=None):
        self.tools = tools
        self.r = prior_r if prior_r is not None else load_prior_r()

    # ------------------------------------------------------------------ context
    def prepare(self, ctx: CaseContext):
        ctx.flagged = self.tools.get_transaction(ctx.flagged_txn_id)
        window = self.tools.card_window(ctx.card_id, ctx.flagged["ts"], EPISODE_HOURS, ctx.cutoff)
        self._window = window
        self._flag_row = next((t for t in window if t["id"] == ctx.flagged_txn_id), None)
        return ctx

    # ------------------------------------------------------------------ ring (R6 / R9) + WCC cluster
    def ring(self, ctx, window_days=RING_WINDOW_DAYS, baseline_days=RING_BASELINE_DAYS):
        data = self.tools.device_ring(ctx.flagged_txn_id, ctx.cutoff, window_days, baseline_days)
        uses = data.get("window_uses", {})
        if not uses:
            return Finding("ring", False, "flagged transaction has no device record (in person) or no device uses")
        profiles = []
        for profile, rows in uses.items():
            cards = {u["card_id"] for u in rows}
            anon = sum(u["proxy_type"] in ANON_PROXIES for u in rows)
            new = sum(u["device_status"] == "New" for u in rows)
            profiles.append({
                "profile": profile, "n_uses": len(rows), "n_cards": len(cards),
                "n_customers": len({u["customer_id"] for u in rows}),
                "amount": round(sum(u["amount"] for u in rows), 2),
                "anon_share": round(anon / len(rows), 2), "new_share": round(new / len(rows), 2),
                "baseline_cards": data.get("baseline_cards", {}).get(profile, 0),
                "first_ts": min(u["ts"] for u in rows), "last_ts": max(u["ts"] for u in rows),
                "cards": sorted(cards), "txn_ids": sorted(u["txn_id"] for u in rows),
                "specific": len(cards) <= SPECIFIC_PROFILE_MAX_CARDS})
        rings = [p for p in profiles if p["n_cards"] >= RING_MIN_CARDS and p["anon_share"] >= RING_MIN_ANON_SHARE]
        cluster = self._device_cluster(ctx)
        details = {"profiles": [{k: v for k, v in p.items() if k not in ("cards", "txn_ids")} for p in profiles],
                   "wcc_cluster": cluster}
        if not rings:
            p = max(profiles, key=lambda p: p["n_cards"])
            return Finding("ring", False, f"device profile shared by {p['n_cards']} cards in {window_days} d, "
                           f"anonymous-proxy share {p['anon_share']:.0%}: no ring", details=details)
        txns = sorted({t for p in rings for t in p["txn_ids"]})
        cards = sorted({c for p in rings for c in p["cards"]})
        by_card = {}
        for profile in rings:
            for u in uses[profile["profile"]]:
                by_card.setdefault(u["card_id"], []).append(u["txn_id"])
        details["txns_by_card"] = {c: sorted(set(v)) for c, v in by_card.items()}
        amount = round(sum(p["amount"] for p in rings), 2)
        p = rings[0]
        claim = (f"Device profile '{p['profile']}' was used by {p['n_cards']} cards of {p['n_customers']} customers "
                 f"({p['n_uses']} transactions, ${p['amount']:,.2f}) between {p['first_ts'][:10]} and "
                 f"{p['last_ts'][:10]}; {p['anon_share']:.0%} behind an anonymous proxy, {p['new_share']:.0%} marked "
                 f"New; {p['baseline_cards']} cards used it in the {RING_BASELINE_DAYS} days before")
        evidence = [{"claim": claim, "source": "graph",
                     "ref": f"query:device_ring(txn={ctx.flagged_txn_id}, window_days={RING_WINDOW_DAYS})",
                     "entity_ids": cards}]
        if cluster and cluster.get("n_cards", 0) > 1:
            evidence.append({"claim": f"WCC over card-device links puts {ctx.card_id} in a component of "
                                      f"{cluster['n_cards']} cards and {cluster['n_profiles']} device profiles "
                                      f"({cluster['anon_n']} anonymous-proxy uses)",
                             "source": "graph", "ref": "algorithm:GDBMS_ALGO.community.wcc(USED_DEVICE)",
                             "entity_ids": cluster["cards"][:25]})
        return Finding("ring", True, f"ring: {p['n_cards']} cards on one anonymous-proxy device, ${amount:,.2f}",
                       txn_ids=txns, card_ids=[c for c in cards if c != ctx.card_id],
                       device_profiles=[p["profile"] for p in rings], exposure=amount, evidence=evidence,
                       details=details)

    def _device_cluster(self, ctx):
        res = self.tools.device_clusters(shift(ctx.cutoff, days=-30), ctx.cutoff, 2, SPECIFIC_PROFILE_MAX_CARDS)
        cid = res["card_component"].get(ctx.card_id)
        if cid is None:
            return {"component": None, "n_cards": 1, "note": "card shares no specific device with other cards",
                    "projection": res["projection"]}
        c = res["components"][cid]
        return {"component": cid, "n_cards": len(c["cards"]), "n_profiles": len(c["profiles"]),
                "n_txns": c["n_txns"], "amount": c["amount"], "anon_n": c["anon_n"],
                "cards": c["cards"], "profiles": c["profiles"][:10], "projection": res["projection"]}

    # ------------------------------------------------------------------ structuring / card testing
    def _pattern_groups(self, ctx, result):
        amount = {c["id"]: c["amount"] for c in result["candidates"]}
        when = {c["id"]: c["ts"] for c in result["candidates"]}
        clusters = []
        for ids in _merge_groups(result["groups"]):
            first, last = min(when[i] for i in ids), max(when[i] for i in ids)
            near = ctx.flagged_txn_id in ids or _hours_apart(first, ctx.flagged["ts"]) <= NEAR_FLAG_H \
                or _hours_apart(last, ctx.flagged["ts"]) <= NEAR_FLAG_H
            clusters.append({"txn_ids": sorted(ids, key=lambda i: when[i]), "first_ts": first, "last_ts": last,
                             "amount": round(sum(amount[i] for i in ids), 2), "near_flagged": near,
                             "amounts": [amount[i] for i in sorted(ids, key=lambda i: when[i])]})
        return clusters

    def structuring(self, ctx, lookback_days=LOOKBACK_DAYS):
        res = self.tools.structuring(ctx.card_id, shift(ctx.cutoff, days=-lookback_days), ctx.cutoff,
                                     STRUCT_LO, STRUCT_HI, STRUCT_WINDOW_MIN, STRUCT_MIN_N)
        clusters = [c for c in self._pattern_groups(ctx, res) if c["near_flagged"]]
        if not clusters:
            return Finding("structuring", False, f"no {STRUCT_MIN_N}+ online purchases of ${STRUCT_LO:.0f}-"
                           f"{STRUCT_HI:.0f} within {STRUCT_WINDOW_MIN} min near the flagged transaction",
                           details={"candidates": len(res["candidates"])})
        c = max(clusters, key=lambda c: (ctx.flagged_txn_id in c["txn_ids"], len(c["txn_ids"])))
        mins = (parse_ts(c["last_ts"]) - parse_ts(c["first_ts"])).total_seconds() / 60
        claim = (f"{len(c['txn_ids'])} online purchases on {ctx.card_id} within {mins:.0f} minutes "
                 f"({c['first_ts']} to {c['last_ts'][11:]}), each between ${STRUCT_LO:.0f} and ${STRUCT_HI:.0f} "
                 f"({', '.join(f'${a:,.2f}' for a in c['amounts'])}), total ${c['amount']:,.2f}")
        return Finding("structuring", True, f"structuring: {len(c['txn_ids'])} buys just under $500 in {mins:.0f} min",
                       txn_ids=c["txn_ids"], exposure=c["amount"],
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:structuring(card={ctx.card_id}, lo={STRUCT_LO:.0f}, hi={STRUCT_HI:.0f}, "
                                         f"window_min={STRUCT_WINDOW_MIN})", "entity_ids": c["txn_ids"]}],
                       details={"clusters": clusters})

    def card_testing(self, ctx, lookback_days=LOOKBACK_DAYS):
        res = self.tools.card_testing(ctx.card_id, shift(ctx.cutoff, days=-lookback_days), ctx.cutoff,
                                      TEST_SMALL, TEST_WINDOW_MIN, TEST_MIN_N, TEST_FOLLOW_H)
        clusters = [c for c in self._pattern_groups(ctx, res) if c["near_flagged"]]
        if not clusters:
            return Finding("card_testing", False, f"no {TEST_MIN_N}+ online authorizations under ${TEST_SMALL:.0f} "
                           f"within {TEST_WINDOW_MIN} min near the flagged transaction",
                           details={"candidates": len(res["candidates"])})
        c = max(clusters, key=lambda c: len(c["txn_ids"]))
        follows = sorted({(f["ts"], f["txn_id"], f["amount"]) for g in res["groups"] if g["id"] in c["txn_ids"]
                          for f in g["@follow"] if f["ts"] > c["last_ts"]})
        purchase = follows[0] if follows else None
        ids = c["txn_ids"] + ([purchase[1]] if purchase else [])
        exposure = round(c["amount"] + (purchase[2] if purchase else 0), 2)
        claim = (f"{len(c['txn_ids'])} online authorizations under ${TEST_SMALL:.0f} on {ctx.card_id} between "
                 f"{c['first_ts']} and {c['last_ts'][11:]}" +
                 (f", followed at {purchase[0]} by a ${purchase[2]:,.2f} online purchase" if purchase
                  else ", no larger purchase followed within 24 h"))
        return Finding("card_testing", bool(purchase), ("card testing: " if purchase else "small auths only: ") +
                       f"{len(c['txn_ids'])} tiny auths" + (f" then ${purchase[2]:,.2f}" if purchase else ""),
                       txn_ids=ids, exposure=exposure,
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:card_testing(card={ctx.card_id}, small_max={TEST_SMALL:.0f})",
                                  "entity_ids": ids}],
                       details={"clusters": clusters, "purchase_over_100_cleared": bool(purchase and purchase[2] > 100)})

    # ------------------------------------------------------------------ card history fit
    def _card_profile(self, ctx):
        if getattr(self, "_profile_for", None) != ctx.flagged_txn_id:
            self._profile = self.tools.card_profile(ctx.card_id, ctx.flagged["ts"])   # strictly before the flagged txn
            self._profile_for = ctx.flagged_txn_id
        return self._profile

    def profile_fit(self, ctx):
        """Does the flagged txn look like the card's history (product, amount band, region, email)?
        fired = it does NOT (a product or amount band used in < 5% of the card's earlier transactions)."""
        prof = self._card_profile(ctx)
        n = prof.get("n", 0)
        if not n:
            return Finding("profile_fit", False, "no card history before the flagged transaction",
                           details={"history_n": 0, "fits": False, "misfit": []})
        f = ctx.flagged
        amt = f["amount"]
        band = next(b for lim, b in ((5, "a_lt5"), (50, "b_5_50"), (100, "c_50_100"), (250, "d_100_250"),
                                     (500, "e_250_500"), (1000, "f_500_1000"), (float("inf"), "g_ge1000")) if amt < lim)
        share = lambda key, val: prof.get(key, {}).get(val, 0) / n
        shares = {"product": round(share("by_product", f["product_cd"]), 3),
                  "amount_band": round(share("by_amount_band", band), 3),
                  "region": round(share("by_region", f["addr1"]), 3), "email": round(share("by_email", f["p_email"]), 3)}
        misfit = [k for k in ("product", "amount_band") if shares[k] < FIT_MIN_SHARE]
        claim = (f"Before the flagged transaction {ctx.card_id} had {n:,} transactions: {shares['product']:.1%} with "
                 f"product {f['product_cd']}, {shares['amount_band']:.1%} in the amount band of ${amt:,.2f}, "
                 f"{shares['region']:.1%} in region {f['addr1'] or '(none)'}")
        return Finding("profile_fit", bool(misfit), f"outside card history ({', '.join(misfit)})" if misfit
                       else "fits card history",
                       evidence=[{"claim": claim, "source": "graph", "ref": f"query:card_profile(card={ctx.card_id})",
                                  "entity_ids": [ctx.card_id]}],
                       details={"history_n": n, "shares": shares, "misfit": misfit, "fits": not misfit})

    # ------------------------------------------------------------------ CNP burst / new device
    def burst(self, ctx):
        high = [t for t in self._window if t["channel"] == "online"
                and (corrected(t["model_score"], self.r) or 0) >= EPISODE_MIN_PROB]
        fired = len(high) >= 2
        ids = [t["id"] for t in high]
        claim = (f"{len(high)} online transactions on {ctx.card_id} within {EPISODE_HOURS} h of the flagged one have a "
                 f"prior-corrected model score >= {EPISODE_MIN_PROB} (out of {len(self._window)} card transactions "
                 f"in that window)")
        return Finding("burst", fired, f"CNP burst: {len(high)} high-score online txns in {EPISODE_HOURS} h" if fired
                       else f"{len(high)} high-score online txns within {EPISODE_HOURS} h", txn_ids=ids if fired else [],
                       exposure=round(sum(abs(t["amount"]) for t in high), 2) if fired else 0.0,
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:card_window(card={ctx.card_id}, hours={EPISODE_HOURS})",
                                  "entity_ids": ids}],
                       details={"window_txns": len(self._window),
                                "scores": {t["id"]: round(corrected(t["model_score"], self.r) or -1, 3) for t in high}})

    def new_device(self, ctx):
        row = self._flag_row or {}
        devices, status, proxy = row.get("@device", []), row.get("@device_status", []), row.get("@proxy", [])
        if not devices:
            return Finding("new_device", False, "no device record (in-person or identity missing)")
        profile = self._card_profile(ctx)
        seen_before = {d: profile.get("by_device", {}).get(d, 0) for d in devices}
        is_new = "New" in status
        anon = bool(set(proxy) & ANON_PROXIES)
        never_on_card = all(n == 0 for n in seen_before.values())
        fired = is_new or never_on_card or anon
        claim = (f"Flagged transaction came from '{devices[0]}', identity status {', '.join(status) or 'n/a'}, "
                 f"proxy {', '.join(p for p in proxy if p) or 'none'}; that profile was used "
                 f"{sum(seen_before.values())} times on {ctx.card_id} before")
        return Finding("new_device", fired, ("new device" if is_new or never_on_card else "known device") +
                       (" behind anonymous proxy" if anon else ""), device_profiles=devices,
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:card_profile(card={ctx.card_id})", "entity_ids": [ctx.flagged_txn_id]}],
                       details={"status": status, "proxy": proxy, "prior_uses_on_card": seen_before,
                                "device_type": row.get("@device_type", []),
                                "card_devices_before": len(profile.get("by_device", {}))})

    # ------------------------------------------------------------------ recurring (R7)
    def recurring(self, ctx, abs_tol=1.0, rel_tol=0.02):
        res = self.tools.recurring_check(ctx.flagged_txn_id, ctx.cutoff, abs_tol=abs_tol, rel_tol=rel_tol)
        flag_dev = set((res["flagged"] or {}).get("@device", []))
        matches = res["matches"]
        same_dev = [m for m in matches if flag_dev and flag_dev & set(m.get("@device", []))]
        series = same_dev if flag_dev else matches
        dates = [parse_ts(m["ts"]) for m in series] + [parse_ts(ctx.flagged["ts"])]
        gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
        monthly = len(series) >= 3 and gaps and all(25 <= g <= 35 for g in gaps[-3:])
        details = {"matches": len(matches), "same_device_matches": len(same_dev),
                   "series_dates": [m["ts"][:10] for m in series][-8:], "gaps_days": gaps[-8:]}
        claim = (f"{len(matches)} earlier charges on {ctx.card_id} with product {ctx.flagged['product_cd']} and amount "
                 f"within $1/2% of ${ctx.flagged['amount']:,.2f}" +
                 (f", {len(same_dev)} of them from the same device" if flag_dev else "") +
                 (f"; dates {', '.join(details['series_dates'])}; gaps {gaps[-6:]} days" if series else ""))
        return Finding("recurring", bool(monthly), "monthly recurring charge (R7)" if monthly else
                       f"{len(series)} similar prior charges, not monthly", txn_ids=[m["id"] for m in series][-8:],
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:recurring_check(txn={ctx.flagged_txn_id})",
                                  "entity_ids": [m["id"] for m in series][-8:]}], details=details)

    # ------------------------------------------------------------------ region: trip vs clone
    def region(self, ctx, hours=REGION_NEAR_H, trip_days=TRIP_DAYS):
        if ctx.flagged.get("channel") != "in_person":
            return Finding("region", False, "online transaction: billing region is not a location")
        res = self.tools.region_check(ctx.flagged_txn_id, ctx.cutoff, hours, trip_days)
        region = ctx.flagged.get("addr1") or "(none)"
        prior, n_regions = res["region_prior_n"], res["card_prior_region_count"]
        elsewhere = [t for t in res["elsewhere_near"] if t["channel"] == "in_person"]
        trip_days = {t["ts"][:10] for t in res["same_region_near"]} | {ctx.flagged["ts"][:10]}
        if prior > 0:
            verdict, fired = "known_region", False
        elif n_regions > AGGREGATE_CARD_REGIONS:
            verdict, fired = "new_region_inconclusive", False   # card aggregates many cardholders
        elif elsewhere:
            verdict, fired = "clone", True
        elif len(trip_days) >= 2:
            verdict, fired = "trip", False
        else:
            verdict, fired = "new_region_single", False
        claim = (f"Region {region} was used {prior} times on {ctx.card_id} before (on {res['region_prior_days']} days, "
                 f"first {str(res.get('region_first'))[:10]}); the card had {n_regions} billing regions before; "
                 f"{len(elsewhere)} in-person transactions elsewhere within {REGION_NEAR_H:.0f} h; activity in "
                 f"{region} on {len(trip_days)} days within +-{TRIP_DAYS} d")
        return Finding("region", fired, f"region {region}: {verdict.replace('_', ' ')}",
                       txn_ids=[t["txn_id"] for t in elsewhere] if fired else [],
                       evidence=[{"claim": claim, "source": "graph",
                                  "ref": f"query:region_check(txn={ctx.flagged_txn_id}, hours={REGION_NEAR_H:.0f})",
                                  "entity_ids": [ctx.flagged_txn_id]}],
                       details={"verdict": verdict, "region_prior_n": prior, "card_regions": n_regions,
                                "elsewhere_near": len(elsewhere), "trip_days": sorted(trip_days)})

    # ------------------------------------------------------------------ case memory
    def similar_cases(self, ctx, ring_finding=None, max_per_relation=10):
        res = self.tools.similar_cases(ctx.flagged_txn_id, ctx.cutoff, max_per_relation)
        specific_device = bool(ring_finding and any(p.get("specific") for p in ring_finding.details.get("profiles", [])))
        picked, rows = [], []
        for rel in ("same_card", "connected_card", "same_customer", "shared_device"):
            if rel == "shared_device" and not specific_device:
                continue       # a generic profile links to hundreds of unrelated cases
            for c in res.get(rel, []):
                if c["case_id"] not in picked:
                    picked.append(c["case_id"])
                    rows.append({"case_id": c["case_id"], "via": rel, "outcome": c["outcome"], "pattern": c["pattern"],
                                 "opened_at": c["opened_at"][:10], "notes": c["analyst_notes"]})
        counts = {rel: res.get(f"n_{rel}", 0) for rel in ("same_card", "connected_card", "same_customer", "shared_device")}
        claim = (f"Closed cases before {ctx.opened_at[:10]}: {counts['same_card']} on this card, "
                 f"{counts['connected_card']} naming it as connected, {counts['same_customer']} on other cards of "
                 f"{ctx.customer_id}, {counts['shared_device']} involving the same device profile")
        return Finding("similar_cases", bool(picked), f"{len(picked)} related closed cases", evidence=[
            {"claim": claim, "source": "graph", "ref": f"query:similar_cases(txn={ctx.flagged_txn_id})",
             "entity_ids": picked[:10]}], details={"counts": counts, "cases": rows})

    def signature_cases(self, ctx, findings):
        """Closed cases with the SAME SIGNATURE as a fired pattern detector, found from their transactions in the
        graph (not from note text): structuring = 3+ online buys in [$400, $500) within 60 min; card testing =
        3+ online auths < $5 within 60 min followed by a larger online buy; ring = a txn on the same device profile
        behind an anonymous/hidden proxy."""
        fired = [n for n in ("structuring", "card_testing", "ring") if findings.get(n) and findings[n].fired]
        if not fired:
            return Finding("signature_cases", False, "no pattern detector fired")
        data = self.tools.case_signatures(ctx.cutoff, 3)
        txns, devs = {}, {}
        for t in data["txns"]:
            txns.setdefault(t["case_id"], []).append(t)
        for d in data["devices"]:
            devs.setdefault(d["case_id"], []).append(d)
        ring_profiles = set(findings["ring"].device_profiles) if "ring" in fired else set()
        matches, coverage = {}, {}
        for cid, rows in txns.items():
            online = sorted((t for t in rows if t["channel"] == "online"), key=lambda t: t["ts"])
            hit = set()                                # the case's txns that carry the signature
            if "structuring" in fired:
                run = _burst(online, lambda t: STRUCT_LO <= t["amount"] < STRUCT_HI, STRUCT_MIN_N, STRUCT_WINDOW_MIN)
                if run:
                    matches.setdefault(cid, []).append("structuring")
                    hit |= {t["txn_id"] for t in run}
            if "card_testing" in fired:
                small = _burst(online, lambda t: t["amount"] < TEST_SMALL, TEST_MIN_N, TEST_WINDOW_MIN)
                follow = [t for t in online if small and t["amount"] >= TEST_SMALL and t["ts"] > small[-1]["ts"]]
                if follow:
                    matches.setdefault(cid, []).append("card_testing")
                    hit |= {t["txn_id"] for t in small} | {follow[0]["txn_id"]}
            ring_txns = {x["txn_id"] for x in devs.get(cid, [])
                         if x["profile"] in ring_profiles and x["proxy_type"] in ANON_PROXIES}
            if "ring" in fired and ring_txns:
                matches.setdefault(cid, []).append("ring")
                hit |= ring_txns
            if cid in matches:
                coverage[cid] = len(hit) / len({t["txn_id"] for t in rows})
        # the SAME signature = it explains most of the old case; a 36-txn case with one $400-500 burst is not a match
        matches = {c: s for c, s in matches.items() if coverage[c] >= SIGNATURE_MIN_COVERAGE}
        cases = data["cases"]
        rows = sorted(({"case_id": c, "signature": sig, "coverage": round(coverage[c], 2), "pattern": cases[c]["pattern"],
                        "opened_at": cases[c]["opened_at"][:10], "exposure_usd": cases[c]["exposure_usd"],
                        "notes": cases[c]["notes"]} for c, sig in matches.items()),
                      key=lambda r: (-r["coverage"], r["pattern"] != "undocumented", r["opened_at"]))
        ids = [r["case_id"] for r in rows]
        claim = (f"{len(ids)} confirmed closed cases have the same {'/'.join(fired)} signature in their transactions"
                 + (f": {', '.join(ids[:8])}" if ids else "")
                 + (f" (recorded as {', '.join(sorted({r['pattern'] for r in rows}))})" if rows else ""))
        return Finding("signature_cases", bool(ids), f"{len(ids)} cases with the same signature",
                       evidence=[{"claim": claim, "source": "graph", "ref": "query:case_signatures(min_txns=3)",
                                  "entity_ids": ids[:10]}],
                       details={"signatures": fired, "cases": rows})

    # ------------------------------------------------------------------ episode
    def episode(self, ctx, findings):
        """Card-level episode, the closed-case convention (CC-2649: its own card's txns in txn_ids and exposure, the
        other ring cards only in connected_card_ids). Ring txns on OTHER cards are therefore not members; the ring
        total stays in the ring finding for the SAR narrative. Window and threshold are tuned on out-of-fold
        Jul-Oct scores (scripts/tune_episode.py: +-48 h, >= 0.30 gives the best F1, 0.897)."""
        seeds, rings, connected = set(), set(), []
        for name in ("structuring", "card_testing"):
            f = findings.get(name)
            if f and f.fired:
                seeds |= set(f.txn_ids)
        ring = findings.get("ring")
        if ring and ring.fired:
            rings |= set(ring.device_profiles)
            seeds |= set(ring.details.get("txns_by_card", {}).get(ctx.card_id, []))
            connected = ring.card_ids
        res = self.tools.episode(ctx.flagged_txn_id, ctx.cutoff, self.r, EPISODE_HOURS, EPISODE_MIN_PROB, rings, seeds)
        members = [m for m in res["members"] if m["card_id"] == ctx.card_id]
        ids = [m["id"] for m in members]
        exposure = round(sum(abs(m["amount"]) for m in members), 2)
        why = {m["id"]: sorted(m["@why"]) for m in members}
        return Finding("episode", len(ids) > 1, f"{len(ids)} txns, ${exposure:,.2f}", txn_ids=ids,
                       card_ids=connected, device_profiles=sorted(rings), exposure=exposure,
                       evidence=[{"claim": f"Episode of {len(ids)} transactions on {ctx.card_id} from "
                                           f"{members[0]['ts'] if members else ''}, total ${exposure:,.2f} "
                                           f"(reasons: {sorted({w for v in why.values() for w in v})})",
                                  "source": "graph", "ref": f"query:episode(txn={ctx.flagged_txn_id}, "
                                  f"hours={EPISODE_HOURS}, min_prob={EPISODE_MIN_PROB})", "entity_ids": ids[:30]}],
                       details={"first_suspicious_txn_id": ids[0] if ids else "", "first_ts": res["first_ts"],
                                "why": why,
                                # full attributes of every member, for the SAR narrative (members can fall outside
                                # the 48 h card window, e.g. an earlier ring transaction)
                                "members": [{"id": m["id"], "ts": m["ts"], "amount": m["amount"],
                                             "channel": m["channel"], "product_cd": m["product_cd"]}
                                            for m in members]})

    # ------------------------------------------------------------------ extra tools the LLM may request
    # Only these detectors, only these numeric parameters, each clamped to a safe range: an LLM choice can change
    # WHICH evidence is gathered, never what the evidence says or what the policy decides.
    EXTRA_TOOLS = {
        "region_check": ("region", {"hours": (1.0, 24.0), "trip_days": (1, 14)}),
        "recurring_check": ("recurring", {"abs_tol": (0.25, 10.0), "rel_tol": (0.005, 0.25)}),
        "device_ring": ("ring", {"window_days": (1, 60), "baseline_days": (7, 120)}),
        "similar_cases": ("similar_cases", {"max_per_relation": (1, 25)}),
        "structuring": ("structuring", {"lookback_days": (1, 30)}),
        "card_testing": ("card_testing", {"lookback_days": (1, 30)}),
    }

    def run_extra_tool(self, ctx, tool, params, findings):
        """Run one allow-listed detector with clamped parameters. Returns (detector_name, Finding, used_params)."""
        if tool not in self.EXTRA_TOOLS:
            raise ValueError(f"tool {tool!r} is not allowed")
        name, spec = self.EXTRA_TOOLS[tool]
        used = {}
        for key, (lo, hi) in spec.items():
            if key in params and params[key] is not None:
                value = type(lo)(params[key])
                used[key] = min(max(value, lo), hi)
        if name == "similar_cases":
            finding = self.similar_cases(ctx, findings.get("ring"), **used)
        else:
            finding = getattr(self, name)(ctx, **used)
        return name, finding, used

    # ------------------------------------------------------------------ all
    def run_all(self, ctx):
        self.prepare(ctx)
        out = {}
        for name in ("ring", "structuring", "card_testing", "burst", "profile_fit", "new_device", "recurring", "region"):
            out[name] = getattr(self, name)(ctx)
        out["similar_cases"] = self.similar_cases(ctx, out["ring"])
        out["signature_cases"] = self.signature_cases(ctx, out)
        out["episode"] = self.episode(ctx, out)
        return out
