"""
tune_episode.py - tune the episode rule and calibrate model scores, using 5-fold out-of-fold Jul-Oct scores
(train_case_memory_model.py --oof). No Nov-Dec data and no case-pack answers are used.

1. Episode rule: episode = flagged txn + same-card txns within +-H hours of it (before the case's opened_at) whose
   prior-corrected score >= theta. Each confirmed closed case is replayed with the alert on one of its txns, and the
   episode is compared with the case's txn_ids (precision, recall, F1, exposure within 10%).
2. Calibration: prior-corrected score -> P(txn belongs to a confirmed-fraud case) at natural prevalence (all Jul-Oct
   traffic). Isotonic regression fitted on Jul-Sep and checked on Oct, then refitted on Jul-Oct for use.
Writes derived/episode_tuning.json and derived/calibration.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "derived"
r = json.loads((D / "model_prior.json").read_text())["r"]
corr = lambda p: r * p / (1 - p + r * p)

t = pd.read_csv(ROOT / "transactions.csv", usecols=["TransactionID", "ts", "TransactionAmt"])
t = t[t.ts < "2016-11-01"]
t["ts"] = pd.to_datetime(t.ts)
t = t.merge(pd.read_csv(D / "txn_card.csv", usecols=["TransactionID", "card_id"]), on="TransactionID")
t = t.merge(pd.read_csv(D / "oof_scores_jul_oct.csv.gz"), on="TransactionID")
t["pc"] = corr(t.oof_score.clip(0, 0.999999))
cc = pd.read_csv(ROOT / "closed_cases_history.csv", parse_dates=["opened_at"])
fr = cc[cc.outcome == "confirmed_fraud"]
pos = {int(x) for s in fr.txn_ids for x in s.split("|")}
t["y"] = t.TransactionID.isin(pos).astype(int)

# ---------------------------------------------------------------- calibration
bins = [0, .005, .01, .02, .05, .1, .2, .3, .5, .7, .9, 1.0001]


def bin_table(df, pred):
    g = df.assign(b=pd.cut(df[pred], bins, right=False)).groupby("b", observed=True)
    return g.agg(n=("y", "size"), mean_pred=(pred, "mean"), fraud_rate=("y", "mean")).reset_index()


jul_sep, octo = t[t.ts < "2016-10-01"], t[t.ts >= "2016-10-01"]
iso_js = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(jul_sep.pc, jul_sep.y)
octo = octo.assign(cal=iso_js.predict(octo.pc))
brier = lambda y, p: float(np.mean((y - p) ** 2))
print(f"Oct at natural prevalence: fraud rate {octo.y.mean():.4f}; Brier corrected {brier(octo.y, octo.pc):.5f}, "
      f"isotonic(Jul-Sep) {brier(octo.y, octo.cal):.5f}")
print("Oct: prior-corrected score vs observed fraud rate")
print(bin_table(octo, "pc").round(4).to_string(index=False))
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(t.pc, t.y)
calib = {"x": [round(float(v), 6) for v in iso.X_thresholds_], "y": [round(float(v), 6) for v in iso.y_thresholds_],
         "base_rate": round(float(t.y.mean()), 6), "prior_r": r,
         "note": "input = prior-corrected model score; output = P(txn in a confirmed-fraud case), Jul-Oct, isotonic",
         "oct_check": {"brier_corrected": brier(octo.y, octo.pc), "brier_isotonic_jul_sep": brier(octo.y, octo.cal)},
         "table_jul_oct": bin_table(t, "pc").astype({"b": str}).round(5).to_dict("records")}
# Does the calibration hold for transactions the BANK scored >= 0.7 (all 900 bank-score alerts in the closed cases
# were cleared)? The policy quotes this table when it calls a bank-score alert fraud.
bank = pd.read_csv(ROOT / "transactions.csv", usecols=["TransactionID", "risk_score"])
hb = t.merge(bank, on="TransactionID")
hb = hb[hb.risk_score >= 0.7].assign(cal=lambda d: iso.predict(d.pc))
calib["bank_ge_0_7"] = {
    "n": int(len(hb)), "fraud_rate": round(float(hb.y.mean()), 4),
    "bins": hb.assign(b=pd.cut(hb.cal, [0, .01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001], right=False)).groupby("b", observed=True)
              .agg(n=("y", "size"), predicted=("cal", "mean"), observed=("y", "mean")).reset_index()
              .assign(lo=lambda d: d.b.map(lambda i: i.left), hi=lambda d: d.b.map(lambda i: i.right))
              .drop(columns="b").round(4).to_dict("records")}
print("bank >= 0.7 subgroup:", calib["bank_ge_0_7"])
(D / "calibration.json").write_text(json.dumps(calib, indent=2))

# ---------------------------------------------------------------- episode tuning
by_card = {c: g.sort_values("ts") for c, g in t.groupby("card_id")}
H_GRID, THETA_GRID = [1, 6, 12, 24, 48, 72, 120], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
rows = []
rng = np.random.default_rng(7)
for case in fr.itertuples():
    ids = [int(x) for x in case.txn_ids.split("|")]
    card = by_card.get(case.card_id)
    if card is None:
        continue
    members = card[card.TransactionID.isin(ids)]
    if members.empty:
        continue
    true = set(members.TransactionID)
    true_amt = members.TransactionAmt.abs().sum()
    for mode, flag in (("last", members.iloc[-1]), ("random", members.iloc[rng.integers(len(members))])):
        near = card[(card.ts < case.opened_at) & ((card.ts - flag.ts).abs() <= pd.Timedelta(hours=max(H_GRID)))]
        dh = ((near.ts - flag.ts).abs().dt.total_seconds() / 3600).values
        for H in H_GRID:
            for th in THETA_GRID:
                sel = near[(dh <= H) & (near.pc.values >= th)]
                ep = set(sel.TransactionID) | {flag.TransactionID}
                amt = near[near.TransactionID.isin(ep)].TransactionAmt.abs().sum()
                tp = len(ep & true)
                rows.append((mode, H, th, case.n_txns > 1, tp / len(ep), tp / len(true), abs(amt - true_amt) <= 0.1 * true_amt))
res = pd.DataFrame(rows, columns=["mode", "H", "theta", "multi", "precision", "recall", "exposure_ok"])
res["f1"] = 2 * res.precision * res.recall / (res.precision + res.recall)
summary = res.groupby(["mode", "H", "theta"]).agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                                   f1=("f1", "mean"), exposure_ok=("exposure_ok", "mean")).reset_index()
multi = res[res.multi].groupby(["mode", "H", "theta"]).f1.mean().rename("f1_multi").reset_index()
summary = summary.merge(multi, on=["mode", "H", "theta"])
best = summary[summary["mode"] == "random"].sort_values(["f1", "exposure_ok"], ascending=False).iloc[0]
flag_only = res[(res.H == 1) & (res.theta == 0.7)].groupby("mode")[["recall", "exposure_ok"]].mean()
print("\nEpisode grid (alert on a random case txn), top 8 by F1:")
print(summary[summary["mode"] == "random"].sort_values("f1", ascending=False).head(8).round(3).to_string(index=False))
print("\nCurrent rule (H=48, theta=0.3):")
print(summary[(summary.H == 48) & (summary.theta == 0.3)].round(3).to_string(index=False))
out = {"best": {"hours": int(best.H), "min_prob": float(best.theta), "f1": round(best.f1, 3),
                "precision": round(best.precision, 3), "recall": round(best.recall, 3),
                "exposure_within_10pct": round(best.exposure_ok, 3), "f1_multi_txn_cases": round(best.f1_multi, 3)},
       "grid": summary.round(4).to_dict("records")}
(D / "episode_tuning.json").write_text(json.dumps(out, indent=2))
print("\nbest:", out["best"])
