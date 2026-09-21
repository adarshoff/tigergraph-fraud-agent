"""
train_case_memory_model.py - learn from the bank's closed cases, score the exam period.

Labels come ONLY from closed_cases_history.csv (the bank's own case memory):
  positive = every transaction listed in a confirmed_fraud case (Jul-Oct)
  negative = transactions in cleared cases + a random sample of Jul-Oct transactions
             that appear in no case (mostly legitimate; a little label noise is expected)
No external / Kaggle labels are used.

Run in the folder with transactions.csv, identity.csv, closed_cases_history.csv:
    pip install pandas lightgbm scikit-learn
    python train_case_memory_model.py
    python train_case_memory_model.py --oof   # 5-fold out-of-fold scores for all Jul-Oct txns (needs the model file)
Outputs:
    model_scores_nov_dec.csv.gz   TransactionID, model_score for every Nov-Dec transaction
    model_report.txt              validation metrics (train Jul-Aug, early-stop Sep, test Oct)
    case_memory_model.txt         the LightGBM model (for the agent to load)
Needs ~3 GB free RAM. Takes a few minutes.
"""
import re, sys, warnings, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

TX, ID, CC = "transactions.csv", "identity.csv", "closed_cases_history.csv"
NEG_SAMPLE = 80_000
SEED = 7

# ---------- load transactions in float32 chunks
header = pd.read_csv(TX, nrows=0).columns
CAT_TX = [c for c in ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)] if c in header]
DROP = {"TransactionDT", "ts", "customer_id", "channel", "card1"}   # ids/time/issuer: not behavioural
parts = []
for ch in pd.read_csv(TX, chunksize=100_000, low_memory=False):
    for c in ch.columns:
        if c not in DROP and c != "TransactionID" and ch[c].dtype == "float64":
            ch[c] = ch[c].astype("float32")
    parts.append(ch)
    print("loaded", sum(len(p) for p in parts))
t = pd.concat(parts, ignore_index=True); del parts
t["ts"] = pd.to_datetime(t["ts"])

ident = pd.read_csv(ID)
CAT_ID = [c for c in ident.columns if not pd.api.types.is_numeric_dtype(ident[c])]
ident = ident.set_index("TransactionID")
for c in ident.columns:   # column-by-column left join: avoids a full-frame copy (merge needs >3 GB extra)
    t[c] = t.TransactionID.map(ident[c])
del ident

# ---------- engineered, label-free features
t["amt_cents"] = (t.TransactionAmt * 100 % 100).astype("float32")
t["hour"] = t.ts.dt.hour.astype("float32")
t["has_identity"] = t.id_01.notna().astype("float32") if "id_01" in t else 0

for c in t.columns:
    if c not in DROP and c != "TransactionID" and not pd.api.types.is_numeric_dtype(t[c]):
        t[c] = t[c].astype("category")

# ---------- labels from closed cases only
cc = pd.read_csv(CC)
def ids(frame):
    return {int(x) for s in frame.txn_ids.dropna() for x in str(s).split("|")}
pos = ids(cc[cc.outcome == "confirmed_fraud"])
cleared = ids(cc[cc.outcome == "cleared"])
in_case = pos | cleared
hist = t.loc[t.ts < "2016-11-01", ["TransactionID"]]
neg_pool = hist[~hist.TransactionID.isin(in_case)]
neg = set(neg_pool.sample(min(NEG_SAMPLE, len(neg_pool)), random_state=SEED).TransactionID) | cleared
lab = t[t.TransactionID.isin(pos | neg)].copy()
lab["y"] = lab.TransactionID.isin(pos).astype(int)
print(f"labelled: {lab.y.sum()} fraud, {(lab.y == 0).sum()} not fraud")

FEATS = [c for c in t.columns if c not in DROP | {"TransactionID", "y"}]
params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=40,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=SEED)

# ---------- --oof: out-of-fold scores for every Jul-Oct transaction (episode tuning + calibration), then exit
if "--oof" in sys.argv:
    from sklearn.model_selection import GroupKFold
    n_rounds = lgb.Booster(model_file="case_memory_model.txt").num_trees()   # same size as the final model
    case_of = {int(x): r.case_id for r in cc.itertuples() for x in str(r.txn_ids).split("|")}
    groups = lab.TransactionID.map(lambda x: case_of.get(x, f"t{x}"))       # a case's txns stay in one fold
    unl = t.loc[(t.ts < "2016-11-01") & ~t.TransactionID.isin(lab.TransactionID), ["TransactionID"] + FEATS]
    del t, hist, neg_pool
    oof, unl_score = np.zeros(len(lab)), np.zeros(len(unl))
    for k, (tr_i, te_i) in enumerate(GroupKFold(5).split(lab, lab.y, groups)):
        m = lgb.train(params, lgb.Dataset(lab.iloc[tr_i][FEATS], lab.y.iloc[tr_i]), num_boost_round=n_rounds)
        oof[te_i] = m.predict(lab.iloc[te_i][FEATS])
        # unlabelled rows were never trained on by any fold: average the 5 fold models
        unl_score += np.concatenate([m.predict(unl.iloc[i:i + 20_000][FEATS]) for i in range(0, len(unl), 20_000)]) / 5
        print(f"fold {k}: AUC {roc_auc_score(lab.y.iloc[te_i], oof[te_i]):.4f}", flush=True)
    print(f"OOF AUC on labelled Jul-Oct: {roc_auc_score(lab.y, oof):.4f} ({n_rounds} trees per fold)")
    out = pd.concat([pd.DataFrame({"TransactionID": lab.TransactionID.values, "oof_score": oof.round(5), "labelled": 1}),
                     pd.DataFrame({"TransactionID": unl.TransactionID.values, "oof_score": unl_score.round(5), "labelled": 0})])
    out.to_csv("derived/oof_scores_jul_oct.csv.gz", index=False, compression="gzip")
    print(f"wrote {len(out)} out-of-fold scores -> derived/oof_scores_jul_oct.csv.gz")
    sys.exit(0)

t = t.loc[t.ts >= "2016-11-01", ["TransactionID"] + FEATS]   # keep only the exam period for scoring; frees ~1 GB
del hist, neg_pool

# ---------- time-split validation: train Jul-Aug, early-stop on Sep, report on Oct (never seen in training)
tr = lab[lab.ts < "2016-09-01"]
va = lab[(lab.ts >= "2016-09-01") & (lab.ts < "2016-10-01")]
te = lab[lab.ts >= "2016-10-01"]
m = lgb.train(params, lgb.Dataset(tr[FEATS], tr.y), num_boost_round=3000,
              valid_sets=[lgb.Dataset(va[FEATS], va.y)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
p = m.predict(te[FEATS], num_iteration=m.best_iteration)
auc, ap = roc_auc_score(te.y, p), average_precision_score(te.y, p)
auc_bank = roc_auc_score(te.y, te.risk_score)
lines = [f"Split: train Jul-Aug n={len(tr)} (fraud={tr.y.sum()}), early-stop Sep n={len(va)} (fraud={va.y.sum()})",
         f"Held-out test (Oct, unseen in training and early stopping): n={len(te)}, fraud={te.y.sum()}",
         f"  case-memory model  AUC={auc:.4f}  AP={ap:.4f}  best_iter={m.best_iteration}",
         f"  bank risk_score    AUC={auc_bank:.4f}  AP={average_precision_score(te.y, te.risk_score):.4f}"]
for thr in (0.3, 0.5, 0.7, 0.85):
    sel = p >= thr
    lines.append(f"  thr {thr}: flagged {sel.sum()}, precision {te.y[sel].mean() if sel.any() else 0:.3f}, recall {te.y[sel].sum() / te.y.sum():.3f}")
imp = pd.Series(m.feature_importance("gain"), FEATS).sort_values(ascending=False).head(25)
lines.append("Top features (gain):\n" + imp.round(0).to_string())
report = "\n".join(lines); print(report)
open("model_report.txt", "w").write(report)

# ---------- final model on all Jul-Oct labels, score Nov-Dec
best_iter = m.best_iteration
del m, tr, va, te, p
final = lgb.train(params, lgb.Dataset(lab[FEATS], lab.y), num_boost_round=max(int(best_iter * 1.1), 50))
final.save_model("case_memory_model.txt")
del lab
scores = [final.predict(t.iloc[i:i + 20_000][FEATS]) for i in range(0, len(t), 20_000)]   # batches keep memory low
out = pd.DataFrame({"TransactionID": t.TransactionID.values, "model_score": np.concatenate(scores).round(4)})
out.to_csv("model_scores_nov_dec.csv.gz", index=False, compression="gzip")
print(f"scored {len(out)} Nov-Dec transactions -> model_scores_nov_dec.csv.gz")