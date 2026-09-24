"""
model_prior.py - negative-sampling rate of the case-memory model, for prior correction (docs/DESIGN.md).

The model was trained with NEG_SAMPLE no-case Jul-Oct transactions drawn from a pool of all Jul-Oct transactions
that appear in no closed case. Its raw scores are corrected with r = NEG_SAMPLE / len(pool):
    odds_true = r * p / (1 - p),   p_true = odds_true / (1 + odds_true)
Writes derived/model_prior.json. NEG_SAMPLE is read from train_case_memory_model.py so there is one source of truth.
"""
import json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "train_case_memory_model.py"

neg_sample = int(re.search(r"^NEG_SAMPLE\s*=\s*([\d_]+)", TRAIN.read_text(), re.M).group(1).replace("_", ""))
t = pd.read_csv(ROOT / "transactions.csv", usecols=["TransactionID", "ts"])
cc = pd.read_csv(ROOT / "closed_cases_history.csv", usecols=["txn_ids"])
in_case = {int(x) for s in cc.txn_ids.dropna() for x in str(s).split("|")}
hist = t[t.ts < "2016-11-01"]
pool = int((~hist.TransactionID.isin(in_case)).sum())
out = {"neg_sample": neg_sample, "neg_pool": pool, "r": neg_sample / pool,
       "note": "p_true = r*p / (1 - p + r*p); cleared-case txns were kept at rate 1 (ignored here)"}
(ROOT / "derived" / "model_prior.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
