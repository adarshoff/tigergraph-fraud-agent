"""
extract_subset.py - cut transactions.csv down to the slice needed to investigate the 20 cases.

Put this file in the same folder as:
    transactions.csv, identity.csv, case_pack.csv, closed_cases_history.csv
Then run:
    pip install pandas
    python extract_subset.py
Output: subset_transactions.csv.gz and subset_identity.csv.gz (upload both).

What it keeps:
  1. Every transaction of the 20 case-pack customers (all their cards, full history).
  2. Every transaction from a *rare* device profile seen on a flagged transaction
     (shared-device rings, e.g. HHG-014), plus the full history of the cards involved.
  3. Full history of cards listed as connected in closed cases for those customers.
  4. Transactions in the flagged billing regions within +/-3 days of each flagged txn.
V1..V339 are dropped to keep the file small (they stay in your TigerGraph load).
"""
import re
import pandas as pd

TX, ID, CP, CC = "transactions.csv", "identity.csv", "case_pack.csv", "closed_cases_history.csv"
CHUNK = 100_000
RARE_PROFILE_MAX = 400      # device profiles used by more txns than this are "common" (e.g. plain Windows/Chrome)
REGION_WINDOW = pd.Timedelta(days=3)

cp = pd.read_csv(CP)
cc = pd.read_csv(CC)
customers = set(cp.customer_id)

# ---- connected cards from closed cases of the case-pack customers
extra_customers = set()
for cards in cc.loc[cc.customer_id.isin(customers), "connected_card_ids"].dropna():
    extra_customers |= {c.split("-")[0] for c in cards.split("|")}

# ---- device profiles
ident = pd.read_csv(ID)
prof_cols = ["DeviceInfo", "id_30", "id_31", "id_33"]
ident["profile"] = ident[prof_cols].fillna("nan").astype(str).apply(lambda r: " | ".join(r), axis=1)
flagged = set(cp.flagged_txn_id)
flag_profiles = set(ident.loc[ident.TransactionID.isin(flagged), "profile"])
counts = ident.profile.value_counts()
rare = {p for p in flag_profiles if counts.get(p, 0) <= RARE_PROFILE_MAX and p != "nan | nan | nan | nan"}
ring_ids = set(ident.loc[ident.profile.isin(rare), "TransactionID"])
# explicit: anonymous-proxy SM-G935F profile referenced in closed cases CC-2649/2971/2985/3035
g935 = ident.DeviceInfo.fillna("").str.contains("SM-G935F") & ident.id_23.fillna("").str.contains("ANONYMOUS")
ring_ids |= set(ident.loc[g935, "TransactionID"])
print(f"rare flagged profiles: {len(rare)}, ring txns: {len(ring_ids)}")

# ---- flagged regions (from trigger text) with time windows
region_windows = []
for _, r in cp.iterrows():
    m = re.search(r"billing region ([\d.]+)", str(r.trigger_text))
    if m:
        t = pd.Timestamp(r.opened_at)
        region_windows.append((float(m.group(1)), t - REGION_WINDOW, t + REGION_WINDOW))

header = pd.read_csv(TX, nrows=0).columns
keep_cols = [c for c in header if not re.fullmatch(r"V\d+", c)]


def in_region_window(df):
    mask = pd.Series(False, index=df.index)
    ts = pd.to_datetime(df.ts)
    for addr, lo, hi in region_windows:
        mask |= (df.addr1 == addr) & (ts >= lo) & (ts <= hi)
    return mask


# ---- pass 1: target customers, ring txns, region windows
parts = []
for i, ch in enumerate(pd.read_csv(TX, usecols=keep_cols, chunksize=CHUNK, low_memory=False)):
    m = ch.customer_id.isin(customers | extra_customers) | ch.TransactionID.isin(ring_ids) | in_region_window(ch)
    parts.append(ch[m])
    print(f"pass 1 chunk {i}: kept {m.sum()}")
sub = pd.concat(parts)

# ---- pass 2: full history of every customer touched by the ring
ring_customers = set(sub.loc[sub.TransactionID.isin(ring_ids), "customer_id"])
need = ring_customers - customers - extra_customers
print(f"pass 2: fetching full history for {len(need)} ring customers")
if need:
    parts = [sub]
    for ch in pd.read_csv(TX, usecols=keep_cols, chunksize=CHUNK, low_memory=False):
        parts.append(ch[ch.customer_id.isin(need)])
    sub = pd.concat(parts).drop_duplicates("TransactionID")

sub = sub.sort_values("ts")
sub.to_csv("subset_transactions.csv.gz", index=False, compression="gzip")
ident[ident.TransactionID.isin(set(sub.TransactionID))].drop(columns="profile") \
    .to_csv("subset_identity.csv.gz", index=False, compression="gzip")
print(f"done: {len(sub)} transactions, {sub.customer_id.nunique()} customers -> subset_transactions.csv.gz")