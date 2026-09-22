# TigerGraph Agentic Fraud Investigation — project brief

Hackathon: TigerGraph × Hacker House Goa 2026 (partner trial). Goal: get selected.
Read `README.md` (dataset README) fully before coding: it contains the Fraud Policy (R1–R10, approval routes,
stop rules) and the exact Answer Format. The answer files are scored field by field against a hidden key.

## Data files (in this folder)
- `transactions.csv` (708 MB, 590,742 rows, 393 Vesta cols + customer_id, ts, channel, risk_score). Read in chunks, float32.
- `identity.csv` (online txns only), `closed_cases_history.csv` (5,565 cases Jul–Oct), `case_pack.csv` (20 exam cases).
- On Windows, Python was blocked from reading files in Downloads (Controlled folder access). Keep everything in this folder.

## Verified findings (do not re-derive, but do re-check with code)
1. **card_id rule** (re-checked by `load_data.py prepare`: matches 14,955/14,955 closed-case txns, 4,665/4,665
   first-fraud txns, 20/20 case-pack flagged txns): `customer_id` = issuer group (= card1).
   `card_id = customer_id + "-K" + n`, where n = dense rank of the customer's distinct `card6` values in order
   **missing → credit → debit** (then "charge card", "debit or credit").
2. **Customers are issuer groups**, not people: some have 10,000+ txns, dozens of regions and hundreds of devices.
   "New region / new device / unusual amount" rules alone fire on almost everything. Do not rely on them alone.
3. **SAR rule** (policy 3a, confirmed by history): report_filed=Yes iff confirmed fraud AND (exposure > $1,000 OR
   shared device/region/other customer's fraud OR undocumented pattern). Cleared cases never have a report.
4. **Undocumented patterns in history** (read analyst_notes):
   a. Device ring: Samsung `SM-G935F Build/NRD90M | Android 7.0 | chrome 62.0 for android | 1920x1080` behind
      `IP_PROXY:ANONYMOUS`, many cardholders (CC-2649, CC-2971, CC-2985, CC-3035, Aug 2016).
   b. Structuring: ~4 online purchases within ~40 min, each just under $500 (CC-3748, 3841, 3907, 4086, 4124).
5. **HHG-014** = second wave of ring 4a: 20 cards used that profile 2016-11-14 → 2016-11-22 (before the case
   opened), ~$3,738 total. C13487-K1 had 2 txns (Nov 15, Nov 22 = 3478561). Apply R6 + R9: name the device,
   CREATE_CASE, FILE_REPORT (L2), ESCALATE_TO_ANALYST, MONITOR_CONNECTED_CARDS for the other 19 cards.
   Only use transactions dated before the case's opened_at.
6. **HHG-006** = structuring 4b on C07297-K1, 2016-11-21 20:00–20:30: txns 3476602 ($478.95), 3476633 ($456.96),
   3476665 ($488.04), 3476682 ($482.12), two new devices (IE11/Win7 and iOS 11.2.1 behind transparent proxy).
   Exposure $1,906.07. pattern=undocumented, R9 → CREATE_CASE, FILE_REPORT, ESCALATE_TO_ANALYST, BLOCK_CARD (L1).
7. **HHG-009**: the R7 (disputed but legitimate) reading is WEAK. Card is almost all product S, small amounts,
   known device, and ~$30 charges appear on Jul 11, Oct 7, Oct 20, Dec 15. But that is irregular, not "same merchant,
   same amount, monthly", and the data has no merchant field, so "same merchant" cannot be shown. Against it: model
   score 0.995 (99.9th pct of Nov–Dec; ≈0.97 after prior correction). Do not default to R7; the model evidence
   outweighs the recurrence. At best `uncertain` + R8, and only if Phase 3 finds a real monthly pattern.
8. **HHG-012**: customer C05876 was cleared before for travel (CC-0003). Region 494 seen 21× before on the card.
9. README: ~half the 20 cases are legitimate; scores > 0.7 are mostly legitimate; `uncertain` earns full credit
   on ambiguous cases if actions follow R1/R8. `fraud_probability` is scored for calibration.
10. A `:00`-seconds timestamp is NOT a reliable seeded-row fingerprint (base rate 1/60). Never cite timestamp
    artifacts as evidence.

## The case-memory model (main accuracy lever)
`train_case_memory_model.py` trains LightGBM only on closed-case labels (positives = confirmed-fraud case txns,
negatives = cleared + sampled no-case Jul–Oct txns). Validation: train Jul–Aug, early-stop on Sep, report on Oct
(never seen). The final model is retrained on all Jul–Oct labels and scores all Nov–Dec txns →
`model_scores_nov_dec.csv.gz`. Full-data result on Oct: **model AUC 0.949 / AP 0.825 vs bank risk_score 0.859 / 0.524**
(the old leaky split, early-stopping on Oct, gave 0.955). Needs ~3 GB of commit memory; this machine has a 2 GB page
file and ~20 GB held by other apps, so the script avoids full-frame copies (see its comments).

Model scores of the 20 flagged txns: `flagged_model_scores.csv`. **HHG-006 scores 0.128 (89.6th pct) and HHG-014
scores 0.368 (95.4th pct), not near zero.** Both are still low in absolute terms, so the model under-weights
rings/structuring and the graph must catch them. This complementarity is the architecture's core idea. Other
notable scores: HHG-008 0.991, HHG-009 0.995, HHG-010 0.018 (bank 0.90), HHG-015 0.008 (bank 0.77), HHG-004 0.027.
**Never use the public Kaggle/IEEE files or isFraud labels: disqualification.**

### Model score → `fraud_probability`: correct for negative downsampling first
Raw `model_score` is NOT a probability. Negatives were downsampled: 80,000 of 402,449 no-case Jul–Oct txns
(r ≈ 0.199; cleared-case txns were kept at rate 1). Correct the prior before use:
`odds_true = r * p / (1 - p)`, `p_true = odds_true / (1 + odds_true)`.
Examples: 0.995 → ≈0.975, 0.368 → ≈0.10, 0.128 → ≈0.028, 0.027 → ≈0.005.
- Compute r from the training script (log len(neg_pool)); don't hard-code it.
- Check calibration on a held-out month scored at its natural prevalence (all Oct txns, not the sampled set), and
  refit (Platt/isotonic) if needed.
- The corrected value is P(txn ends up in a confirmed-fraud case) over all traffic, not over alerts. It is one input
  to `fraud_probability`, combined with graph evidence and the customer's response, never the answer by itself.

### Fraud episodes are defined by neighbouring high-score transactions
The flagged txn is where the alert fired, not the episode (README). Build the episode from same-card txns around the
flagged one (dated before `opened_at`) whose corrected score is high, plus txns linked by the same new device, proxy
or ring, even if those score low. `affected_txn_ids`, `first_suspicious_txn_id` and `exposure_usd` follow from
this set. Tune the time window and threshold on closed cases (their txn_ids spans and n_txns). Use out-of-fold scores
for Jul–Oct txns, because in-sample scores on training txns are leaked.

### Customer denies, but the evidence says legitimate (design; applies to HHG-004 and every customer_report)
The trigger message is the customer's first denial. It always opens a case (3a: every dispute → CREATE_CASE).
`agent/policy.py` then puts the case in one of three branches, deterministically:
- **A. Denial corroborated.** Any independent fraud signal: corrected score ≥ 0.30, card-testing/burst/structuring
  sequence, new device or proxy in the episode, link to a fraud case or ring, or amount/product outside the card's
  history. → R2: BLOCK_CARD (L1 ≤ $2,500, L2 above), CREATE_CASE, plus FILE_REPORT (L2) when 3a applies.
- **B. Matches the card's own recurring pattern.** Same product and amount band, ≥ 3 prior occurrences at a regular
  interval, known device. → R7: CREATE_CASE, VERIFY_WITH_CUSTOMER, WARN_CUSTOMER. Never block.
- **C. Denial contradicted.** No fraud signal and ≥ 2 independent legitimate signals: corrected score ≤ 0.15; device
  profile and region already used on this card without incident; amount/product within the card's normal range;
  no link to fraud cases/rings/shared devices. Because rings and structuring score low (HHG-006, HHG-014), a low
  model score counts only after these graph checks pass.
  Verdict `uncertain`, `fraud_probability` 0.25–0.40 (a real denial keeps it above 0.15).
  Initial: CREATE_CASE (3a), VERIFY_WITH_CUSTOMER with merchant/date/device details (R1: the denial is the only
  fraud signal and p < 0.70, so verify before any block), MONITOR_CARD, ESCALATE_TO_ANALYST (R8: evidence
  conflicts). **No BLOCK_CARD in branch C.**
  Simulated reply, recorded in `evidence_requests`:
  - Strongly legitimate evidence (≥ 3 legitimate signals, including prior use of the exact device profile): assume
    the customer recognises the charge after seeing the details (household member or forgotten purchase) → R3
    CLOSE_NO_FRAUD, verdict `legitimate`, status `closed_legitimate`, exposure 0, no SAR.
  - Otherwise: assume no reply → R4 MONITOR_CARD + DECLINE_TRANSACTION for pending auths, ESCALATE (exposure > $500
    or R8), verdict `uncertain`, status `escalated`.
  - Pick the assumption by rule from the evidence, never case by case to fit an expected answer.
- **Precedence.** If A and B both hold, the evidence conflicts: verdict `uncertain`, R7 actions + ESCALATE_TO_ANALYST
  (R8), and no block until verification comes back. B needs a genuinely regular pattern; HHG-009's irregular $30
  charges probably fail it, which puts HHG-009 in branch A.
HHG-004 (model 0.027, ≈0.005 corrected; bank 0.34; online C, $128.33) is a branch C candidate, but it is decided
only after the Phase 3 graph checks. HHG-008 (0.991) is branch A unless the graph contradicts it.

## Required stack (from the brief)
TigerGraph Savanna (or Community Edition) for graph + vector storage; GSQL + graph algorithms; TigerGraph MCP
(https://github.com/tigergraph/tigergraph-mcp) for agent tools; GraphRAG over policy, patterns, analyst notes and
regulatory docs; a UI. Agent framework: LangGraph. LLM: for reasoning, tool choice and explanations only,
never replacing graph analysis or the policy engine.

## Target repo layout
```
gsql/schema.gsql, gsql/loading_jobs.gsql, gsql/queries/*.gsql
scripts/load_data.py           # pyTigerGraph loader, uses card_id rule
scripts/train_case_memory_model.py
agent/tools.py                 # MCP / pyTigerGraph query wrappers
agent/detectors.py             # ring, structuring, card testing (R5), burst, recurring (R7), region trip vs clone
agent/policy.py                # R1–R10, routes (auto/L1/L2 with $2,500 BLOCK_CARD split), stop rules, SAR rule
agent/graph_workflow.py        # LangGraph: trigger→investigate→assess→request evidence→re-decide→write case→memory
agent/rag.py                   # vector retrieval of policy/patterns/closed-case notes
agent/answer_writer.py         # JSON per README format + validator (every ID must exist in the dataset)
run_cases.py                   # runs all 20 → cases/HHG-0xx.json, writes Case vertices to the graph
app.py                         # Streamlit dashboard
.env.example                   # TG_HOST, TG_USERNAME, TG_PASSWORD, TG_GRAPH, LLM key
```

## Phase 2: graph schema and loading (DONE, loaded on Savanna and verified)
- Savanna auth: `TG_SECRET` from the workspace owner. DB user `adarsh.ai` has no roles.
- The workspace also holds TigerGraph's sample graph `Transaction_Fraud` with global types (incl. `Card`). Keep it,
  and check new type names against `USE GLOBAL LS` before adding them.
- `load_data.py verify` uses live COUNT queries. getVertexCount/getEdgeCount read cached stats that lag for minutes
  after a load. Verified: all 21 vertex/edge counts, 0 phantom vertices, all 20 alerts linked to the right
  txn and card, CC-2649 with its 3 txns.
- GSQL gotchas hit so far:
  - `proxy` is a reserved word.
  - In a multi-target LOAD, WHERE binds to one target only.
  - pyTigerGraph's `gsql()` raises when the query text merely contains "RUN LOADING JOB", so comments are stripped
    before sending.
- `gsql/schema.gsql`: Customer, BankCard (named so to avoid the `Card` type of the Savanna sample graph `Transaction_Fraud`), Transaction, DeviceProfile, EmailDomain, BillingRegion, ClosedCase, Alert
  (case pack), InvestigationCase (the agent's own case memory) + edges (NEXT/PREV per card by ts).
  - IDs are verbatim from the data (region "444.0", txn "3514030").
  - Nullable Vesta fields (dist, C, D, M) are STRING so empty stays "unknown".
  - Per-use identity fields (New/Found, proxy, match status) live on the FROM_DEVICE edge.
  - Vector attributes for RAG come in a later schema change.
- `gsql/loading_jobs.gsql`: TigerGraph parses the CSVs, never pandas.
  - Columns are positional ($N), and `load_data.py` asserts the headers still match those positions.
  - `_` leaves attributes untouched, so `card_id` and `model_score` come from separate small jobs.
- `scripts/load_data.py prepare|schema|jobs|load|verify|all`.
  - `prepare` is local: it reads 7 columns, writes `derived/` (txn_card, txn_next, model_scores,
    expected_counts.json) and validates the card_id rule. It has been run: 19 s.
  - `load` streams line-aligned 32 MB chunks to /ddl (Savanna) or uses `--server-dir` (Community Edition with this
    folder mounted). `--dry-run` has been run; line counts match.
  - `verify` compares counts with expected_counts.json.
- `pyTigerGraph` 2.0.4 is installed; use `python -m pip`, because plain `pip` targets another interpreter.
  Helper scripts live in `scratch/`.

## Phase 3: queries + detectors (DONE; acceptance tests pass)
- 12 installed queries in `gsql/queries/` (install: `python scripts/install_queries.py`, ~3.5 min). All take
  `cutoff` = opened_at. Wrappers: `agent/tools.py`. Detectors: `agent/detectors.py`. Run:
  `python scripts/phase3_run.py` → `derived/phase3_findings.json` plus a summary table.
- The graph algorithm is `GDBMS_ALGO.community.wcc` over a USED_DEVICE projection (card→device, 30 days, profile
  ≤ 30 cards, **anonymous/hidden-proxy links only**).
  - Without the proxy filter, aggregate issuer-group cards act as hubs and make one 1,232-card component.
  - HHG-014's card sits in the largest component: 27 cards.
  - The generated query `GDBMS_ALGO_community_wcc_<hash>` is called over REST.
- Acceptance tests:
  - HHG-014 ring: 20 cards, $3,778.14, 100% anonymous, all before opened_at.
  - HHG-006 structuring: exactly 4 txns, $1,906.07.
- Known limits:
  - The episode threshold (corrected ≥ 0.30) and window (±48 h) are NOT tuned; that needs out-of-fold Jul–Oct scores.
  - `new_device` fires on 11/20 cases (weak signal, finding 2).
  - `similar_cases` is graph-relational only. Pattern-based retrieval (e.g. HHG-006 → CC-3748 structuring history)
    needs the RAG phase.
- pyTigerGraph: pass VERTEX params as 1-tuples `(id,)`. An empty SET param arrives as NULL, so send a placeholder.

## Pre-Phase-4 fixes (done)
- (a) Episode exposure is card-level (CC-2649: $390.04 = its own card's 3 txns; the 23 ring cards are only
  connected). Other ring cards go in connected_card_ids, and the SAR states the ring total. HHG-014 episode:
  2 txns on C13487-K1, $187.33.
- (b) `signature_cases` detector + `case_signatures` query: matches closed cases by the signature in their
  transactions (structuring / card testing / same device behind a proxy), not by note text. The query is NOT
  INSTALLED yet (Savanna was down).
- (c) OOF: `python train_case_memory_model.py --oof` → `derived/oof_scores_jul_oct.csv.gz` (5-fold GroupKFold by
  case, AUC 0.964). `scripts/tune_episode.py`:
  - ±48 h / corrected ≥ 0.30 is the best of the grid (F1 0.897, precision 0.978, recall 0.868).
  - Isotonic calibration → `derived/calibration.json`. It holds within bank ≥ 0.7 / < 0.7 / in-person / online
    subgroups, so risk triggers need no extra prior.
- (d) HHG-013's 9-card WCC cluster is NOT a ring: 8 generic desktop profiles (IE11/Chrome), 2–3 cards each, chained
  via aggregate hub cards. HHG-013's own txn came from a different device with no proxy.
- History facts used by the policy:
  - Customer-reported cases: 4,665/4,665 were confirmed fraud.
  - Model-alert cases (bank ≥ 0.81): 900/900 were cleared (travel 716, new phone 158, confirmed purchase 26).
  - In-person fraud: region new → out_of_region_use; region known → account_takeover.
  - Online fraud: id_15 New → cnp_new_device; otherwise card_not_present_fraud.

## Phase 4: policy (DONE live; 50 unit tests pass)
- Live run: `python scripts/phase4_live.py` (install + HHG-006 check + all 20 cases).
  - Policy-only changes: `python scripts/phase4_decisions.py --from-findings` reuses `derived/phase4_findings.json`.
  - Result: 11 fraud, 8 legitimate, 1 uncertain (HHG-004). SAR only for HHG-006 and HHG-014.
- signature_cases: HHG-006 → CC-3748/3841/3907/4086/4124 (+CC-1949 at 100% coverage, CC-0447/4741 at 80%);
  HHG-014 → CC-2649/2985. A match needs coverage ≥ 50% (share of the old case's txns the signature explains).
- Bank-score alerts (≥ 0.7) are ALWAYS verified before a block (history: 900/900 verified and cleared). A fraud
  verdict from a simulated denial is capped at 0.85 and carries the history explanation.
- `agent/policy.py`: log-odds of calibrated model + denial prior (0.85, capped) + detector weights → probability.
  - Paths: pattern (ring/structuring/testing), denial branches A/B/C and weak, risk (stop-high / stop-low /
    VERIFY with a rule-chosen simulated reply: ≥ 0.60 deny, ≤ 0.35 confirm, else no reply → R4).
  - Tests: `python -m pytest tests -q`.
- `scripts/phase4_decisions.py [--provisional]`. The provisional table used saved Phase 3 findings (no
  profile_fit, no signature_cases). Live run still to do: install case_signatures, rerun detectors, rerun decisions.
- Policy revisions (48 tests pass):
  - Probabilities are clamped to [0.03, 0.97]. A simulated denial adds +2.0 log-odds, a confirmation −2.5.
  - Replies say "travelling" only when the region is new to the card; the device is named from the identity
    DeviceType (card_window now returns it; reinstall needed).
  - No DECLINE on a disputed, already-cleared charge.
  - Bank-score alerts (≥ 0.7) called fraud carry an `explanation` citing the 900 cleared alerts and the
    bank ≥ 0.7 calibration table (`calibration.json` → `bank_ge_0_7`).
- **Live run = `python scripts/phase4_live.py`**: installs case_signatures + card_window, checks that HHG-006
  retrieves CC-3748/3841/3907/4086/4124, then runs the decisions live.
- Savanna workspace `tg-f6c439a6…` has auto-start disabled. When stopped, every endpoint returns 500
  "Auto start is not enabled for this workspace". Start it from the console before any graph step.

## Phase 5: MCP + RAG + LangGraph + answer files (DONE; 20/20 valid)
- **Run:** `python run_cases.py` (all 20 through MCP, opened_at order) → `cases/HHG-0xx.json`,
  `derived/run_summary.json`. `--only HHG-006,HHG-014`, `--direct` (bypass MCP for debugging).
- **MCP:** `pip install tigergraph-mcp` (1.0.3, pulls tigergraphx; it downgraded langchain-community to 0.3.31).
  `agent/mcp_tools.py` starts it over stdio: `python -c "from tigergraph_mcp.main import main; main()"
  --env-file .env --transport stdio` (the package has NO `__main__`), and calls
  `tigergraph__run_installed_query`, `tigergraph__get_node`, `tigergraph__add_node`, `tigergraph__add_edges`.
  MCPGraphTools subclasses GraphTools, so detectors are unchanged; results verified identical to REST.
  - VERTEX params travel as a 1-element list; a plain string makes pyTigerGraph retry over GET.
  - add_edges wants FLAT dicts: `{"source_type", "source_id", "target_type", "target_id", **attrs}`. A nested
    "attributes" key silently writes NOTHING (the first run wrote 0 edges).
- **RAG:** `python -m agent.rag build|test`. 5,607 DocChunks (20 policy, 5 patterns, 17 regulatory, 5,565 case
  notes) with TF-IDF+SVD 256-dim vectors (no embedding API key, so embeddings are deterministic and offline),
  stored as a TigerGraph vector attribute, searched by `rag_search` (GSQL `vectorSearch`, SYNTAX v3, LIST<float>).
  ABOUT_CASE links note chunks to their ClosedCase. Each investigation adds its own summary chunk (memory).
- **Workflow:** `agent/graph_workflow.py` (LangGraph): trigger → investigate → assess → request_evidence →
  re_decide → explain → write_case → memory. The policy computes initial+final in one deterministic pass, so
  re_decide reports the transition instead of recomputing it.
- **LLM (`agent/llm.py`), two jobs only; decisions stay in policy.py:**
  1. `choose_tools`: after the standard investigation it may request ≤ 3 more detector runs from
     `Detectors.EXTRA_TOOLS` (region_check, recurring_check, device_ring, similar_cases, structuring,
     card_testing) with parameters clamped to safe ranges and a reason each. The workflow node `extra_tools` runs
     them, rebuilds the dependent findings, and the policy then re-decides. Requests, clamped params, reasons and
     results go into `case.evidence` as `ref: llm_tool:<tool>`.
  2. `write_case_text` / `sar_narrative`: summary, uncertainty note, document-evidence claims (each citing a
     retrieved chunk id, `ref: rag:<chunk>`; a claim citing anything else is dropped) and the SAR narrative.
     Template writer remains the fallback on any error.
  - Provider: GROQ_API_KEY in .env, `openai/gpt-oss-120b` (the llama models are not available to this key),
    temperature 0 **plus seed 7** — temperature alone is not reproducible on Groq.
  - Seeded run: 20/20 valid, ~81k tokens (3.3k–6.6k per case), 299 tool calls, 7 extra tool runs over 5 cases,
    0 template fallbacks. None of the extra runs changed a finding.
- **Answers:** `agent/answer_writer.py` builds and validates (fields, enums, sar.file vs FILE_REPORT, legitimate ⇒
  no txns/exposure/report, and every id checked against the CSVs). 20/20 valid; 279 tool calls, 282 s total.
- Graph memory after the run: 20 InvestigationCase + 20 INVESTIGATES, 21 CASE_TXN, 39 CASE_CARD, 1 CASE_DEVICE,
  65 SIMILAR_TO, 20 investigation DocChunks.

## Phase 6: web console (API done + 17 tests; UI built; live capture pending a running workspace)
- **Run:** `python -m uvicorn api.main:app --port 8000` and `cd web && npm run dev` (Vite proxies /api → 8000).
- `api/` (FastAPI): /cases, /cases/{id}, /graph, /ring, /burst, /similar, /memory, /approval (GET+POST),
  /stream (SSE). `api/backend.py` reads decisions from cases/*.json + derived/case_findings.json; it never
  recomputes one. Tests: `tests/test_api.py` (fake graph, no TigerGraph needed).
  - Approvals write back to InvestigationCase (`gsql/schema_phase6.gsql` added approval_status / approvals /
    approved_at). Status is derived: pending → partially_approved → approved, or rejected.
  - A circuit breaker (GRAPH_RETRY_S) stops retrying a dead graph on every request: /cases went 5.8 s → 0.08 s
    with Savanna down. Graph-backed views degrade (`graph_error`) instead of 500.
  - `run_cases.py` now also writes `derived/case_findings.json` (findings + retrieved chunks) for the UI.
- `web/` (Vite + React + TS + Tailwind + Framer Motion + Cytoscape + Recharts). Product name **Sentinel**, small
  "Built on TigerGraph" badge, no TigerGraph logo. Screens: Queue, Case detail (evidence timeline, before/after
  actions with the simulated reply between them, detectors, LLM tool choices, similar cases, citations, SAR
  preview, approval panel), Graph explorer (ring + time slider + burst chart), Live investigation (SSE), Memory.
- Screenshots: `python scratch/shot.py <path> <out.png> [selector] [ms] [clicks...]` (needs
  MSYS_NO_PATHCONV=1 in Git Bash; `domcontentloaded`, not networkidle — Vite's HMR socket never idles).
- Gotchas: `pkill` does not kill the server on Windows — stop it by port with Get-NetTCPConnection. The SSE
  evidence_request event renames the request's own `type` to `request_type` or it overwrites the event type.
- **Groq rate limits (diagnosed):** the free tier has TWO buckets. 8,000 **tokens per minute** (visible in the
  response headers) and 200,000 **tokens per day**, which refills continuously at ~2.3 tokens/s. The 429s that
  produced template prose were the DAILY bucket, not the per-minute one. `agent/llm.py` now:
  - talks to Groq over plain HTTP (`_GroqDirect`) because langchain_groq hides the rate-limit headers;
  - throttles from `x-ratelimit-remaining-tokens` instead of estimating (`_TokenBudget.sync`);
  - parses "try again in 5m44.736s" (`_parse_reset` handles ms/s/m/h) and waits it out, up to RETRY_MAX_S = 2700,
    rather than falling back to the template after a short backoff.
  A full 20-case run costs ~80k tokens, so it fits one day's bucket only if nothing else is spent that day.
- **`run_cases.py --only` used to clobber the derived files** for every case it did not run (`merge_json` fixes it).
  `--findings-only` rebuilds `derived/case_findings.json` + `run_summary.json` from the graph without rewriting the
  answer files or calling the LLM; it keeps each case's recorded stats and extras.
- **Replay mode:** every live run through the API is recorded to `derived/runs/<case>.json` (each event with its
  offset). `GET /api/cases/{id}/stream?mode=replay&speed=2` streams it back with no graph calls and no tokens;
  the Live screen defaults to replay so the demo is free. `GET /api/runs` lists what is recorded.
- **The queue was reading approvals one vertex at a time** (~8 s for /api/cases; pyTigerGraph's getVerticesById
  loops per id). `Backend.all_approvals` now runs ONE interpreted query (0.58 s) with a 3 s cache that writes
  invalidate: /api/cases is 0.73 s warm.
- Approval flow verified end to end on 2026-09-22: clicking "Approve L1" on HHG-006 in the browser wrote
  `approval_status=partially_approved` + the BLOCK_CARD entry to InvestigationCase CASE-2016-006, and it survived
  an API restart. FILE_REPORT (L2) stays pending, so the status is correctly partial.
- **Approvals are the analyst's input, so no test may leave one behind.** `python scripts/reset_approvals.py`
  reports what is set (dry run) and `--apply` clears every InvestigationCase back to pending (`--keep ID` spares
  one). Run it before a submission or a demo; after the last run the queue reads 20/20 pending.
- A live run holds the backend's graph lock for its whole duration. Reads now wait LOCK_WAIT_S (0.5 s) and then
  serve the cached approvals, so the queue and the case dropdown stay responsive mid-run instead of freezing.
- Recorded run committed for the demo: `derived/runs/HHG-014.json` (37 events, 112 s, 6,547 tokens when recorded).
  `.gitignore` whitelists `derived/runs/*.json` so a rehearsal needs no quota. Replay reproduces the live screen
  exactly: same steps, same event feed, same decision panel.
- The graph explorer has a time slider on BOTH panels: the ring (cards appearing one use at a time, HHG-014) and
  the burst timeline (HHG-006's 4 structuring charges revealing against normal traffic, running total $1,906.07).
- `agent/llm.py`: LLMWriter.summary delegates to write_case_text, so the template fallback must call
  `TemplateWriter.summary(self, ...)` explicitly or it recurses (this crashed a full run once).

## Rules for working
- Policy decisions come from `agent/policy.py` (deterministic code), not from the LLM. The LLM writes summaries,
  evidence claims and SAR narratives.
- Every case file must have both `initial` and `final` actions and `what_changed`. Simulated customer and analyst
  replies go in `evidence_requests` with the stated assumption.
- Record real `tool_calls`, `tokens`, `latency_s`.
- Validate all 20 JSON files against the README field list before calling anything done.
- Work phase by phase; show results and wait for confirmation between phases.
