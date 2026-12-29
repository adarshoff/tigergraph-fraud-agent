# Sentinel: a graph-based fraud investigation agent

Sentinel investigates card-fraud alerts the way an analyst would. It takes an alert, pulls the
card's history, devices, regions and similar closed cases out of a TigerGraph graph, decides
what kind of fraud it is (if any), how far it goes and what the bank should do next, and
records who has to approve each action. It knows when it needs more evidence before it
decides, and it writes every investigation back into the graph as case memory for the next one.

The design rule is that **the language model never makes the decision.** Detection, fraud
probability, approval routing and the decision to file a suspicious activity report are
deterministic code. The model is allowed two jobs only: asking for up to three extra detector
runs, with parameters clamped to safe ranges, and writing the case summary and report prose,
where every claim must cite a retrieved document chunk or it is dropped.

<p align="center"><img src="docs/screenshots/case_detail.png" alt="Case detail screen with evidence timeline, actions before and after the evidence request, and the approval panel" width="820"></p>

## What it does

- **Investigates 20 alerts end to end** through the TigerGraph MCP server: case record,
  suspicious activity report where the policy requires one, and next best actions with their
  approval route (`auto`, team lead or fraud manager), before and after the evidence it asked for.
- **Finds patterns that per-transaction scores miss.** A device ring (20 cards behind one
  anonymous-proxy device profile, $3,778.14) and a structuring burst (four online purchases just
  under $500 in 30 minutes, $1,906.07) both score low on the transaction model. Graph
  detectors catch them.
- **Learns from closed cases.** A LightGBM model trained only on the bank's closed-case labels,
  plus signature matching that links a new case to old ones by the shape of their
  transactions, not by note text.
- **Asks before it acts.** A customer's denial with no independent fraud signal leads to
  verification, monitoring and escalation, never a card block.
- **Keeps a person in charge.** A web console shows the queue, each case's evidence and
  reasoning, the ring and burst on a time slider, and an approval panel that writes the
  analyst's decision back to the graph.

## How it works

```
alert ──► investigate ──► assess ──► request evidence ──► re-decide ──► explain ──► write case ──► memory
          12 GSQL          policy     simulated reply       policy        LLM prose     answer file     case vertex +
          queries,         engine     (chosen by rule        engine        citing        validated       summary chunk
          detectors,       (no LLM)   from the evidence)    (no LLM)      retrieved     against the     for the next
          WCC ring                                                         chunks        dataset         investigation
```

| Part | What it is |
|---|---|
| Graph | TigerGraph Savanna: customers, cards, 590,742 transactions, device profiles, email domains, billing regions, 5,565 closed cases, alerts and the agent's own investigation cases |
| Detectors (`agent/detectors.py`) | Device ring (weakly connected components over card–device links behind anonymous proxies), structuring, card testing, bursts, recurring charges, region trip vs clone |
| Case-memory model (`train_case_memory_model.py`) | LightGBM on closed-case labels only, corrected for negative downsampling and isotonic-calibrated |
| Policy engine (`agent/policy.py`) | The fraud policy's rules R1–R10, approval routes, stop rules and the report rule, as deterministic code |
| Retrieval (`agent/rag.py`) | 5,607 chunks of policy, patterns, regulatory references and closed-case notes, stored as TigerGraph vectors |
| Workflow (`agent/graph_workflow.py`) | LangGraph, calling TigerGraph through MCP |
| Answers (`agent/answer_writer.py`) | Builds each answer file and checks every field, enum and cited ID against the dataset |
| Console (`api/`, `web/`) | FastAPI with live and replayed investigation streams; React, Cytoscape and Recharts |

## Results

- **Case-memory model vs the bank's own risk score**, on October, a month held out from
  training and early stopping: **AUC 0.949 vs 0.859, average precision 0.825 vs 0.524**
  (`model_report.txt`).
- **Episode tuning** on out-of-fold scores from July to October: ±48 hours around the alert at
  calibrated probability ≥ 0.30 was the best setting on the grid (F1 0.897, precision 0.978,
  recall 0.868).
- **All 20 answer files validate** against the answer format, with every transaction, card and
  case ID checked against the dataset. Verdicts: 11 fraud, 8 legitimate, 1 uncertain; reports
  filed for the ring and the structuring case only.
- **The model stayed in its lane.** In the seeded run recorded in `docs/DESIGN.md`, it
  requested 7 extra detector runs over 5 cases; none of them changed a finding.

The answer key is hidden, so these results say nothing about how many verdicts are correct.

## Running it

You need a TigerGraph workspace (Savanna or Community Edition), Python 3.11, Node 20 and,
for the written explanations, a Groq API key. Without the key, a template writer produces the prose.

```bash
cp .env.example .env                         # TG_HOST, TG_USERNAME, TG_PASSWORD, TG_GRAPH, GROQ_API_KEY
python scripts/load_data.py all              # schema, loading jobs, load and verify
python scripts/install_queries.py            # 12 GSQL queries, about 3.5 minutes
python train_case_memory_model.py            # model scores for November and December
python -m agent.rag build                    # retrieval corpus in the graph
python run_cases.py                          # all 20 cases through MCP -> cases/HHG-0xx.json
python -m pytest tests -q                    # policy and API tests (no graph needed)
```

Console: `python -m uvicorn api.main:app --port 8000`, then `cd web && npm install && npm run dev`.
A recorded run of the ring case is committed, so the live screen can replay it with no graph
calls and no tokens.

The data files are not in the repository. The dataset, the fraud policy and the answer format
are described in [`docs/TASK.md`](docs/TASK.md). Engineering notes, including what went wrong,
are in [`docs/DESIGN.md`](docs/DESIGN.md).

## Limitations

- **Customers are issuer groups, not people.** Some have more than 10,000 transactions, so
  "new device" or "new region" signals fire on most cases and count for little on their own.
- **Customer and analyst replies are simulated.** The policy picks the assumed reply by rule
  from the evidence and records it in the case file; it is never chosen per case.
- **One graph, one month of alerts.** The detectors and thresholds were tuned on this dataset
  and have not been tested on another bank's data.
- **Python dependencies are not pinned** in a requirements file yet.
- **The free Groq tier limits a full run** to about one per day (about 80,000 tokens).

## Data

IEEE-CIS Fraud Detection dataset, Vesta Corporation, via the IEEE Computational Intelligence
Society. Customers, calendar, channel, risk scores, closed cases and the case pack were added
by TigerGraph. The data is anonymized by its publisher.
