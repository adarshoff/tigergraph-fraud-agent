"""
agent/rag.py - GraphRAG over the policy, the known patterns, the regulatory references and the closed-case notes.

    python -m agent.rag build      # build the corpus, fit embeddings, upsert DocChunk vertices into TigerGraph
    python -m agent.rag test       # retrieve for a few sample contexts

Embeddings are TF-IDF + truncated SVD (scikit-learn), 256 dimensions, L2-normalised: deterministic, offline and
reproducible, which matters because no embedding API key is configured. The model is saved to
derived/rag_model.joblib so retrieval at run time embeds a query exactly as the corpus was embedded. The vectors
live in TigerGraph as a DocChunk vector attribute and are searched with GDBMS vectorSearch (cosine).

Retrieval is by case context: trigger text, channel, product, amount, what the detectors found, the pattern and the
region/device facts are turned into one query string; policy/pattern/regulatory chunks and past case notes are
retrieved separately so a case always gets both the rule text and the bank's own precedent.
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "derived" / "rag_model.joblib"
CORPUS_FILE = ROOT / "derived" / "rag_corpus.json"
DIM = 256


# ---------------------------------------------------------------- corpus
def build_corpus():
    """README policy sections + the five patterns + regulatory references + one chunk per closed case."""
    chunks = []
    readme = (ROOT / "docs" / "TASK.md").read_text(encoding="utf-8")

    # policy rules R1-R10 and the numbered policy sections, each its own chunk
    for m in re.finditer(r"\*\*(R\d+)\.\s*([^*]+)\*\*(.*?)(?=\n\*\*R\d+\.|\n###|\n---)", readme, re.S):
        chunks.append({"chunk_id": f"policy:{m.group(1)}", "doc_type": "policy", "source": "README Fraud Policy",
                       "title": f"{m.group(1)} {m.group(2).strip()}", "ref": m.group(1),
                       "text": f"{m.group(1)}. {m.group(2).strip()} {' '.join(m.group(3).split())}"})
    for m in re.finditer(r"\n### (\d+[a-z]?\.[^\n]+)\n(.*?)(?=\n### |\n---)", readme, re.S):
        title = m.group(1).strip()
        chunks.append({"chunk_id": f"policy:section:{title.split('.')[0]}", "doc_type": "policy",
                       "source": "README Fraud Policy", "title": title, "ref": title.split(".")[0],
                       "text": f"{title}: {' '.join(m.group(2).split())}"})

    # the five known fraud patterns
    for m in re.finditer(r"\*\*(\d)\.\s*([^*]+)\*\*\s*(.*?)(?=\n\*\*\d\.|\n##)", readme, re.S):
        n, name, body = m.group(1), m.group(2).strip(" ."), " ".join(m.group(3).split())
        if len(body) > 40:
            chunks.append({"chunk_id": f"pattern:{n}", "doc_type": "pattern", "source": "README known patterns",
                           "title": name, "ref": f"pattern {n}", "text": f"{name}: {body}"})

    # regulatory references (title + publisher + URL)
    section = readme[readme.index("## Regulatory references"):readme.index("## Things to know")]
    org = ""
    for line in section.splitlines():
        if line.startswith("**"):
            org = line.strip("* ")
        m = re.match(r"- \[(.+?)\]\((\S+)\)(.*)", line.strip())
        if m:
            chunks.append({"chunk_id": f"reg:{len(chunks)}", "doc_type": "regulatory", "source": org,
                           "title": m.group(1), "ref": m.group(2),
                           "text": f"{org}: {m.group(1)}. {m.group(3).strip(': ')} {m.group(2)}"})

    # one chunk per closed case: the analyst note plus its outcome, pattern, exposure and actions
    cc = pd.read_csv(ROOT / "closed_cases_history.csv")
    for r in cc.itertuples():
        chunks.append({"chunk_id": f"case:{r.case_id}", "doc_type": "case_note", "source": "closed_cases_history",
                       "title": f"{r.case_id} {r.outcome} / {r.pattern}", "ref": r.case_id,
                       "text": (f"{r.case_id}: outcome {r.outcome}, pattern {r.pattern}, "
                                f"{r.n_txns} transactions, exposure ${r.exposure_usd:,.2f}, "
                                f"actions {r.actions_taken}, report filed {r.report_filed}. {r.analyst_notes}")})
    return chunks


def fit_embeddings(chunks, dim=DIM):
    texts = [f"{c['title']} {c['text']}" for c in chunks]
    model = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True),
        TruncatedSVD(n_components=dim, random_state=7),
        Normalizer(copy=False))
    vectors = model.fit_transform(texts)
    return model, vectors.astype(float)


# ---------------------------------------------------------------- index
class RagIndex:
    """Embeds a query the same way the corpus was embedded and retrieves DocChunks with TigerGraph vectorSearch."""

    def __init__(self, tools, model_file=MODEL_FILE):
        self.tools = tools
        self.model = load(model_file)

    def embed(self, text):
        return [round(float(x), 6) for x in self.model.transform([text])[0]]

    def search(self, text, k=5, doc_types=()):
        res = self.tools._run("rag_search", {"query_vector": self.embed(text), "k": k,
                                             "doc_types": list(doc_types) or []})
        hits, dist = [], {}
        for block in res:
            for key, val in block.items():
                if key == "distances" and isinstance(val, dict):
                    dist = val
                elif isinstance(val, list):
                    hits = [{"chunk_id": v["v_id"], **{a: b for a, b in v["attributes"].items() if a != "emb"}}
                            for v in val if isinstance(v, dict) and "v_id" in v]
        for h in hits:
            h["distance"] = round(float(dist.get(h["chunk_id"], 0)), 4)
        return sorted(hits, key=lambda h: h["distance"])

    def for_case(self, ctx, findings, decision, k_policy=4, k_cases=4):
        """Retrieve rule text and past-case precedent for one investigation."""
        f = ctx.get("flagged", {})
        fired = [n for n, v in findings.items() if (v.get("fired") if isinstance(v, dict) else v.fired)]
        query = (f"{ctx.get('trigger_text', '')} {f.get('channel', '')} product {f.get('product_cd', '')} "
                 f"amount ${f.get('amount', 0):,.2f} region {f.get('addr1', '')} "
                 f"detectors: {', '.join(fired)}; verdict {decision.verdict}; pattern {decision.pattern}; "
                 f"{'; '.join(t for _, t in decision.fraud_signals + decision.legit_signals)}")
        return {"policy": self.search(query, k_policy, ("policy", "pattern", "regulatory")),
                "cases": self.search(query, k_cases, ("case_note",)), "query": query}


# ---------------------------------------------------------------- build / upsert
def upsert_chunks(conn, chunks, vectors, batch=500):
    total = 0
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = vectors[i:i + batch]
        data = {c["chunk_id"]: {**{k: c[k] for k in ("doc_type", "source", "title", "ref", "text")},
                                "emb": [round(float(x), 6) for x in v]} for c, v in zip(part, vecs)}
        total += conn.upsertVertices("DocChunk", [(k, v) for k, v in data.items()])
        print(f"  upserted {total}/{len(chunks)}", flush=True)
    return total


def link_case_notes(conn, chunks, batch=1000):
    edges = [(c["chunk_id"], c["ref"]) for c in chunks if c["doc_type"] == "case_note"]
    n = 0
    for i in range(0, len(edges), batch):
        n += conn.upsertEdges("DocChunk", "ABOUT_CASE", "ClosedCase", [(a, b, {}) for a, b in edges[i:i + batch]])
    return n


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    from agent.tools import GraphTools, connect
    if cmd == "build":
        chunks = build_corpus()
        by_type = pd.Series([c["doc_type"] for c in chunks]).value_counts().to_dict()
        print("corpus:", len(chunks), by_type)
        model, vectors = fit_embeddings(chunks)
        dump(model, MODEL_FILE)
        CORPUS_FILE.write_text(json.dumps([{k: v for k, v in c.items() if k != "text"} for c in chunks], indent=1))
        conn = connect()
        print("upserting DocChunk vertices with embeddings ...")
        print("vertices:", upsert_chunks(conn, chunks, vectors), "| ABOUT_CASE edges:", link_case_notes(conn, chunks))
    elif cmd == "test":
        idx = RagIndex(GraphTools())
        for q in ("four online purchases just under $500 within forty minutes on one card",
                  "cardholder travelled to another billing region, card present",
                  "when must a suspicious activity report be filed"):
            print(f"\nQ: {q}")
            for h in idx.search(q, 4):
                print(f"  {h['distance']:.3f} [{h['doc_type']}] {h['title'][:70]} :: {h['text'][:90]}")


if __name__ == "__main__":
    main()
