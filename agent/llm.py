"""
agent/llm.py - the LLM layer: bounded tool selection and grounded explanations.

The LLM never decides anything. agent/policy.py fixes the verdict, probability, pattern, actions, routes and the
report decision; the LLM has exactly two jobs:

  1. Bounded tool selection (choose_tools): after the standard investigation it may request up to MAX_EXTRA_TOOLS
     more detector runs, from an allow-list, with parameters clamped by agent/detectors.py, each with a stated
     reason. It chooses WHICH evidence to gather, never what the evidence says. Choices and reasons are recorded
     in the case file, and the policy then re-decides deterministically on whatever findings exist.
  2. Grounded explanation (write_case_text, sar_narrative): the summary, an uncertainty note, document-evidence
     claims and the SAR narrative, written from the decision plus the retrieved RAG context. A claim citing a
     source the retrieval did not return is dropped.

Providers are detected from the environment, in order: ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY (model from
GROQ_MODEL, default openai/gpt-oss-120b). With no key, or on any LLM error, TemplateWriter produces the text
deterministically, so the pipeline still runs offline; `tokens` is then 0.
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAX_EXTRA_TOOLS = 3        # the LLM may request at most this many additional detector runs
RETRY_BASE_S, RETRY_MAX_S = 8, 2700  # backoff for provider rate limits before giving up to the template.
# The free tier also has a TOKENS-PER-DAY bucket that refills at ~2.3 tokens/s, so a legitimate wait can be
# tens of minutes; honour whatever delay the provider states rather than falling back to template prose.
# Groq's free tier is a TOKENS-PER-MINUTE budget (8,000 for openai/gpt-oss-120b) that resets each minute, and one
# of our prompts is 3-4k tokens. Pace the calls to stay inside it instead of firing and retrying on 429.
TPM_BUDGET = int(os.environ.get("LLM_TPM_BUDGET", "8000"))
TPM_WINDOW_S = 60


def _retry_after(text):
    """Groq puts the wait in the message: "Please try again in 7.86s" or "in 5m44.736s" (the daily bucket)."""
    m = re.search(r"try again in ([\dhms.]+)", text or "")
    got = _parse_reset(m.group(1)) if m else None
    return got + 1 if got else None

SYSTEM = """You are a bank fraud analyst working on an investigation that has already been decided.
Rules:
- Never change or question the verdict, probability, pattern, actions or the report decision you are given.
- Use only the facts supplied (transaction ids, dates, amounts, devices, cards, cited cases). Invent nothing.
- Plain, precise English. No marketing words, no hedging beyond what the evidence states.
- Amounts as $1,234.56, dates as YYYY-MM-DD."""


def _fmt_money(x):
    return f"${x:,.2f}"


def _parse_reset(text):
    """Groq writes the bucket's refill time as "577ms", "7.86s" or "1m30s"."""
    if not text:
        return None
    total, seen = 0.0, False
    for value, unit in re.findall(r"([\d.]+)(ms|m|s|h)", text):
        total += float(value) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
        seen = True
    return total if seen else None


class _TokenBudget:
    """Throttle: never start a call that would exceed the provider's tokens-per-minute budget.

    Estimating what a call will cost is too coarse to stay inside an 8,000/minute bucket (gpt-oss spends
    reasoning tokens too), so once a response has reported `x-ratelimit-remaining-tokens` the budget follows
    that number instead and only falls back to the sliding-window estimate before the first reply.
    """

    def __init__(self, budget=TPM_BUDGET, window=TPM_WINDOW_S):
        self.budget, self.window, self.spent = budget, window, []
        self.remaining, self.full_at = None, 0.0

    def sync(self, remaining, reset_s):
        """Record what the provider itself says is left, and when the bucket is full again."""
        self.remaining = remaining
        self.full_at = time.time() + (reset_s if reset_s is not None else self.window)

    def wait_for(self, need):
        need = min(need, int(self.budget * 0.95))
        if self.remaining is not None:
            while self.remaining < need:
                sleep = max(self.full_at - time.time(), 0) + 1
                print(f"  LLM budget: {self.remaining:,} tokens left of {self.budget:,}, need ~{need:,}; "
                      f"waiting {sleep:.0f}s", flush=True)
                time.sleep(sleep)
                self.remaining = self.budget          # the bucket is full again after its reset
            return
        while True:
            now = time.time()
            self.spent = [(t, n) for t, n in self.spent if now - t < self.window]
            used = sum(n for _, n in self.spent)
            if used + need <= self.budget * 0.95 or not self.spent:
                return
            sleep = self.window - (now - self.spent[0][0]) + 0.5
            print(f"  LLM budget: {used:,}/{self.budget:,} tokens this minute, waiting {sleep:.0f}s", flush=True)
            time.sleep(max(sleep, 1))

    def record(self, tokens):
        self.spent.append((time.time(), tokens))
        if self.remaining is not None:
            self.remaining = max(self.remaining - tokens, 0)


class _GroqDirect:
    """Groq over plain HTTP, so the rate-limit headers are visible.

    langchain_groq hides the response headers, and they carry the only exact statement of how much of the
    tokens-per-minute bucket is left. Same interface as ChatGroq.invoke for the one call site below.
    """

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model, budget, seed=7, temperature=0):
        import requests
        self._requests = requests
        self.model, self.budget, self.seed, self.temperature = model, budget, seed, temperature
        self.key = os.environ["GROQ_API_KEY"].strip()

    def invoke(self, messages, max_tokens=700):
        role = {"system": "system", "human": "user", "user": "user"}
        body = {"model": self.model, "temperature": self.temperature, "seed": self.seed,
                "max_tokens": max_tokens,
                "messages": [{"role": role.get(r, r), "content": c} for r, c in messages]}
        r = self._requests.post(self.URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120)
        rem = r.headers.get("x-ratelimit-remaining-tokens")
        if rem is not None:
            self.budget.sync(int(rem), _parse_reset(r.headers.get("x-ratelimit-reset-tokens")))
        if r.status_code != 200:
            # the Retry-After header is the authoritative delay; restate it in the message the retry loop parses
            after = r.headers.get("retry-after")
            hint = f" Please try again in {after}s." if after else ""
            raise RuntimeError(f"Error code: {r.status_code} - {r.text[:400]}{hint}")
        data = r.json()
        return _Reply(data["choices"][0]["message"].get("content") or "",
                      {"total_tokens": data.get("usage", {}).get("total_tokens", 0)})


class _Reply:
    def __init__(self, content, usage_metadata):
        self.content, self.usage_metadata = content, usage_metadata


class TemplateWriter:
    """Deterministic writer: used when no LLM key is configured, and as the fallback when a call fails."""
    provider = "template (no LLM key configured)"
    tokens = 0
    fallbacks = 0

    # ---------------------------------------------------------------- 1. tool selection (asks for nothing)
    def choose_tools(self, ctx, decision, findings, allowed):
        return []

    # ---------------------------------------------------------------- 2. explanation
    def write_case_text(self, ctx, decision, findings, rag, extras):
        # TemplateWriter.summary explicitly: a subclass whose summary() delegates back here would recurse
        return {"summary": TemplateWriter.summary(self, ctx, decision, findings, rag), "uncertainty": "",
                "evidence": []}

    def summary(self, ctx, decision, findings, rag):
        f = ctx["flagged"]
        fired = [k for k, v in findings.items() if v.get("fired") and k not in ("episode", "similar_cases",
                                                                                "signature_cases")]
        bits = [f"{ctx['case_id']}: {ctx['trigger_type'].replace('_', ' ')} on {ctx['card_id']} for "
                f"{_fmt_money(f['amount'])} ({f['channel']}, product {f['product_cd']}) on {str(f['ts'])[:10]}."]
        if fired:
            bits.append("The graph shows " + "; ".join(findings[k]["summary"] for k in fired) + ".")
        else:
            bits.append("No fraud pattern fired on the card's graph neighbourhood.")
        bits.append(f"The case-memory model gives the flagged transaction a calibrated probability of "
                    f"{decision.contributions[0][2].split('calibrated ')[-1]}, and the policy engine puts the case at "
                    f"{decision.fraud_probability:.2f} ({decision.verdict}).")
        if decision.affected_txn_ids:
            bits.append(f"The episode is {len(decision.affected_txn_ids)} transaction(s) totalling "
                        f"{_fmt_money(decision.exposure_usd)}"
                        + (f", with {len(decision.connected_card_ids)} connected cards" if decision.connected_card_ids
                           else "") + ".")
        if decision.similar_prior_cases:
            bits.append(f"Closest past cases: {', '.join(decision.similar_prior_cases[:4])}.")
        bits.append("Recommended: " + ", ".join(f"{a.action} ({a.route})" for a in decision.final) + ".")
        return " ".join(bits)

    def sar_narrative(self, ctx, decision, findings, rag, txns):
        f = ctx["flagged"]
        first, last = (txns[0]["ts"][:10], txns[-1]["ts"][:10]) if txns else (str(f["ts"])[:10], str(f["ts"])[:10])
        lines = [f"Between {first} and {last}, card {ctx['card_id']} of customer {ctx['customer_id']} was used for "
                 f"{len(txns) or 1} transaction(s) totalling {_fmt_money(decision.exposure_usd)} that this "
                 f"investigation assesses as fraudulent."]
        if txns:
            lines.append("The transactions were " + "; ".join(
                f"{t['id']} on {t['ts']} for {_fmt_money(abs(t['amount']))} ({t['channel']}, product "
                f"{t['product_cd']})" for t in txns[:6]) + ".")
        ring = findings.get("ring", {})
        if ring.get("fired"):
            p = ring["details"]["profiles"][0]
            lines.append(f"All of them came from the device profile {ring['device_profiles'][0]}, which was used by "
                         f"{p['n_cards']} cards of {p['n_customers']} customers between {str(p['first_ts'])[:10]} and "
                         f"{str(p['last_ts'])[:10]} for {_fmt_money(p['amount'])} in total, every use behind an "
                         f"anonymous proxy and marked as a new device.")
            lines.append(f"The other cards using that device in the same window are "
                         f"{', '.join(decision.connected_card_ids[:10])}"
                         f"{' and others' if len(decision.connected_card_ids) > 10 else ''}.")
        struct = findings.get("structuring", {})
        if struct.get("fired"):
            c = next((x for x in struct["details"]["clusters"] if x["txn_ids"] == struct["txn_ids"]),
                     struct["details"]["clusters"][0])
            mins = round((np.datetime64(c["last_ts"]) - np.datetime64(c["first_ts"])) / np.timedelta64(1, "m"))
            lines.append(f"The purchases were split into amounts of "
                         f"{', '.join(_fmt_money(a) for a in c['amounts'])}, each just below $500, inside "
                         f"{mins} minutes.")
        if decision.pattern_description:
            lines.append(decision.pattern_description.split(" Found by")[0])
        if decision.similar_prior_cases:
            lines.append(f"The bank confirmed the same signature before in cases "
                         f"{', '.join(decision.similar_prior_cases[:5])}.")
        why = decision.stop_reason.replace("Stopped: ", "").replace("Stopped:", "")
        lines.append(f"It is suspicious because {why[0].lower()}{why[1:]}" if why else
                     "It is suspicious because the pattern is inconsistent with the cardholder's own history.")
        lines.append("Actions taken: " + ", ".join(f"{a.action} ({a.route})" for a in decision.final) + ".")
        return " ".join(lines)


class LLMWriter(TemplateWriter):
    """Same products, produced by an LLM; falls back to the template on any error."""

    def __init__(self, model=None):
        self.tokens = 0
        self.fallbacks = 0            # how many texts came from the template because a call failed
        self.budget = _TokenBudget()
        self.provider = None
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip())
            self.model = model or "claude-sonnet-5"
            self.provider = f"anthropic:{self.model}"
        elif os.environ.get("OPENAI_API_KEY", "").strip():
            from langchain_openai import ChatOpenAI
            self.client = ChatOpenAI(model=model or "gpt-4o-mini", temperature=0)
            self.provider = f"openai:{self.client.model_name}"
        elif os.environ.get("GROQ_API_KEY", "").strip():
            name = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
            # temperature 0 alone is not reproducible on this provider; seed as well
            self.client = _GroqDirect(name, self.budget, seed=7, temperature=0)
            self.provider = f"groq:{name}"
        if not self.provider:
            raise RuntimeError("no LLM key configured")

    # ---------------------------------------------------------------- plumbing
    def _call(self, prompt, max_tokens=700, retries=4):
        """Rate limits (429) are normal on a free tier: wait and retry before falling back to the template."""
        for attempt in range(retries):
            try:
                return self._call_once(prompt, max_tokens)
            except Exception as e:
                text = str(e)
                retryable = "429" in text or "rate limit" in text.lower() or "overloaded" in text.lower()
                if not retryable or attempt == retries - 1:
                    raise
                # a token bucket that is already empty needs a full window, not a short backoff
                wait = _retry_after(text) or (TPM_WINDOW_S + 2 if "token" in text.lower()
                                              else RETRY_BASE_S * (2 ** attempt))
                print(f"  LLM rate limited; retrying in {wait:.0f}s", flush=True)
                time.sleep(min(wait, RETRY_MAX_S))
        raise RuntimeError("unreachable")

    def _call_once(self, prompt, max_tokens=700):
        self.budget.wait_for(len(prompt) // 4 + max_tokens + 400)   # ~4 chars per token, plus the system prompt
        if self.provider.startswith("anthropic"):
            msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=SYSTEM,
                                              messages=[{"role": "user", "content": prompt}])
            used = msg.usage.input_tokens + msg.usage.output_tokens
            self.tokens += used
            self.budget.record(used)
            return "".join(b.text for b in msg.content if b.type == "text").strip()
        msgs = [("system", SYSTEM), ("human", prompt)]
        res = (self.client.invoke(msgs, max_tokens=max_tokens) if isinstance(self.client, _GroqDirect)
               else self.client.invoke(msgs))
        usage = getattr(res, "usage_metadata", None) or {}
        used = int(usage.get("total_tokens", 0)) or (len(prompt) // 4 + 200)
        self.tokens += int(usage.get("total_tokens", 0))
        self.budget.record(used)
        return res.content.strip()

    @staticmethod
    def _json(raw):
        return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))

    def _context(self, ctx, decision, findings, rag):
        ev = [e["claim"] for f in findings.values() for e in f.get("evidence", [])]
        policy = [f"- {h['chunk_id']} [{h['doc_type']}] {h['title']}: {h['text'][:400]}" for h in rag.get("policy", [])]
        cases = [f"- {h['chunk_id']} {h['title']}: {h['text'][:300]}" for h in rag.get("cases", [])]
        return (f"CASE {ctx['case_id']} ({ctx['trigger_type']}): {ctx['trigger_text']}\n"
                f"Flagged transaction {ctx['flagged_txn_id']} on card {ctx['card_id']} (customer {ctx['customer_id']}):"
                f" {_fmt_money(ctx['flagged']['amount'])}, {ctx['flagged']['channel']}, product "
                f"{ctx['flagged']['product_cd']}, {ctx['flagged']['ts']}.\n"
                f"DECIDED (do not change): verdict {decision.verdict}, probability {decision.fraud_probability:.2f}, "
                f"pattern {decision.pattern}, exposure {_fmt_money(decision.exposure_usd)}, "
                f"episode {decision.affected_txn_ids}, connected cards {decision.connected_card_ids[:10]}, "
                f"report {'required' if decision.sar_file else 'not required'} ({decision.sar_reason}).\n"
                f"Actions: initial {[a.action for a in decision.initial]} -> final "
                f"{[(a.action, a.route) for a in decision.final]}. Rules: {decision.rules}.\n"
                f"Stop reason: {decision.stop_reason}\n"
                + ("Extra reasoning to include: " + " ".join(decision.explanation) + "\n" if decision.explanation else "")
                + "EVIDENCE:\n" + "\n".join(f"- {e}" for e in ev)
                + "\nPOLICY CONTEXT (retrieved):\n" + "\n".join(policy)
                + "\nPAST CASES (retrieved):\n" + "\n".join(cases))

    # ---------------------------------------------------------------- 1. bounded tool selection
    def choose_tools(self, ctx, decision, findings, allowed):
        menu = "\n".join(f"- {name}: parameters {dict(spec)}" for name, (_, spec) in allowed.items())
        state = "\n".join(f"- {k}: {'FIRED' if v.get('fired') else 'not fired'} - {v.get('summary', '')[:160]}"
                          for k, v in findings.items())
        f = ctx["flagged"]
        prompt = (f"CASE {ctx['case_id']} ({ctx['trigger_type']}): {ctx['trigger_text']}\n"
                  f"Flagged {ctx['flagged_txn_id']} on {ctx['card_id']}: {_fmt_money(f['amount'])}, {f['channel']}, "
                  f"product {f['product_cd']}, region {f.get('addr1') or 'none'}, {f['ts']}.\n"
                  f"Standard investigation:\n{state}\n\n"
                  f"You may request up to {MAX_EXTRA_TOOLS} MORE detector runs, with different parameters, to test a "
                  f"specific doubt. Allowed tools and their parameter ranges:\n{menu}\n\n"
                  "Ask only for a run that could change the picture: a wider device_ring window when a device looks "
                  "shared; recurring_check with a looser tolerance when the amount looks like a subscription; "
                  "region_check with more hours when a card-present region is new; structuring or card_testing with "
                  "a longer lookback when a burst may start earlier; similar_cases with more rows when the card has "
                  "a long history. Request nothing if the evidence is already clear.\n"
                  'Answer with JSON only: {"requests": [{"tool": "...", "params": {...}, "reason": "one sentence"}]}')
        try:
            data = self._json(self._call(prompt, max_tokens=400))
            out = []
            for r in data.get("requests", [])[:MAX_EXTRA_TOOLS]:
                tool = str(r.get("tool", "")).strip()
                reason = str(r.get("reason", "")).strip()
                if tool in allowed and reason:
                    params = {k: v for k, v in (r.get("params") or {}).items() if k in allowed[tool][1]}
                    out.append({"tool": tool, "params": params, "reason": reason[:300]})
            return out
        except Exception as e:
            self.fallbacks += 1
            print(f"  LLM tool selection failed ({str(e)[:90]}); continuing with the standard investigation")
            return []

    # ---------------------------------------------------------------- 2. grounded explanation
    def write_case_text(self, ctx, decision, findings, rag, extras):
        sources = {h["chunk_id"]: h for h in rag.get("policy", []) + rag.get("cases", [])}
        listing = "\n".join(f"- {cid} [{h['doc_type']}] {h['title']}: {h['text'][:320]}" for cid, h in sources.items())
        extra_note = "\n".join(f"- asked for {e['tool']} ({e['params']}) because {e['reason']} -> {e['result']}"
                               for e in extras) or "- none"
        prompt = (self._context(ctx, decision, findings, rag) +
                  f"\nEXTRA TOOL RUNS YOU REQUESTED:\n{extra_note}\n"
                  f"\nRETRIEVED SOURCES (cite by id):\n{listing}\n\n"
                  "Answer with JSON only, no markdown:\n"
                  '{"summary": "2-6 sentences an analyst can read: what was found, what it means and what happens '
                  'next", "uncertainty": "1-2 sentences on what could still change this, or empty if nothing would", '
                  '"evidence": [{"claim": "one sentence tying this decision to a rule or a past case", '
                  '"ref": "<one id from RETRIEVED SOURCES>"}]}\n'
                  "Give two or three evidence items. Every ref must be an id listed above. Use no number that is "
                  "not given above.")
        try:
            data = self._json(self._call(prompt, max_tokens=900))
            summary = str(data.get("summary", "")).strip()
            if len(summary.split()) < 15:
                raise ValueError("summary too short")
            ev = [{"claim": str(e["claim"]).strip(), "ref": str(e["ref"])}
                  for e in data.get("evidence", [])
                  if str(e.get("ref", "")) in sources and str(e.get("claim", "")).strip()]
            return {"summary": summary, "uncertainty": str(data.get("uncertainty", "")).strip(), "evidence": ev}
        except Exception as e:
            self.fallbacks += 1
            print(f"  LLM case text failed ({str(e)[:90]}); using the template")
            return TemplateWriter.write_case_text(self, ctx, decision, findings, rag, extras)

    def summary(self, ctx, decision, findings, rag):
        return self.write_case_text(ctx, decision, findings, rag, [])["summary"]

    def sar_narrative(self, ctx, decision, findings, rag, txns):
        try:
            rows = "; ".join(f"{t['id']} {t['ts']} {_fmt_money(abs(t['amount']))} {t['channel']} {t['product_cd']}"
                             for t in txns)
            text = self._call(self._context(ctx, decision, findings, rag) + f"\nEPISODE TRANSACTIONS: {rows}\n\n"
                              "Write the suspicious activity report narrative: six to twelve sentences covering who, "
                              "what, when, where, how and why it is suspicious. It must stand on its own for a "
                              "regulator who cannot see this file. Prose only: no bullet points, no headings, no "
                              "JSON.", max_tokens=1100)
            n = len([x for x in text.split(". ") if x.strip()])
            if not (6 <= n <= 14):
                raise ValueError(f"narrative has {n} sentences")
            return text
        except Exception as e:
            self.fallbacks += 1
            print(f"  LLM narrative failed ({str(e)[:90]}); using the template")
            return TemplateWriter.sar_narrative(self, ctx, decision, findings, rag, txns)


def get_writer():
    """The .env file is the single place keys live, so load it here too: the graph transport may never have."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    try:
        return LLMWriter()
    except Exception as e:
        print(f"no LLM writer ({str(e)[:90]}); using the deterministic template")
        return TemplateWriter()
