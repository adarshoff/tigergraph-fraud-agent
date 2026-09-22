/** Case detail: what the agent found, what it decided, what it asked, and what a human still has to approve. */
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowRight, BookOpen, Bot, Check, ChevronLeft, CircleDot, FileWarning, Layers, MessageSquare, Network, ShieldQuestion, X,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Empty, Panel, ProbBar, RouteBadge, Spinner, Stat, Tag, VerdictBadge } from "../components/ui";
import { api, money, type ActionRec, type CaseDetail as Detail, type SimilarCase } from "../lib/api";

const DETECTOR_ORDER = ["ring", "structuring", "card_testing", "burst", "profile_fit", "new_device", "recurring",
  "region", "similar_cases", "signature_cases", "episode"];

function ActionList({ actions, muted }: { actions: ActionRec[]; muted?: boolean }) {
  return (
    <ul className="space-y-2">
      {actions.map((a) => (
        <li key={a.action} className={`rounded-lg border border-line-soft bg-ink-600 p-2.5 ${muted ? "opacity-70" : ""}`}>
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-sm">{a.action.replace(/_/g, " ")}</span>
            <RouteBadge route={a.route} />
          </div>
          <p className="text-xs text-fg-muted mt-1 leading-relaxed">{a.reason}</p>
        </li>
      ))}
    </ul>
  );
}

function ApprovalPanel({ caseId, detail, onChange }: {
  caseId: string; detail: Detail; onChange: (a: Detail["approval"]) => void;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const required = detail.approval.required;
  const decided = Object.fromEntries(detail.approval.approvals.map((a) => [a.action, a]));

  const send = async (action: string, decision: "approved" | "rejected") => {
    setBusy(action + decision); setError(null);
    try {
      const res = await api.approve(caseId, { action, decision, approver: "analyst@bank" });
      onChange({ approval_status: res.approval_status, approvals: res.approvals, required: res.required });
    } catch (e: any) { setError(String(e.message ?? e)); } finally { setBusy(null); }
  };

  if (!required.length) return <Empty>Every action on this case is route <span className="text-fg-muted">auto</span>: the agent may act alone.</Empty>;

  return (
    <div className="space-y-2">
      {required.map((a) => {
        const done = decided[a.action];
        return (
          <div key={a.action} className="rounded-lg border border-line-soft bg-ink-600 p-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-sm font-medium">{a.action.replace(/_/g, " ")}</div>
                <p className="text-xs text-fg-muted mt-0.5">{a.reason}</p>
              </div>
              <RouteBadge route={a.route} />
            </div>
            <div className="flex items-center gap-2 mt-2.5">
              {done ? (
                <Tag tone={done.decision === "approved" ? "ok" : "warn"}>
                  {done.decision} · {done.approver} · {done.at.slice(0, 16)}
                </Tag>
              ) : (
                <>
                  <button className="btn-accent" disabled={!!busy} onClick={() => send(a.action, "approved")}>
                    <Check className="h-3.5 w-3.5" /> Approve {a.route}
                  </button>
                  <button className="btn-ghost" disabled={!!busy} onClick={() => send(a.action, "rejected")}>
                    <X className="h-3.5 w-3.5" /> Reject
                  </button>
                </>
              )}
            </div>
          </div>
        );
      })}
      <p className="text-[11px] text-fg-faint">
        Decisions are written to {detail.case.graph_case_id} in the graph, next to the agent's recommendation.
      </p>
      {error && <p className="text-xs text-verdict-fraud">{error}</p>}
    </div>
  );
}

export default function CaseDetail() {
  const { caseId = "" } = useParams();
  const [d, setD] = useState<Detail | null>(null);
  const [similar, setSimilar] = useState<SimilarCase[] | null>(null);
  const [tab, setTab] = useState<"evidence" | "sar">("evidence");

  useEffect(() => {
    setD(null);
    api.case(caseId).then(setD).catch(() => setD(null));
    api.similar(caseId).then(setSimilar).catch(() => setSimilar([]));
  }, [caseId]);

  if (!d) return <Spinner label={`Loading ${caseId}`} />;
  const c = d.case;
  const fired = DETECTOR_ORDER.filter((k) => d.findings[k]?.fired);
  const quiet = DETECTOR_ORDER.filter((k) => d.findings[k] && !d.findings[k].fired);

  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-4">
        <div>
          <Link to="/" className="text-xs text-fg-faint hover:text-fg-muted inline-flex items-center gap-1">
            <ChevronLeft className="h-3 w-3" /> queue
          </Link>
          <h1 className="text-xl font-semibold tracking-tight mt-1 flex items-center gap-3">
            {caseId} <VerdictBadge verdict={c.verdict} />
            {d.sar.file && <Tag tone="warn"><FileWarning className="h-3 w-3" /> report required</Tag>}
          </h1>
          <p className="text-sm text-fg-muted mt-1 max-w-3xl">{d.pack.trigger_text}</p>
        </div>
        <div className="flex gap-2">
          <Link to={`/graph?case=${caseId}`} className="btn-ghost"><Network className="h-3.5 w-3.5" /> graph</Link>
          <Link to={`/live?case=${caseId}`} className="btn-accent"><Bot className="h-3.5 w-3.5" /> run live</Link>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <Stat label="Probability" value={<ProbBar value={c.fraud_probability} width={110} />} hint={`status ${c.status}`} />
        <Stat label="Pattern" value={c.pattern.replace(/_/g, " ")} hint={`${c.affected_txn_ids.length} transactions`} />
        <Stat label="Exposure" value={money(c.exposure_usd)} hint={c.connected_card_ids.length ? `${c.connected_card_ids.length} connected cards` : "card level"} />
        <Stat label="Cost" value={`${d.tool_calls} calls`} hint={`${d.tokens.toLocaleString()} tokens · ${d.latency_s}s`} />
        <Stat label="Approval" value={d.approval.approval_status.replace("_", " ")} hint={`${d.approval.required.length} action(s) need a human`} />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <div className="xl:col-span-2 space-y-4">
          <Panel title="Summary" subtitle="Written by the LLM from the retrieved policy and past cases">
            <p className="text-sm leading-relaxed text-fg">{c.summary}</p>
            <p className="text-xs text-fg-faint mt-3 border-t border-line-soft pt-3">{d.stop_reason}</p>
          </Panel>

          <Panel title="Next best action" subtitle="Before and after the evidence the agent asked for">
            <div className="grid md:grid-cols-[1fr_auto_1fr] gap-3 items-stretch">
              <div>
                <div className="kv mb-2">Initial</div>
                <ActionList actions={d.next_best_actions.initial} muted />
              </div>
              <div className="flex md:flex-col items-center justify-center gap-2 md:w-48">
                {d.evidence_requests.length === 0 ? (
                  <div className="text-center text-xs text-fg-faint px-2">
                    <ArrowRight className="h-4 w-4 mx-auto mb-1" />
                    no evidence requested
                  </div>
                ) : d.evidence_requests.map((r, i) => (
                  <motion.div key={i} initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}
                              className="panel p-3 text-center">
                    <MessageSquare className="h-4 w-4 mx-auto text-accent mb-1" />
                    <div className="kv">{r.type.replace(/_/g, " ")}</div>
                    <p className="text-[11px] text-fg-muted mt-1 leading-relaxed">{r.assumed_response}</p>
                    <div className="text-[10px] text-fg-faint mt-1">simulated, after step {r.asked_after_step}</div>
                  </motion.div>
                ))}
              </div>
              <div>
                <div className="kv mb-2">Final</div>
                <ActionList actions={d.next_best_actions.final} />
              </div>
            </div>
            <p className="text-xs text-fg-muted mt-3 border-t border-line-soft pt-3">
              <span className="kv mr-2">what changed</span>{d.next_best_actions.what_changed}
            </p>
          </Panel>

          <Panel
            title={tab === "evidence" ? "Evidence" : "Suspicious activity report"}
            subtitle={tab === "evidence" ? "Every claim with the query or document behind it" : d.sar.reason}
            right={
              <div className="flex gap-1">
                <button className={tab === "evidence" ? "btn-accent" : "btn-ghost"} onClick={() => setTab("evidence")}>evidence</button>
                <button className={tab === "sar" ? "btn-accent" : "btn-ghost"} onClick={() => setTab("sar")} disabled={!d.sar.file}>SAR</button>
              </div>
            }>
            <AnimatePresence mode="wait">
              {tab === "evidence" ? (
                <motion.ol key="ev" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                           className="relative border-l border-line-soft ml-1.5 space-y-3">
                  {c.evidence.map((e, i) => (
                    <li key={i} className="pl-4 relative">
                      <CircleDot className={`h-3 w-3 absolute -left-[7px] top-1 ${
                        e.source === "graph" ? "text-accent" : e.source === "customer" ? "text-verdict-uncertain" : "text-fg-faint"}`} />
                      <p className="text-sm leading-relaxed">{e.claim}</p>
                      <div className="flex flex-wrap items-center gap-2 mt-1">
                        <Tag tone={e.source === "graph" ? "accent" : "default"}>{e.source}</Tag>
                        <span className="mono text-fg-faint">{e.ref}</span>
                        {e.entity_ids.slice(0, 4).map((id) => (
                          <span key={id} className="mono text-[11px] text-fg-muted bg-ink-600 border border-line-soft rounded px-1.5">{id}</span>
                        ))}
                        {e.entity_ids.length > 4 && <span className="text-[11px] text-fg-faint">+{e.entity_ids.length - 4}</span>}
                      </div>
                    </li>
                  ))}
                </motion.ol>
              ) : (
                <motion.div key="sar" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="rounded-lg border border-line-soft bg-ink-800 p-4">
                    <div className="flex flex-wrap gap-2 mb-3">
                      <Tag tone="warn">total {money(d.sar.total_amount_usd)}</Tag>
                      <Tag>{d.sar.activity_dates.join(" → ")}</Tag>
                      <Tag>{d.sar.subjects.length} subjects</Tag>
                    </div>
                    <p className="text-sm leading-7 whitespace-pre-line">{d.sar.narrative}</p>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </Panel>
        </div>

        <div className="space-y-4">
          <Panel title="Approval" subtitle="L1 and L2 actions wait for a human">
            <ApprovalPanel caseId={caseId} detail={d} onChange={(a) => setD({ ...d, approval: a })} />
          </Panel>

          <Panel title="Detectors" subtitle={`${fired.length} fired · ${quiet.length} quiet`}>
            <ul className="space-y-1.5">
              {fired.map((k) => (
                <li key={k} className="rounded-lg border border-accent/30 bg-accent/5 p-2.5">
                  <div className="flex items-center gap-2 text-sm font-medium"><Layers className="h-3.5 w-3.5 text-accent" />{k.replace(/_/g, " ")}</div>
                  <p className="text-xs text-fg-muted mt-1">{d.findings[k].summary}</p>
                </li>
              ))}
              {quiet.map((k) => (
                <li key={k} className="flex items-start gap-2 text-xs text-fg-faint px-1">
                  <span className="mt-1 h-1 w-1 rounded-full bg-fg-faint shrink-0" />
                  <span><span className="text-fg-muted">{k.replace(/_/g, " ")}</span> — {d.findings[k].summary}</span>
                </li>
              ))}
            </ul>
          </Panel>

          <Panel title="Agent's extra checks" subtitle="Tools the LLM asked for, and why">
            {d.llm_tools.length === 0 ? <Empty>The standard investigation was enough; no extra tools requested.</Empty> : (
              <ul className="space-y-2">
                {d.llm_tools.map((t, i) => (
                  <li key={i} className="rounded-lg border border-line-soft bg-ink-600 p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="mono text-accent-soft">{t.tool}({JSON.stringify(t.used_params ?? t.params)})</span>
                      <Tag tone={t.changed_the_finding ? "accent" : "default"}>
                        {t.changed_the_finding ? "changed the finding" : "no change"}
                      </Tag>
                    </div>
                    <p className="text-xs text-fg-muted mt-1 italic">“{t.reason}”</p>
                    <p className="text-xs text-fg mt-1">{t.result}</p>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Similar past cases" subtitle="Retrieved from the bank's closed cases">
            {!similar ? <Spinner /> : similar.length === 0 ? <Empty>No prior case matched.</Empty> : (
              <ul className="space-y-2">
                {similar.map((s) => (
                  <li key={s.case_id} className="rounded-lg border border-line-soft bg-ink-600 p-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-sm">{s.case_id}</span>
                      <div className="flex gap-1.5">
                        <Tag tone={s.outcome === "confirmed_fraud" ? "warn" : "ok"}>{s.outcome.replace("_", " ")}</Tag>
                        <Tag>{s.via}{s.coverage ? ` ${Math.round(s.coverage * 100)}%` : ""}</Tag>
                      </div>
                    </div>
                    <div className="text-xs text-fg-faint mt-0.5">
                      {s.opened_at.slice(0, 10)} · {s.pattern.replace(/_/g, " ")} · {money(s.exposure_usd)} · {s.actions_taken.replace(/\|/g, ", ")}
                    </div>
                    <p className="text-xs text-fg-muted mt-1 line-clamp-3">{s.notes}</p>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Policy consulted" subtitle="Passages retrieved for this case">
            {(d.retrieved?.policy ?? []).length === 0 && d.citations.length === 0 ? (
              <Empty>No retrieval recorded.</Empty>
            ) : (
              <div className="space-y-2">
                {d.citations.map((e, i) => (
                  <div key={i} className="rounded-lg border border-line-soft bg-ink-600 p-2.5">
                    <div className="flex items-center gap-2 text-xs text-accent-soft mono"><BookOpen className="h-3 w-3" />{e.ref.replace("rag:", "")}</div>
                    <p className="text-xs text-fg mt-1">{e.claim}</p>
                  </div>
                ))}
                {(d.retrieved?.policy ?? []).map((h) => (
                  <details key={h.chunk_id} className="rounded-lg border border-line-soft bg-ink-800 p-2.5">
                    <summary className="text-xs cursor-pointer text-fg-muted flex items-center gap-2">
                      <ShieldQuestion className="h-3 w-3 text-fg-faint" />{h.title}
                      <span className="mono text-fg-faint ml-auto">{h.distance?.toFixed(3)}</span>
                    </summary>
                    <p className="text-xs text-fg-muted mt-2 leading-relaxed">{h.text}</p>
                  </details>
                ))}
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
