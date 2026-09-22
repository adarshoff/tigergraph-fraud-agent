/** Live investigation: runs one case through the LangGraph workflow and shows every step as it happens. */
import { AnimatePresence, motion } from "framer-motion";
import {
  Bot, Brain, CheckCircle2, Database, Gavel, History, MessageSquare, Play, Search, Sparkles, Square,
  Wrench, Zap,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Panel, ProbBar, RouteBadge, Stat, Tag, VerdictBadge } from "../components/ui";
import { api, money, shortTs, type CaseRow, type RunRecord } from "../lib/api";

type Evt = Record<string, any> & { type: string };

const STEPS = ["trigger", "investigate", "extra_tools", "assess", "request_evidence", "re_decide", "explain",
  "write_case", "memory"] as const;

const STEP_LABEL: Record<string, string> = {
  trigger: "Read the alert", investigate: "Run the detectors", extra_tools: "LLM picks extra checks",
  assess: "Policy decides", request_evidence: "Ask for evidence", re_decide: "Re-decide",
  explain: "Write the explanation", write_case: "Write the case to the graph", memory: "Update case memory",
};

const ICON: Record<string, any> = {
  tool_call: Database, llm_tool: Wrench, decision: Gavel, evidence_request: MessageSquare, start: Play,
  done: CheckCircle2, step_end: Search, error: Square,
};

export default function Live() {
  const [params, setParams] = useSearchParams();
  const caseId = params.get("case") ?? "HHG-014";
  const [rows, setRows] = useState<CaseRow[]>([]);
  const [events, setEvents] = useState<Evt[]>([]);
  const [running, setRunning] = useState(false);
  const [mode, setMode] = useState<"live" | "replay">("replay");   // the demo default costs nothing
  const [saved, setSaved] = useState<Record<string, RunRecord>>({});
  const closer = useRef<null | (() => void)>(null);
  const feedRef = useRef<HTMLDivElement>(null);

  useEffect(() => { api.cases().then(setRows).catch(() => setRows([])); }, []);
  useEffect(() => { api.runs().then(setSaved).catch(() => setSaved({})); }, [running]);
  useEffect(() => { feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: "smooth" }); }, [events]);
  useEffect(() => () => closer.current?.(), []);

  const record = saved[caseId];
  const start = () => {
    setEvents([]); setRunning(true);
    closer.current = api.stream(caseId, (e) => setEvents((prev) => [...prev, e]), () => setRunning(false),
                                { mode, speed: mode === "replay" ? 2 : 1 });
  };
  const stop = () => { closer.current?.(); setRunning(false); };

  const done = events.find((e) => e.type === "done");
  const decision = events.find((e) => e.type === "decision");
  const start_ = events.find((e) => e.type === "start");
  const stepState = useMemo(() => {
    const state: Record<string, "idle" | "running" | "done"> = {};
    STEPS.forEach((s) => (state[s] = "idle"));
    events.forEach((e) => {
      if (e.type === "step_start") state[e.step] = "running";
      if (e.type === "step_end") state[e.step] = "done";
    });
    return state;
  }, [events]);
  const feed = events.filter((e) => ["tool_call", "llm_tool", "step_end", "evidence_request", "error"].includes(e.type));

  return (
    <div className="space-y-4">
      <Panel
        title="Live investigation"
        subtitle="The same LangGraph workflow that produced the answer files, streamed step by step"
        right={
          <div className="flex items-center gap-2">
            <select value={caseId} onChange={(e) => setParams({ case: e.target.value })} disabled={running}
                    className="bg-ink-600 border border-line rounded-lg px-2.5 py-1.5 text-sm focus:outline-none focus:border-accent/60">
              {rows.map((r) => <option key={r.case_id} value={r.case_id}>{r.case_id} · {r.verdict}</option>)}
            </select>
            <div className="flex rounded-lg border border-line overflow-hidden text-xs">
              {(["replay", "live"] as const).map((m) => (
                <button key={m} disabled={running} onClick={() => setMode(m)}
                        className={`px-2.5 py-1.5 flex items-center gap-1.5 transition-colors ${
                          mode === m ? "bg-accent/20 text-accent-soft" : "bg-ink-600 text-fg-muted hover:text-fg"}`}>
                  {m === "replay" ? <History className="h-3.5 w-3.5" /> : <Zap className="h-3.5 w-3.5" />}
                  {m === "replay" ? "replay saved" : "live run"}
                </button>
              ))}
            </div>
            {running
              ? <button className="btn-ghost" onClick={stop}><Square className="h-3.5 w-3.5" /> stop</button>
              : <button className="btn-accent" onClick={start} disabled={mode === "replay" && !record}>
                  <Play className="h-3.5 w-3.5" /> {mode === "replay" ? "Replay run" : "Run investigation"}
                </button>}
          </div>
        }>
        <div className="grid grid-cols-3 md:grid-cols-9 gap-1.5">
          {STEPS.map((s) => {
            const st = stepState[s];
            return (
              <div key={s} className={`rounded-lg border p-2 text-center transition-colors ${
                st === "done" ? "border-accent/40 bg-accent/10"
                  : st === "running" ? "border-accent bg-accent/20 animate-pulseRing" : "border-line-soft bg-ink-600"}`}>
                <div className={`text-[10px] uppercase tracking-wider ${st === "idle" ? "text-fg-faint" : "text-accent-soft"}`}>
                  {s.replace("_", " ")}
                </div>
                <div className="text-[11px] mt-0.5 leading-tight text-fg-muted">{STEP_LABEL[s]}</div>
              </div>
            );
          })}
        </div>
        <p className="text-xs mt-3 border-t border-line-soft pt-3 text-fg-muted">
          {mode === "replay"
            ? (record
                ? <>Replaying the run recorded {shortTs(record.recorded_at)} — {record.events} events,
                    {" "}{record.seconds}s, {record.tokens.toLocaleString()} tokens spent then and
                    {" "}<span className="text-accent-soft">none now</span>. Same steps, same decision.</>
                : <>No saved run for {caseId} yet. Run it live once and it is recorded for free replay.</>)
            : <>A live run calls TigerGraph through MCP and spends LLM tokens. The decision comes from
                {" "}agent/policy.py either way.</>}
        </p>
        {start_ && (
          <p className="text-xs text-fg-muted mt-3 border-t border-line-soft pt-3">
            <span className="kv mr-2">trigger</span>{start_.trigger_text}
            <span className="ml-2 text-fg-faint">writer: {start_.writer}</span>
          </p>
        )}
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-[1.2fr_1fr] gap-4">
        <Panel title="Event feed" subtitle="Every graph call, every LLM choice, in order">
          <div ref={feedRef} className="max-h-[30rem] overflow-y-auto pr-1 space-y-1.5">
            <AnimatePresence initial={false}>
              {feed.map((e, i) => {
                const Icon = ICON[e.type] ?? Search;
                return (
                  <motion.div key={i} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }}
                              className={`rounded-lg border p-2 flex gap-2.5 items-start ${
                                e.type === "llm_tool" ? "border-accent/40 bg-accent/5"
                                  : e.type === "error" ? "border-verdict-fraud/50 bg-verdict-fraud/10"
                                  : "border-line-soft bg-ink-600"}`}>
                    <Icon className={`h-3.5 w-3.5 mt-0.5 shrink-0 ${
                      e.type === "llm_tool" ? "text-accent" : "text-fg-faint"}`} />
                    <div className="min-w-0 flex-1">
                      {e.type === "tool_call" && (
                        <div className="flex items-baseline gap-2 justify-between">
                          <span className="mono text-fg truncate">{e.tool}</span>
                          <span className="mono text-fg-faint shrink-0">{e.seconds}s</span>
                        </div>
                      )}
                      {e.type === "step_end" && (
                        <div className="flex items-baseline gap-2 justify-between">
                          <span className="text-sm">{STEP_LABEL[e.step] ?? e.step}
                            {e.note && <span className="text-fg-muted"> — {e.note}</span>}</span>
                          <span className="mono text-fg-faint shrink-0">{e.seconds}s · {e.tool_calls} calls</span>
                        </div>
                      )}
                      {e.type === "llm_tool" && (<>
                        <div className="mono text-accent-soft">{e.tool}({JSON.stringify(e.params)})</div>
                        <div className="text-xs text-fg-muted italic mt-0.5">“{e.reason}”</div>
                        <div className="text-xs mt-0.5">{e.result}
                          <span className="text-fg-faint"> · {e.changed_the_finding ? "changed the finding" : "no change"}</span>
                        </div>
                      </>)}
                      {e.type === "evidence_request" && (<>
                        <div className="text-sm">
                          Evidence requested: <span className="text-accent-soft">{e.request_type?.replace("_", " ")}</span>
                          <span className="text-fg-faint text-xs"> (simulated, after step {e.asked_after_step})</span>
                        </div>
                        <div className="text-xs text-fg-muted mt-0.5">{e.assumed_response}</div>
                      </>)}
                      {e.type === "error" && <div className="text-sm text-verdict-fraud">{e.message}</div>}
                    </div>
                  </motion.div>
                );
              })}
            </AnimatePresence>
            {!events.length && (
              <div className="text-sm text-fg-faint text-center py-10">
                <Bot className="h-5 w-5 mx-auto mb-2 opacity-50" />
                Press “Run investigation” to watch the agent work this case.
              </div>
            )}
          </div>
        </Panel>

        <div className="space-y-4">
          <Panel title="Policy decision" subtitle="Computed by agent/policy.py, not by the model">
            {!decision ? (
              <div className="text-sm text-fg-faint py-8 text-center">waiting for the assess step…</div>
            ) : (
              <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="space-y-3">
                <div className="flex items-center gap-3">
                  <VerdictBadge verdict={decision.verdict} />
                  <ProbBar value={decision.fraud_probability} width={120} />
                  <Tag>{decision.pattern.replace(/_/g, " ")}</Tag>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Stat label="Exposure" value={money(decision.exposure_usd)} hint={`${decision.affected.length} txns`} />
                  <Stat label="Branch" value={<span className="text-sm">{decision.branch}</span>}
                        hint={`rules ${decision.rules.join(", ")}`} />
                </div>
                <div>
                  <div className="kv mb-1.5">How the probability was built</div>
                  <ul className="space-y-1">
                    {decision.contributions.map((c: any, i: number) => (
                      <li key={i} className="flex items-start gap-2 text-xs">
                        <span className={`mono w-12 shrink-0 text-right ${c.delta >= 0 ? "text-verdict-fraud" : "text-verdict-legit"}`}>
                          {c.delta >= 0 ? "+" : ""}{c.delta.toFixed(2)}
                        </span>
                        <span className="text-fg-muted">{c.text}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="kv mb-1.5">Final actions</div>
                  <div className="flex flex-wrap gap-1.5">
                    {decision.final.map((a: any) => (
                      <span key={a.action} className="chip bg-ink-500 border-line text-fg">
                        {a.action.replace(/_/g, " ")} <RouteBadge route={a.route} />
                      </span>
                    ))}
                  </div>
                </div>
                <p className="text-xs text-fg-faint border-t border-line-soft pt-2">{decision.stop_reason}</p>
              </motion.div>
            )}
          </Panel>

          {done && (
            <Panel title="Written up" subtitle={`${done.seconds}s · ${done.tool_calls} graph calls · ${done.tokens.toLocaleString()} tokens`}>
              <p className="text-sm leading-relaxed">{done.summary}</p>
              {done.uncertainty && (
                <p className="text-xs text-verdict-uncertain mt-2 flex gap-1.5">
                  <Sparkles className="h-3.5 w-3.5 shrink-0 mt-0.5" />{done.uncertainty}
                </p>
              )}
              <p className="text-xs text-fg-faint mt-2 flex items-center gap-1.5">
                <Brain className="h-3.5 w-3.5" /> case memory updated: {done.graph_case_id}
              </p>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
