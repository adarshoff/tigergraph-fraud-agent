/** Case queue: all 20 investigations with trigger, verdict, probability, SAR and approval status. */
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, FileWarning, HelpCircle, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Panel, ProbBar, Spinner, Stat, Tag, VerdictBadge } from "../components/ui";
import { api, money, type CaseRow, type Verdict } from "../lib/api";

const VERDICTS: (Verdict | "all")[] = ["all", "fraud", "uncertain", "legitimate"];
const TRIGGERS = ["all", "risk_score", "customer_report", "analyst_request"];

const approvalTone = (s: string) =>
  s === "approved" ? "ok" : s === "rejected" ? "warn" : s === "partially_approved" ? "accent" : "default";

export default function Queue() {
  const [rows, setRows] = useState<CaseRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [verdict, setVerdict] = useState<Verdict | "all">("all");
  const [trigger, setTrigger] = useState("all");
  const [sarOnly, setSarOnly] = useState(false);
  const [q, setQ] = useState("");
  const navigate = useNavigate();

  useEffect(() => { api.cases().then(setRows).catch((e) => setError(String(e))); }, []);

  const filtered = useMemo(() => (rows ?? []).filter((r) =>
    (verdict === "all" || r.verdict === verdict) &&
    (trigger === "all" || r.trigger_type === trigger) &&
    (!sarOnly || r.sar) &&
    (q === "" || [r.case_id, r.card_id, r.customer_id, r.pattern, r.trigger_text]
      .join(" ").toLowerCase().includes(q.toLowerCase()))), [rows, verdict, trigger, sarOnly, q]);

  if (error) return <Panel title="Case queue"><p className="text-sm text-verdict-fraud">{error}</p></Panel>;
  if (!rows) return <Spinner label="Loading the queue" />;

  const counts = {
    fraud: rows.filter((r) => r.verdict === "fraud").length,
    uncertain: rows.filter((r) => r.verdict === "uncertain").length,
    legitimate: rows.filter((r) => r.verdict === "legitimate").length,
    sar: rows.filter((r) => r.sar).length,
    pending: rows.filter((r) => r.needs_approval.length && r.approval_status === "pending").length,
    exposure: rows.reduce((s, r) => s + r.exposure_usd, 0),
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <Stat label="Fraud" value={<span className="text-verdict-fraud">{counts.fraud}</span>} hint="of 20 alerts" />
        <Stat label="Uncertain" value={<span className="text-verdict-uncertain">{counts.uncertain}</span>} hint="escalated under R8" />
        <Stat label="Legitimate" value={<span className="text-verdict-legit">{counts.legitimate}</span>} hint="closed, no report" />
        <Stat label="Reports to file" value={counts.sar} hint="policy 3a" />
        <Stat label="Exposure identified" value={money(counts.exposure)} hint={`${counts.pending} awaiting approval`} />
      </div>

      <Panel
        title="Case queue"
        subtitle="Every alert in the exam pack, with what the agent decided and what still needs a human"
        right={
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-fg-faint absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="case, card, customer, pattern"
                     className="bg-ink-600 border border-line rounded-lg pl-8 pr-3 py-1.5 text-sm w-64
                                placeholder:text-fg-faint focus:outline-none focus:border-accent/60" />
            </div>
            <button onClick={() => setSarOnly(!sarOnly)}
                    className={sarOnly ? "btn-accent" : "btn-ghost"}>
              <FileWarning className="h-3.5 w-3.5" /> SAR
            </button>
          </div>
        }>
        <div className="flex flex-wrap items-center gap-2 mb-3">
          {VERDICTS.map((v) => (
            <button key={v} onClick={() => setVerdict(v)}
                    className={v === verdict ? "btn-accent" : "btn-ghost"}>{v}</button>
          ))}
          <span className="mx-1 h-4 w-px bg-line" />
          {TRIGGERS.map((t) => (
            <button key={t} onClick={() => setTrigger(t)}
                    className={t === trigger ? "btn-accent" : "btn-ghost"}>{t.replace("_", " ")}</button>
          ))}
          <span className="ml-auto text-xs text-fg-faint">{filtered.length} of {rows.length}</span>
        </div>

        <div className="overflow-hidden rounded-lg border border-line-soft">
          <table className="w-full text-sm">
            <thead className="bg-ink-600 text-fg-faint">
              <tr className="[&>th]:text-left [&>th]:font-medium [&>th]:px-3 [&>th]:py-2 [&>th]:text-xs [&>th]:uppercase [&>th]:tracking-wider">
                <th>Case</th><th>Trigger</th><th>Verdict</th><th>Probability</th><th>Pattern</th>
                <th className="text-right">Exposure</th><th>Report</th><th>Approval</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r, i) => (
                <motion.tr key={r.case_id} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }}
                           transition={{ delay: i * 0.015 }}
                           onClick={() => navigate(`/case/${r.case_id}`)}
                           className="border-t border-line-soft hover:bg-ink-600/60 cursor-pointer">
                  <td className="px-3 py-2.5">
                    <div className="font-medium">{r.case_id}</div>
                    <div className="text-xs text-fg-faint mono">{r.card_id} · {r.opened_at.slice(0, 10)}</div>
                  </td>
                  <td className="px-3 py-2.5">
                    <Tag>{r.trigger_type.replace("_", " ")}</Tag>
                    {r.bank_risk_score != null && (
                      <span className="ml-1.5 text-xs text-fg-faint mono">bank {r.bank_risk_score.toFixed(2)}</span>
                    )}
                  </td>
                  <td className="px-3 py-2.5"><VerdictBadge verdict={r.verdict} /></td>
                  <td className="px-3 py-2.5"><ProbBar value={r.fraud_probability} /></td>
                  <td className="px-3 py-2.5 text-fg-muted">
                    {r.pattern === "none" ? <span className="text-fg-faint">—</span> : r.pattern.replace(/_/g, " ")}
                  </td>
                  <td className="px-3 py-2.5 text-right mono">
                    {r.exposure_usd ? money(r.exposure_usd) : <span className="text-fg-faint">—</span>}
                    {r.n_connected > 0 && <div className="text-[11px] text-accent-soft">+{r.n_connected} cards</div>}
                  </td>
                  <td className="px-3 py-2.5">
                    {r.sar ? <span className="chip bg-verdict-fraud/10 border-verdict-fraud/40 text-verdict-fraud">
                      <AlertTriangle className="h-3 w-3" /> file</span>
                      : <span className="text-fg-faint text-xs">no</span>}
                  </td>
                  <td className="px-3 py-2.5">
                    {r.needs_approval.length === 0
                      ? <span className="text-fg-faint text-xs flex items-center gap-1">
                          <CheckCircle2 className="h-3.5 w-3.5" /> auto only</span>
                      : <Tag tone={approvalTone(r.approval_status) as any}>
                          {r.approval_status === "pending" && <HelpCircle className="h-3 w-3" />}
                          {r.approval_status.replace("_", " ")} · {r.needs_approval.map((a) => a.route).join("/")}
                        </Tag>}
                  </td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
