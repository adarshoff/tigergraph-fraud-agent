/** Graph explorer: the ring (cards ↔ device) with animated expansion and a time slider, and the burst timeline. */
import cytoscape from "cytoscape";
import { motion } from "framer-motion";
import { Cpu, CreditCard, Play, Receipt, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { Empty, Panel, Spinner, Stat, Tag } from "../components/ui";
import { api, money, type BurstRow, type CaseRow, type Neighbourhood, type RingUse } from "../lib/api";

const STYLE: cytoscape.StylesheetJson = [
  { selector: "node", style: {
      "background-color": "#20252B", "border-width": 1, "border-color": "#3A424C",
      label: "data(label)", color: "#98A0AA", "font-size": 9, "font-family": "Inter, sans-serif",
      "text-valign": "bottom", "text-margin-y": 5, width: 18, height: 18 } },
  { selector: 'node[kind="card"]', style: { "background-color": "#1E2937", "border-color": "#3D5675", shape: "round-rectangle", width: 26, height: 18 } },
  { selector: 'node[focus]', style: { "background-color": "#F26A21", "border-color": "#FF8A4C", color: "#E8EAED", width: 34, height: 22, "font-size": 11 } },
  { selector: 'node[kind="device"]', style: { "background-color": "#7A3410", "border-color": "#F26A21", shape: "diamond", width: 34, height: 34, color: "#FF8A4C" } },
  { selector: 'node[kind="txn"]', style: { "background-color": "#243141", "border-color": "#3D5675", shape: "ellipse", width: 14, height: 14 } },
  { selector: "edge", style: { width: 1, "line-color": "#2A3038", "curve-style": "bezier", opacity: 0.8 } },
  { selector: 'edge[kind="USED_DEVICE"]', style: { "line-color": "#7A3410", width: 1.5 } },
  { selector: ".dim", style: { opacity: 0.12 } },
];

function RingGraph({ data, uses, cutoffIndex }: { data: Neighbourhood; uses: RingUse[]; cutoffIndex: number }) {
  const box = useRef<HTMLDivElement>(null);
  const cy = useRef<cytoscape.Core | null>(null);

  useEffect(() => {
    if (!box.current) return;
    cy.current?.destroy();
    cy.current = cytoscape({
      container: box.current, elements: data.elements as any, style: STYLE,
      layout: { name: "concentric", concentric: (n: any) => (n.data("kind") === "device" ? 3 : n.data("focus") ? 2 : 1),
                levelWidth: () => 1, minNodeSpacing: 26, animate: true, animationDuration: 600 } as any,
      wheelSensitivity: 0.2,
    });
    return () => cy.current?.destroy();
  }, [data]);

  // time slider: only cards whose first ring use is at or before the cutoff stay lit
  useEffect(() => {
    const c = cy.current;
    if (!c || !uses.length) return;
    const visible = new Set(uses.slice(0, cutoffIndex + 1).map((u) => u.card_id));
    c.batch(() => {
      c.nodes().forEach((n) => {
        const kind = n.data("kind");
        const lit = kind !== "card" || n.data("focus") || visible.has(n.id());
        n.toggleClass("dim", !lit);
        n.connectedEdges().toggleClass("dim", !lit);
      });
    });
  }, [cutoffIndex, uses]);

  return <div ref={box} className="h-[26rem] rounded-lg border border-line-soft bg-ink-800" />;
}

function BurstChart({ rows, upto }: { rows: BurstRow[]; upto: number }) {
  const all = rows.map((r) => ({ ...r, t: new Date(r.ts.replace(" ", "T")).getTime() }));
  const data = all.slice(0, upto + 1);
  if (!all.length) return <Empty>No transactions in the window.</Empty>;
  const flagged = data.find((d) => d.flagged);
  return (
    <ResponsiveContainer width="100%" height={240}>
      <ScatterChart margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
        <CartesianGrid stroke="#1D2228" />
        <XAxis type="number" dataKey="t" scale="time" stroke="#6B737D" fontSize={11}
               domain={[all[0].t, all[all.length - 1].t]}
               tickFormatter={(t) => new Date(t).toISOString().slice(5, 16).replace("T", " ")} />
        <YAxis type="number" dataKey="amount" stroke="#6B737D" fontSize={11}
               domain={[0, Math.max(...all.map((d) => d.amount)) * 1.15]}
               tickFormatter={(v) => `$${v.toLocaleString()}`} />
        <Tooltip contentStyle={{ background: "#14171B", border: "1px solid #262B32", borderRadius: 8, fontSize: 12 }}
                 labelFormatter={() => ""} formatter={(_v, _n, p: any) => [
                   `${money(p.payload.amount)} · ${p.payload.channel} ${p.payload.product} · model ${p.payload.model_score?.toFixed?.(3)}`,
                   p.payload.txn_id]} />
        {flagged && <ReferenceLine x={flagged.t} stroke="#F26A21" strokeDasharray="4 3" />}
        <Scatter data={data}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.flagged ? "#F26A21" : d.in_episode ? "#FF8A4C" : "#3D5675"}
                  r={d.in_episode ? 7 : 4} />
          ))}
        </Scatter>
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export default function GraphExplorer() {
  const [params, setParams] = useSearchParams();
  const caseId = params.get("case") ?? "HHG-014";
  const [rows, setRows] = useState<CaseRow[]>([]);
  const [g, setG] = useState<Neighbourhood | null>(null);
  const [uses, setUses] = useState<RingUse[]>([]);
  const [burst, setBurst] = useState<BurstRow[]>([]);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [burstIdx, setBurstIdx] = useState(0);
  const [burstPlaying, setBurstPlaying] = useState(false);
  const [graphError, setGraphError] = useState<string | null>(null);

  useEffect(() => { api.cases().then(setRows).catch(() => setRows([])); }, []);
  useEffect(() => {
    setG(null); setUses([]); setBurst([]); setIdx(0); setPlaying(false);
    api.graph(caseId).then(setG).catch(() => setG(null));
    api.ring(caseId).then((r: any) => {
      setUses(r.uses); setIdx(Math.max(r.uses.length - 1, 0)); setGraphError(r.graph_error ?? null);
    }).catch(() => setUses([]));
    api.burst(caseId).then((b) => { setBurst(b.rows); setBurstIdx(Math.max(b.rows.length - 1, 0)); })
      .catch(() => setBurst([]));
  }, [caseId]);

  useEffect(() => {
    if (!playing || !uses.length) return;
    const t = setInterval(() => setIdx((i) => {
      if (i >= uses.length - 1) { setPlaying(false); return i; }
      return i + 1;
    }), 320);
    return () => clearInterval(t);
  }, [playing, uses.length]);

  useEffect(() => {
    if (!burstPlaying || !burst.length) return;
    const t = setInterval(() => setBurstIdx((i) => {
      if (i >= burst.length - 1) { setBurstPlaying(false); return i; }
      return i + 1;
    }), 420);
    return () => clearInterval(t);
  }, [burstPlaying, burst.length]);

  const cutoff = uses[idx];
  const shown = useMemo(() => uses.slice(0, idx + 1), [uses, idx]);
  const cards = new Set(shown.map((u) => u.card_id));
  const total = shown.reduce((s, u) => s + u.amount, 0);

  return (
    <div className="space-y-4">
      <Panel
        title="Graph explorer"
        subtitle="What the investigation actually traversed: the card, its transactions and the device that links other cards"
        right={
          <select value={caseId} onChange={(e) => setParams({ case: e.target.value })}
                  className="bg-ink-600 border border-line rounded-lg px-2.5 py-1.5 text-sm focus:outline-none focus:border-accent/60">
            {rows.map((r) => <option key={r.case_id} value={r.case_id}>{r.case_id} · {r.verdict}</option>)}
          </select>
        }>
        {!g ? <Spinner label="Loading the neighbourhood" /> : (
          <div className="grid grid-cols-1 xl:grid-cols-[2fr_1fr] gap-4">
            <div>
              <RingGraph data={g} uses={uses} cutoffIndex={idx} />
              {graphError && (
                <p className="mt-3 text-xs text-verdict-uncertain border border-verdict-uncertain/30
                              bg-verdict-uncertain/5 rounded-lg p-2">
                  Live graph unavailable ({graphError}), so the time slider is off. The layout above comes from the
                  findings recorded with the case.
                </p>
              )}
              {uses.length > 0 && (
                <div className="mt-3 space-y-2">
                  <div className="flex items-center gap-3">
                    <button className="btn-accent" onClick={() => { if (idx >= uses.length - 1) setIdx(0); setPlaying(!playing); }}>
                      <Play className="h-3.5 w-3.5" /> {playing ? "pause" : "play"}
                    </button>
                    <button className="btn-ghost" onClick={() => { setIdx(uses.length - 1); setPlaying(false); }}>
                      <RotateCcw className="h-3.5 w-3.5" /> all
                    </button>
                    <input type="range" min={0} max={uses.length - 1} value={idx}
                           onChange={(e) => { setPlaying(false); setIdx(Number(e.target.value)); }}
                           className="flex-1 accent-[#F26A21]" />
                    <span className="mono text-xs text-fg-muted w-40 text-right">{cutoff?.ts}</span>
                  </div>
                  <div className="flex gap-3 text-xs text-fg-muted">
                    <span><span className="text-accent-soft">{cards.size}</span> cards</span>
                    <span><span className="text-accent-soft">{shown.length}</span> uses</span>
                    <span><span className="text-accent-soft">{money(total)}</span> so far</span>
                  </div>
                </div>
              )}
            </div>
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <Stat label="Nodes" value={g.elements.filter((e) => !e.data.source).length} />
                <Stat label="Edges" value={g.elements.filter((e) => e.data.source).length} />
              </div>
              <div className="flex flex-wrap gap-2 text-xs">
                <Tag tone="accent"><CreditCard className="h-3 w-3" /> flagged card</Tag>
                <Tag><CreditCard className="h-3 w-3" /> other card</Tag>
                <Tag tone="accent"><Cpu className="h-3 w-3" /> device profile</Tag>
                <Tag><Receipt className="h-3 w-3" /> transaction</Tag>
              </div>
              {g.ring ? (
                <div className="panel p-3">
                  <div className="kv mb-1">Ring device</div>
                  <p className="mono text-[11px] text-accent-soft break-words">{g.ring_profiles[0]}</p>
                  <p className="text-xs text-fg-muted mt-2">
                    Every card below used this one profile behind an anonymous proxy inside the window. Drag the
                    slider to watch the ring appear card by card.
                  </p>
                </div>
              ) : (
                <div className="panel p-3 text-xs text-fg-muted">
                  No ring on this case: the graph shows the card and the transactions the policy put in the episode.
                </div>
              )}
              {shown.length > 0 && (
                <div className="panel p-3 max-h-56 overflow-y-auto">
                  <div className="kv mb-2">Uses in order</div>
                  <ul className="space-y-1">
                    {shown.slice().reverse().map((u) => (
                      <motion.li key={u.txn_id} initial={{ opacity: 0, x: -4 }} animate={{ opacity: 1, x: 0 }}
                                 className="flex items-center justify-between gap-2 text-xs">
                        <span className="mono text-fg-muted">{u.ts.slice(5, 16)}</span>
                        <span className="mono">{u.card_id}</span>
                        <span className="mono text-accent-soft">{money(u.amount)}</span>
                      </motion.li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        )}
      </Panel>

      <Panel title="Burst timeline"
             subtitle="The card's transactions 48 h around the flagged one; filled points are the episode"
             right={burst.length > 1 && (
               <span className="text-xs text-fg-muted">
                 <span className="text-accent-soft">{burst.filter((r) => r.in_episode).length}</span> of {burst.length}
                 {" "}in the episode
               </span>)}>
        <BurstChart rows={burst} upto={burstIdx} />
        {burst.length > 1 && (
          <div className="mt-3 flex items-center gap-3">
            <button className="btn-accent"
                    onClick={() => { if (burstIdx >= burst.length - 1) setBurstIdx(0); setBurstPlaying(!burstPlaying); }}>
              <Play className="h-3.5 w-3.5" /> {burstPlaying ? "pause" : "play"}
            </button>
            <button className="btn-ghost" onClick={() => { setBurstIdx(burst.length - 1); setBurstPlaying(false); }}>
              <RotateCcw className="h-3.5 w-3.5" /> all
            </button>
            <input type="range" min={0} max={burst.length - 1} value={burstIdx}
                   onChange={(e) => { setBurstPlaying(false); setBurstIdx(Number(e.target.value)); }}
                   className="flex-1 accent-[#F26A21]" />
            <span className="mono text-xs text-fg-muted w-40 text-right">{burst[burstIdx]?.ts}</span>
          </div>
        )}
        {burst.length > 1 && (
          <p className="text-xs text-fg-faint mt-2">
            Running total to here:{" "}
            <span className="text-accent-soft">
              {money(burst.slice(0, burstIdx + 1).filter((r) => r.in_episode).reduce((s, r) => s + r.amount, 0))}
            </span>{" "}in episode transactions.
          </p>
        )}
      </Panel>
    </div>
  );
}
