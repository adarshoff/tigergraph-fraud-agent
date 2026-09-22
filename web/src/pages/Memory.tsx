/** Case memory: this run's investigations and the closed cases they cite, linked by pattern. */
import cytoscape from "cytoscape";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Empty, Panel, Spinner, Stat, Tag } from "../components/ui";
import { api, money, type GraphElement } from "../lib/api";

const STYLE: cytoscape.StylesheetJson = [
  { selector: "node", style: {
      label: "data(label)", "font-size": 9, "font-family": "Inter, sans-serif", color: "#98A0AA",
      "text-valign": "bottom", "text-margin-y": 4, width: 16, height: 16,
      "background-color": "#20252B", "border-width": 1, "border-color": "#3A424C" } },
  { selector: 'node[kind="investigation"]', style: {
      "background-color": "#F26A21", "border-color": "#FF8A4C", shape: "round-rectangle",
      width: 30, height: 20, color: "#E8EAED", "font-size": 10 } },
  { selector: 'node[kind="closed"]', style: { "background-color": "#1E2937", "border-color": "#3D5675" } },
  { selector: 'node[verdict="legitimate"]', style: { "background-color": "#1B3B2E", "border-color": "#37D399" } },
  { selector: 'node[verdict="uncertain"]', style: { "background-color": "#3B3117", "border-color": "#FFB020" } },
  { selector: "edge", style: { width: 1, "line-color": "#2A3038", "curve-style": "bezier" } },
  { selector: 'edge[same_pattern]', style: { "line-color": "#F26A21", width: 1.6, opacity: 0.9 } },
  { selector: ".faded", style: { opacity: 0.12 } },
];

export default function Memory() {
  const box = useRef<HTMLDivElement>(null);
  const cy = useRef<cytoscape.Core | null>(null);
  const [elements, setElements] = useState<GraphElement[] | null>(null);
  const [selected, setSelected] = useState<Record<string, any> | null>(null);
  const navigate = useNavigate();

  useEffect(() => { api.memory().then((m) => setElements(m.elements)).catch(() => setElements([])); }, []);

  useEffect(() => {
    if (!box.current || !elements?.length) return;
    cy.current?.destroy();
    const c = cytoscape({
      container: box.current, elements: elements as any, style: STYLE,
      layout: { name: "cose", animate: true, animationDuration: 700, nodeRepulsion: 9000, idealEdgeLength: 70,
                padding: 24 } as any,
      wheelSensitivity: 0.2,
    });
    c.on("tap", "node", (e) => {
      const n = e.target;
      setSelected(n.data());
      c.elements().addClass("faded");
      n.removeClass("faded");
      n.neighborhood().removeClass("faded");
      n.connectedEdges().removeClass("faded");
    });
    c.on("tap", (e) => { if (e.target === c) { setSelected(null); c.elements().removeClass("faded"); } });
    cy.current = c;
    return () => c.destroy();
  }, [elements]);

  if (!elements) return <Spinner label="Loading case memory" />;

  const investigations = elements.filter((e) => e.data.kind === "investigation");
  const closed = elements.filter((e) => e.data.kind === "closed");
  const links = elements.filter((e) => e.data.source);
  const samePattern = links.filter((e) => e.data.same_pattern);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <Stat label="Investigations" value={investigations.length} hint="written to the graph this run" />
        <Stat label="Closed cases cited" value={closed.length} hint="from the bank's history" />
        <Stat label="Links" value={links.length} hint="SIMILAR_TO edges" />
        <Stat label="Same pattern" value={samePattern.length} hint="cited case shares the pattern" />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[2fr_1fr] gap-4">
        <Panel title="Case memory" subtitle="Orange: this run. Blue: closed cases. Orange links share the pattern.">
          <div ref={box} className="h-[32rem] rounded-lg border border-line-soft bg-ink-800" />
          <p className="text-xs text-fg-faint mt-2">
            Click a node to isolate it. The next investigation retrieves these same links from TigerGraph.
          </p>
        </Panel>

        <Panel title={selected ? selected.label : "Selection"} subtitle={selected ? selected.kind : "click a node"}>
          {!selected ? (
            <Empty>Nothing selected. HHG-006 sits on five structuring precedents; HHG-014 on the August ring.</Empty>
          ) : selected.kind === "investigation" ? (
            <div className="space-y-2">
              <div className="flex flex-wrap gap-1.5">
                <Tag tone={selected.verdict === "fraud" ? "warn" : selected.verdict === "legitimate" ? "ok" : "default"}>
                  {selected.verdict}
                </Tag>
                <Tag>{String(selected.pattern).replace(/_/g, " ")}</Tag>
                {selected.sar && <Tag tone="warn">report filed</Tag>}
              </div>
              <div className="text-sm text-fg-muted">
                probability {Number(selected.probability).toFixed(2)} · exposure {money(Number(selected.exposure))}
              </div>
              <div className="mono text-xs text-fg-faint">{selected.graph_case_id}</div>
              <button className="btn-accent" onClick={() => navigate(`/case/${selected.id}`)}>open case</button>
            </div>
          ) : (
            <div className="space-y-2">
              <div className="flex flex-wrap gap-1.5">
                <Tag tone={selected.outcome === "confirmed_fraud" ? "warn" : "ok"}>
                  {String(selected.outcome).replace("_", " ")}
                </Tag>
                <Tag>{String(selected.pattern).replace(/_/g, " ")}</Tag>
              </div>
              <div className="text-sm text-fg-muted">exposure {money(Number(selected.exposure))}</div>
              <p className="text-xs text-fg-muted leading-relaxed">{selected.notes}</p>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
