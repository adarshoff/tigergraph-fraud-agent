/** App shell: left sidebar, top bar, content. Sentinel is our product name; TigerGraph is credited, not imitated. */
import clsx from "clsx";
import { motion } from "framer-motion";
import { Activity, Brain, FolderSearch, Network, ShieldCheck, Waypoints } from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useEffect, useState } from "react";
import { api } from "../lib/api";

const NAV = [
  { to: "/", label: "Case queue", icon: FolderSearch, end: true },
  { to: "/graph", label: "Graph explorer", icon: Network },
  { to: "/live", label: "Live investigation", icon: Activity },
  { to: "/memory", label: "Case memory", icon: Brain },
];

function Health() {
  const [state, setState] = useState<{ cases: number; graph: boolean } | null>(null);
  useEffect(() => { api.health().then(setState).catch(() => setState(null)); }, []);
  return (
    <div className="flex items-center gap-2 text-xs text-fg-faint">
      <span className={clsx("h-1.5 w-1.5 rounded-full", state ? "bg-verdict-legit animate-pulseRing" : "bg-verdict-fraud")} />
      {state ? `${state.cases} cases · graph ${state.graph ? "connected" : "idle"}` : "api offline"}
    </div>
  );
}

export default function Layout() {
  const { pathname } = useLocation();
  return (
    <div className="min-h-screen grid grid-cols-[232px_1fr] bg-ink-900">
      <aside className="border-r border-line bg-ink-800 flex flex-col">
        <div className="px-4 h-14 flex items-center gap-2.5 border-b border-line">
          <div className="h-7 w-7 rounded-lg bg-accent/15 border border-accent/40 grid place-items-center">
            <ShieldCheck className="h-4 w-4 text-accent" />
          </div>
          <div className="leading-tight">
            <div className="text-[15px] font-semibold tracking-tight">Sentinel</div>
            <div className="text-[10px] uppercase tracking-[0.14em] text-fg-faint">Fraud investigation</div>
          </div>
        </div>

        <nav className="p-2 space-y-0.5">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end}
              className={({ isActive }) => clsx(
                "relative flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-colors",
                isActive ? "text-fg bg-ink-600" : "text-fg-muted hover:text-fg hover:bg-ink-700")}>
              {({ isActive }) => (<>
                {isActive && (
                  <motion.span layoutId="nav-active" className="absolute left-0 top-1.5 bottom-1.5 w-0.5 rounded-full bg-accent" />
                )}
                <Icon className="h-4 w-4" />
                {label}
              </>)}
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto p-3 space-y-2">
          <div className="panel p-3">
            <div className="kv mb-1">Decisions</div>
            <p className="text-[11px] leading-relaxed text-fg-muted">
              Verdicts, actions and approval routes come from the policy engine. This console shows them; it never
              recomputes one.
            </p>
          </div>
          <a href="https://www.tigergraph.com" target="_blank" rel="noreferrer"
             className="flex items-center gap-2 px-2 py-1.5 rounded-lg border border-line-soft text-[11px] text-fg-faint hover:text-fg-muted hover:border-line">
            <Waypoints className="h-3.5 w-3.5 text-accent" />
            Built on TigerGraph
          </a>
        </div>
      </aside>

      <div className="flex flex-col min-w-0">
        <header className="h-14 border-b border-line bg-ink-800/80 backdrop-blur flex items-center justify-between px-5">
          <div className="text-sm text-fg-muted">
            {NAV.find((n) => (n.end ? pathname === n.to : pathname.startsWith(n.to)))?.label ?? "Case"}
          </div>
          <Health />
        </header>
        <main className="flex-1 min-w-0 p-5"><Outlet /></main>
      </div>
    </div>
  );
}
