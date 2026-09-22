/** Small presentational pieces shared by every screen. */
import clsx from "clsx";
import { motion } from "framer-motion";
import type { ReactNode } from "react";
import type { Route, Verdict } from "../lib/api";

export function Panel({ title, subtitle, right, children, className }: {
  title?: ReactNode; subtitle?: ReactNode; right?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={clsx("panel", className)}>
      {(title || right) && (
        <header className="panel-head">
          <div>
            <h2 className="text-sm font-semibold tracking-tight">{title}</h2>
            {subtitle && <p className="text-xs text-fg-muted mt-0.5">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

const verdictStyle: Record<Verdict, string> = {
  fraud: "bg-verdict-fraud/10 border-verdict-fraud/40 text-verdict-fraud",
  legitimate: "bg-verdict-legit/10 border-verdict-legit/40 text-verdict-legit",
  uncertain: "bg-verdict-uncertain/10 border-verdict-uncertain/40 text-verdict-uncertain",
};

export const VerdictBadge = ({ verdict }: { verdict: Verdict }) => (
  <span className={clsx("chip", verdictStyle[verdict])}>{verdict}</span>
);

const routeStyle: Record<Route, string> = {
  auto: "bg-ink-500 border-line text-fg-muted",
  L1: "bg-accent/10 border-accent/40 text-accent-soft",
  L2: "bg-verdict-fraud/10 border-verdict-fraud/40 text-verdict-fraud",
};

export const RouteBadge = ({ route }: { route: Route }) => (
  <span className={clsx("chip", routeStyle[route])}>{route}</span>
);

export const Tag = ({ children, tone = "default" }: { children: ReactNode; tone?: "default" | "accent" | "ok" | "warn" }) => (
  <span className={clsx("chip", {
    "bg-ink-500 border-line text-fg-muted": tone === "default",
    "bg-accent/10 border-accent/40 text-accent-soft": tone === "accent",
    "bg-verdict-legit/10 border-verdict-legit/40 text-verdict-legit": tone === "ok",
    "bg-verdict-uncertain/10 border-verdict-uncertain/40 text-verdict-uncertain": tone === "warn",
  })}>{children}</span>
);

/** Probability as a thin bar; orange for the agent's number, never a traffic light. */
export function ProbBar({ value, width = 96 }: { value: number; width?: number }) {
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 rounded-full bg-ink-500 overflow-hidden" style={{ width }}>
        <motion.div className="h-full bg-accent" initial={{ width: 0 }} animate={{ width: `${value * 100}%` }}
                    transition={{ duration: 0.5, ease: "easeOut" }} />
      </div>
      <span className="mono text-fg-muted w-9 text-right">{value.toFixed(2)}</span>
    </div>
  );
}

export const Stat = ({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) => (
  <div className="panel p-3">
    <div className="kv">{label}</div>
    <div className="text-lg font-semibold mt-1 leading-tight">{value}</div>
    {hint && <div className="text-xs text-fg-faint mt-0.5">{hint}</div>}
  </div>
);

export const Empty = ({ children }: { children: ReactNode }) => (
  <div className="text-sm text-fg-faint py-8 text-center">{children}</div>
);

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-sm text-fg-muted py-6 justify-center">
      <span className="h-3 w-3 rounded-full border-2 border-accent border-t-transparent animate-spin" />
      {label ?? "Loading"}
    </div>
  );
}
