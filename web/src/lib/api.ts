/** Typed client for the investigation API. The UI only reads decisions; it never computes one. */
const BASE = "/api";

export type Verdict = "fraud" | "legitimate" | "uncertain";
export type Route = "auto" | "L1" | "L2";

export interface ActionRec { action: string; route: Route; reason: string }
export interface ApprovalEntry {
  action: string; route: Route; decision: "approved" | "rejected"; approver: string; note: string; at: string;
}
export interface CaseRow {
  case_id: string; opened_at: string; trigger_type: string; trigger_text: string;
  card_id: string; customer_id: string; bank_risk_score: number | null;
  verdict: Verdict; fraud_probability: number; pattern: string; exposure_usd: number;
  status: string; sar: boolean; n_affected: number; n_connected: number;
  tool_calls: number; tokens: number; latency_s: number; graph_case_id: string;
  needs_approval: ActionRec[]; approval_status: string; approvals: ApprovalEntry[];
}
export interface RunRecord { recorded_at: string; events: number; seconds: number; tokens: number }
export interface Evidence { claim: string; source: string; ref: string; entity_ids: string[] }
export interface Finding {
  detector: string; fired: boolean; summary: string; txn_ids: string[]; card_ids: string[];
  device_profiles: string[]; details: Record<string, any>;
}
export interface LlmTool {
  tool: string; params: Record<string, any>; used_params?: Record<string, any>; reason: string;
  result: string; changed_the_finding?: boolean;
}
export interface EpisodeTxn { id: string; ts: string; amount: number; channel: string; product_cd: string }
export interface CaseDetail {
  case_id: string;
  case: {
    status: string; verdict: Verdict; fraud_probability: number; pattern: string; pattern_description: string;
    affected_txn_ids: string[]; first_suspicious_txn_id: string; connected_card_ids: string[];
    connected_device_profiles: string[]; exposure_usd: number; evidence: Evidence[];
    similar_prior_cases: string[]; summary: string; written_to_graph: boolean; graph_case_id: string;
  };
  evidence_requests: { type: string; asked_after_step: number; assumed_response: string }[];
  next_best_actions: { initial: ActionRec[]; final: ActionRec[]; what_changed: string };
  sar: { file: boolean; reason: string; narrative: string; subjects: string[]; total_amount_usd: number;
         activity_dates: string[] };
  stop_reason: string; tool_calls: number; tokens: number; latency_s: number;
  pack: Record<string, string>;
  findings: Record<string, Finding>;
  llm_tools: LlmTool[];
  citations: Evidence[];
  retrieved: { policy?: RetrievedChunk[]; cases?: RetrievedChunk[] };
  graph_evidence: Evidence[];
  approval: { approval_status: string; approvals: ApprovalEntry[]; required: ActionRec[] };
  episode: EpisodeTxn[];
}
export interface RetrievedChunk {
  chunk_id: string; doc_type: string; title: string; text: string; distance: number;
}
export interface SimilarCase {
  case_id: string; opened_at: string; outcome: string; pattern: string; n_txns: number; exposure_usd: number;
  report_filed: string; actions_taken: string; notes: string; card_id: string; customer_id: string;
  via: string; coverage: number | null;
}
export interface GraphElement { data: Record<string, any> }
export interface Neighbourhood {
  case_id: string; elements: GraphElement[]; ring: boolean; time_range: string[]; ring_profiles: string[];
}
export interface RingUse {
  txn_id: string; card_id: string; customer_id: string; ts: string; amount: number; proxy: string; status: string;
}
export interface BurstRow {
  txn_id: string; ts: string; amount: number; channel: string; product: string; model_score: number;
  in_episode: boolean; flagged: boolean;
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} on ${path}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => get<{ status: string; cases: number; graph: boolean }>("/health"),
  cases: () => get<CaseRow[]>("/cases"),
  case: (id: string) => get<CaseDetail>(`/cases/${id}`),
  similar: (id: string) => get<SimilarCase[]>(`/cases/${id}/similar`),
  graph: (id: string) => get<Neighbourhood>(`/cases/${id}/graph`),
  ring: (id: string) => get<{ case_id: string; profile: string; uses: RingUse[] }>(`/cases/${id}/ring`),
  burst: (id: string) => get<{ case_id: string; card_id: string; rows: BurstRow[] }>(`/cases/${id}/burst`),
  memory: () => get<{ elements: GraphElement[] }>("/memory"),
  approval: (id: string) => get<CaseDetail["approval"]>(`/cases/${id}/approval`),
  approve: async (id: string, body: { action: string; decision: string; approver?: string; note?: string }) => {
    const res = await fetch(`${BASE}/cases/${id}/approval`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({ detail: res.statusText }))).detail);
    return res.json();
  },
  /** Which cases have a recorded run that can be replayed without spending tokens. */
  runs: async (): Promise<Record<string, RunRecord>> => {
    const res = await fetch(`${BASE}/runs`);
    if (!res.ok) throw new Error(`runs ${res.status}`);
    return res.json();
  },
  /** Server-Sent Events for an investigation. mode "replay" streams a recorded run. Returns a closer. */
  stream: (id: string, onEvent: (e: any) => void, onEnd: () => void,
           opts: { mode?: "live" | "replay"; speed?: number } = {}) => {
    const q = new URLSearchParams({ mode: opts.mode ?? "live", speed: String(opts.speed ?? 1) });
    const src = new EventSource(`${BASE}/cases/${id}/stream?${q}`);
    src.onmessage = (m) => { try { onEvent(JSON.parse(m.data)); } catch { /* keep-alive */ } };
    src.addEventListener("end", () => { src.close(); onEnd(); });
    src.onerror = () => { src.close(); onEnd(); };
    return () => src.close();
  },
};

export const money = (n: number) =>
  n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
export const pct = (n: number) => `${Math.round(n * 100)}%`;
export const shortTs = (ts: string) => (ts || "").slice(0, 16).replace("T", " ");
