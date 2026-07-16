// API client + types mirroring agent_eval_harness.artifacts

export interface Aggregates {
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  avg_latency_ms: number;
  avg_steps: number;
  total_input_tokens: number | null;
  total_output_tokens: number | null;
  scorer_averages: Record<string, number>;
  scorer_pass_rates: Record<string, number>;
}

export interface RunSummary {
  run_id: string;
  created_at: string;
  target: string;
  dataset_path: string;
  judge: string;
  harness_version: string;
  aggregates: Aggregates;
}

export interface CaseAssertions {
  answer_contains: string[];
  answer_regex: string | null;
  max_steps: number | null;
  forbidden_tools: string[];
}

export interface EvalCase {
  id: string;
  input: string;
  expected_behavior: string;
  expected_tools: string[];
  tags: string[];
  assertions: CaseAssertions;
}

export interface ToolCallRecord {
  id: string;
  name: string;
  args: Record<string, unknown>;
  result: string | null;
  error: string | null;
  duration_ms: number | null;
}

export interface TrajectoryMessage {
  role: string;
  content: string;
  tool_calls: { id: string; name: string; args: Record<string, unknown> }[];
  tool_call_id: string | null;
}

export interface TrajectoryStep {
  index: number;
  node: string;
  duration_ms: number;
  messages: TrajectoryMessage[];
  tool_calls: ToolCallRecord[];
}

export interface Trajectory {
  case_id: string;
  input: string;
  steps: TrajectoryStep[];
  final_answer: string;
  total_duration_ms: number;
  input_tokens: number | null;
  output_tokens: number | null;
  error: string | null;
}

export interface ScoreResult {
  scorer: string;
  score: number;
  passed: boolean;
  gating: boolean;
  reasoning: string;
  details: Record<string, unknown>;
}

export interface CaseResult {
  case: EvalCase;
  trajectory: Trajectory;
  scores: ScoreResult[];
  passed: boolean;
}

export interface RunDetail extends RunSummary {
  cases: CaseResult[];
}

export interface CaseDelta {
  case_id: string;
  status: "added" | "removed" | "regressed" | "improved" | "unchanged";
  tags: string[];
  baseline_passed: boolean | null;
  candidate_passed: boolean | null;
  latency_delta_ms: number | null;
  score_deltas: Record<string, number>;
}

export interface CompareResult {
  baseline: RunSummary;
  candidate: RunSummary;
  gate: {
    passed: boolean;
    regressions: string[];
    improvements: string[];
    warnings: string[];
  };
  cases: CaseDelta[];
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      /* keep statusText */
    }
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  runs: () => getJson<RunSummary[]>("/api/runs"),
  run: (runId: string) => getJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`),
  caseDetail: (runId: string, caseId: string) =>
    getJson<CaseResult>(
      `/api/runs/${encodeURIComponent(runId)}/cases/${encodeURIComponent(caseId)}`,
    ),
  compare: (base: string, candidate: string) =>
    getJson<CompareResult>(
      `/api/compare?base=${encodeURIComponent(base)}&candidate=${encodeURIComponent(candidate)}`,
    ),
};

export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`;
}

export function formatPercent(fraction: number): string {
  return `${(fraction * 100).toFixed(0)}%`;
}

export function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  return isNaN(date.getTime()) ? iso : date.toLocaleString();
}
