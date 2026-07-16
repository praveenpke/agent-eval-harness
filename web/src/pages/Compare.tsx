import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  api,
  CompareResult,
  formatMs,
  formatPercent,
  RunSummary,
} from "../api";
import { ErrorBox, PassBadge, Tags } from "../components/ui";

const STATUS_BADGE: Record<string, string> = {
  regressed: "fail",
  improved: "pass",
  unchanged: "neutral",
  added: "warn",
  removed: "warn",
};

export default function ComparePage() {
  const [params, setParams] = useSearchParams();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [error, setError] = useState<unknown>(null);

  const base = params.get("base") ?? "";
  const candidate = params.get("candidate") ?? "";

  useEffect(() => {
    api.runs().then(setRuns).catch(setError);
  }, []);

  useEffect(() => {
    setResult(null);
    setError(null);
    if (base && candidate) {
      api.compare(base, candidate).then(setResult).catch(setError);
    }
  }, [base, candidate]);

  const setParam = (key: "base" | "candidate", value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next);
  };

  return (
    <>
      <h2>Run comparison</h2>
      <div className="compare-pickers">
        <div>
          <label>baseline</label>
          <select value={base} onChange={(e) => setParam("base", e.target.value)}>
            <option value="">select run…</option>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} ({formatPercent(run.aggregates.pass_rate)})
              </option>
            ))}
          </select>
        </div>
        <div>
          <label>candidate</label>
          <select
            value={candidate}
            onChange={(e) => setParam("candidate", e.target.value)}
          >
            <option value="">select run…</option>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} ({formatPercent(run.aggregates.pass_rate)})
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <ErrorBox error={error} />}
      {!result && !error && base && candidate && (
        <p className="muted">Comparing…</p>
      )}
      {!base || !candidate ? (
        <p className="muted">Select a baseline and a candidate run to compare.</p>
      ) : null}

      {result && (
        <>
          <div className="cards">
            <div className="card">
              <div className="label">Gate</div>
              <div className={`value ${result.gate.passed ? "pass" : "fail"}`}>
                {result.gate.passed ? "PASSED" : "FAILED"}
              </div>
            </div>
            <div className="card">
              <div className="label">Baseline pass rate</div>
              <div className="value">
                {formatPercent(result.baseline.aggregates.pass_rate)}
              </div>
            </div>
            <div className="card">
              <div className="label">Candidate pass rate</div>
              <div className="value">
                {formatPercent(result.candidate.aggregates.pass_rate)}
              </div>
            </div>
            <div className="card">
              <div className="label">Avg latency Δ</div>
              <div className="value">
                {formatMs(
                  result.candidate.aggregates.avg_latency_ms -
                    result.baseline.aggregates.avg_latency_ms,
                )}
              </div>
            </div>
          </div>

          {result.gate.regressions.length > 0 && (
            <>
              <h3>Regressions</h3>
              <ul className="list-plain">
                {result.gate.regressions.map((line) => (
                  <li key={line} className="delta-neg">
                    {line}
                  </li>
                ))}
              </ul>
            </>
          )}
          {result.gate.improvements.length > 0 && (
            <>
              <h3>Improvements</h3>
              <ul className="list-plain">
                {result.gate.improvements.map((line) => (
                  <li key={line} className="delta-pos">
                    {line}
                  </li>
                ))}
              </ul>
            </>
          )}
          {result.gate.warnings.length > 0 && (
            <>
              <h3>Warnings</h3>
              <ul className="list-plain">
                {result.gate.warnings.map((line) => (
                  <li key={line} className="muted">
                    {line}
                  </li>
                ))}
              </ul>
            </>
          )}

          <h3>Per-case deltas</h3>
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Tags</th>
                <th>Baseline</th>
                <th>Candidate</th>
                <th>Status</th>
                <th className="num">Latency Δ</th>
                <th>Score deltas</th>
              </tr>
            </thead>
            <tbody>
              {result.cases.map((caseDelta) => (
                <tr key={caseDelta.case_id}>
                  <td className="mono">{caseDelta.case_id}</td>
                  <td>
                    <Tags tags={caseDelta.tags} />
                  </td>
                  <td>
                    <PassBadge passed={caseDelta.baseline_passed} />
                  </td>
                  <td>
                    <PassBadge passed={caseDelta.candidate_passed} />
                  </td>
                  <td>
                    <span className={`badge ${STATUS_BADGE[caseDelta.status]}`}>
                      {caseDelta.status}
                    </span>
                  </td>
                  <td className="num">
                    {caseDelta.latency_delta_ms == null
                      ? "–"
                      : formatMs(caseDelta.latency_delta_ms)}
                  </td>
                  <td className="mono">
                    {Object.entries(caseDelta.score_deltas).map(([scorer, delta]) => (
                      <div
                        key={scorer}
                        className={delta > 0 ? "delta-pos" : "delta-neg"}
                      >
                        {scorer}: {delta > 0 ? "+" : ""}
                        {delta.toFixed(2)}
                      </div>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </>
  );
}
