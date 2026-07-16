import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, formatMs, formatPercent, formatTimestamp, RunSummary } from "../api";
import { ErrorBox } from "../components/ui";

export default function RunsList() {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const navigate = useNavigate();

  useEffect(() => {
    api.runs().then(setRuns).catch(setError);
  }, []);

  if (error) return <ErrorBox error={error} />;
  if (!runs) return <p className="muted">Loading runs…</p>;
  if (runs.length === 0)
    return (
      <>
        <h2>Runs</h2>
        <p className="muted">
          No runs yet. Produce one with:{" "}
          <code className="mono">
            eval-harness run --target examples.demo_agent.agent:build_graph --dataset
            examples/demo_agent/golden_dataset.yaml
          </code>
        </p>
      </>
    );

  return (
    <>
      <h2>Runs</h2>
      <table>
        <thead>
          <tr>
            <th>Run</th>
            <th>Created</th>
            <th>Target</th>
            <th>Judge</th>
            <th className="num">Cases</th>
            <th className="num">Pass rate</th>
            <th className="num">Avg latency</th>
            <th>Status</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run, index) => {
            const allPass = run.aggregates.passed_cases === run.aggregates.total_cases;
            const previous = runs[index + 1];
            return (
              <tr
                key={run.run_id}
                className="clickable"
                onClick={() => navigate(`/runs/${run.run_id}`)}
              >
                <td className="mono">
                  <Link to={`/runs/${run.run_id}`}>{run.run_id}</Link>
                </td>
                <td className="muted">{formatTimestamp(run.created_at)}</td>
                <td className="mono">{run.target}</td>
                <td>{run.judge}</td>
                <td className="num">
                  {run.aggregates.passed_cases}/{run.aggregates.total_cases}
                </td>
                <td className="num">{formatPercent(run.aggregates.pass_rate)}</td>
                <td className="num">{formatMs(run.aggregates.avg_latency_ms)}</td>
                <td>
                  <span className={`badge ${allPass ? "pass" : "fail"}`}>
                    {allPass ? "ALL PASS" : "FAILURES"}
                  </span>
                </td>
                <td onClick={(e) => e.stopPropagation()}>
                  {previous && (
                    <Link
                      to={`/compare?base=${previous.run_id}&candidate=${run.run_id}`}
                      className="muted"
                    >
                      vs prev
                    </Link>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}
