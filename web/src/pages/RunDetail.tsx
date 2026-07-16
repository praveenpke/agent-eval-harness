import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  api,
  formatMs,
  formatPercent,
  formatTimestamp,
  RunDetail,
} from "../api";
import { ErrorBox, PassBadge, ScoreBar, Tags } from "../components/ui";

export default function RunDetailPage() {
  const { runId } = useParams<{ runId: string }>();
  const [run, setRun] = useState<RunDetail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [tagFilter, setTagFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const navigate = useNavigate();

  useEffect(() => {
    if (runId) api.run(runId).then(setRun).catch(setError);
  }, [runId]);

  const allTags = useMemo(() => {
    if (!run) return [];
    return [...new Set(run.cases.flatMap((c) => c.case.tags))].sort();
  }, [run]);

  if (error) return <ErrorBox error={error} />;
  if (!run) return <p className="muted">Loading run…</p>;

  const cases = run.cases.filter((caseResult) => {
    if (tagFilter !== "all" && !caseResult.case.tags.includes(tagFilter)) return false;
    if (statusFilter === "pass" && !caseResult.passed) return false;
    if (statusFilter === "fail" && caseResult.passed) return false;
    return true;
  });
  const agg = run.aggregates;

  return (
    <>
      <h2 className="mono">{run.run_id}</h2>
      <p className="muted">
        {formatTimestamp(run.created_at)} · target <span className="mono">{run.target}</span> ·
        dataset <span className="mono">{run.dataset_path}</span> · judge {run.judge}
      </p>

      <div className="cards">
        <div className="card">
          <div className="label">Pass rate</div>
          <div className={`value ${agg.pass_rate === 1 ? "pass" : "fail"}`}>
            {formatPercent(agg.pass_rate)}
          </div>
        </div>
        <div className="card">
          <div className="label">Cases</div>
          <div className="value">
            {agg.passed_cases}/{agg.total_cases}
          </div>
        </div>
        <div className="card">
          <div className="label">Avg latency</div>
          <div className="value">{formatMs(agg.avg_latency_ms)}</div>
        </div>
        <div className="card">
          <div className="label">Avg steps</div>
          <div className="value">{agg.avg_steps.toFixed(1)}</div>
        </div>
        {agg.total_input_tokens != null && (
          <div className="card">
            <div className="label">Tokens in / out</div>
            <div className="value">
              {agg.total_input_tokens} / {agg.total_output_tokens}
            </div>
          </div>
        )}
      </div>

      <h3>Scorer averages</h3>
      {Object.entries(agg.scorer_averages).map(([name, value]) => (
        <ScoreBar
          key={name}
          name={name}
          value={value}
          passRate={agg.scorer_pass_rates[name]}
        />
      ))}

      <h3>Cases</h3>
      <div className="filters">
        <select value={tagFilter} onChange={(e) => setTagFilter(e.target.value)}>
          <option value="all">all tags</option>
          {allTags.map((tag) => (
            <option key={tag} value={tag}>
              {tag}
            </option>
          ))}
        </select>
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="all">all statuses</option>
          <option value="pass">pass only</option>
          <option value="fail">fail only</option>
        </select>
        <span className="muted">
          {cases.length} of {run.cases.length} cases
        </span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Case</th>
            <th>Tags</th>
            <th>Status</th>
            <th className="num">Steps</th>
            <th className="num">Tool calls</th>
            <th className="num">Latency</th>
            <th>Failing scorers</th>
          </tr>
        </thead>
        <tbody>
          {cases.map((caseResult) => {
            const failing = caseResult.scores
              .filter((s) => s.gating && !s.passed)
              .map((s) => s.scorer);
            const toolCalls = caseResult.trajectory.steps.reduce(
              (n, step) => n + step.tool_calls.length,
              0,
            );
            return (
              <tr
                key={caseResult.case.id}
                className="clickable"
                onClick={() => navigate(`/runs/${run.run_id}/cases/${caseResult.case.id}`)}
              >
                <td className="mono">
                  <Link to={`/runs/${run.run_id}/cases/${caseResult.case.id}`}>
                    {caseResult.case.id}
                  </Link>
                </td>
                <td>
                  <Tags tags={caseResult.case.tags} />
                </td>
                <td>
                  <PassBadge passed={caseResult.passed} />
                </td>
                <td className="num">{caseResult.trajectory.steps.length}</td>
                <td className="num">{toolCalls}</td>
                <td className="num">{formatMs(caseResult.trajectory.total_duration_ms)}</td>
                <td className="mono muted">{failing.join(", ")}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}
