import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, CaseResult, formatMs } from "../api";
import { ErrorBox, PassBadge, Tags, Verdict } from "../components/ui";

export default function CaseDetailPage() {
  const { runId, caseId } = useParams<{ runId: string; caseId: string }>();
  const [result, setResult] = useState<CaseResult | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (runId && caseId) api.caseDetail(runId, caseId).then(setResult).catch(setError);
  }, [runId, caseId]);

  if (error) return <ErrorBox error={error} />;
  if (!result) return <p className="muted">Loading case…</p>;

  const { case: evalCase, trajectory, scores } = result;

  return (
    <>
      <p>
        <Link to={`/runs/${runId}`}>← back to run</Link>
      </p>
      <h2 className="mono">
        {evalCase.id} <PassBadge passed={result.passed} />
      </h2>
      <p>
        <Tags tags={evalCase.tags} />
      </p>

      <h3>Case</h3>
      <div className="msg">
        <div className="role user">input</div>
        <pre>{evalCase.input}</pre>
      </div>
      <div className="msg">
        <div className="role assistant">expected behavior</div>
        <pre>{evalCase.expected_behavior}</pre>
      </div>
      {evalCase.expected_tools.length > 0 && (
        <p className="muted">
          expected tools:{" "}
          <span className="mono">{evalCase.expected_tools.join(", ")}</span>
        </p>
      )}

      <h3>
        Trajectory · {trajectory.steps.length} steps ·{" "}
        {formatMs(trajectory.total_duration_ms)}
        {trajectory.input_tokens != null &&
          ` · ${trajectory.input_tokens} in / ${trajectory.output_tokens} out tokens`}
      </h3>
      {trajectory.error && <ErrorBox error={`run error: ${trajectory.error}`} />}
      {trajectory.steps.map((step) => (
        <div className="step" key={step.index}>
          <div className="step-head">
            <span className="muted mono">#{step.index + 1}</span>
            <span className="node">{step.node}</span>
            <span className="muted mono">{formatMs(step.duration_ms)}</span>
          </div>
          <div className="step-body">
            {step.messages.map((message, mi) => (
              <div className="msg" key={mi}>
                <div className={`role ${message.role}`}>
                  {message.role}
                  {message.tool_calls.length > 0 && " · requests tool call"}
                </div>
                {message.content && <pre>{message.content}</pre>}
              </div>
            ))}
            {step.tool_calls.length > 0 && (
              <div>
                {step.tool_calls.map((call) => (
                  <div className="toolcall" key={call.id}>
                    <span className="fn">{call.name}</span>({JSON.stringify(call.args)})
                    {call.duration_ms != null && (
                      <span className="muted"> · {formatMs(call.duration_ms)}</span>
                    )}
                    {call.result != null && (
                      <div className="result">→ {call.result}</div>
                    )}
                    {call.error && <div className="err">error: {call.error}</div>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      ))}

      <h3>Final answer</h3>
      <div className="msg">
        <pre>{trajectory.final_answer || "(none)"}</pre>
      </div>

      <h3>Scorer verdicts</h3>
      {scores.map((score) => (
        <Verdict key={score.scorer} result={score} />
      ))}
    </>
  );
}
