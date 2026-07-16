import { ScoreResult } from "../api";

export function PassBadge({ passed }: { passed: boolean | null }) {
  if (passed === null) return <span className="badge neutral">–</span>;
  return (
    <span className={`badge ${passed ? "pass" : "fail"}`}>
      {passed ? "PASS" : "FAIL"}
    </span>
  );
}

export function Tags({ tags }: { tags: string[] }) {
  return (
    <>
      {tags.map((tag) => (
        <span key={tag} className="tag">
          {tag}
        </span>
      ))}
    </>
  );
}

export function ScoreBar({
  name,
  value,
  passRate,
}: {
  name: string;
  value: number;
  passRate?: number;
}) {
  const cls = value >= 0.8 ? "good" : value < 0.5 ? "bad" : "";
  return (
    <div className="scorebar">
      <span className="name">{name}</span>
      <div className="track">
        <div className={`fill ${cls}`} style={{ width: `${value * 100}%` }} />
      </div>
      <span className="val">{value.toFixed(2)}</span>
      {passRate !== undefined && (
        <span className="val muted">{(passRate * 100).toFixed(0)}%</span>
      )}
    </div>
  );
}

export function Verdict({ result }: { result: ScoreResult }) {
  return (
    <div className="verdict">
      <div className="head">
        <span className="scorer">{result.scorer}</span>
        <PassBadge passed={result.passed} />
        <span className="mono muted">score {result.score.toFixed(2)}</span>
        {!result.gating && <span className="badge neutral">non-gating</span>}
      </div>
      {result.reasoning && <div className="reasoning">{result.reasoning}</div>}
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  return <div className="error-box">{String(error)}</div>;
}
