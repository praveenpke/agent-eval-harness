import { NavLink, Route, Routes } from "react-router-dom";
import RunsList from "./pages/RunsList";
import RunDetailPage from "./pages/RunDetail";
import CaseDetailPage from "./pages/CaseDetail";
import ComparePage from "./pages/Compare";

export default function App() {
  return (
    <>
      <header className="topbar">
        <h1>
          <NavLink to="/">agent-eval-harness</NavLink>
        </h1>
        <nav>
          <NavLink to="/" end className={({ isActive }) => (isActive ? "active" : "")}>
            Runs
          </NavLink>
          <NavLink to="/compare" className={({ isActive }) => (isActive ? "active" : "")}>
            Compare
          </NavLink>
        </nav>
      </header>
      <main className="page">
        <Routes>
          <Route path="/" element={<RunsList />} />
          <Route path="/runs/:runId" element={<RunDetailPage />} />
          <Route path="/runs/:runId/cases/:caseId" element={<CaseDetailPage />} />
          <Route path="/compare" element={<ComparePage />} />
        </Routes>
      </main>
    </>
  );
}
