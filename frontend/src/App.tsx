import { NavLink, Route, Routes } from "react-router-dom";
import { BookOpen, FileBarChart, Gauge, MessagesSquare, Settings2, Users } from "lucide-react";
import { Logo } from "./components/Logo";
import { useApi } from "./hooks";
import Dashboard from "./pages/Dashboard";
import Copilot from "./pages/Copilot";
import Customers from "./pages/Customers";
import Knowledge from "./pages/Knowledge";
import Reports from "./pages/Reports";
import MLOps from "./pages/MLOps";

const NAV = [
  { to: "/", label: "Dashboard", icon: Gauge },
  { to: "/copilot", label: "Copilot", icon: MessagesSquare },
  { to: "/customers", label: "Customers", icon: Users },
  { to: "/knowledge", label: "Knowledge base", icon: BookOpen },
  { to: "/reports", label: "Reports", icon: FileBarChart },
  { to: "/mlops", label: "Models & quality", icon: Settings2 },
];

export default function App() {
  const { data: health } = useApi<any>("/api/health");
  const llm = health?.llm;
  return (
    <div className="shell">
      <aside className="sidebar">
        <NavLink to="/" className="brand" aria-label="CofoundrTN home">
          <Logo />
        </NavLink>
        <nav className="nav">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}>
              <Icon size={18} strokeWidth={2} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="side-foot">
          <div>
            <b>{health?.company ?? "NexaFlow Tunisia"}</b>
          </div>
          <div style={{ marginTop: 4 }}>
            <span className="engine-dot" style={{ background: llm?.enabled ? "#9be07a" : "#f3c25a" }} />
            {llm ? (llm.enabled ? `LLM: ${llm.model}` : "Offline mode (no LLM key)") : "Connecting…"}
          </div>
          {health && (
            <div style={{ marginTop: 2 }}>
              {health.index.documents} indexed documents, tools via {health.tool_transport === "mcp" ? "MCP server" : "local calls"}
            </div>
          )}
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/copilot" element={<Copilot />} />
          <Route path="/customers" element={<Customers />} />
          <Route path="/knowledge" element={<Knowledge />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/mlops" element={<MLOps />} />
        </Routes>
      </main>
    </div>
  );
}
