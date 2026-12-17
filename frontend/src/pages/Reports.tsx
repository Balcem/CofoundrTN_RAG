import { useState } from "react";
import { AlertTriangle, Printer } from "lucide-react";
import { pct, tnd } from "../api";
import { useApi } from "../hooks";
import { Delta, ErrorBox, Loading, Panel } from "../components/ui";

const LABEL: Record<string, string> = {
  mrr: "MRR",
  revenue: "Cash collected",
  expenses: "Expenses",
  net_burn: "Net burn",
  active_customers: "Active customers",
  churn_rate: "Monthly churn",
  late_invoice_rate: "Late invoices",
};
const INVERT = new Set(["expenses", "net_burn", "churn_rate", "late_invoice_rate"]);

export default function Reports() {
  const { data: months } = useApi<string[]>("/api/reports/months");
  const [month, setMonth] = useState<string>("");
  const path = `/api/reports/monthly${month ? `?month=${month}` : ""}`;
  const { data: r, error, loading } = useApi<any>(path, [path]);
  if (error) return <ErrorBox error={error} />;
  if (!r) return <Loading />;
  const s = r.kpis.summary;
  const rows = r.kpis.monthly;
  return (
    <div className="stack" style={{ opacity: loading ? 0.6 : 1 }}>
      <div className="page-head">
        <div>
          <h1>Management report, {r.month}</h1>
          <p>Generated from the same deterministic tools the copilot uses. Print it or save it as PDF for the board.</p>
        </div>
        <div className="row no-print">
          <select className="select" value={month || r.month} onChange={(e) => setMonth(e.target.value)} aria-label="Month">
            {months?.map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
          <button className="btn" onClick={() => window.print()}>
            <Printer size={15} /> Print or save PDF
          </button>
        </div>
      </div>

      <Panel title="Risks to discuss">
        {r.risks.length ? (
          <ul className="risk-list">
            {r.risks.map((x: string) => (
              <li key={x}>
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} /> {x}
              </li>
            ))}
          </ul>
        ) : (
          <p className="small">No indicator is outside the objectives of the business plan this month.</p>
        )}
      </Panel>

      <div className="grid g-21">
        <Panel title="Key indicators" hint={`Last three months, ${r.kpis.period.start} to ${r.kpis.period.end}.`}>
          <table className="table">
            <thead>
              <tr>
                <th>Indicator</th>
                {rows.map((m: any) => (
                  <th key={m.month} className="r">
                    {m.month}
                  </th>
                ))}
                <th className="r">Change</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(s).map((key) => (
                <tr key={key}>
                  <td>{LABEL[key] ?? key}</td>
                  {rows.map((m: any) => (
                    <td key={m.month} className="r">
                      {key.endsWith("rate") ? pct(m[key]) : tnd(m[key])}
                    </td>
                  ))}
                  <td className="r">
                    <Delta value={s[key].change_pct} invert={INVERT.has(key)} suffix="" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <Panel title="Cash and runway">
          <table className="table">
            <tbody>
              <tr>
                <td>Cash balance</td>
                <td className="r">{tnd(r.runway.cash_balance)} TND</td>
              </tr>
              <tr>
                <td>Average monthly net burn</td>
                <td className="r">{tnd(r.runway.avg_monthly_net_burn)} TND</td>
              </tr>
              <tr>
                <td>Average monthly expenses</td>
                <td className="r">{tnd(r.runway.avg_monthly_expenses)} TND</td>
              </tr>
              <tr>
                <td>Runway</td>
                <td className="r">
                  <b>{r.runway.runway_months ?? "∞"} months</b>
                </td>
              </tr>
              <tr>
                <td>Status</td>
                <td className="r">{r.runway.status}</td>
              </tr>
            </tbody>
          </table>
          <p className="small muted">{r.runway.formula}</p>
        </Panel>
      </div>

      <div className="grid g-2">
        <Panel title="Collections" hint={`${r.collections.late_or_unpaid_invoices} late or unpaid invoices, ${tnd(r.collections.amount)} TND, ${pct(r.collections.share_pct)} of invoices past due date.`}>
          <table className="table">
            <thead>
              <tr>
                <th>Customer</th>
                <th className="r">Overdue amount</th>
              </tr>
            </thead>
            <tbody>
              {r.collections.top_customers.map((c: any) => (
                <tr key={c.customer}>
                  <td>{c.customer}</td>
                  <td className="r">{tnd(c.amount)} TND</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <Panel title="Costs" hint={`Last ${r.costs.months} months compared with the ${r.costs.months} before.`}>
          <table className="table">
            <thead>
              <tr>
                <th>Category</th>
                <th className="r">Previous</th>
                <th className="r">Current</th>
                <th className="r">Change</th>
              </tr>
            </thead>
            <tbody>
              {r.costs.categories.map((c: any) => (
                <tr key={c.category}>
                  <td style={{ textTransform: "capitalize" }}>{c.category}</td>
                  <td className="r">{tnd(c.previous)}</td>
                  <td className="r">{tnd(c.current)}</td>
                  <td className="r">
                    <Delta value={c.change_pct} invert suffix="" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}
