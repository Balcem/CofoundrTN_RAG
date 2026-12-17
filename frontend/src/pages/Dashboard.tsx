import { Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Link } from "react-router-dom";
import { MessagesSquare } from "lucide-react";
import { k, pct, tnd } from "../api";
import { useApi } from "../hooks";
import { ChartTooltip, Delta, ErrorBox, Loading, Panel } from "../components/ui";

const CARD_LABELS: Record<string, string> = {
  mrr: "MRR",
  arr: "ARR",
  revenue: "Cash collected",
  expenses: "Expenses",
  active_customers: "Active customers",
  churn_rate: "Monthly churn",
  late_invoice_rate: "Late invoices",
  arpa: "Revenue per account",
};
const INVERT = new Set(["expenses", "churn_rate", "late_invoice_rate"]);

function RunwayHero({ runway }: { runway: any }) {
  const months = runway.runway_months ?? 18;
  const target = 12;
  const cells = Array.from({ length: 18 }, (_, i) => Math.max(0, Math.min(1, months - i)));
  const below = runway.runway_months != null && runway.runway_months < target;
  return (
    <section className="runway" aria-label="Cash runway">
      <div>
        <div className="runway-figure">
          {runway.runway_months == null ? "∞" : runway.runway_months.toFixed(1)}
          <span>months of runway</span>
        </div>
        <p className="runway-text">
          <b>{tnd(runway.cash_balance)} TND</b> in the bank at the end of {runway.as_of}, burning <b>{tnd(runway.avg_monthly_net_burn)} TND</b> a month on
          average over the last {runway.window_months} months.{" "}
          {below ? "That is below the 12-month minimum set in the business plan." : "That meets the 12-month minimum set in the business plan."}
        </p>
      </div>
      <div>
        <div className="track" role="img" aria-label={`${months.toFixed(1)} months of runway out of 18 shown`}>
          {cells.map((f, i) => (
            <div key={i} className={`cell ${below && i < months ? "danger" : ""}`}>
              {f > 0 && <i className="track-cell-in" style={{ width: `${f * 100}%`, animationDelay: `${i * 45}ms`, right: "auto" }} />}
            </div>
          ))}
          <div className="track-target" style={{ left: `calc(${(target / 18) * 100}% - 2px)` }}>
            <em>12-month target</em>
          </div>
        </div>
        <div className="track-axis">
          <span>Now</span>
          <span>+6 months</span>
          <span>+12</span>
          <span>+18</span>
        </div>
      </div>
    </section>
  );
}

export default function Dashboard() {
  const { data, error } = useApi<any>("/api/dashboard");
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const monthly = data.monthly.map((m: any) => ({ ...m, label: m.month.slice(2) }));
  const funding = data.funding?.[0];
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Where NexaFlow stands in {data.as_of}</h1>
          <p>All figures are computed from the operational database (amounts in TND, excluding VAT).</p>
        </div>
        <Link to="/copilot" className="btn primary">
          <MessagesSquare size={16} /> Ask the copilot why
        </Link>
      </div>

      <RunwayHero runway={data.runway} />

      <div className="kpis">
        {data.cards.map((c: any) => (
          <div className="kpi" key={c.metric}>
            <div className="kpi-name">{CARD_LABELS[c.metric]}</div>
            <div className="kpi-value">
              {c.unit === "%" ? pct(c.value) : tnd(c.value)}
              {c.unit === "TND" && <small>TND</small>}
            </div>
            <Delta value={c.change_pct} invert={INVERT.has(c.metric)} />
          </div>
        ))}
      </div>

      <div className="grid g-21">
        <Panel title="Recurring revenue vs cash" hint="MRR keeps growing while cash collected falls behind expenses since mid-2026.">
          <ResponsiveContainer width="100%" height={280}>
            <ComposedChart data={monthly} margin={{ top: 6, right: 8, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
              <YAxis tickFormatter={k} tick={{ fontSize: 11, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="revenue" name="Cash collected" fill="#7FB2F0" radius={[3, 3, 0, 0]} barSize={14} />
              <Line dataKey="mrr" name="MRR" stroke="#123A73" strokeWidth={2.5} dot={false} />
              <Line dataKey="expenses" name="Expenses" stroke="#E4002B" strokeWidth={2} strokeDasharray="5 4" dot={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Cash balance" hint={funding ? `Includes the ${funding.round} round of ${tnd(funding.amount)} TND (${funding.date}).` : undefined}>
          <ResponsiveContainer width="100%" height={280}>
            <AreaChart data={data.cash.map((c: any) => ({ ...c, label: c.month.slice(2) }))} margin={{ top: 6, right: 8, left: -8, bottom: 0 }}>
              <defs>
                <linearGradient id="cashFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#2F6FC2" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="#2F6FC2" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
              <YAxis tickFormatter={k} tick={{ fontSize: 11, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Area dataKey="cash" name="Cash" stroke="#2F6FC2" strokeWidth={2} fill="url(#cashFill)" />
            </AreaChart>
          </ResponsiveContainer>
        </Panel>
      </div>

      <div className="grid g-3">
        <Panel title="Customers and churn" hint="Active customers (bars) and monthly churn rate (line).">
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={monthly} margin={{ top: 6, right: 0, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} interval={2} />
              <YAxis yAxisId="a" tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
              <YAxis yAxisId="b" orientation="right" tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} unit="%" />
              <Tooltip content={<ChartTooltip unit="" />} />
              <Bar yAxisId="a" dataKey="active_customers" name="Active customers" fill="#dbe6f5" radius={[3, 3, 0, 0]} />
              <Line yAxisId="b" dataKey="churn_rate" name="Churn %" stroke="#E4002B" strokeWidth={2} dot={false} unit="%" />
              <ReferenceLine yAxisId="b" y={3} stroke="#5E7D2A" strokeDasharray="3 3" />
            </ComposedChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Expenses by category" hint={`Last ${data.expenses.months} months vs the ${data.expenses.months} before.`}>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={data.expenses.categories} layout="vertical" margin={{ top: 0, right: 10, left: 10, bottom: 0 }}>
              <XAxis type="number" tickFormatter={k} tick={{ fontSize: 10, fill: "#7c88a1" }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="category" tick={{ fontSize: 11, fill: "#4a5873" }} width={92} axisLine={false} tickLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Bar dataKey="previous" name="Previous" fill="#dbe6f5" barSize={8} radius={[0, 3, 3, 0]} />
              <Bar dataKey="current" name="Current" fill="#123A73" barSize={8} radius={[0, 3, 3, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Late and unpaid invoices" hint={`Issued in the last ${data.collections.months} months.`}>
          <div className="kpi-value num">
            {tnd(data.collections.amount)}
            <small>TND</small>
          </div>
          <p className="small muted" style={{ margin: "2px 0 12px" }}>
            {data.collections.late_or_unpaid_invoices} invoices, {pct(data.collections.share_pct)} of invoices past due date. {data.collections.pending_not_yet_due} more
            are not yet due.
          </p>
          <table className="table">
            <tbody>
              {data.collections.top_customers.map((c: any) => (
                <tr key={c.customer}>
                  <td>{c.customer}</td>
                  <td className="r">{tnd(c.amount)} TND</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}
