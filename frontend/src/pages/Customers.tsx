import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { X } from "lucide-react";
import { tnd } from "../api";
import { useApi } from "../hooks";
import { ChartTooltip, ErrorBox, Loading, Panel, RiskChip } from "../components/ui";

function CustomerDrawer({ id, onClose }: { id: number; onClose: () => void }) {
  const { data, error } = useApi<any>(`/api/customers/${id}`, [id]);
  return (
    <>
      <div className="drawer-bg" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label="Customer details">
        <div className="row">
          <h2 style={{ margin: 0, fontFamily: "var(--display)", fontWeight: 600, fontSize: "1.2rem" }}>{data?.customer.name ?? "Customer"}</h2>
          <span className="spacer" />
          <button className="btn" onClick={onClose} aria-label="Close">
            <X size={15} />
          </button>
        </div>
        {error && <ErrorBox error={error} />}
        {!data ? (
          <Loading />
        ) : (
          <div className="stack" style={{ marginTop: 14 }}>
            <p className="small muted" style={{ margin: 0 }}>
              #{data.customer.id}, {data.customer.industry}, {data.customer.city}, {data.customer.size_band} employees, customer since {data.customer.signup_date.slice(0, 10)}
            </p>
            {data.churn && (
              <Panel title={`${Math.round(data.churn.churn_probability * 100)}% probability of not renewing`} hint={`Next expiry ${data.churn.expiry_date} (${data.churn.days_to_expiry} days), ${data.churn.plan} plan, ${data.churn.billing_cycle}.`}>
                <RiskChip level={data.churn.risk_level} />
                <ul className="small" style={{ margin: "10px 0 0", paddingLeft: 18 }}>
                  {data.churn.factors.map((f: any) => (
                    <li key={f.feature}>{f.explanation}</li>
                  ))}
                  {data.churn.cancellation_requested ? <li>The customer has already requested cancellation.</li> : null}
                </ul>
              </Panel>
            )}
            <Panel title="Monthly product usage">
              <ResponsiveContainer width="100%" height={180}>
                <LineChart data={data.usage.map((u: any) => ({ ...u, label: u.month.slice(2, 7) }))} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                  <CartesianGrid stroke="#edf1f6" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
                  <YAxis tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
                  <Tooltip content={<ChartTooltip unit="" />} />
                  <Line dataKey="sessions" name="Sessions" stroke="#2F6FC2" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </Panel>
            <Panel title="Recent invoices">
              <table className="table">
                <thead>
                  <tr>
                    <th>Issued</th>
                    <th className="r">Amount</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {data.invoices.slice(0, 8).map((inv: any) => (
                    <tr key={inv.id}>
                      <td>{inv.issue_date.slice(0, 10)}</td>
                      <td className="r">{tnd(inv.amount, 2)} TND</td>
                      <td>
                        <span className={`chip ${inv.status === "paid" ? "ok" : inv.status === "pending" ? "ghost" : inv.status === "late" ? "medium" : "high"}`}>{inv.status}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
            {data.tickets.length > 0 && (
              <Panel title="Support tickets">
                <div className="stack" style={{ gap: 8 }}>
                  {data.tickets.slice(0, 6).map((t: any, i: number) => (
                    <div key={i} className="source">
                      <div className="row small">
                        <b>{t.category}</b>
                        <span className="muted">{t.created_at.slice(0, 10)}</span>
                        <span className="spacer" />
                        <span className="muted">satisfaction {t.satisfaction}/5</span>
                      </div>
                      <div className="small">{t.text}</div>
                    </div>
                  ))}
                </div>
              </Panel>
            )}
          </div>
        )}
      </aside>
    </>
  );
}

export default function Customers() {
  const [risk, setRisk] = useState<string>("");
  const [expiring, setExpiring] = useState<string>("");
  const [open, setOpen] = useState<number | null>(null);
  const q = `/api/customers/churn?top_n=100${risk ? `&risk=${risk}` : ""}${expiring ? `&expiring_within_days=${expiring}` : ""}`;
  const { data, error, loading } = useApi<any>(q, [q]);
  const { data: seg } = useApi<any>("/api/customers/segments");
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const pop = data.population;
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Customers at risk of leaving</h1>
          <p>
            Probability that each active customer does not renew within 30 days of the next expiry, with the factors that drive it (SHAP). Model trained on{" "}
            {data.model.source === "kkbox" ? "the real KKBox subscription dataset" : "NexaFlow history (demo; train on KKBox for reportable results)"}, ROC-AUC{" "}
            {data.model.roc_auc.toFixed(3)}.
          </p>
        </div>
      </div>

      <div className="kpis">
        <div className="kpi">
          <div className="kpi-name">Active customers</div>
          <div className="kpi-value">{pop.active_customers}</div>
        </div>
        <div className="kpi">
          <div className="kpi-name">High risk</div>
          <div className="kpi-value" style={{ color: "var(--harissa)" }}>{pop.high_risk}</div>
        </div>
        <div className="kpi">
          <div className="kpi-name">Medium risk</div>
          <div className="kpi-value" style={{ color: "#9a6608" }}>{pop.medium_risk}</div>
        </div>
        <div className="kpi">
          <div className="kpi-name">MRR at risk</div>
          <div className="kpi-value">
            {tnd(pop.mrr_at_risk)}
            <small>TND</small>
          </div>
        </div>
      </div>

      <div className="grid g-12">
        <Panel title="Average risk by plan" hint="Mean churn probability of active customers.">
          {seg ? (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={seg.by_plan.map((p: any) => ({ ...p, risk: +(p.avg_risk * 100).toFixed(1) }))} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                <CartesianGrid stroke="#edf1f6" vertical={false} />
                <XAxis dataKey="plan" tick={{ fontSize: 11, fill: "#4a5873" }} tickLine={false} axisLine={false} />
                <YAxis unit="%" tick={{ fontSize: 10, fill: "#7c88a1" }} tickLine={false} axisLine={false} />
                <Tooltip content={<ChartTooltip unit="%" />} />
                <Bar dataKey="risk" name="Avg. risk" fill="#123A73" radius={[3, 3, 0, 0]} barSize={34} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <Loading />
          )}
        </Panel>
        <Panel
          title="Ranked by churn probability"
          actions={
            <div className="row">
              <div className="seg" role="group" aria-label="Risk level">
                {[
                  ["", "All"],
                  ["high", "High"],
                  ["medium", "Medium"],
                ].map(([v, l]) => (
                  <button key={v} className={risk === v ? "on" : ""} onClick={() => setRisk(v)}>
                    {l}
                  </button>
                ))}
              </div>
              <select className="select" value={expiring} onChange={(e) => setExpiring(e.target.value)} aria-label="Expiry window">
                <option value="">Any expiry date</option>
                <option value="30">Expiring within 30 days</option>
                <option value="90">Expiring within 90 days</option>
              </select>
            </div>
          }
        >
          <div style={{ maxHeight: 520, overflow: "auto", opacity: loading ? 0.5 : 1 }}>
            <table className="table">
              <thead>
                <tr>
                  <th>Customer</th>
                  <th>Plan</th>
                  <th className="r">MRR</th>
                  <th>Expires</th>
                  <th>Risk</th>
                  <th>Main factor</th>
                </tr>
              </thead>
              <tbody>
                {data.customers.map((c: any) => (
                  <tr key={c.customer_id} className="click" onClick={() => setOpen(c.customer_id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setOpen(c.customer_id)}>
                    <td>
                      <b>{c.name}</b>
                      <div className="muted small">
                        {c.industry}, {c.city}
                      </div>
                    </td>
                    <td>{c.plan}</td>
                    <td className="r">{tnd(c.monthly_price)}</td>
                    <td style={{ whiteSpace: "nowrap" }}>{c.expiry_date}</td>
                    <td>
                      <div className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
                        <div className="bar-mini" style={{ width: 60 }}>
                          <i style={{ width: `${c.churn_probability * 100}%`, background: c.risk_level === "high" ? "#E4002B" : c.risk_level === "medium" ? "#D9961A" : "#5E7D2A" }} />
                        </div>
                        <span className="num">{Math.round(c.churn_probability * 100)}%</span>
                      </div>
                    </td>
                    <td className="small">{c.cancellation_requested ? "Cancellation requested" : c.factors[0]?.explanation.replace(/ \((increases|reduces) risk\)$/, "") ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {data.customers.length === 0 && <div className="empty">No customer matches these filters.</div>}
          </div>
        </Panel>
      </div>
      {open != null && <CustomerDrawer id={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
