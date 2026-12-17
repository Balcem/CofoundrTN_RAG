import { ReactNode } from "react";
import { pct } from "../api";

export function Delta({ value, invert = false, suffix = "vs prev. month" }: { value: number | null | undefined; invert?: boolean; suffix?: string }) {
  if (value == null) return <span className="delta flat">—</span>;
  const good = invert ? value < 0 : value > 0;
  const cls = Math.abs(value) < 0.05 ? "flat" : good ? "up" : "down";
  return (
    <span className={`delta ${cls}`}>
      {value > 0 ? "▲" : value < 0 ? "▼" : "•"} {Math.abs(value).toFixed(1)}% <span className="muted" style={{ fontWeight: 500 }}>{suffix}</span>
    </span>
  );
}

export function Panel({ title, hint, actions, children, style }: { title?: ReactNode; hint?: ReactNode; actions?: ReactNode; children: ReactNode; style?: React.CSSProperties }) {
  return (
    <section className="panel" style={style}>
      {(title || actions) && (
        <div className="row" style={{ alignItems: "flex-start", marginBottom: hint ? 0 : 12 }}>
          <div>
            {title && <h2>{title}</h2>}
            {hint && <p className="hint">{hint}</p>}
          </div>
          <div className="spacer" />
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function RiskChip({ level }: { level: string }) {
  const label = level === "high" ? "High risk" : level === "medium" ? "Medium risk" : "Low risk";
  return <span className={`chip ${level}`}>{label}</span>;
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return <div className="loading">{label}</div>;
}

export function ErrorBox({ error }: { error: string }) {
  return (
    <div className="error">
      {error}. Check that the API is running (<code className="code">python manage.py api</code>) and that{" "}
      <code className="code">python manage.py bootstrap</code> has been run.
    </div>
  );
}

export function Target({ value, target, lowerIsBetter = false, fmt = (v: number) => v.toFixed(3) }: { value: number | null | undefined; target: number; lowerIsBetter?: boolean; fmt?: (v: number) => string }) {
  if (value == null) return <span className="muted">—</span>;
  const ok = lowerIsBetter ? value <= target : value >= target;
  return <span className={ok ? "target-ok" : "target-ko"}>{fmt(value)}</span>;
}

export const percent = pct;

export function ChartTooltip({ active, payload, label, unit = "TND" }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <b>{label}</b>
      {payload.map((p: any) => (
        <div key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {new Intl.NumberFormat("fr-TN", { maximumFractionDigits: 1 }).format(p.value)} {p.unit ?? unit}
        </div>
      ))}
    </div>
  );
}
