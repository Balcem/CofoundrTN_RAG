"""Seeded synthetic data generator for NexaFlow Tunisia (fictional B2B SaaS).

Design choices (see proposal §9.1):
* Churn is NOT produced by deterministic rules. Each customer has a hidden
  satisfaction variable and a hidden "disengagement" state. Churn hazard depends
  on these latent variables plus noise, so a model only sees noisy proxies
  (usage, payments, tickets) and cannot simply re-learn the generator.
* Churn definition = no renewal within 30 days of subscription expiry (KKBox).
* Business scenarios are injected on purpose: growth period, churn spike,
  late payments, infrastructure cost rise, and a usage drift for monitoring.

Usage:  python -m cofoundr.data.generator [--reset]
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
from faker import Faker

from cofoundr.config import get_settings
from cofoundr.db import models as m
from cofoundr.db.session import get_engine, init_db, session_scope

PLANS = [
    # name, monthly price (TND, excl. VAT), size multiplier for usage
    ("Starter", 99.0, 1.0),
    ("Growth", 299.0, 2.2),
    ("Enterprise", 890.0, 5.0),
]
INDUSTRIES = ["Retail", "Logistics", "Healthcare", "Education", "Finance", "Manufacturing", "Tourism", "Agrifood", "Services", "Real estate"]
CITIES = ["Tunis", "Ariana", "Sfax", "Sousse", "Bizerte", "Nabeul", "Monastir", "Ben Arous", "Gabès", "Kairouan"]
SIZE_BANDS = [("1-10", 0.45), ("11-50", 0.35), ("51-200", 0.15), ("200+", 0.05)]
TICKET_TEXTS = {
    "billing": ["La facture du mois ne correspond pas au plan souscrit.", "We were charged twice for the same subscription period.", "Demande d'une facture avec le matricule fiscal corrigé."],
    "bug": ["Le tableau de bord ne se charge pas depuis ce matin.", "Export to Excel fails with large datasets.", "Synchronisation des stocks bloquée."],
    "integration": ["Problème de connexion avec notre ERP.", "The API returns 401 after token refresh.", "Webhook non reçu pour les nouvelles commandes."],
    "how_to": ["Comment ajouter un nouvel utilisateur ?", "How do we configure role permissions?", "Où trouver le rapport mensuel des ventes ?"],
    "cancellation": ["Nous envisageons de résilier notre abonnement.", "Please explain the cancellation terms of our contract.", "Le service est trop cher pour notre usage actuel."],
}
DEPARTMENTS = [("Engineering", ["Backend Engineer", "Frontend Engineer", "DevOps Engineer", "Data Engineer", "QA Engineer"], 3600),
               ("Product", ["Product Manager", "UX Designer"], 3400),
               ("Sales", ["Account Executive", "Sales Development Rep"], 2700),
               ("Customer Success", ["Customer Success Manager", "Support Specialist"], 2300),
               ("Operations", ["Finance Officer", "HR Officer", "Office Manager"], 2500)]


def month_start(d: date) -> date:
    return d.replace(day=1)


def add_months(d: date, n: int) -> date:
    y, mth = divmod(d.month - 1 + n, 12)
    year = d.year + y
    month = mth + 1
    day = min(d.day, [31, 29 if year % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    return date(year, month, day)


def ym(d: date) -> str:
    return d.strftime("%Y-%m")


@dataclass
class CustomerState:
    cid: int
    satisfaction: float          # hidden
    plan_idx: int
    cycle: str
    size_mult: float
    signup: date
    discount: float
    disengaged: bool = False     # hidden
    churned: bool = False
    churn_date: date | None = None
    late_history: list[int] = field(default_factory=list)
    tickets: int = 0


class Generator:
    def __init__(self) -> None:
        s = get_settings()
        self.cfg = s.get("synthetic_data")
        self.rng = np.random.default_rng(self.cfg["seed"])
        self.fake = Faker(["fr_FR"])
        Faker.seed(self.cfg["seed"])
        self.company_id = s.company_id
        self.start = date.fromisoformat(self.cfg["start_date"])
        self.end = date.fromisoformat(self.cfg["end_date"])
        sc = self.cfg["scenarios"]
        self.sc_churn = sc["churn_spike"]
        self.sc_late = sc["late_payments_from"]
        self.sc_infra = sc["infra_cost_rise_from"]
        self.sc_growth = sc["growth_period"]
        self.sc_drift = sc["drift_from"]
        self.months = []
        d = month_start(self.start)
        while d <= self.end:
            self.months.append(d)
            d = add_months(d, 1)

    # ----------------------------------------------------------------- helpers
    def _signup_dates(self, n: int) -> list[date]:
        weights = []
        for i, mth in enumerate(self.months):
            w = 1.0 + 0.03 * i
            if self.sc_growth[0] <= ym(mth) <= self.sc_growth[1]:
                w *= 2.2
            if ym(mth) >= ym(add_months(self.end, -1)):
                w *= 0.6
            weights.append(w)
        weights = np.array(weights) / sum(weights)
        # ~18% of customers already existed at start (legacy customers)
        out = []
        for _ in range(n):
            if self.rng.random() < 0.18:
                out.append(self.start - timedelta(days=int(self.rng.integers(30, 600))))
            else:
                mth = self.months[self.rng.choice(len(self.months), p=weights)]
                out.append(mth + timedelta(days=int(self.rng.integers(0, 27))))
        return sorted(out)

    def _late_probability(self, when: date, st: CustomerState) -> float:
        p = 0.10 + 0.08 * max(0.0, -st.satisfaction)
        if ym(when) >= self.sc_late:
            months_in = (when.year - int(self.sc_late[:4])) * 12 + when.month - int(self.sc_late[5:7]) + 1
            p += min(0.30, 0.07 * months_in)
        return min(p, 0.75)

    def _churn_logit(self, when: date, st: CustomerState, usage_ratio: float) -> float:
        z = -3.4
        z += -0.9 * st.satisfaction
        z += 1.5 if st.disengaged else 0.0
        z += -0.25 * math.log(max(usage_ratio, 0.05))
        z += 0.35 * min(st.tickets, 6) / 3
        z += 0.6 * (np.mean(st.late_history[-3:]) if st.late_history else 0.0)
        z += -0.4 if st.cycle == "annual" else 0.0
        z += 0.25 * st.discount * 5
        if ym(when) == self.sc_churn:
            z += 1.3
        if ym(when) in (ym(add_months(date.fromisoformat(self.sc_churn + "-01"), 1)),):
            z += 0.6
        z += self.rng.normal(0, 0.6)  # unexplained noise
        return z

    # -------------------------------------------------------------- generation
    def run(self, reset: bool = True) -> dict[str, int]:
        init_db(drop=reset)
        counts: dict[str, int] = {}
        with session_scope() as db:
            db.add(m.Company(id=self.company_id, name=get_settings().get("company", "name"), currency="TND",
                             opening_cash=float(self.cfg["opening_cash"]), opening_date=self.start))
            db.flush()
            for i, (name, price, _) in enumerate(PLANS, start=1):
                db.add(m.Plan(id=i, company_id=self.company_id, name=name, monthly_price=price, annual_price=price * 10))
            for rid, (rdate, rname, investor, amount) in enumerate(self.cfg.get("funding_rounds", []), start=1):
                db.add(m.FundingRound(id=rid, company_id=self.company_id, round_date=date.fromisoformat(rdate),
                                      round_name=rname, investor=investor, amount=float(amount)))
        counts.update(self._customers_and_billing())
        counts.update(self._employees_and_expenses())
        return counts

    def _customers_and_billing(self) -> dict[str, int]:
        n = self.cfg["n_customers"]
        signups = self._signup_dates(n)
        sub_id = inv_id = pay_id = ev_id = tk_id = 0
        subs, invoices, payments, events, tickets, customers = [], [], [], [], [], []
        for cid, signup in enumerate(signups, start=1):
            size_band = self.rng.choice([b for b, _ in SIZE_BANDS], p=[w for _, w in SIZE_BANDS])
            plan_idx = int(self.rng.choice(3, p=[0.55, 0.33, 0.12] if size_band in ("1-10", "11-50") else [0.2, 0.45, 0.35]))
            st = CustomerState(
                cid=cid,
                satisfaction=float(self.rng.normal(0, 1)),
                plan_idx=plan_idx,
                cycle="annual" if self.rng.random() < 0.28 else "monthly",
                size_mult=PLANS[plan_idx][2] * {"1-10": 0.6, "11-50": 1.0, "51-200": 1.8, "200+": 3.0}[size_band],
                signup=signup,
                discount=float(self.rng.choice([0.0, 0.0, 0.0, 0.1, 0.15, 0.2])),
            )
            company_name = self.fake.company()
            # Legacy customers: start simulating from a term that overlaps the start date
            cursor = signup
            prev_usage: list[float] = []
            while cursor <= self.end and not st.churned:
                months_in_term = 12 if st.cycle == "annual" else 1
                term_end = add_months(cursor, months_in_term) - timedelta(days=1)
                monthly_price = PLANS[st.plan_idx][1]
                list_price = monthly_price * (10 if st.cycle == "annual" else 1)
                paid_price = round(list_price * (1 - st.discount), 2)
                auto_renew = bool(self.rng.random() < (0.75 + 0.1 * np.tanh(st.satisfaction)))

                # usage for each month of the term (only within simulation window)
                usage_ratio = 1.0
                for k in range(months_in_term):
                    mth = month_start(add_months(cursor, k))
                    if mth < month_start(self.start) or mth > self.end:
                        continue
                    if not st.disengaged and self.rng.random() < 0.025 + 0.03 * max(0, -st.satisfaction):
                        st.disengaged = True
                    base = 40 * st.size_mult * math.exp(0.35 * st.satisfaction)
                    decay = 0.55 if st.disengaged else 1.0
                    sessions = max(0.0, base * decay * self.rng.lognormal(0, 0.25))
                    feat = sessions * 6 * self.rng.lognormal(0, 0.3)
                    if ym(mth) >= self.sc_drift:  # new mobile app: more but shorter sessions
                        sessions *= 1.7
                        feat *= 0.65
                    users = max(1, int(st.size_mult * 3 * decay * self.rng.lognormal(0, 0.2)))
                    ev_id += 1
                    events.append(dict(id=ev_id, company_id=self.company_id, customer_id=cid, month=mth,
                                       active_users=users, sessions=int(sessions), feature_events=int(feat)))
                    prev_usage.append(sessions)
                    # tickets
                    lam = 0.15 + 0.25 * max(0, -st.satisfaction) + (0.3 if st.disengaged else 0)
                    for _ in range(self.rng.poisson(lam)):
                        cat = self.rng.choice(list(TICKET_TEXTS), p=[0.25, 0.25, 0.15, 0.25, 0.10] if not st.disengaged else [0.25, 0.2, 0.1, 0.15, 0.3])
                        tk_id += 1
                        st.tickets += 1
                        tickets.append(dict(id=tk_id, company_id=self.company_id, customer_id=cid,
                                            created_at=mth + timedelta(days=int(self.rng.integers(0, 27))),
                                            category=str(cat), priority=str(self.rng.choice(["low", "medium", "high"], p=[0.5, 0.35, 0.15])),
                                            resolution_days=int(self.rng.integers(0, 9)),
                                            satisfaction=int(np.clip(round(3.4 + st.satisfaction + self.rng.normal(0, 0.8)), 1, 5)),
                                            text=str(self.rng.choice(TICKET_TEXTS[str(cat)]))))
                if len(prev_usage) >= 4:
                    usage_ratio = prev_usage[-1] / (np.mean(prev_usage[-4:-1]) + 1e-6)

                # subscription + invoice + payment (only if term intersects simulation window)
                if term_end >= self.start:
                    sub_id += 1
                    subs.append(dict(id=sub_id, company_id=self.company_id, customer_id=cid, plan_id=st.plan_idx + 1,
                                     billing_cycle=st.cycle, start_date=cursor, end_date=term_end, list_price=list_price,
                                     paid_price=paid_price, auto_renew=auto_renew, is_cancel=False))
                    issue = max(cursor, self.start)
                    if issue <= self.end:
                        inv_id += 1
                        late = self.rng.random() < self._late_probability(issue, st)
                        days_late = int(self.rng.integers(5, 75)) if late else 0
                        pay_date = issue + timedelta(days=int(self.rng.integers(3, 28)) + days_late)
                        status = "paid"
                        if pay_date > self.end:
                            status = "pending" if issue + timedelta(days=30) > self.end else "unpaid"
                        elif late:
                            status = "late"
                        st.late_history.append(1 if late else 0)
                        invoices.append(dict(id=inv_id, company_id=self.company_id, customer_id=cid, subscription_id=sub_id,
                                             issue_date=issue, due_date=issue + timedelta(days=30), amount=paid_price, status=status))
                        if status not in ("unpaid", "pending"):
                            pay_id += 1
                            payments.append(dict(id=pay_id, company_id=self.company_id, invoice_id=inv_id, payment_date=pay_date,
                                                 amount=paid_price, method=str(self.rng.choice(["virement", "chèque", "carte", "e-dinar"], p=[0.55, 0.2, 0.2, 0.05])),
                                                 days_late=days_late))

                # renewal decision at term end
                renewal_date = term_end + timedelta(days=1)
                if renewal_date > self.end:
                    break
                if term_end >= self.start:
                    logit = self._churn_logit(renewal_date, st, usage_ratio)
                    if not auto_renew:
                        logit += 0.5
                    if self.rng.random() < 1 / (1 + math.exp(-logit)):
                        st.churned = True
                        st.churn_date = renewal_date
                        subs[-1]["is_cancel"] = bool(self.rng.random() < 0.6)
                        break
                    # temporary cancel then come back (counts in n_cancellations)
                    if self.rng.random() < 0.04:
                        subs[-1]["is_cancel"] = True
                    # occasional upgrade/downgrade
                    if self.rng.random() < 0.03 and st.plan_idx < 2 and st.satisfaction > 0.5:
                        st.plan_idx += 1
                    if self.rng.random() < 0.06 and st.cycle == "monthly" and st.satisfaction > 0.8:
                        st.cycle = "annual"
                cursor = renewal_date

            # skip legacy customers that churned before the simulation window
            customers.append(dict(id=cid, company_id=self.company_id, name=company_name, industry=str(self.rng.choice(INDUSTRIES)),
                                  city=str(self.rng.choice(CITIES, p=[0.3, 0.1, 0.14, 0.12, 0.06, 0.08, 0.06, 0.06, 0.04, 0.04])),
                                  size_band=str(size_band), signup_date=signup,
                                  status="churned" if st.churned else "active", churn_date=st.churn_date))

        engine = get_engine()
        with engine.begin() as conn:
            conn.execute(m.Customer.__table__.insert(), customers)
            for table, rows in ((m.Subscription, subs), (m.Invoice, invoices), (m.Payment, payments),
                                (m.UsageEvent, events), (m.SupportTicket, tickets)):
                for i in range(0, len(rows), 5000):
                    conn.execute(table.__table__.insert(), rows[i:i + 5000])
        return {"customers": len(customers), "subscriptions": len(subs), "invoices": len(invoices),
                "payments": len(payments), "usage_events": len(events), "support_tickets": len(tickets)}

    def _employees_and_expenses(self) -> dict[str, int]:
        employees = []
        eid = 0
        # Team grows from 14 to ~30 people
        for i, mth in enumerate(self.months):
            target = 14 + int(i * 0.5)
            while len(employees) < target:
                dept, roles, base = DEPARTMENTS[int(self.rng.choice(len(DEPARTMENTS), p=[0.45, 0.12, 0.18, 0.15, 0.10]))]
                eid += 1
                employees.append(m.Employee(id=eid, company_id=self.company_id, name=self.fake.name(), role=str(self.rng.choice(roles)),
                                            department=dept, monthly_salary=round(base * self.rng.uniform(0.75, 1.5), -1),
                                            hire_date=mth + timedelta(days=int(self.rng.integers(0, 20)))))
        with session_scope() as db:
            db.add_all(employees)

        expenses = []
        xid = 0
        n_active_by_month = self._active_customers_by_month()
        for mth in self.months:
            def add(cat: str, vendor: str, amount: float, mth: date = mth) -> None:
                nonlocal xid
                xid += 1
                expenses.append(dict(id=xid, company_id=self.company_id, expense_date=mth + timedelta(days=int(self.rng.integers(0, 27))),
                                     category=cat, vendor=vendor, amount=round(amount, 2)))
            payroll = sum(e.monthly_salary for e in employees if e.hire_date <= add_months(mth, 1))
            add("salaries", "Payroll + CNSS", payroll * 1.165)  # employer social contributions
            active = n_active_by_month.get(mth, 0)
            infra = 4200 + 22 * active
            if ym(mth) >= self.sc_infra:
                infra *= 1.75  # migration to a new cloud region + GPU workloads
            add("infrastructure", "AWS (Frankfurt)", infra * 0.7 * self.rng.uniform(0.95, 1.08))
            add("infrastructure", "OVHcloud", infra * 0.3 * self.rng.uniform(0.95, 1.08))
            mkt = 9000 if not (self.sc_growth[0] <= ym(mth) <= self.sc_growth[1]) else 19000
            add("marketing", "Meta Ads / LinkedIn", mkt * self.rng.uniform(0.8, 1.2))
            add("office", "Loyer bureau Les Berges du Lac", 6800)
            add("tools", "SaaS tools (Slack, GitHub, Figma)", 2400 + 45 * len([e for e in employees if e.hire_date <= mth]))
            add("other", "Divers (comptable, juridique, déplacements)", self.rng.uniform(2500, 6000))
        engine = get_engine()
        with engine.begin() as conn:
            conn.execute(m.Expense.__table__.insert(), expenses)
        return {"employees": len(employees), "expenses": len(expenses)}

    def _active_customers_by_month(self) -> dict[date, int]:
        from sqlalchemy import select
        with get_engine().connect() as conn:
            rows = conn.execute(select(m.Subscription.start_date, m.Subscription.end_date)).all()
        out = {}
        for mth in self.months:
            out[mth] = sum(1 for s, e in rows if s <= mth <= e or (s <= add_months(mth, 1) - timedelta(days=1) and e >= mth))
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the NexaFlow synthetic database")
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()
    counts = Generator().run(reset=not args.no_reset)
    for k, v in counts.items():
        print(f"  {k:<16} {v:>7}")


if __name__ == "__main__":
    main()
