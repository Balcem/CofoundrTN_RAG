"""Deterministic offline copilot (no LLM required).

Used when no LLM is configured, so the platform is fully demonstrable offline.
A keyword router (FR/EN) selects agents and tools, and answers are composed from
templates using only tool outputs, with numbered citations.
"""
from __future__ import annotations

import re

from cofoundr.rag.chunking import guess_language
from cofoundr.tools.business import monthly_table

KW = {
    "runway": ["runway", "trésorerie", "tresorerie", "cash", "burn", "liquidit", "combien de mois", "how many months", "position de caisse", "solde"],
    "metrics": ["mrr", "arr", "revenu", "revenue", "chiffre d'affaires", "dépense", "depense", "expense", "kpi", "indicateur", "croissance", "growth",
                "clients actifs", "active customers", "taux de churn", "churn rate", "retard", "late", "impay", "facture", "invoice", "coût", "cost",
                "performance", "évolution", "trend", "tendance", "marge", "situation"],
    "churn": ["risque de", "at risk", "à risque", "likely to cancel", "susceptible", "résilier", "resilier", "quitter", "churn predict",
              "prédiction", "prediction", "which customers", "quels clients", "clients risquent", "cancel their", "risk of churn", "high risk", "risque élevé", "risque de churn"],
    "report": ["rapport mensuel", "monthly report", "management report", "rapport de gestion", "board report", "synthèse du mois", "génère un rapport", "generate a report"],
    "compare": ["compar", "différence", "difference", "what changed", "qu'est-ce qui a changé", "changements", "versions"],
    "docs": ["label", "startup act", "loi", "law", "décret", "decret", "decree", "circulaire", "circular", "bct", "banque centrale", "devise", "currency",
             "politique", "policy", "contrat", "contract", "agreement", "délai de paiement", "payment terms", "tarif", "pricing", "prix", "price", "grille",
             "investissement", "investment", "données personnelles", "personal data", "data protection", "juridique", "legal", "règle", "rule",
             "document", "playbook", "business plan", "objectif", "target", "memo", "note interne", "procédure", "procedure", "pénalit", "penalt",
             "résiliation", "cancellation", "remise", "discount", "avantage", "benefit", "migration"],
    "why": ["pourquoi", "why", "explique", "explain", "raison", "reason", "cause", "analyse", "analyze", "analyse la situation", "recommand", "que faire", "what should"],
}
KPI_STRONG = ["mrr", "arr", "revenu", "revenue", "chiffre d'affaires", "kpi", "indicateur", "taux de", "rate", "dépenses", "expenses", "combien",
              "how much", "how many", "évolution", "trend", "tendance", "performance", "clients actifs", "active customers", "trésorerie", "cash"]
REGULATORY_HINTS = ["label", "startup act", "loi", "law", "décret", "decree", "circulaire", "circular", "bct", "banque centrale", "devise", "currency",
                    "investissement", "investment law", "jort", "allocation", "carte technologique"]


def _has(q: str, key: str) -> bool:
    return any(k in q for k in KW[key])


def route(question: str) -> dict:
    """Return the agents and tool calls the offline router would make."""
    q = question.lower()
    calls: list[tuple[str, dict]] = []
    last = str(monthly_table().index[-1])
    m = re.search(r"(\d+)\s*(derniers mois|last months|mois|months)", q)
    n_months = int(m.group(1)) if m and 1 <= int(m.group(1)) <= 24 else None
    months = re.findall(r"20\d\d-\d\d", q)

    if _has(q, "report"):
        calls.append(("generate_business_report", {"month": months[0] if months else None}))
    if _has(q, "runway"):
        calls.append(("calculate_cash_runway", {"window_months": 3}))
    if _has(q, "churn") and not _has(q, "report"):
        calls.append(("predict_customer_churn", {"top_n": 10}))
    wants_metrics = _has(q, "metrics") and (not _has(q, "docs") or any(k in q for k in KPI_STRONG))
    if (wants_metrics or (_has(q, "runway") and _has(q, "why"))) and not _has(q, "report"):
        metrics = ["mrr", "revenue", "expenses", "net_burn"]
        if re.search(r"\barr\b", q):
            metrics.insert(0, "arr")
        if any(k in q for k in ["client", "customer", "churn"]):
            metrics += ["active_customers", "churn_rate"]
        if any(k in q for k in ["retard", "late", "impay", "facture", "invoice", "paiement", "payment", "cash", "trésorerie"]):
            metrics += ["late_invoice_rate"]
        if any(k in q for k in ["infra", "cloud", "coût", "cost", "dépense", "expense"]):
            metrics += ["infrastructure_cost", "salaries_cost"]
        args: dict = {"metrics": list(dict.fromkeys(metrics))}
        if months:
            args["start_month"], args["end_month"] = months[0], months[-1]
        elif n_months:
            import pandas as pd

            args["start_month"] = str(pd.Period(last, "M") - (n_months - 1))
        calls.append(("get_business_metrics", args))
    if _has(q, "compare") and any(k in q for k in ["grille", "pricing", "tarif", "prix", "price"]):
        calls.append(("compare_documents", {"doc_id_a": "nf_pricing_grid_2025", "doc_id_b": "nf_pricing_grid_2026"}))
    needs_docs = _has(q, "docs") or (_has(q, "why") and any(c[0] in ("get_business_metrics", "calculate_cash_runway") for c in calls))
    if needs_docs and not any(c[0] == "compare_documents" for c in calls):
        collection = "regulatory" if any(k in q for k in REGULATORY_HINTS) else ("internal" if not _has(q, "docs") else None)
        query = question
        if _has(q, "why") and not _has(q, "docs"):
            query = question + " retards de paiement coûts infrastructure churn board report"
        calls.append(("search_documents", {"query": query, "collection": collection, "top_k": 4}))
    if not calls:
        calls.append(("get_business_metrics", {}))
    agents = []
    if any(c[0] in ("get_business_metrics", "calculate_cash_runway", "predict_customer_churn", "generate_business_report") for c in calls):
        agents.append("analytics")
    if any(c[0] in ("search_documents", "compare_documents") for c in calls):
        agents.append("knowledge")
    return {"agents": agents, "calls": calls}


STATUS_FR = {"cash-flow positive": "trésorerie positive", "critical (< 6 months)": "critique, moins de 6 mois",
             "below target (< 12 months)": "sous l'objectif de 12 mois", "healthy (>= 12 months)": "sain, au moins 12 mois"}


def _fmt(x: float, lang: str, dec: int = 0) -> str:
    s = f"{x:,.{dec}f}"
    return s.replace(",", " ").replace(".", ",") if lang == "fr" else s


def compose(question: str, results: list[tuple[str, dict]], sources: list[dict]) -> str:
    lang = "fr" if guess_language(question) == "fr" else "en"
    fr = lang == "fr"
    L: list[str] = []
    recs: list[str] = []
    for name, r in results:
        if name == "calculate_cash_runway":
            rw = r["runway_months"]
            L.append(("**Trésorerie** : " if fr else "**Cash position**: ") +
                     (f"solde estimé de {_fmt(r['cash_balance'], lang)} TND à fin {r['as_of']}, burn net moyen de {_fmt(r['avg_monthly_net_burn'], lang)} TND/mois "
                      f"sur {r['window_months']} mois, soit un runway de {_fmt(rw, lang, 1) if rw else '∞'} mois ({STATUS_FR.get(r['status'], r['status'])})." if fr else
                      f"estimated balance of {_fmt(r['cash_balance'], lang)} TND at the end of {r['as_of']}, average net burn of "
                      f"{_fmt(r['avg_monthly_net_burn'], lang)} TND/month over {r['window_months']} months, i.e. a runway of "
                      f"{_fmt(rw, lang, 1) if rw else '∞'} months ({r['status']})."))
            if rw and rw < 12:
                recs.append("Réduire le burn ou préparer une levée : le runway est sous l'objectif de 12 mois du business plan." if fr else
                            "Reduce burn or prepare fundraising: runway is below the 12-month target of the business plan.")
        elif name == "get_business_metrics":
            p = r["period"]
            L.append(f"**Indicateurs ({p['start']} → {p['end']})** :" if fr else f"**KPIs ({p['start']} → {p['end']})**:")
            for metric, v in r["summary"].items():
                unit = "%" if metric.endswith("rate") else ("" if metric.endswith("customers") else " TND")
                ch = "" if v["change_pct"] is None else (f" ({'+' if v['change_pct'] >= 0 else ''}{_fmt(v['change_pct'], lang, 1)} % vs mois précédent)" if fr
                                                         else f" ({'+' if v['change_pct'] >= 0 else ''}{_fmt(v['change_pct'], lang, 1)}% vs previous month)")
                L.append(f"- {metric}: {_fmt(v['last'], lang, 1 if unit == '%' else 0)}{unit}{ch}")
            s = r["summary"]
            if "late_invoice_rate" in s and s["late_invoice_rate"]["period_avg"] > 15:
                recs.append("Renforcer le recouvrement (relances J+3/J+15, échéanciers) : le taux de factures en retard dépasse 15 %." if fr else
                            "Tighten collections (reminders at D+3/D+15, payment plans): the late-invoice rate exceeds 15%.")
            if "infrastructure_cost" in s and (s["infrastructure_cost"]["change_pct"] or 0) > 10:
                recs.append("Optimiser les coûts cloud (instances réservées, extinction des environnements de test)." if fr else
                            "Optimize cloud costs (reserved instances, shut down test environments at night).")
        elif name == "predict_customer_churn":
            pop = r["population"]
            L.append(f"**Risque de churn** : {pop['high_risk']} clients à risque élevé et {pop['medium_risk']} à risque moyen sur {pop['active_customers']} "
                      f"clients actifs ({_fmt(pop['mrr_at_risk'], lang)} TND de MRR exposé). Clients les plus à risque :" if fr else
                      f"**Churn risk**: {pop['high_risk']} high-risk and {pop['medium_risk']} medium-risk customers out of {pop['active_customers']} active "
                      f"customers ({_fmt(pop['mrr_at_risk'], lang)} TND of MRR at risk). Top customers at risk:")
            for c in r["customers"][:5]:
                why = "; ".join(f["explanation"] for f in c["factors"][:2])
                L.append(f"- {c['name']} (#{c['customer_id']}, {c['plan']}, {_fmt(c['churn_probability'] * 100, lang, 0)} %, "
                         f"{'expiration' if fr else 'expires'} {c['expiry_date']}) — {why}")
            recs.append("Lancer le playbook Customer Success sur les comptes à risque élevé (revue sous 7 jours, formation, remise ponctuelle ≤ 10 %)." if fr else
                        "Run the Customer Success playbook on high-risk accounts (review within 7 days, training, one-time discount ≤ 10%).")
        elif name == "generate_business_report":
            k = r["kpis"]["summary"]
            L.append(f"**Rapport de gestion {r['month']}** : MRR {_fmt(k['mrr']['last'], lang)} TND, encaissements {_fmt(k['revenue']['last'], lang)} TND, "
                      f"dépenses {_fmt(k['expenses']['last'], lang)} TND, runway {r['runway']['runway_months']} mois, "
                      f"{r['collections']['late_or_unpaid_invoices']} factures en retard ou impayées ({_fmt(r['collections']['amount'], lang)} TND)." if fr else
                      f"**Management report {r['month']}**: MRR {_fmt(k['mrr']['last'], lang)} TND, cash collected {_fmt(k['revenue']['last'], lang)} TND, "
                      f"expenses {_fmt(k['expenses']['last'], lang)} TND, runway {r['runway']['runway_months']} months, "
                      f"{r['collections']['late_or_unpaid_invoices']} late or unpaid invoices ({_fmt(r['collections']['amount'], lang)} TND).")
            for risk in r["risks"]:
                L.append(f"- ⚠ {risk}")
        elif name == "compare_documents":
            a, b = r["document_a"], r["document_b"]
            L.append(f"**Comparaison** {a['title']} (v{a['version']}) → {b['title']} (v{b['version']}) : {r['n_changes']} changements." if fr else
                      f"**Comparison** {a['title']} (v{a['version']}) → {b['title']} (v{b['version']}): {r['n_changes']} changes.")
            for ch in r["changes"][:6]:
                if ch["type"] == "modified":
                    L.append(f"- « {ch['before'][:140]} » → « {ch['after'][:140]} »")
                else:
                    L.append(f"- {ch['type']}: {(ch['after'] or ch['before'])[:160]}")
        elif name == "search_documents":
            if not r["results"]:
                L.append("Aucun document pertinent trouvé dans la base de connaissances." if fr else "No relevant document found in the knowledge base.")
                continue
            L.append("**Extraits des documents** :" if fr else "**From the documents**:")
            for res in r["results"][:3]:
                idx = next(i for i, s in enumerate(sources, start=1) if s["chunk_id"] == res["chunk_id"])
                excerpt = re.sub(r"\s+", " ", res["text"]).strip()
                excerpt = re.sub(r"^(\d+)\. ", r"\1\\. ", excerpt)  # avoid markdown turning it into a numbered list
                L.append(f"- {excerpt[:320]}{'…' if len(excerpt) > 320 else ''} [{idx}]")
    if recs:
        L.append("")
        L.append("**Recommandations** :" if fr else "**Recommendations**:")
        L += [f"{i}. {x}" for i, x in enumerate(dict.fromkeys(recs), start=1)]
    L.append("")
    L.append("_Mode hors ligne : réponse générée sans LLM à partir des outils et documents._" if fr else
             "_Offline mode: answer composed without an LLM from tool outputs and documents._")
    text = "\n".join(L)
    return re.sub(r"\n(\*\*)", r"\n\n\1", text)  # blank line before each section so markdown keeps blocks apart
