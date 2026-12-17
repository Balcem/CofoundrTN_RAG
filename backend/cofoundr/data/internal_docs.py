"""Synthetic internal documents of NexaFlow Tunisia, rendered as PDFs.

All figures are consistent with the synthetic database (prices, payment terms,
funding round, infrastructure migration of May 2026...). Two versions of the
pricing grid are produced to demonstrate document versioning.

The PDFs are shipped with the project in corpus/internal/ (tracked in git), so the
RAG works without running this script. Run it only after changing DOCS below; the
output is byte-for-byte reproducible (reportlab invariant mode).

Usage:  python -m cofoundr.data.internal_docs [--out corpus/internal]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from cofoundr.config import get_settings

DOCS: list[dict] = [
    {
        "doc_id": "nf_payment_terms_policy", "title": "Politique de facturation et de recouvrement", "doc_type": "policy",
        "language": "fr", "version": "2.1", "date": "2025-01-10", "status": "in_force",
        "sections": [
            ("1. Objet", "La présente politique définit les règles de facturation et de recouvrement des abonnements NexaFlow. Elle s'applique à tous les clients B2B, quel que soit leur plan (Starter, Growth ou Enterprise)."),
            ("2. Émission des factures", "Les factures sont émises au début de chaque période d'abonnement : chaque mois pour les abonnements mensuels et une fois par an pour les abonnements annuels. Les montants sont exprimés en dinars tunisiens (TND) hors taxes ; la TVA applicable est ajoutée selon la réglementation fiscale en vigueur."),
            ("3. Délai de paiement", "Le délai de paiement standard est de 30 jours à compter de la date d'émission de la facture. Les moyens de paiement acceptés sont le virement bancaire, le chèque, la carte bancaire et e-dinar."),
            ("4. Retards de paiement", "Une facture est considérée en retard dès le premier jour suivant l'échéance. Le processus de relance est le suivant : rappel automatique à J+3, appel du Customer Success Manager à J+15, mise en demeure à J+30 et suspension de l'accès à J+45 après validation par la direction financière."),
            ("5. Pénalités", "Des pénalités de retard de 1 % par mois de retard peuvent être appliquées aux clients Growth et Enterprise. Elles peuvent être annulées en cas d'accord de paiement échelonné signé avec le client."),
            ("6. Indicateurs suivis", "La direction financière suit chaque mois le taux de factures en retard, le délai moyen de paiement (DSO) et le montant des créances échues. Un taux de factures en retard supérieur à 20 % déclenche une revue de la politique de crédit."),
        ],
    },
    {
        "doc_id": "nf_subscription_agreement", "title": "Master Subscription Agreement (MSA)", "doc_type": "contract",
        "language": "en", "version": "3.0", "date": "2025-03-01", "status": "in_force",
        "sections": [
            ("1. Scope", "This Master Subscription Agreement governs access to the NexaFlow inventory and order-management platform by business customers located in Tunisia and abroad."),
            ("2. Term and renewal", "Subscriptions are concluded for a monthly or an annual term. Unless auto-renewal is disabled by the customer, each subscription renews automatically for a period equal to the initial term."),
            ("3. Cancellation", "The customer may cancel a subscription at any time from the administration console. Cancellation takes effect at the end of the current term; no refund is granted for the remaining period. A customer that does not renew within 30 days after the expiry date is considered churned and its data is archived."),
            ("4. Fees", "Fees are those of the pricing grid in force at the start of each term. Annual subscriptions are billed at the price of ten months. Commercial discounts may not exceed 20% of the list price without approval of the CEO."),
            ("5. Service level", "NexaFlow commits to a monthly availability of 99.5% for Growth and Enterprise plans. Planned maintenance is announced at least 72 hours in advance."),
            ("6. Data protection", "Personal data processed on behalf of the customer is handled in accordance with Organic Law No. 2004-63 on the protection of personal data and with NexaFlow's data protection policy."),
        ],
    },
    {
        "doc_id": "nf_pricing_grid_2025", "title": "Grille tarifaire 2025", "doc_type": "pricing", "language": "fr",
        "version": "1.0", "date": "2025-01-01", "status": "superseded", "family": "pricing_grid",
        "sections": [
            ("Plans et prix mensuels (HT)", "Starter : 89 TND par mois, jusqu'à 5 utilisateurs. Growth : 269 TND par mois, jusqu'à 25 utilisateurs et intégrations ERP. Enterprise : 790 TND par mois, utilisateurs illimités, SLA et support dédié."),
            ("Abonnement annuel", "L'abonnement annuel est facturé au prix de dix mois, soit deux mois offerts."),
            ("Remises", "Remise de lancement de 10 % pour les startups labellisées. Remise maximale autorisée : 15 %."),
        ],
    },
    {
        "doc_id": "nf_pricing_grid_2026", "title": "Grille tarifaire 2026", "doc_type": "pricing", "language": "fr",
        "version": "2.0", "date": "2026-01-01", "status": "in_force", "family": "pricing_grid",
        "sections": [
            ("Plans et prix mensuels (HT)", "Starter : 99 TND par mois, jusqu'à 5 utilisateurs. Growth : 299 TND par mois, jusqu'à 25 utilisateurs et intégrations ERP. Enterprise : 890 TND par mois, utilisateurs illimités, SLA et support dédié."),
            ("Abonnement annuel", "L'abonnement annuel est facturé au prix de dix mois, soit deux mois offerts."),
            ("Remises", "Remise de 10 % pour les startups labellisées et les associations. Remise maximale autorisée : 20 %, au-delà validation du CEO obligatoire."),
            ("Justification de la hausse", "La hausse moyenne de 11 % par rapport à 2025 finance la nouvelle infrastructure cloud et le support client étendu."),
        ],
    },
    {
        "doc_id": "nf_business_plan_2026", "title": "Business Plan 2026", "doc_type": "business_plan", "language": "en",
        "version": "1.2", "date": "2025-12-15", "status": "in_force",
        "sections": [
            ("Executive summary", "NexaFlow Tunisia is a B2B SaaS platform for inventory and order management used by small and medium businesses in Tunisia. The company raised a Seed round of 1,000,000 TND from Carthage Ventures in December 2024."),
            ("2026 objectives", "Reach 600 active customers by December 2026, keep monthly customer churn below 3%, and keep the share of late invoices below 15%. The minimum acceptable cash runway is 12 months; below this threshold the board must review the hiring plan."),
            ("Hiring plan", "The team grows from 24 to 30 people in 2026, mainly in engineering and customer success. Salaries represent about 60% of operating expenses."),
            ("Key risks", "Main risks are increased competition (a regional competitor plans a launch in early 2026), rising cloud costs, and slower collection of receivables from SMEs."),
        ],
    },
    {
        "doc_id": "nf_infra_migration_memo", "title": "Note interne : migration de l'infrastructure cloud", "doc_type": "memo",
        "language": "fr", "version": "1.0", "date": "2026-04-20", "status": "in_force",
        "sections": [
            ("Contexte", "Pour réduire la latence et préparer les fonctionnalités d'IA, l'équipe technique migre la plateforme vers une nouvelle région cloud et ajoute des instances GPU."),
            ("Impact financier", "À partir de mai 2026, les coûts d'infrastructure augmentent d'environ 75 % pendant la période de double exécution des environnements. Le retour à un niveau normal est prévu après la fin de la migration, au plus tôt en janvier 2027."),
            ("Actions d'optimisation", "Réservation d'instances sur un an, extinction automatique des environnements de test la nuit et revue mensuelle des coûts avec le CTO."),
        ],
    },
    {
        "doc_id": "nf_board_report_q2_2026", "title": "Board report – Q2 2026", "doc_type": "financial_report", "language": "en",
        "version": "1.0", "date": "2026-07-10", "status": "in_force",
        "sections": [
            ("Highlights", "Customer growth continued in Q2 2026 but March 2026 showed a churn spike after the launch of a regional competitor. Retention actions were launched by the customer success team."),
            ("Collections", "The share of late invoices increased in June 2026. Several SME customers reported cash-flow difficulties and asked for payment plans."),
            ("Costs", "Infrastructure costs rose from May 2026 because of the cloud migration described in the internal memo. Payroll remains the largest expense category."),
            ("Board decisions", "The board asked management to tighten the collection process, to prepare a churn-prevention plan, and to monitor runway monthly."),
        ],
    },
    {
        "doc_id": "nf_customer_success_playbook", "title": "Customer Success Playbook", "doc_type": "playbook", "language": "en",
        "version": "1.4", "date": "2026-02-01", "status": "in_force",
        "sections": [
            ("Health signals", "Warning signals include a drop in monthly sessions of more than 30%, more than two support tickets in a month, a cancellation request, and disabled auto-renewal."),
            ("Retention actions", "For high-risk accounts the CSM schedules a business review within 7 days, proposes training sessions, and can offer a one-time discount of up to 10% approved by the head of customer success."),
            ("Escalation", "Enterprise accounts at risk are escalated to the CEO. Cancellation tickets must be answered within 24 hours."),
        ],
    },
    {
        "doc_id": "nf_data_protection_policy", "title": "Politique de protection des données personnelles", "doc_type": "policy",
        "language": "fr", "version": "1.1", "date": "2025-05-05", "status": "in_force",
        "sections": [
            ("Cadre légal", "NexaFlow traite les données personnelles conformément à la loi organique n° 2004-63 du 27 juillet 2004 relative à la protection des données à caractère personnel."),
            ("Mesures", "Les données des clients sont isolées par entreprise, chiffrées au repos et en transit, et l'accès est limité selon le rôle des employés. Les journaux d'accès sont conservés 12 mois."),
            ("Droits des personnes", "Toute demande d'accès, de rectification ou d'opposition est traitée par le responsable de la protection des données dans un délai de 30 jours."),
        ],
    },
    {
        "doc_id": "nf_expense_policy", "title": "Politique de dépenses et achats", "doc_type": "policy", "language": "fr",
        "version": "1.0", "date": "2025-02-01", "status": "in_force",
        "sections": [
            ("Seuils d'approbation", "Toute dépense supérieure à 2 000 TND doit être approuvée par le responsable financier. Au-delà de 10 000 TND, l'accord du CEO est obligatoire."),
            ("Outils SaaS", "Les abonnements à des outils SaaS étrangers sont payés par carte technologique internationale dans la limite de l'allocation annuelle autorisée."),
            ("Notes de frais", "Les notes de frais sont remboursées sous 15 jours sur présentation des justificatifs."),
        ],
    },
]


def _build_pdf(doc: dict, path) -> None:
    rl_config.invariant = 1  # no timestamp / random id in the PDF: same input -> same bytes (clean git diffs)
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], textColor="#1f3a5f")
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=10.5, leading=15)
    meta = ParagraphStyle("m", parent=styles["BodyText"], fontSize=8.5, textColor="#666666")

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(20 * mm, 12 * mm, f"NexaFlow Tunisia — {doc['title']} — v{doc['version']}")
        canvas.drawRightString(190 * mm, 12 * mm, f"Page {d.page}")
        canvas.restoreState()

    story = [Paragraph(doc["title"], styles["Title"]),
             Paragraph(f"Document {doc['doc_id']} · version {doc['version']} · {doc['date']} · statut : {doc['status']}", meta),
             Spacer(1, 6 * mm)]
    for i, (heading, text) in enumerate(doc["sections"]):
        story += [Paragraph(heading, h), Paragraph(text, body), Spacer(1, 3 * mm)]
        if i == 3 and len(doc["sections"]) > 5:
            story.append(PageBreak())  # multi-page documents exercise page citations
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm, bottomMargin=20 * mm,
                      title=doc["title"]).build(story, onFirstPage=footer, onLaterPages=footer)


def main(out: Path | None = None) -> Path:
    out = Path(out) if out else get_settings().corpus_dir / "internal"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for doc in DOCS:
        path = out / f"{doc['doc_id']}.pdf"
        _build_pdf(doc, path)
        rows.append({"doc_id": doc["doc_id"], "filename": path.name, "collection": "internal", "title": doc["title"],
                     "doc_type": doc["doc_type"], "language": doc["language"], "version": doc["version"],
                     "date_publication": doc["date"], "status": doc["status"], "family": doc.get("family", doc["doc_id"]),
                     "official_ref": "", "source_url": "synthetic", "date_retrieved": doc["date"],
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"  {len(rows)} internal documents written to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output folder (default: corpus/internal)")
    main(ap.parse_args().out)
