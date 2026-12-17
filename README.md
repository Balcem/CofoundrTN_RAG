# CofoundrTN

**An agentic AI-powered business intelligence and decision-support platform for SaaS startups.**
AI Engineering capstone project (TEK-UP). This repository implements the revised project proposal end to end:
a synthetic Tunisian SaaS company (NexaFlow Tunisia), a multilingual hybrid RAG over official Tunisian regulation
and internal documents, deterministic business tools exposed through an MCP server, a LangGraph multi-agent copilot
with answer verification, a churn model tracked in MLflow, fine-tuning pipelines, a full evaluation framework
(including the single- vs multi-agent ablation), MLOps/LLMOps tooling and a six-page React web application.

```
React web app (6 pages) ──► FastAPI ──► LangGraph Supervisor ─┬─► Analytics agent ─┐
                                                              └─► Knowledge agent ─┤──► MCP server (validated, read-only, audited tools)
                                        Synthesizer ◄──────────────────────────────┘        │            │              │
                                        Verifier (numbers + citations)          PostgreSQL/SQLite   XGBoost churn   Qdrant + BM25
                                                                                (NexaFlow data)     (MLflow registry) (hybrid RAG)
```

> **MLOps course project.** The same repository also covers the *Cahier des charges MLOps*: DVC pipeline, MLflow registry
> (staging → production), churn prediction API, Prefect flows, CI/CD/CT, Docker registry + rollback, Prometheus/Grafana
> monitoring. See [section 8](#8-mlops-course-project) and [`docs/mlops/`](docs/mlops/).

---

## 1. Quick start (local, about 5 minutes, no Docker, no API key)

Requirements: **Python 3.11+** and **Node.js 18+**.

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r backend/requirements-dev.txt
pip install -r backend/requirements-ml.txt   # recommended: neural embeddings + fine-tuning (installs torch)

# 2. Build everything: synthetic database, internal PDFs, document index, churn model (MLflow)
python manage.py bootstrap

# 3. Start the backend (http://localhost:8000, API docs at /docs)
python manage.py api

# 4. In a second terminal, start the web app (http://localhost:5173)
cd frontend
npm install
npm run dev
```

Single-process alternative: `cd frontend && npm run build`, then `python manage.py api` also serves the UI on http://localhost:8000.

**Without an LLM key** the copilot runs in *offline mode*: a deterministic keyword router calls the same tools and composes
verified answers from templates, so every page works offline. **Without sentence-transformers** the system falls back to
hashing embeddings (it prints a warning). Both fallbacks exist so the project always runs; use the real components for your results.

### Enable the LLM agents
Copy `.env.example` to `.env` and set an OpenAI-compatible endpoint:

| Provider | Settings |
|---|---|
| OpenAI | `LLM_API_KEY=sk-...` `LLM_MODEL=gpt-4o-mini` |
| Mistral | `LLM_API_KEY=...` `LLM_BASE_URL=https://api.mistral.ai/v1` `LLM_MODEL=mistral-small-latest` |
| Groq (free tier) | `LLM_API_KEY=...` `LLM_BASE_URL=https://api.groq.com/openai/v1` `LLM_MODEL=openai/gpt-oss-120b` `LLM_REASONING_EFFORT=low` |
| Ollama (local) | `LLM_BASE_URL=http://localhost:11434/v1` `LLM_MODEL=qwen2.5:7b-instruct` |

Restart the API. The sidebar shows the active engine, and the Copilot page lets you switch between **Multi-agent** and **Single agent**.

**Free tiers (e.g. Groq: 8K tokens/minute, 10 requests/minute, 100 requests/day).** The copilot keeps every LLM request
under `LLM_MAX_INPUT_TOKENS` (4000) + `LLM_MAX_TOKENS` (1024) tokens: at most `LLM_MAX_TOOL_ITERATIONS` (3) turns per agent,
4 passages of 450 characters per search, older tool outputs shortened to fit. On a 429 it waits the `retry-after` time when it
is short (≤ 30 s); on a daily quota, a 413 or a timeout it answers in offline mode with a note, always within
`COPILOT_DEADLINE_S` (150 s, below the 180 s nginx timeout). A multi-agent question uses 3 to 8 requests. All limits are in `.env.example`.

### Use the real data (needed for reportable results)
The RAG corpus is part of the repository, in `corpus/` (10 internal NexaFlow PDFs + 11 official Tunisian texts,
each folder with a `manifest.csv`). Every document is described in [docs/RAG_CORPUS.md](docs/RAG_CORPUS.md).
If `python manage.py corpus-status` shows regulatory PDFs as MISSING (fresh fork), download them once and commit them:
```bash
python manage.py download-docs     # official PDFs -> corpus/regulatory/ (URLs in backend/cofoundr/data/regulatory_manifest.csv)
python manage.py ingest            # re-index (the 20 regulatory evaluation questions become active)
git add corpus && git commit -m "Add regulatory corpus"

pip install kaggle py7zr           # put your Kaggle token in ~/.kaggle/kaggle.json and join the KKBox competition
python manage.py download-kkbox    # WSDM Cup 2018 v2 files only (do not commit them: competition rules)
python manage.py train --source kkbox
```
If a government site blocks the automatic download, open the URL from the manifest in a browser, save the PDF in
`corpus/regulatory/` with the expected file name, and run `python manage.py download-docs` again (it fills in the SHA-256). Then check the regulatory evaluation questions
(`backend/cofoundr/eval/datasets/retrieval_questions.json`, ids `reg-*`) against the actual texts. Their expected documents
were set before the texts were available here, so a team member must validate them.

---

## 2. Web application

| Page | What it does |
|---|---|
| **Dashboard** | Runway hero (months of runway against the 12-month target), KPI band (MRR, ARR, cash collected, expenses, customers, churn, late invoices, ARPA), MRR vs cash vs expenses, cash balance with the funding round, churn, expense breakdown, overdue invoices |
| **Copilot** | Chat in French or English, multi-agent / single-agent switch, clickable citations, a "How this answer was built" trace (routing, tool calls with arguments and latency, verification, tokens and cost), sources with links to the PDFs, feedback buttons |
| **Customers** | Churn risk of every active customer with SHAP explanations, filters (risk level, expiry window), risk by plan, detail drawer (usage, invoices, tickets, factors) |
| **Knowledge base** | Hybrid search with a mode selector (dense / BM25 / hybrid / hybrid + rerank) and filters, document library with metadata, version comparison (pricing grid 2025 vs 2026), upload and live indexing |
| **Reports** | Monthly management report (risks, KPIs, cash and runway, collections, costs) with print / save as PDF |
| **Models & quality** | Churn model comparison and SHAP, retrieval, agent and generation evaluations against the proposal targets, fine-tuning results, drift check, MLflow registry and runs, tool audit, live copilot monitoring |

**Logo.** Two squares, one for each co-founder, interlock into the eight-point star found on Tunisian doors and zellige. The red core is the decision point and the red of the Tunisian flag.

---

## 3. How the proposal maps to the code

| Proposal | Implementation |
|---|---|
| §9.1 Synthetic NexaFlow database | `cofoundr/data/generator.py`: seeded; churn driven by **hidden** satisfaction and disengagement plus noise (not deterministic rules); KKBox churn definition; injected scenarios: growth 2025-02→08, churn spike 2026-03, infrastructure cost rise 2026-05, late payments 2026-06, usage drift 2026-08; seed round Dec 2024 |
| RAG corpus | `corpus/internal`, `corpus/regulatory` (PDFs + manifests, in git), described in [docs/RAG_CORPUS.md](docs/RAG_CORPUS.md) |
| §9.1 Internal documents | `cofoundr/data/internal_docs.py` (shipped in `corpus/internal/`, reproducible): 10 PDFs consistent with the database (policies, MSA, two pricing-grid versions, business plan, board report, memo...) |
| §9.2 Regulatory corpus + manifest | `regulatory_manifest.csv` (JORT reference, URL, type, date, language, status) + `data/download.py` (SHA-256, retrieval date) |
| §11 RAG pipeline | `rag/chunking.py` (structure-aware: Article / Chapitre / numbered sections, page numbers kept), `rag/index.py` (Qdrant, payload filters, company isolation), `rag/retriever.py` (dense + BM25 + RRF + cross-encoder) |
| §8 MCP tools | `tools/registry.py` (pydantic validation + audit log), `mcp_server.py` (FastMCP, stdio or streamable HTTP). Agents call tools in-process (`TOOL_TRANSPORT=local`) or **through the MCP server** (`TOOL_TRANSPORT=mcp`, the default in Docker) |
| §7 Multi-agent architecture | `agents/graph.py`: LangGraph Supervisor → Analytics → Knowledge → Synthesizer → Verifier (one regeneration if verification fails) + single-agent ReAct baseline |
| §11 step 8 Answer verification | `agents/verification.py`: every number must match a tool output, passage or the question (rounding tolerance), every `[n]` must exist |
| §12 Churn ML | `ml/features.py` (same **scale-free** features for KKBox and NexaFlow so the model transfers), `ml/train_churn.py` (LR vs XGBoost, threshold chosen on validation, ROC/PR-AUC, SHAP, MLflow, champion/challenger), `tools/churn.py` |
| §13 Fine-tuning | `finetune/generate_pairs.py` (LLM or heuristic queries, round-trip filter, hard negatives, split by document, overlap with the manual set removed), `train_embeddings.py` (FT-1, MNRL), `train_reranker.py` (FT-2) |
| §14 MLOps / LLMOps | MLflow tracking + registry (aliases), versioned prompts (`agents/prompts/v1`), YAML config, `manage.py`/Makefile stages, GitHub Actions with an evaluation gate, Docker Compose, **LangSmith tracing + evaluation** (optional, [docs/LANGSMITH.md](docs/LANGSMITH.md)), Langfuse callbacks (optional), local trace log, drift monitor (PSI + KS, Evidently optional) |
| §15 Evaluation | `eval/retrieval_eval.py` (51 questions: Recall@K, MRR, nDCG@10, 4 strategies, per collection), `eval/agent_eval.py` (30 scenarios, ablation), `eval/generation_eval.py` (citation and numerical accuracy; LLM-judge faithfulness, relevancy and context relevance) |

---

## 4. Commands

| Command (Windows: `python manage.py ...`) | Purpose |
|---|---|
| `make bootstrap` | data + documents + index + churn model |
| `make api` / `make ui` / `make mcp` | backend / frontend / MCP server over HTTP (:8765) |
| `make download-docs`, `make download-kkbox`, `make train-kkbox` | real data |
| `make eval` | retrieval + agents (single vs multi when an LLM is configured) + generation; results in `data/results/` and MLflow |
| `python manage.py corpus-status` | which RAG documents are present in `corpus/` |
| `python manage.py langsmith-eval` | LangSmith dataset + experiment (retrieval relevance, answer correctness, groundedness); `--local` runs it without LangSmith |
| `make finetune` | FT-1 embeddings + FT-2 reranker, promoted (and re-indexed) only if better than the base model |
| `make drift` | drift report |
| `make test` / `make lint` | 37 tests (tools, RAG, verification, LangGraph wiring with a fake LLM, API, ML pipeline, prediction API) / ruff |
| `make docker-up` | full stack |

MLflow UI (local setup): `mlflow ui --backend-store-uri sqlite:///data/mlflow.db` → http://localhost:5000

**Use the MCP server from Claude Desktop** (`claude_desktop_config.json`):
```json
{ "mcpServers": { "cofoundrtn": { "command": "python", "args": ["-m", "cofoundr.mcp_server"], "cwd": "/absolute/path/to/backend" } } }
```

---

## 5. Docker (PostgreSQL, Qdrant, MLflow server, MCP server, API, frontend)

```bash
cp .env.example .env    # optional: LLM key
make docker-up          # = docker compose up --build -d && docker compose exec api python /app/manage.py bootstrap
```
UI http://localhost:3000, API http://localhost:8000/docs, MLflow http://localhost:5000, Qdrant http://localhost:6333/dashboard.
In this setup the API reaches every tool through the MCP server (`TOOL_TRANSPORT=mcp`).

---

## 6. What was tested, and honest limitations

Tested in the build environment (offline sandbox): data generation, document generation and indexing, all four retrieval
modes and the retrieval evaluation, every business tool, the MCP server over **stdio and streamable HTTP**, the LangGraph
graph and the single-agent baseline (with a scripted fake LLM), offline copilot answers and their verification,
churn training with MLflow tracking, registry and promotion, drift detection, all API endpoints, the frontend build and
every page in a headless browser.

Not runnable in the build environment (no access to Hugging Face, Kaggle, PyTorch or LLM APIs), so **run them on your machine**:
real LLM calls, neural embeddings and reranker, the fine-tuning scripts, the KKBox pipeline and the regulatory PDF download.
They use standard, stable APIs (sentence-transformers `fit`, Kaggle CLI, OpenAI-compatible chat with tool calling) but were not executed here.

Other points to state in the report:
* NexaFlow metrics illustrate the system; they are not evidence about real startups. Report churn metrics from **KKBox**.
* The offline router's keywords were refined on the 30 agent scenarios, so its perfect scores are optimistic. The meaningful
  agentic comparison is **multi-agent vs single-agent with an LLM**.
* KKBox is a consumer subscription service, not a B2B SaaS; the transfer relies on scale-free features (percentiles, ratios).
  KKBox v2 has a single labelled month, so its split is a stratified split by user; NexaFlow uses a temporal split.
* LLM-judge generation metrics are RAGAS-style metrics implemented with a custom judge prompt (the RAGAS API changes often).
* Legal answers come from the frozen corpus and are not legal advice.
* FT-3 (QLoRA of a small LLM for tool calling, a *Could* item) is not implemented.

---

## 7. Project structure
```
params.yaml, dvc.yaml  MLOps pipeline parameters and stages (DVC)
notebooks/           EDA and baseline experiments (MLflow)
models/, reports/    pipeline outputs (models: DVC; metrics, plots, monitoring reports: git)
docker/              serve.Dockerfile (inference API), train.Dockerfile (pipeline + Prefect)
monitoring/          Prometheus (+ alert rules), Alertmanager, Grafana dashboards
configs/env/         dev / staging / prod settings of the prediction API
docker-compose.mlops.yml   MLflow, registry, Prefect, APIs staging + prod, Prometheus, Alertmanager, Grafana
backend/cofoundr/pipeline/       DVC stages + MLflow registry operations (promote, rollback)
backend/cofoundr/serving/        churn prediction API (FastAPI), JSON logging, traffic simulator
backend/cofoundr/orchestration/  Prefect flows
backend/cofoundr/deploy.py       release / deploy / rollback of the API images
backend/cofoundr/
  config.py            settings (configs/config.yaml + .env)
  db/                  SQLAlchemy schema (company_id everywhere) and sessions
  data/                generator, internal documents, regulatory manifest, downloader
  rag/                 extraction, chunking, embeddings, index (Qdrant), hybrid retriever
  tools/               business analytics, churn scoring, document tools, tool registry
  ml/                  churn features and training
  agents/              LangGraph graph, prompts (versioned), offline router, verification, MCP/local tool client
  finetune/            pair generation, embedding and reranker fine-tuning
  eval/                datasets + retrieval / agent / generation / LangSmith evaluation
  observability.py     LangSmith tracing (off by default)
  monitoring/          MLflow helpers, drift monitor
  api/main.py          FastAPI
  mcp_server.py        MCP server
backend/tests/         pytest suite
frontend/              React + TypeScript + Vite (6 pages)
corpus/                RAG documents (internal + regulatory PDFs, manifest.csv): see docs/RAG_CORPUS.md
configs/config.yaml    all parameters (scenarios, RAG, churn, fine-tuning, targets, CI gates)
docs/                  revised project proposal, RAG_CORPUS.md, LANGSMITH.md
```

---

## 8. MLOps (course project)

The MLOps part industrialises the churn model end to end. Full documentation in [`docs/mlops/`](docs/mlops/):
[architecture](docs/mlops/ARCHITECTURE.md), [step-by-step deployment guide](docs/mlops/DEPLOYMENT.md),
[API](docs/mlops/API.md), [performance and monitoring report](docs/mlops/MONITORING_REPORT.md),
[requirement-by-requirement coverage of the Cahier des charges](docs/mlops/COVERAGE.md).

```bash
pip install -r backend/requirements-dev.txt -r backend/requirements-mlops.txt
python manage.py mlops-init                    # git + DVC + local DVC remote
python manage.py pipeline                      # dvc repro: ingest -> validate -> featurize -> split -> train -> evaluate
python manage.py promote                       # MLflow alias staging -> production
python manage.py serve --env prod              # churn API, Swagger on http://localhost:8100/docs
python manage.py simulate-traffic --drift && python manage.py monitor     # drift + live performance
prefect server start  &  python manage.py flow serve                      # scheduled flows, UI on http://localhost:4200
docker compose -f docker-compose.mlops.yml up -d                          # full stack (Grafana :3001, Prometheus :9090, registry :5001)
docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py simulate-traffic --drift   # Docker: traffic + monitor run in the orchestrator
python manage.py release --tag v1 && python manage.py deploy --env staging --tag v1 && python manage.py deploy --env prod --tag v1
```

| Concern | Tool |
|---|---|
| Code / data / models versioning | Git, DVC (local remote, S3-ready), MLflow Model Registry |
| Pipeline | `dvc.yaml` + `params.yaml` (6 stages, metrics and plots) |
| Tracking | MLflow (CV + test metrics, git commit, data hash) |
| Orchestration | Prefect 3 (training weekly, ingestion every 15 min, monitoring hourly with continuous training) |
| Serving | FastAPI + Docker (multi-stage, non-root), staging and prod environments |
| CI/CD/CT | GitHub Actions: `ci.yml`, `cd.yml` (GHCR, staging → prod with approval), `ct.yml` |
| Monitoring | JSON prediction logs, Prometheus metrics + 9 alert rules, Alertmanager, Grafana, PSI/KS + Evidently drift |
| Rollback | automatic on failed deployment, `rollback --env`, `rollback-model` |
