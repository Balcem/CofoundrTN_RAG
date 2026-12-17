# LangSmith: tracing and evaluation

[LangSmith](https://smith.langchain.com) is LangChain's cloud platform for LLM observability and evaluation.
CofoundrTN uses it for two things, both optional and **off by default**:

1. **Tracing**: every copilot question becomes a trace tree in LangSmith:
   `copilot` → LangGraph nodes (supervisor, analytics, knowledge, synthesize, verify) → each LLM call (prompt,
   output, tokens, latency, cost) → each tool call (`tool:search_documents`...) → `rag.search` (query, filters and the
   retrieved chunks shown as documents). Code: `backend/cofoundr/observability.py`.
2. **Evaluation**: a dataset of 24 RAG questions with reference answers (`backend/cofoundr/eval/datasets/rag_qa.json`,
   on the documents of [RAG_CORPUS.md](RAG_CORPUS.md)) is uploaded to LangSmith as `cofoundrtn-rag-qa`, the RAG
   answers every question, and evaluators score each answer. Each run is an *experiment*, so two configurations
   (embedder, reranker, LLM, prompt version) can be compared side by side. Code: `backend/cofoundr/eval/langsmith_eval.py`.

| Evaluator | Kind | What it measures |
|---|---|---|
| `retrieval_hit` | deterministic | 1 if an expected document is in the top-5 retrieved chunks |
| `retrieval_mrr` | deterministic | 1 / rank of the first chunk from an expected document |
| `key_facts` | deterministic | share of the reference key facts (figures, names) found in the answer |
| `retrieval_relevance` | LLM-as-judge | share of the retrieved passages useful for the question |
| `answer_correctness` | LLM-as-judge | answer vs reference answer (0, 0.5, 1) |
| `groundedness` | LLM-as-judge | are all claims of the answer supported by the retrieved passages (0, 0.5, 1) |

The LLM-as-judge evaluators use the LLM configured in `.env` (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`; Groq's free
tier works). Without an LLM the answer is extractive and only the three deterministic evaluators run.

## Settings (`.env`)

```
LANGSMITH_API_KEY=lsv2_pt_...      # LangSmith -> Settings -> API Keys -> Create API Key
LANGSMITH_TRACING=true             # false = no traces (the evaluation still works with the key)
LANGSMITH_PROJECT=cofoundrtn       # name of the tracing project in LangSmith
```
Tracing only switches on when both `LANGSMITH_TRACING=true` and a key are set. EU-region accounts also need
`LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. `/api/mlops` reports the state under `observability.langsmith`.

## Step by step (Windows PowerShell, local setup)

1. Create a free account at https://smith.langchain.com, then Settings → API Keys → Create API Key. Copy the key (`lsv2_...`).

2. Go to the project and activate the virtual environment:
   ```powershell
   cd C:\path\to\CofoundrTN
   .venv\Scripts\Activate.ps1
   pip install -r backend\requirements.txt
   ```

3. Open `.env` and add these three lines at the end (paste your key), then save:
   ```powershell
   notepad .env
   ```
   ```
   LANGSMITH_API_KEY=lsv2_pt_xxxxxxxxxxxxxxxx
   LANGSMITH_TRACING=true
   LANGSMITH_PROJECT=cofoundrtn
   ```

4. Make sure all 21 documents are present and indexed:
   ```powershell
   python manage.py corpus-status
   python manage.py ingest
   ```

5. Try the evaluation locally first (nothing is sent to LangSmith):
   ```powershell
   python manage.py langsmith-eval --local
   ```

6. Run it in LangSmith:
   ```powershell
   python manage.py langsmith-eval
   ```
   Open https://smith.langchain.com → **Datasets & Experiments** → `cofoundrtn-rag-qa` → the experiment `cofoundrtn-rag-...`.

7. Evaluate the whole multi-agent copilot instead of the RAG chain (needs the LLM):
   ```powershell
   python manage.py langsmith-eval --target copilot
   ```

8. See the traces: start the API (`python manage.py api`) and the UI, ask a question on the Copilot page, then open
   LangSmith → **Tracing projects** → `cofoundrtn`.

To compare configurations, change a setting in `.env` (for example `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`, or another
`LLM_MODEL`), run step 6 again with a name, e.g. `python manage.py langsmith-eval --prefix reranker`, then select the
two experiments in LangSmith and click **Compare**.

## With Docker

Put the same three lines in `.env` (docker compose reads them), then:
```powershell
docker compose up --build -d
docker compose exec api python /app/manage.py ingest
docker compose exec api python /app/manage.py langsmith-eval
```
The image contains `corpus/`, so rebuild it (`--build`) after adding documents. In Docker the agents call the tools
through the MCP server, so `rag.search` appears as its own trace (from the `mcp` container) next to the `copilot` trace.

## Options

```
python manage.py langsmith-eval [--target rag|copilot] [--local] [--upload-only] [--no-llm-judge] [--prefix NAME] [--concurrency 2]
```
Questions whose documents are not indexed (regulatory PDFs missing) are skipped and reported. The local run writes
`data/results/langsmith_eval_local.json`.
