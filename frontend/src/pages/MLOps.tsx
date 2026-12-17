import { useState } from "react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { RefreshCw } from "lucide-react";
import { api, pct } from "../api";
import { useApi } from "../hooks";
import { ChartTooltip, ErrorBox, Loading, Panel, Target } from "../components/ui";

const FEATURE_LABEL: Record<string, string> = {
  tenure_days: "Tenure",
  price_pct: "Price level",
  auto_renew: "Auto-renewal",
  n_cancellations: "Past cancellations",
  activity_pct: "Usage last month",
  activity_trend: "Usage trend",
  discount_ratio: "Discount",
};
const MODE_LABEL: Record<string, string> = { dense: "Dense (vectors)", bm25: "Keywords (BM25)", hybrid: "Hybrid (RRF)", hybrid_rerank: "Hybrid + rerank" };
const ARCH_LABEL: Record<string, string> = { multi: "Multi-agent (supervisor)", single: "Single agent (baseline)", offline: "Offline keyword router" };

function Command({ children }: { children: string }) {
  return <code className="code">{children}</code>;
}

export default function MLOps() {
  const { data, error, reload } = useApi<any>("/api/mlops");
  const [drift, setDrift] = useState<any>(null);
  const [running, setRunning] = useState(false);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const t = data.config.targets;
  const o = data.observability;
  const res = data.results;
  const churn = res.churn_results;
  const retrieval = res.retrieval_eval;
  const agents = res.agent_eval;
  const gen = res.generation_eval;
  const ft = res.finetune_embeddings;
  const ftr = res.finetune_reranker;
  const dr = drift ?? res.drift_report;
  const runDrift = async () => {
    setRunning(true);
    try {
      setDrift(await api.post("/api/mlops/drift"));
    } finally {
      setRunning(false);
    }
  };
  const fb = data.feedback;
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Models and answer quality</h1>
          <p>Evaluation results against the proposal targets, the MLflow model registry, live monitoring of the copilot and data-drift checks.</p>
        </div>
        <button className="btn" onClick={reload}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      <div className="kpis">
        <div className="kpi">
          <div className="kpi-name">Copilot questions</div>
          <div className="kpi-value">{o.queries}</div>
          <span className="delta flat">{fb.positive ?? 0} helpful, {fb.negative ?? 0} not helpful</span>
        </div>
        <div className="kpi">
          <div className="kpi-name">Latency p50 / p95</div>
          <div className="kpi-value">
            {o.latency_p50_s ?? "—"}
            <small>s</small> / {o.latency_p95_s ?? "—"}
            <small>s</small>
          </div>
          <span className="delta flat">target median under {t.median_latency_s}s</span>
        </div>
        <div className="kpi">
          <div className="kpi-name">Verified answers</div>
          <div className="kpi-value">{o.verified_share == null ? "—" : pct(o.verified_share * 100, 0)}</div>
          <span className="delta flat">tool error rate {pct(o.tool_error_rate * 100)}</span>
        </div>
        <div className="kpi">
          <div className="kpi-name">LLM cost so far</div>
          <div className="kpi-value">${o.total_cost_usd.toFixed(3)}</div>
          <span className="delta flat">{o.tokens} tokens{o.langfuse ? ", traced in Langfuse" : ""}</span>
        </div>
      </div>

      <div className="grid g-21">
        <Panel
          title="Churn prediction: baseline vs XGBoost"
          hint={churn ? `Trained on ${churn.source === "kkbox" ? "KKBox (real data)" : "NexaFlow (synthetic, demo only)"}; split: ${churn.split}; ${churn.n_train} training and ${churn.n_test} test rows.` : undefined}
        >
          {churn ? (
            <>
              <table className="table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="r">ROC-AUC</th>
                    <th className="r">PR-AUC</th>
                    <th className="r">F1</th>
                    <th className="r">Precision</th>
                    <th className="r">Recall</th>
                    <th className="r">Threshold</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(churn.models).map(([name, m]: any) => (
                    <tr key={name}>
                      <td>
                        {name === "xgboost" ? "XGBoost" : "Logistic regression"}
                        {name === "xgboost" && churn.promoted && <span className="chip ok" style={{ marginLeft: 6 }}>champion</span>}
                      </td>
                      <td className="r">{m.roc_auc.toFixed(3)}</td>
                      <td className="r">{m.pr_auc.toFixed(3)}</td>
                      <td className="r">{m.f1.toFixed(3)}</td>
                      <td className="r">{m.precision.toFixed(3)}</td>
                      <td className="r">{m.recall.toFixed(3)}</td>
                      <td className="r">{m.threshold.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="small muted">{churn.note}</p>
            </>
          ) : (
            <p className="small">
              No training run yet. Run <Command>python manage.py train</Command>.
            </p>
          )}
        </Panel>
        <Panel title="What drives churn" hint="Mean absolute SHAP value on the test set.">
          {churn?.models?.xgboost?.shap_importance ? (
            <ResponsiveContainer width="100%" height={230}>
              <BarChart
                layout="vertical"
                data={Object.entries(churn.models.xgboost.shap_importance).map(([f, v]: any) => ({ f: FEATURE_LABEL[f] ?? f, v }))}
                margin={{ top: 0, right: 10, left: 10, bottom: 0 }}
              >
                <XAxis type="number" hide />
                <YAxis type="category" dataKey="f" width={120} tick={{ fontSize: 11, fill: "#4a5873" }} axisLine={false} tickLine={false} />
                <Tooltip content={<ChartTooltip unit="" />} />
                <Bar dataKey="v" name="SHAP" fill="#2F6FC2" barSize={12} radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <Loading label="No SHAP values yet" />
          )}
        </Panel>
      </div>

      <Panel
        title="Retrieval evaluation"
        hint={
          retrieval
            ? `${retrieval.n_questions} manually annotated questions, embedder ${retrieval.embedder}, reranker ${retrieval.reranker}. ${retrieval.skipped_questions.length ? `${retrieval.skipped_questions.length} regulatory questions skipped until the official PDFs are downloaded.` : ""}`
            : undefined
        }
      >
        {retrieval ? (
          <table className="table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="r">Recall@1</th>
                <th className="r">Recall@3</th>
                <th className="r">Recall@5 (target {t.recall_at_5})</th>
                <th className="r">Recall@10</th>
                <th className="r">MRR</th>
                <th className="r">nDCG@10</th>
                <th className="r">Latency</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(retrieval.modes).map(([mode, r]: any) => (
                <tr key={mode}>
                  <td>{MODE_LABEL[mode]}</td>
                  <td className="r">{r.all["recall@1"].toFixed(3)}</td>
                  <td className="r">{r.all["recall@3"].toFixed(3)}</td>
                  <td className="r">
                    <Target value={r.all["recall@5"]} target={t.recall_at_5} />
                  </td>
                  <td className="r">{r.all["recall@10"].toFixed(3)}</td>
                  <td className="r">{r.all.mrr.toFixed(3)}</td>
                  <td className="r">{r.all["ndcg@10"].toFixed(3)}</td>
                  <td className="r">{r.all.latency_ms} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="small">
            Run <Command>python manage.py eval</Command>.
          </p>
        )}
      </Panel>

      <div className="grid g-2">
        <Panel title="Agents: single vs multi-agent" hint={agents ? `${agents.n_scenarios} annotated business scenarios, engine ${agents.engine}.` : undefined}>
          {agents ? (
            <table className="table">
              <thead>
                <tr>
                  <th>Metric</th>
                  {Object.keys(agents.architectures).map((a) => (
                    <th key={a} className="r">
                      {ARCH_LABEL[a]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  ["routing_accuracy", "Routing accuracy", t.routing_accuracy, false],
                  ["tool_selection_accuracy", "Tool selection accuracy", t.routing_accuracy, false],
                  ["incorrect_tool_invocation_rate", "Incorrect tool calls", 0.1, true],
                  ["task_completion_rate", "Task completion", 0.9, false],
                  ["final_value_accuracy", "Correct final values", t.numerical_accuracy, false],
                  ["numerical_accuracy", "Numerical accuracy", t.numerical_accuracy, false],
                  ["median_latency_s", "Median latency (s)", t.median_latency_s, true],
                  ["avg_cost_usd", "Avg. cost (USD)", 1, true],
                ].map(([key, label, target, lower]: any) => (
                  <tr key={key}>
                    <td>{label}</td>
                    {Object.values(agents.architectures).map((r: any, i) => (
                      <td key={i} className="r">
                        <Target value={r[key]} target={target} lowerIsBetter={lower} fmt={(v) => (key === "avg_cost_usd" ? v.toFixed(5) : v.toFixed(key.includes("latency") ? 2 : 3))} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="small">
              Run <Command>python manage.py eval</Command>. With an LLM key it compares both architectures on the same scenarios.
            </p>
          )}
        </Panel>
        <Panel title="Answer generation" hint={gen ? `${gen.n} questions, engine ${gen.engine}.` : undefined}>
          {gen ? (
            <table className="table">
              <tbody>
                {[
                  ["faithfulness", "Faithfulness (LLM judge)", t.faithfulness],
                  ["answer_relevancy", "Answer relevancy (LLM judge)", 0.8],
                  ["context_relevance", "Context relevance (LLM judge)", 0.6],
                  ["citation_accuracy", "Citation accuracy", t.citation_accuracy],
                  ["numerical_accuracy", "Numerical accuracy", t.numerical_accuracy],
                  ["verified_share", "Answers passing verification", 0.9],
                ].map(([key, label, target]: any) => (
                  <tr key={key}>
                    <td>{label}</td>
                    <td className="r">
                      <Target value={gen[key]} target={target} />
                    </td>
                    <td className="r muted small">target {target}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="small">No generation evaluation yet.</p>
          )}
          {gen?.note && <p className="small muted">{gen.note}</p>}
        </Panel>
      </div>

      <div className="grid g-2">
        <Panel title="Fine-tuning" hint="Base vs fine-tuned retrieval models on the held-out manual questions. A model is promoted only if it wins.">
          {ft || ftr ? (
            <table className="table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th className="r">Base</th>
                  <th className="r">Fine-tuned</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {ft && (
                  <tr>
                    <td>FT-1 embeddings, Recall@5 (dense)</td>
                    <td className="r">{ft.comparison.base.all["recall@5"].toFixed(3)}</td>
                    <td className="r">{ft.comparison.finetuned.all["recall@5"].toFixed(3)}</td>
                    <td>{ft.promoted ? <span className="chip ok">promoted</span> : <span className="chip ghost">kept base</span>}</td>
                  </tr>
                )}
                {ftr && (
                  <tr>
                    <td>FT-2 reranker, MRR</td>
                    <td className="r">{ftr.base.mrr.toFixed(3)}</td>
                    <td className="r">{ftr.finetuned.mrr.toFixed(3)}</td>
                    <td>{ftr.promoted ? <span className="chip ok">promoted</span> : <span className="chip ghost">kept base</span>}</td>
                  </tr>
                )}
              </tbody>
            </table>
          ) : (
            <div className="small">
              <p>No fine-tuning run yet. On a machine with sentence-transformers (a free Colab or Kaggle GPU for bge-m3):</p>
              <ol>
                <li>
                  <Command>pip install -r backend/requirements-ml.txt</Command>
                </li>
                <li>
                  <Command>python manage.py download-docs</Command> then <Command>python manage.py ingest</Command>
                </li>
                <li>
                  <Command>python manage.py finetune --promote --reranker</Command>
                </li>
              </ol>
            </div>
          )}
        </Panel>
        <Panel
          title="Data drift"
          hint={dr ? `Current window ${dr.current_window[0]} to ${dr.current_window[1]} vs reference ${dr.reference_window[0]} to ${dr.reference_window[1]}.` : "Compares recent usage and payment signals with the training period."}
          actions={
            <button className="btn" onClick={runDrift} disabled={running}>
              <RefreshCw size={14} /> {running ? "Checking…" : "Run drift check"}
            </button>
          }
        >
          {dr ? (
            <>
              <table className="table">
                <thead>
                  <tr>
                    <th>Signal</th>
                    <th className="r">PSI</th>
                    <th className="r">KS p-value</th>
                    <th className="r">Reference mean</th>
                    <th className="r">Current mean</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {dr.signals.map((s: any) => (
                    <tr key={s.signal}>
                      <td>{s.signal.replaceAll("_", " ")}</td>
                      <td className="r">{s.psi}</td>
                      <td className="r">{s.ks_pvalue}</td>
                      <td className="r">{s.reference_mean}</td>
                      <td className="r">{s.current_mean}</td>
                      <td>{s.drift ? <span className="chip high">drift</span> : <span className="chip ok">stable</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="small" style={{ marginBottom: 0 }}>{dr.action}</p>
            </>
          ) : (
            <p className="small">No drift report yet.</p>
          )}
        </Panel>
      </div>

      <Panel
        title="MLOps pipeline: DVC, quality gate, churn API in production"
        hint="Outputs of dvc repro (reports/), the staging gate and the latest production monitoring run of the prediction API (docs/mlops)."
      >
        {data.pipeline?.metrics ? (
          <div className="grid g-2">
            <div>
              <table className="table">
                <tbody>
                  <tr>
                    <td>Data validation</td>
                    <td className="r">
                      {data.pipeline.validation?.passed ? <span className="chip ok">passed</span> : <span className="chip high">failed</span>}{" "}
                      <span className="muted small">{data.pipeline.validation?.n_rows} rows</span>
                    </td>
                  </tr>
                  <tr>
                    <td>Candidate ({data.pipeline.metrics.candidate}, v{data.pipeline.metrics.model_version ?? "-"})</td>
                    <td className="r">
                      ROC-AUC {data.pipeline.metrics.roc_auc} · PR-AUC {data.pipeline.metrics.pr_auc} · F1 {data.pipeline.metrics.f1}
                    </td>
                  </tr>
                  {data.pipeline.metrics.baseline && (
                    <tr>
                      <td>Baseline (logistic regression)</td>
                      <td className="r">
                        ROC-AUC {data.pipeline.metrics.baseline.roc_auc} · PR-AUC {data.pipeline.metrics.baseline.pr_auc}
                      </td>
                    </tr>
                  )}
                  <tr>
                    <td>Quality gate (alias staging)</td>
                    <td className="r">{data.pipeline.gate?.passed ? <span className="chip ok">passed</span> : <span className="chip high">failed</span>}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div>
              {data.pipeline.monitoring?.feature_drift?.length ? (
                <table className="table">
                  <tbody>
                    <tr>
                      <td>Production status</td>
                      <td className="r">
                        <span className={`chip ${data.pipeline.monitoring.retrain_recommended ? "high" : "ok"}`}>{data.pipeline.monitoring.status}</span>
                      </td>
                    </tr>
                    <tr>
                      <td>Predictions monitored</td>
                      <td className="r">{data.pipeline.monitoring.n_predictions}</td>
                    </tr>
                    <tr>
                      <td>Drifting features</td>
                      <td className="r">{(data.pipeline.monitoring.drifted_features || []).map((f: string) => FEATURE_LABEL[f] ?? f).join(", ") || "none"}</td>
                    </tr>
                    <tr>
                      <td>Live ROC-AUC (labelled feedback)</td>
                      <td className="r">{data.pipeline.monitoring.performance?.roc_auc ?? "not enough labels"}</td>
                    </tr>
                  </tbody>
                </table>
              ) : (
                <p className="small">
                  No production monitoring yet. Start the API with <Command>python manage.py serve --env prod</Command>, send traffic with{" "}
                  <Command>python manage.py simulate-traffic</Command>, then run <Command>python manage.py monitor</Command>.
                </p>
              )}
            </div>
          </div>
        ) : (
          <p className="small">
            Pipeline not run yet. Run <Command>python manage.py pipeline</Command> (dvc repro) and <Command>python manage.py promote</Command>.
          </p>
        )}
      </Panel>

      <div className="grid g-2">
        <Panel title="Model registry (MLflow)" hint="Tools load models by alias, so a new version can be promoted or rolled back without code changes.">
          {data.registry.length && !data.registry[0].error ? (
            <table className="table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Aliases</th>
                  <th className="r">Versions</th>
                </tr>
              </thead>
              <tbody>
                {data.registry.map((m: any) => (
                  <tr key={m.name}>
                    <td>{m.name}</td>
                    <td>
                      {Object.entries(m.aliases).map(([a, v]: any) => (
                        <span key={a} className="chip ok" style={{ marginRight: 4 }}>
                          {a}: v{v}
                        </span>
                      ))}
                    </td>
                    <td className="r">{m.versions.length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="small">No registered model yet.</p>
          )}
          <h2 style={{ marginTop: 18 }}>Recent runs</h2>
          <div style={{ maxHeight: 260, overflow: "auto" }}>
            <table className="table">
              <tbody>
                {data.runs.filter((r: any) => !r.error).map((r: any) => (
                  <tr key={r.run_id}>
                    <td>
                      <b>{r.name}</b>
                      <div className="muted small">{r.experiment}</div>
                    </td>
                    <td className="small muted">{r.start_time.slice(0, 16)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
        <Panel title="Tool calls" hint="Every call is validated and written to the audit log.">
          <table className="table">
            <thead>
              <tr>
                <th>Tool</th>
                <th className="r">Calls</th>
                <th className="r">Avg. latency</th>
                <th className="r">Errors</th>
              </tr>
            </thead>
            <tbody>
              {data.tool_audit.map((a: any) => (
                <tr key={a.tool}>
                  <td>{a.tool}</td>
                  <td className="r">{a.calls}</td>
                  <td className="r">{a.avg_latency_ms} ms</td>
                  <td className="r">{a.errors}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2 style={{ marginTop: 18 }}>Latest copilot questions</h2>
          <div style={{ maxHeight: 260, overflow: "auto" }}>
            <table className="table">
              <tbody>
                {o.recent.map((r: any) => (
                  <tr key={r.trace_id}>
                    <td className="small">{r.question}</td>
                    <td className="small r">{r.latency_s}s</td>
                    <td>{r.verified ? <span className="chip ok">verified</span> : <span className="chip high">flagged</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </div>
  );
}
