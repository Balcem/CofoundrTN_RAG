import { FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { CheckCircle2, CircleAlert, FileText, Send, ThumbsDown, ThumbsUp, Trash2 } from "lucide-react";
import { api } from "../api";
import { useApi } from "../hooks";
import { Panel } from "../components/ui";

type Msg = { role: "user" | "ai"; text: string; result?: any; error?: string; rated?: number };
const STORE = "cofoundr-thread";

function load(): Msg[] {
  try {
    return JSON.parse(sessionStorage.getItem(STORE) || "[]");
  } catch {
    return [];
  }
}

const TOOL_LABEL: Record<string, string> = {
  get_business_metrics: "Business metrics",
  calculate_cash_runway: "Cash runway",
  predict_customer_churn: "Churn prediction",
  search_documents: "Document search",
  compare_documents: "Document comparison",
  generate_business_report: "Monthly report",
};

function Answer({ msg, onCite }: { msg: Msg; onCite: (n: number) => void }) {
  const text = msg.text.replace(/\[(\d+)\]/g, (_m, n) => `[${n}](#cite-${n})`);
  return (
    <ReactMarkdown
      components={{
        a: ({ href, children }) => {
          const m = href?.match(/^#cite-(\d+)$/);
          if (m)
            return (
              <button className="cite" onClick={() => onCite(Number(m[1]))} aria-label={`Show source ${m[1]}`}>
                {m[1]}
              </button>
            );
          return (
            <a href={href} target="_blank" rel="noreferrer">
              {children}
            </a>
          );
        },
      }}
    >
      {text}
    </ReactMarkdown>
  );
}

function Trace({ result, flash }: { result: any; flash: number | null }) {
  const v = result.verification;
  return (
    <div className="stack" style={{ gap: 14 }}>
      <Panel title="How this answer was built" hint={`${result.mode === "offline" ? "Offline keyword router" : result.mode === "single" ? "Single agent (baseline)" : "Supervisor + specialised agents"}, engine ${result.engine}, prompts ${result.prompt_version}.`}>
        <ol className="steps">
          {result.trace.map((t: any, i: number) => {
            if (t.agent === "supervisor")
              return (
                <li key={i}>
                  <b>Supervisor</b> routed to {t.plan?.length ? t.plan.map((p: any) => p.agent).join(" and ") : "no agent"}
                  <div className="muted small">{t.reasoning}</div>
                </li>
              );
            if (t.agent === "verifier")
              return (
                <li key={i} className={t.ok ? "verify" : "fail"}>
                  <b>Verifier</b> {t.ok ? "checked every number and citation" : "flagged unsupported content"}
                </li>
              );
            if (t.agent === "synthesizer")
              return (
                <li key={i}>
                  <b>Synthesizer</b> wrote the final answer
                </li>
              );
            return (
              <li key={i} className={t.ok ? "" : "fail"}>
                <b style={{ textTransform: "capitalize" }}>{t.agent?.replace("_", " ")}</b> called {TOOL_LABEL[t.tool] ?? t.tool}{" "}
                <span className="muted">({t.latency_ms} ms)</span>
                {Object.keys(t.args || {}).length > 0 && (
                  <div>
                    <code>{JSON.stringify(t.args)}</code>
                  </div>
                )}
                {t.error && <div className="small" style={{ color: "var(--harissa)" }}>{t.error}</div>}
              </li>
            );
          })}
        </ol>
        <div className="row small" style={{ marginTop: 4 }}>
          {v.verified ? (
            <span className="chip ok">
              <CheckCircle2 size={12} /> Verified
            </span>
          ) : (
            <span className="chip high">
              <CircleAlert size={12} /> Unverified: {v.unsupported_numbers.join(", ") || `citations ${v.invalid_citations.join(", ")}`}
            </span>
          )}
          <span className="chip ghost">{v.numbers_checked} numbers checked</span>
          <span className="chip ghost">{result.latency_s}s</span>
          {result.usage.input_tokens > 0 && (
            <span className="chip ghost">
              {result.usage.input_tokens + result.usage.output_tokens} tokens, ${result.usage.cost_usd.toFixed(4)}
            </span>
          )}
        </div>
      </Panel>
      {result.sources.length > 0 && (
        <Panel title="Sources">
          <div className="stack" style={{ gap: 8 }}>
            {result.sources.map((s: any) => (
              <div key={s.index} id={`src-${s.index}`} className={`source ${flash === s.index ? "flash" : ""}`}>
                <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
                  <span className="cite" style={{ cursor: "default", marginTop: 2 }}>{s.index}</span>
                  <div style={{ flex: 1 }}>
                    <b>{s.title}</b> <span className="muted">p. {s.page}</span>
                  </div>
                  <a href={api.fileUrl(s.doc_id)} target="_blank" rel="noreferrer" className="small" aria-label={`Open ${s.title}`}>
                    <FileText size={14} />
                  </a>
                </div>
                <div className="muted small" style={{ marginTop: 4 }}>
                  {s.excerpt.slice(0, 260)}
                  {s.excerpt.length > 260 && "…"}
                </div>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}

export default function Copilot() {
  const [thread, setThread] = useState<Msg[]>(load);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"multi" | "single">("multi");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [flash, setFlash] = useState<number | null>(null);
  const { data: examples } = useApi<any[]>("/api/copilot/examples");
  const { data: health } = useApi<any>("/api/health");
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORE, JSON.stringify(thread.slice(-30)));
    } catch {
      /* storage unavailable */
    }
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [thread, busy]);

  const ask = async (q: string) => {
    if (!q.trim() || busy) return;
    setInput("");
    setThread((t) => [...t, { role: "user", text: q }]);
    setBusy(true);
    try {
      const result = await api.post("/api/copilot", { question: q, mode });
      setThread((t) => {
        setSelected(t.length);
        return [...t, { role: "ai", text: result.answer, result }];
      });
    } catch (e: any) {
      setThread((t) => [...t, { role: "ai", text: "", error: e.message }]);
    } finally {
      setBusy(false);
    }
  };

  const rate = async (i: number, rating: 1 | -1) => {
    const m = thread[i];
    const q = thread[i - 1]?.text ?? "";
    await api.post("/api/feedback", { trace_id: m.result?.trace_id ?? "", question: q, answer: m.text, rating }).catch(() => undefined);
    setThread((t) => t.map((x, j) => (j === i ? { ...x, rated: rating } : x)));
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    ask(input);
  };
  const lastAi = [...thread.keys()].reverse().find((i) => thread[i].result);
  const current = selected != null && thread[selected]?.result ? thread[selected] : lastAi != null ? thread[lastAi] : null;

  const cite = (msgIndex: number, n: number) => {
    setSelected(msgIndex);
    setFlash(n);
    setTimeout(() => document.getElementById(`src-${n}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 50);
    setTimeout(() => setFlash(null), 1300);
  };

  return (
    <div>
      <div className="page-head">
        <div>
          <h1>Ask about your business</h1>
          <p>
            The copilot reads the numbers through deterministic tools and the documents through hybrid search, then checks every figure and citation before
            answering.
          </p>
        </div>
        <div className="row no-print">
          <div className="seg" role="group" aria-label="Architecture">
            <button className={mode === "multi" ? "on" : ""} onClick={() => setMode("multi")} title="Supervisor + Analytics + Knowledge agents">
              Multi-agent
            </button>
            <button className={mode === "single" ? "on" : ""} onClick={() => setMode("single")} title="Single ReAct agent (ablation baseline)">
              Single agent
            </button>
          </div>
          {thread.length > 0 && (
            <button className="btn" onClick={() => (setThread([]), setSelected(null))}>
              <Trash2 size={14} /> Clear
            </button>
          )}
        </div>
      </div>
      {health && !health.llm.enabled && (
        <p className="small muted" style={{ marginTop: -10 }}>
          No LLM key is configured, so answers are composed offline from the same tools. Add <code className="code">LLM_API_KEY</code> to <code className="code">.env</code>{" "}
          for full agent reasoning.
        </p>
      )}

      <div className="chat">
        <div>
          <div className="thread">
            {thread.length === 0 && (
              <div className="panel">
                <h2>Try one of these</h2>
                <p className="hint">Questions mix numbers, churn predictions, internal documents and Tunisian regulation.</p>
                <div className="examples">
                  {examples?.map((e) => (
                    <button key={e.label} className="example" onClick={() => ask(e.question)}>
                      {e.question}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {thread.map((m, i) =>
              m.role === "user" ? (
                <div key={i} className="msg-user">
                  {m.text}
                </div>
              ) : m.error ? (
                <div key={i} className="error">
                  The copilot could not answer: {m.error}
                </div>
              ) : (
                <div key={i} className="msg-ai" onClick={() => setSelected(i)} style={{ outline: current === m ? "2px solid var(--sea-soft)" : undefined }}>
                  <Answer msg={m} onCite={(n) => cite(i, n)} />
                  <div className="msg-meta">
                    {m.result.agents.map((a: string) => (
                      <span key={a} className="chip">
                        {a.replace("_", " ")}
                      </span>
                    ))}
                    {m.result.verification.verified ? <span className="chip ok">Verified</span> : <span className="chip high">Check figures</span>}
                    <span className="spacer" />
                    <button className="btn" style={{ padding: "4px 8px" }} aria-label="Helpful" disabled={m.rated != null} onClick={() => rate(i, 1)}>
                      <ThumbsUp size={13} color={m.rated === 1 ? "#5E7D2A" : undefined} />
                    </button>
                    <button className="btn" style={{ padding: "4px 8px" }} aria-label="Not helpful" disabled={m.rated != null} onClick={() => rate(i, -1)}>
                      <ThumbsDown size={13} color={m.rated === -1 ? "#E4002B" : undefined} />
                    </button>
                  </div>
                </div>
              ),
            )}
            {busy && (
              <div className="msg-ai typing" aria-live="polite">
                <span />
                <span />
                <span /> <span className="muted small" style={{ width: "auto", height: "auto", background: "none", animation: "none" }}>Agents are working…</span>
              </div>
            )}
            <div ref={end} />
          </div>
          <div className="composer no-print">
            <form onSubmit={onSubmit}>
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    ask(input);
                  }
                }}
                placeholder="Ask in French or English, e.g. « Pourquoi notre trésorerie baisse alors que le MRR augmente ? »"
                aria-label="Question"
              />
              <button className="btn primary" disabled={busy || !input.trim()} type="submit">
                <Send size={15} /> Ask
              </button>
            </form>
          </div>
        </div>
        <div style={{ position: "sticky", top: 20 }}>
          {current?.result ? (
            <Trace result={current.result} flash={flash} />
          ) : (
            <Panel title="How answers are built">
              <ol className="steps">
                <li>The supervisor decides which agents are needed.</li>
                <li>The analytics agent gets numbers from the database tools.</li>
                <li>The knowledge agent searches regulation and internal documents.</li>
                <li className="verify">The verifier checks every number and citation.</li>
              </ol>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
