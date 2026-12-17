import { FormEvent, useState } from "react";
import { FileText, Search, Upload } from "lucide-react";
import { api } from "../api";
import { useApi } from "../hooks";
import { ErrorBox, Loading, Panel } from "../components/ui";

const TYPE_LABEL: Record<string, string> = {
  law: "Law", decree: "Decree", circular: "Circular", report: "Report", guide: "Guide", policy: "Policy", contract: "Contract",
  pricing: "Pricing", business_plan: "Business plan", memo: "Memo", financial_report: "Financial report", playbook: "Playbook", other: "Other",
};

function highlight(text: string, q: string) {
  const words = q.toLowerCase().split(/\W+/).filter((w) => w.length > 3);
  if (!words.length) return text;
  const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return text.split(re).map((part, i) => (re.test(part) ? <mark key={i} style={{ background: "#dbe8fb", padding: 0 }}>{part}</mark> : part));
}

function SearchTab() {
  const [q, setQ] = useState("");
  const [collection, setCollection] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const run = (e?: FormEvent) => {
    e?.preventDefault();
    if (!q.trim()) return;
    setErr(null);
    api.get(`/api/documents/search?q=${encodeURIComponent(q)}&collection=${collection}&mode=${mode}`).then(setRes).catch((x) => setErr(x.message));
  };
  return (
    <Panel title="Search the knowledge base" hint="Hybrid retrieval: semantic vectors in Qdrant fused with BM25 keywords (reciprocal rank fusion), then optional cross-encoder reranking.">
      <form className="row" onSubmit={run}>
        <input className="input" style={{ flex: 1, minWidth: 240 }} value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. durée de validité du label startup, payment terms, prix du plan Growth" aria-label="Search query" />
        <select className="select" value={collection} onChange={(e) => setCollection(e.target.value)} aria-label="Collection">
          <option value="">All documents</option>
          <option value="regulatory">Tunisian regulation</option>
          <option value="internal">Internal documents</option>
        </select>
        <select className="select" value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Retrieval mode">
          <option value="hybrid_rerank">Hybrid + rerank</option>
          <option value="hybrid">Hybrid</option>
          <option value="dense">Dense only</option>
          <option value="bm25">Keywords only</option>
        </select>
        <button className="btn primary" type="submit">
          <Search size={15} /> Search
        </button>
      </form>
      {err && <div className="error" style={{ marginTop: 12 }}>{err}</div>}
      {res && (
        <div className="stack" style={{ gap: 10, marginTop: 16 }}>
          {res.results.length === 0 && <div className="empty">No passage matches this query. Try other words or remove the collection filter.</div>}
          {res.results.map((r: any, i: number) => (
            <div key={r.chunk_id} className="source">
              <div className="row small" style={{ gap: 8 }}>
                <span className="cite" style={{ cursor: "default" }}>{i + 1}</span>
                <b>{r.title}</b>
                <span className="muted">page {r.page}</span>
                <span className={`chip ${r.collection === "regulatory" ? "" : "ghost"}`}>{r.collection === "regulatory" ? "Regulation" : "Internal"}</span>
                <span className="chip ghost">{r.language.toUpperCase()}</span>
                <span className="spacer" />
                <span className="muted num">score {r.score}</span>
                <a href={api.fileUrl(r.doc_id)} target="_blank" rel="noreferrer">
                  <FileText size={13} /> Open
                </a>
              </div>
              <div style={{ marginTop: 6, whiteSpace: "pre-wrap", fontSize: "var(--t-s)" }}>{highlight(r.text, res.query)}</div>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}

function LibraryTab({ docs }: { docs: any[] }) {
  const reg = docs.filter((d) => d.collection === "regulatory");
  const internal = docs.filter((d) => d.collection !== "regulatory");
  const table = (rows: any[]) => (
    <table className="table">
      <thead>
        <tr>
          <th>Document</th>
          <th>Type</th>
          <th>Language</th>
          <th>Version</th>
          <th>Status</th>
          <th className="r">Chunks</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {rows.map((d) => (
          <tr key={d.doc_id}>
            <td>
              <b>{d.title}</b>
              <div className="muted small">{d.official_ref || d.doc_id}</div>
            </td>
            <td>{TYPE_LABEL[d.doc_type] ?? d.doc_type}</td>
            <td>{d.language?.toUpperCase()}</td>
            <td>{d.version}</td>
            <td>
              <span className={`chip ${d.status === "superseded" ? "medium" : "ghost"}`}>{d.status?.replace("_", " ")}</span>
            </td>
            <td className="r">{d.chunks}</td>
            <td>
              <a href={api.fileUrl(d.doc_id)} target="_blank" rel="noreferrer">
                Open
              </a>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
  return (
    <div className="stack">
      <Panel title="Tunisian regulation" hint="Official texts listed in the manifest (Startup Act, decrees, BCT circulars, investment and data-protection laws).">
        {reg.length ? (
          table(reg)
        ) : (
          <div className="empty">
            <h3>No regulatory text indexed yet</h3>
            <p className="small">
              Download the official PDFs with <code className="code">python manage.py download-docs</code>, then run <code className="code">python manage.py ingest</code>.
            </p>
          </div>
        )}
      </Panel>
      <Panel title="Internal documents" hint="NexaFlow policies, contracts, pricing grids, plans and reports, plus your uploads.">
        {table(internal)}
      </Panel>
    </div>
  );
}

function CompareTab({ docs }: { docs: any[] }) {
  const [a, setA] = useState("nf_pricing_grid_2025");
  const [b, setB] = useState("nf_pricing_grid_2026");
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const run = () => {
    setErr(null);
    api.get(`/api/documents/compare?a=${a}&b=${b}`).then(setRes).catch((x) => setErr(x.message));
  };
  const opts = docs.map((d) => (
    <option key={d.doc_id} value={d.doc_id}>
      {d.title} (v{d.version})
    </option>
  ));
  return (
    <Panel title="Compare two documents" hint="Sentence-level differences between two texts or two versions of the same text, with changed figures highlighted.">
      <div className="row">
        <select className="select" value={a} onChange={(e) => setA(e.target.value)} aria-label="Older document">{opts}</select>
        <span className="muted">compared with</span>
        <select className="select" value={b} onChange={(e) => setB(e.target.value)} aria-label="Newer document">{opts}</select>
        <button className="btn primary" onClick={run}>Compare</button>
      </div>
      {err && <div className="error" style={{ marginTop: 12 }}>{err}</div>}
      {res && (
        <div style={{ marginTop: 16 }}>
          <p className="small muted">
            {res.n_changes} changes, similarity {(res.similarity * 100).toFixed(0)}%.
          </p>
          <div className="stack" style={{ gap: 10 }}>
            {res.changes.map((c: any, i: number) => (
              <div key={i} className="small" style={{ lineHeight: 1.7 }}>
                {c.before && <span className="diff-del">{c.before}</span>} {c.after && <span className="diff-add">{c.after}</span>}
              </div>
            ))}
          </div>
        </div>
      )}
    </Panel>
  );
}

function UploadTab({ onDone }: { onDone: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [collection, setCollection] = useState("internal");
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const f = new FormData();
    f.append("file", file);
    f.append("title", title);
    f.append("collection", collection);
    setBusy(true);
    setMsg(null);
    try {
      const r = await api.upload("/api/documents/upload", f);
      setMsg(`Indexed "${title || file.name}". The knowledge base now holds ${r.chunks} passages from ${r.documents} documents.`);
      onDone();
    } catch (x: any) {
      setMsg(`Upload failed: ${x.message}`);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel title="Add a document" hint="PDF, TXT, MD or DOCX. The file is parsed, classified, chunked, embedded and searchable right away.">
      <form className="stack" style={{ maxWidth: 520 }} onSubmit={submit}>
        <input className="input" type="file" accept=".pdf,.txt,.md,.docx" onChange={(e) => setFile(e.target.files?.[0] ?? null)} aria-label="File" />
        <input className="input" placeholder="Title (optional)" value={title} onChange={(e) => setTitle(e.target.value)} aria-label="Title" />
        <select className="select" value={collection} onChange={(e) => setCollection(e.target.value)} aria-label="Collection">
          <option value="internal">Internal document</option>
          <option value="regulatory">Regulatory text</option>
        </select>
        <div>
          <button className="btn primary" disabled={!file || busy} type="submit">
            <Upload size={15} /> {busy ? "Indexing…" : "Upload and index"}
          </button>
        </div>
        {msg && <div className="small">{msg}</div>}
      </form>
    </Panel>
  );
}

export default function Knowledge() {
  const [tab, setTab] = useState("search");
  const { data: docs, error, reload } = useApi<any[]>("/api/documents");
  if (error) return <ErrorBox error={error} />;
  if (!docs) return <Loading />;
  const n = (c: string) => docs.filter((d) => d.collection === c).length;
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Knowledge base</h1>
          <p>
            {n("regulatory")} regulatory texts and {n("internal")} internal documents, searchable in French, English and Arabic.
          </p>
        </div>
        <div className="seg" role="tablist">
          {[
            ["search", "Search"],
            ["library", "Library"],
            ["compare", "Compare"],
            ["upload", "Add document"],
          ].map(([v, l]) => (
            <button key={v} role="tab" aria-selected={tab === v} className={tab === v ? "on" : ""} onClick={() => setTab(v)}>
              {l}
            </button>
          ))}
        </div>
      </div>
      {tab === "search" && <SearchTab />}
      {tab === "library" && <LibraryTab docs={docs} />}
      {tab === "compare" && <CompareTab docs={docs} />}
      {tab === "upload" && <UploadTab onDone={reload} />}
    </div>
  );
}
