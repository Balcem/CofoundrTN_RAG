const BASE = (import.meta as any).env?.VITE_API_URL ?? "";

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* keep status text */
    }
    throw new Error(detail);
  }
  return r.json() as Promise<T>;
}

export const api = {
  get: <T = any>(path: string) => fetch(BASE + path).then((r) => handle<T>(r)),
  post: <T = any>(path: string, body?: unknown) =>
    fetch(BASE + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined }).then((r) =>
      handle<T>(r),
    ),
  upload: <T = any>(path: string, form: FormData) => fetch(BASE + path, { method: "POST", body: form }).then((r) => handle<T>(r)),
  fileUrl: (docId: string) => `${BASE}/api/documents/${encodeURIComponent(docId)}/file`,
};

export const tnd = (v: number | null | undefined, digits = 0) =>
  v == null ? "—" : new Intl.NumberFormat("fr-TN", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(v);
export const pct = (v: number | null | undefined, digits = 1) => (v == null ? "—" : `${v.toFixed(digits)}%`);
export const k = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(0)}k` : `${v.toFixed(0)}`);
