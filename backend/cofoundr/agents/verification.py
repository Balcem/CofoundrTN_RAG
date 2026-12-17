"""Answer verification (proposal §11 step 8).

(a) every numbered citation [n] must refer to an existing source;
(b) every significant number in the answer must match a number found in a tool
    output, a retrieved passage or the question (tolerance for rounding).
"""
from __future__ import annotations

import json
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:[   ,]\d{3})+(?:[.,]\d+)?(?![\w])|(?<![\w.])[-+]?\d+(?:[.,]\d+)?(?![\w])")


def parse_number(token: str) -> float | None:
    t = token.replace(" ", " ").replace(" ", " ").strip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:[ ,]\d{3})+(?:[.,]\d+)?", t):
        # thousands separators: "452 279", "452,279.5", "452 279,5"
        head, _, dec = re.match(r"([-+]?\d{1,3}(?:[ ,]\d{3})+)(?:[.,](\d+))?$", t).group(1, 1, 2)
        head = re.sub(r"[ ,]", "", head)
        return float(f"{head}.{dec}") if dec else float(head)
    try:
        return float(t.replace(",", "."))
    except ValueError:
        return None


def _numbers_in(obj) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_numbers_in(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_numbers_in(v))
    elif isinstance(obj, str):
        out.extend(n for n in (parse_number(m) for m in NUM.findall(obj)) if n is not None)
    return out


def _is_trivial(x: float, token: str) -> bool:
    if re.fullmatch(r"20\d\d", token.strip()):        # years
        return True
    if abs(x) <= 12 and float(x).is_integer():         # small counts, list markers, months
        return True
    return False


def verify_answer(answer: str, tool_results: list[dict], sources: list[dict], question: str = "") -> dict:
    known = _numbers_in(tool_results) + _numbers_in([s.get("text", "") for s in sources]) + _numbers_in(question)
    # also accept derived values commonly written by humans: x12 (ARR), percentages *100
    known += [k * 100 for k in known if abs(k) < 1] + [k / 1000 for k in known if abs(k) >= 1000]
    unsupported, checked = [], 0
    body = re.sub(r"\[\d+\]", " ", answer)
    for token in NUM.findall(body):
        x = parse_number(token)
        if x is None or _is_trivial(x, token):
            continue
        checked += 1
        ok = any(abs(x - k) <= max(0.6, 0.006 * abs(k)) for k in known)
        if not ok:
            unsupported.append(token.strip())
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    bad_citations = sorted({n for n in cited if n < 1 or n > len(sources)})
    numerical_accuracy = 1.0 if checked == 0 else round((checked - len(unsupported)) / checked, 3)
    citation_accuracy = 1.0 if not cited else round(sum(1 for n in cited if 1 <= n <= len(sources)) / len(cited), 3)
    return {"verified": not unsupported and not bad_citations, "numbers_checked": checked, "unsupported_numbers": unsupported[:10],
            "numerical_accuracy": numerical_accuracy, "citations": len(cited), "invalid_citations": bad_citations,
            "citation_accuracy": citation_accuracy}


def compact(result: dict, limit: int = 6000, text_chars: int | None = None, max_results: int | None = None) -> str:
    """JSON view of a tool result small enough for the LLM context."""
    r = dict(result)
    if "results" in r:  # search results: keep only what the LLM needs, with short passages
        r.pop("filters", None)
        r.pop("n_indexed_chunks", None)
        r.pop("mode", None)
        keep = r["results"][:max_results] if max_results else r["results"]
        r["results"] = [{k: (v[:text_chars] + "…" if k == "text" and text_chars and isinstance(v, str) and len(v) > text_chars else v)
                         for k, v in x.items() if k in ("citation", "doc_id", "collection", "text")} for x in keep]
    if "customers" in r:
        r["customers"] = r["customers"][:15]
    if "changes" in r and isinstance(r["changes"], list):
        r["changes"] = r["changes"][:12]
    s = json.dumps(r, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "...(truncated)"
