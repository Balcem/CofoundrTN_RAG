"""Agentic evaluation and single- vs multi-agent ablation (proposal §15.4).

For each scenario: expected agents, expected tools and (optionally) an expected
final value computed by the deterministic tool. Metrics:
routing accuracy, tool selection accuracy, incorrect tool invocation rate,
task completion rate, final value correctness, numerical accuracy,
latency and cost.

Usage:
  python -m cofoundr.eval.agent_eval                 # multi vs single (LLM) or offline router (no LLM)
  python -m cofoundr.eval.agent_eval --modes multi   # one architecture only
  python -m cofoundr.eval.agent_eval --subset 0.3 --gate
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from cofoundr.agents.service import run_copilot
from cofoundr.agents.verification import NUM, parse_number
from cofoundr.config import get_settings
from cofoundr.tools.registry import run_tool

DATASET = Path(__file__).with_name("datasets") / "agent_scenarios.json"


def _field(obj: dict, path: str):
    for part in path.split("."):
        obj = obj[part]
    return obj


def value_found(answer: str, expected: float) -> bool:
    nums = [parse_number(t) for t in NUM.findall(answer)]
    tol = max(0.6, abs(expected) * 0.006)
    return any(n is not None and abs(n - expected) <= tol for n in nums)


def evaluate_mode(scenarios: list[dict], mode: str, offline: bool) -> dict:
    rows = []
    for sc in scenarios:
        try:
            r = run_copilot(sc["question"], mode=mode, offline=offline)
        except Exception as exc:  # noqa: BLE001
            rows.append({"id": sc["id"], "error": str(exc), "routing_ok": False, "tools_ok": False, "completed": False, "calls": 0,
                         "bad_calls": 0, "latency_s": 0, "cost_usd": 0, "value_ok": None, "numerical_accuracy": 0})
            continue
        agents = set(r["agents"]) - {"single_agent"}
        called = [t for t in r["trace"] if t.get("tool")]
        names = {t["tool"] for t in called}
        expected_tools = set(sc["expected_tools"])
        bad = sum(1 for t in called if not t["ok"] or t["tool"] not in expected_tools)
        value_ok = None
        if sc.get("expected_value"):
            ev = sc["expected_value"]
            expected = float(_field(run_tool(ev["tool"], **ev["args"]), ev["field"]))
            value_ok = value_found(r["answer"], expected)
        rows.append({
            "id": sc["id"], "question": sc["question"], "agents": sorted(agents), "tools": sorted(names),
            "routing_ok": (agents == set(sc["expected_agents"])) if mode != "single" else None,
            "tools_ok": expected_tools.issubset(names), "calls": len(called), "bad_calls": bad,
            "completed": bool(r["answer"].strip()) and all(t["ok"] for t in called) and r["verification"]["verified"],
            "value_ok": value_ok, "numerical_accuracy": r["verification"]["numerical_accuracy"],
            "latency_s": r["latency_s"], "cost_usd": r["usage"]["cost_usd"], "tokens": r["usage"]["input_tokens"] + r["usage"]["output_tokens"],
        })
    n = len(rows)
    routing = [x["routing_ok"] for x in rows if x["routing_ok"] is not None]
    values = [x["value_ok"] for x in rows if x["value_ok"] is not None]
    lat = [x["latency_s"] for x in rows]
    return {
        "n": n,
        "routing_accuracy": round(sum(routing) / len(routing), 3) if routing else None,
        "tool_selection_accuracy": round(sum(x["tools_ok"] for x in rows) / n, 3),
        "incorrect_tool_invocation_rate": round(sum(x["bad_calls"] for x in rows) / max(sum(x["calls"] for x in rows), 1), 3),
        "task_completion_rate": round(sum(x["completed"] for x in rows) / n, 3),
        "final_value_accuracy": round(sum(values) / len(values), 3) if values else None,
        "numerical_accuracy": round(statistics.mean(x["numerical_accuracy"] for x in rows), 3),
        "median_latency_s": round(statistics.median(lat), 2), "p95_latency_s": round(sorted(lat)[int(0.95 * (n - 1))], 2),
        "avg_cost_usd": round(statistics.mean(x["cost_usd"] for x in rows), 6),
        "avg_tokens": round(statistics.mean(x.get("tokens", 0) for x in rows), 1),
        "per_scenario": rows,
    }


def run(modes: list[str] | None = None, subset: float = 1.0) -> dict:
    s = get_settings()
    scenarios = json.loads(DATASET.read_text(encoding="utf-8"))
    if subset < 1.0:
        scenarios = scenarios[:: max(1, int(round(1 / subset)))]
    offline = not s.llm_enabled
    modes = ["offline"] if offline else (modes or ["multi", "single"])
    results = {"engine": "offline keyword router" if offline else s.llm_model, "prompt_version": s.prompt_version,
               "n_scenarios": len(scenarios), "architectures": {}}
    for mode in modes:
        results["architectures"][mode] = evaluate_mode(scenarios, "multi" if mode == "offline" else mode, offline)
    if subset == 1.0:
        (s.results_dir / "agent_eval.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        from cofoundr.monitoring.tracking import mlflow_setup

        mlflow = mlflow_setup("agent-evaluation")
        for mode, res in results["architectures"].items():
            with mlflow.start_run(run_name=f"agents-{mode}"):
                mlflow.log_params({"architecture": mode, "engine": results["engine"], "prompt_version": s.prompt_version, "n": res["n"]})
                mlflow.log_metrics({k: float(v) for k, v in res.items() if isinstance(v, (int, float)) and v is not None})
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="*", default=None, choices=["multi", "single"])
    p.add_argument("--subset", type=float, default=1.0)
    p.add_argument("--gate", action="store_true")
    a = p.parse_args()
    res = run(a.modes, a.subset)
    print(f"Engine: {res['engine']} | scenarios: {res['n_scenarios']}")
    keys = ["routing_accuracy", "tool_selection_accuracy", "incorrect_tool_invocation_rate", "task_completion_rate", "final_value_accuracy",
            "numerical_accuracy", "median_latency_s", "avg_cost_usd"]
    for mode, r in res["architectures"].items():
        print(f"\n[{mode}]")
        for k in keys:
            print(f"  {k:<32} {r[k]}")
    if a.gate:
        thr = get_settings().get("evaluation", "ci_gate", "min_routing_accuracy")
        first = next(iter(res["architectures"].values()))
        val = first["routing_accuracy"] or first["tool_selection_accuracy"]
        if val < thr:
            print(f"CI GATE FAILED: routing accuracy {val} < {thr}")
            sys.exit(1)
        print(f"CI gate passed: routing accuracy {val} >= {thr}")


if __name__ == "__main__":
    main()
