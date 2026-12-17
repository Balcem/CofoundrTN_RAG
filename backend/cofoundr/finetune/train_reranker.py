"""FT-2: fine-tuning of the cross-encoder reranker (proposal §13, Should tier).

Training data: (query, positive) labelled 1 and (query, hard negative) labelled 0,
from cofoundr.finetune.generate_pairs. Evaluation: hybrid + rerank Recall@K / MRR on
the held-out manual questions, base reranker vs fine-tuned reranker.

Requires: pip install sentence-transformers ; RERANKER_MODEL (e.g. BAAI/bge-reranker-v2-m3).
Usage:  python -m cofoundr.finetune.train_reranker [--epochs 1] [--promote]
"""
from __future__ import annotations

import argparse
import json
import time

from cofoundr.config import get_settings
from cofoundr.eval.retrieval_eval import evaluate, load_questions
from cofoundr.finetune.generate_pairs import out_dir
from cofoundr.finetune.train_embeddings import _read
from cofoundr.monitoring.tracking import mlflow_setup


def _eval_with(reranker) -> dict:
    from cofoundr.rag.retriever import HybridRetriever

    r = HybridRetriever(reranker=reranker)
    qs, _ = load_questions(r)
    res = evaluate(qs, "hybrid_rerank", get_settings().get("evaluation", "k_values"), r)
    res.pop("per_question", None)
    return res


def train(epochs: int = 1, promote: bool = False) -> dict:
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    s = get_settings()
    base = s.reranker_model or "BAAI/bge-reranker-v2-m3"
    rows = _read(out_dir() / "pairs_train.jsonl")
    if not rows:
        raise SystemExit("No training pairs. Run: python -m cofoundr.finetune.generate_pairs")
    examples = []
    for r in rows:
        examples.append(InputExample(texts=[r["query"], r["positive"]], label=1.0))
        examples += [InputExample(texts=[r["query"], n], label=0.0) for n in r["negatives"][:2]]
    model = CrossEncoder(base, num_labels=1, max_length=512)
    base_res = _eval_with(model)
    target = s.models_dir / "reranker" / f"ft-{time.strftime('%Y%m%d-%H%M%S')}"
    mlflow = mlflow_setup("finetune-reranker")
    with mlflow.start_run(run_name="ft-reranker") as run:
        mlflow.log_params({"base_model": base, "epochs": epochs, "examples": len(examples)})
        model.fit(train_dataloader=DataLoader(examples, shuffle=True, batch_size=s.get("finetune", "batch_size")), epochs=epochs,
                  warmup_steps=int(0.1 * len(examples) / s.get("finetune", "batch_size")), show_progress_bar=True)
        model.save(str(target))
        ft_res = _eval_with(CrossEncoder(str(target)))
        for label, res in (("base", base_res), ("finetuned", ft_res)):
            mlflow.log_metric(f"{label}.recall_at_5", res["recall@5"])
            mlflow.log_metric(f"{label}.mrr", res["mrr"])
        gain = ft_res["mrr"] - base_res["mrr"]
        summary = {"base_model": base, "finetuned_path": str(target), "run_id": run.info.run_id, "base": base_res, "finetuned": ft_res,
                   "mrr_gain": round(gain, 4), "promoted": False}
    if promote and gain > 0:
        (s.models_dir / "reranker" / "champion.txt").write_text(str(target))
        summary["promoted"] = True
    (s.results_dir / "finetune_reranker.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--promote", action="store_true")
    a = p.parse_args()
    print(json.dumps(train(a.epochs, a.promote), indent=2))


if __name__ == "__main__":
    main()
