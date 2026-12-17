"""FT-1: contrastive fine-tuning of the embedding model (proposal §13).

Base model (EMBEDDING_MODEL, e.g. BAAI/bge-m3 or intfloat/multilingual-e5-small) is
fine-tuned with MultipleNegativesRankingLoss on (query, positive, hard negative)
triplets. Evaluation on the held-out MANUAL questions (never used for training):
dense-retrieval Recall@K / MRR / nDCG@10 for base vs fine-tuned, plus a regression
check on the internal collection. Promotion only if the fine-tuned model is better.

Requires: pip install sentence-transformers (and a GPU for bge-m3; CPU is fine for e5-small).
Usage:  python -m cofoundr.finetune.train_embeddings [--epochs 2] [--promote]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cofoundr.config import get_settings
from cofoundr.eval.retrieval_eval import evaluate, load_questions
from cofoundr.finetune.generate_pairs import out_dir
from cofoundr.monitoring.tracking import mlflow_setup


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def compare(base_name: str, ft_path: str) -> dict:
    from cofoundr.rag.embeddings import SentenceTransformerEmbedder
    from cofoundr.rag.retriever import HybridRetriever

    ks = get_settings().get("evaluation", "k_values")
    out = {}
    for label, name in (("base", base_name), ("finetuned", ft_path)):
        r = HybridRetriever(embedder=SentenceTransformerEmbedder(name))
        qs, _ = load_questions(r)
        out[label] = {"all": evaluate(qs, "dense", ks, r)}
        for coll in ("regulatory", "internal"):
            sub = [q for q in qs if q["collection"] == coll]
            if sub:
                out[label][coll] = evaluate(sub, "dense", ks, r)
        for v in out[label].values():
            v.pop("per_question", None)
    return out


def train(epochs: int | None = None, promote: bool = False) -> dict:
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    s = get_settings()
    cfg = s.get("finetune")
    train_rows = _read(out_dir() / "pairs_train.jsonl")
    if not train_rows:
        raise SystemExit("No training pairs. Run: python -m cofoundr.finetune.generate_pairs")
    base = s.embedding_model
    model = SentenceTransformer(base)
    qp, dp = ("query: ", "passage: ") if "e5" in base.lower() else ("", "")
    examples = [InputExample(texts=[qp + r["query"], dp + r["positive"], dp + r["negatives"][0]]) for r in train_rows]
    loader = DataLoader(examples, shuffle=True, batch_size=cfg["batch_size"])
    loss = losses.MultipleNegativesRankingLoss(model)
    epochs = epochs or cfg["epochs"]
    warmup = int(len(loader) * epochs * cfg["warmup_ratio"])
    target = s.models_dir / "embeddings" / f"ft-{time.strftime('%Y%m%d-%H%M%S')}"
    mlflow = mlflow_setup("finetune-embeddings")
    with mlflow.start_run(run_name=f"ft-{Path(base).name}") as run:
        mlflow.log_params({"base_model": base, "epochs": epochs, "batch_size": cfg["batch_size"], "lr": cfg["learning_rate"],
                           "train_pairs": len(train_rows), "loss": "MultipleNegativesRankingLoss"})
        t0 = time.time()
        model.fit(train_objectives=[(loader, loss)], epochs=epochs, warmup_steps=warmup, optimizer_params={"lr": cfg["learning_rate"]},
                  show_progress_bar=True)
        model.save(str(target))
        mlflow.log_metric("train_time_s", time.time() - t0)
        cmp = compare(base, str(target))
        for label, res in cmp.items():
            for key in ("recall@5", "mrr", "ndcg@10"):
                mlflow.log_metric(f"{label}.{key.replace('@', '_at_')}", res["all"][key])
        b, f = cmp["base"], cmp["finetuned"]
        main_gain = f["all"]["recall@5"] - b["all"]["recall@5"]
        regression = ("internal" in b) and (b["internal"]["recall@5"] - f["internal"]["recall@5"] > cfg["regression_tolerance"])
        decision = main_gain > 0 and not regression
        mlflow.log_params({"promotion_decision": decision})
        try:
            mlflow.sentence_transformers.log_model(model, name="model", registered_model_name="cofoundr-embeddings")
        except Exception:  # noqa: BLE001
            mlflow.log_artifacts(str(target), artifact_path="model_files")
        summary = {"base_model": base, "finetuned_path": str(target), "run_id": run.info.run_id, "train_pairs": len(train_rows),
                   "epochs": epochs, "comparison": cmp, "recall@5_gain": round(main_gain, 4), "regression_on_internal": regression,
                   "promoted": False}
    if decision and promote:
        (s.models_dir / "embeddings" / "champion.txt").write_text(str(target))
        from cofoundr.rag.index import ingest_all

        ingest_all(str(target))  # re-index the corpus with the promoted model
        summary["promoted"] = True
    (s.results_dir / "finetune_embeddings.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--promote", action="store_true", help="promote and re-index if the fine-tuned model wins")
    a = p.parse_args()
    r = train(a.epochs, a.promote)
    print(json.dumps({k: v for k, v in r.items() if k != "comparison"}, indent=2))
    for label, res in r["comparison"].items():
        print(f"  {label:<10} R@5={res['all']['recall@5']:.3f}  MRR={res['all']['mrr']:.3f}  nDCG@10={res['all']['ndcg@10']:.3f}")


if __name__ == "__main__":
    main()
