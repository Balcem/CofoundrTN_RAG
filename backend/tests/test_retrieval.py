from cofoundr.eval.retrieval_eval import load_questions, run
from cofoundr.rag.retriever import HybridRetriever, get_retriever


def test_rrf_fusion_order():
    fused = HybridRetriever.rrf([[("a", 1), ("b", 0.5)], [("b", 3), ("c", 1)]])
    assert fused[0][0] == "b"


def test_filters_and_modes():
    r = get_retriever()
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        res = r.search("cancellation refund", 3, mode, {"language": "en"})
        assert res and all(x["language"] == "en" for x in res)


def test_every_answer_span_is_indexed():
    from cofoundr.eval.retrieval_eval import is_relevant

    r = get_retriever()
    qs, _ = load_questions(r)
    assert len(qs) >= 30
    assert all(any(is_relevant(c, q) for c in r.chunks) for q in qs)


def test_retrieval_quality_gate():
    res = run(subset=1.0, log_mlflow=False)
    assert res["modes"]["hybrid"]["all"]["recall@5"] >= 0.6
