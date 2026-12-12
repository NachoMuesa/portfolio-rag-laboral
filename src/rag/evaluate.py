"""Measure retrieval on the test questions and save the results the evaluation page shows.

Usage: `python -m rag.evaluate retrieval` (with `PYTHONPATH=src`).
Writes `eval/resultados_recuperacion.json`: one row per configuration and, for the chosen one,
every question with what was retrieved, so the page can show the failures too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.corpus import ROOT
from rag.retrieval import Retriever, load_articles, load_retriever, mrr, recall_at_k

EVAL = ROOT / "eval"
CONFIGS = [
    ("BM25", "bm25", False),
    ("BM25 + stemming", "bm25", True),
    ("Embeddings (jina-v2-base-es)", "dense", False),
    ("Híbrido (RRF)", "hybrid", False),
    ("Híbrido (RRF) + stemming", "hybrid", True),
]
KS = (1, 3, 5)


def load_questions(path: Path = EVAL / "preguntas.jsonl") -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score(retriever: Retriever, questions: list[dict], mode: str, depth: int = 10) -> dict:
    answerable = [q for q in questions if q["articulos_esperados"]]
    ranked = [[d for d, _ in retriever.ranking(q["pregunta"], mode, depth)] for q in answerable]
    expected = [q["articulos_esperados"] for q in answerable]
    metrics = {f"recall@{k}": round(recall_at_k(ranked, expected, k), 4) for k in KS}
    metrics["mrr"] = round(mrr(ranked, expected), 4)
    details = [
        {"id": q["id"], "pregunta": q["pregunta"], "tema": q.get("tema"), "tipo": q.get("tipo"),
         "esperados": q["articulos_esperados"], "recuperados": r[:5],
         "posicion": next((i for i, d in enumerate(r, start=1) if d in q["articulos_esperados"]), None)}
        for q, r in zip(answerable, ranked)
    ]
    return {"metricas": metrics, "detalle": details}


def evaluate_retrieval(questions: list[dict], dense: Retriever, plain: Retriever, stemmed: Retriever) -> dict:
    rows = []
    for name, mode, stem in CONFIGS:
        retriever = stemmed if stem else (dense if mode != "bm25" else plain)
        if stem and mode != "bm25":
            retriever = Retriever(dense.articles, embedder=dense.embedder, vectors=dense._vectors, stem=True)
        result = score(retriever, questions, mode)
        rows.append({"configuracion": name, "modo": mode, "stemming": stem, **result})
    best = max(rows, key=lambda r: (r["metricas"]["recall@5"], r["metricas"]["mrr"]))
    return {
        "preguntas": len(questions),
        "respondibles": sum(bool(q["articulos_esperados"]) for q in questions),
        "configuraciones": [{k: v for k, v in r.items() if k != "detalle"} for r in rows],
        "elegida": best["configuracion"],
        "detalle": best["detalle"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("etapa", choices=["retrieval"])
    args = parser.parse_args()
    questions = load_questions()
    if args.etapa == "retrieval":
        dense = load_retriever(with_embeddings=True)
        articles = load_articles()
        result = evaluate_retrieval(questions, dense, Retriever(articles), Retriever(articles, stem=True))
        out = EVAL / "resultados_recuperacion.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        for row in result["configuraciones"]:
            m = row["metricas"]
            print(f"{row['configuracion']:32s} R@1 {m['recall@1']:.2f}  R@3 {m['recall@3']:.2f}  "
                  f"R@5 {m['recall@5']:.2f}  MRR {m['mrr']:.2f}")
        print("Elegida:", result["elegida"])


if __name__ == "__main__":
    main()
