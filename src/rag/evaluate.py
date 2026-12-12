"""Measure the assistant on the test questions and save what the evaluation page shows.

Usage: `python -m rag.evaluate` (with `PYTHONPATH=src`). Writes `eval/resultados.json` with:
- retrieval metrics for every configuration tried (the demo: articles indexed with the full model, questions with the quantized one);
- the extractive answer: whether the highlighted sentence is the one that answers;
- the "not found" threshold and how it splits answerable from out-of-scope questions;
- every question with its outcome, failures included.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.corpus import ROOT
from rag.extract import answer, best_sentence, overlap, split_sentences
from rag.retrieval import Retriever, load_articles, load_retriever, mrr, recall_at_k

EVAL = ROOT / "eval"
KS = (1, 3, 5)
SENTENCE_HIT = 0.5  # the highlighted sentence counts as right when it holds at least half of the quote's words
DEMO = "Artículos con el modelo completo, pregunta con el cuantizado (demo)"


def load_questions(path: Path = EVAL / "preguntas.jsonl") -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def retrieval_metrics(retriever: Retriever, questions: list[dict], mode: str, depth: int = 10) -> dict:
    answerable = [q for q in questions if q["articulos_esperados"]]
    ranked = [[d for d, _ in retriever.ranking(q["pregunta"], mode, depth)] for q in answerable]
    expected = [q["articulos_esperados"] for q in answerable]
    metrics = {f"recall@{k}": round(recall_at_k(ranked, expected, k), 4) for k in KS}
    metrics["mrr"] = round(mrr(ranked, expected), 4)
    return metrics


def choose_threshold(answerable: list[float], out_of_scope: list[float]) -> float:
    """Threshold on the top article's score that best separates both groups (balanced accuracy)."""
    candidates = sorted(set(answerable + out_of_scope))
    def balanced(t: float) -> float:
        return (sum(s >= t for s in answerable) / len(answerable) + sum(s < t for s in out_of_scope) / len(out_of_scope)) / 2
    best = max(candidates, key=lambda t: (balanced(t), -t))
    return round(best, 4)


def evaluate_answers(retriever: Retriever, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        result = answer(q["pregunta"], retriever, k=3, threshold=0.0)
        top = result["resultados"][0]
        row = {"id": q["id"], "pregunta": q["pregunta"], "tema": q.get("tema"), "tipo": q.get("tipo"),
               "esperados": q["articulos_esperados"], "cita_esperada": q["cita_textual"],
               "recuperados": [r["id"] for r in result["resultados"]], "puntaje": top["puntaje"],
               "oracion": top["oracion"], "articulo_oracion": top["id"]}
        if q["articulos_esperados"]:
            expected = q["articulos_esperados"]
            row["posicion"] = next((i for i, r in enumerate(result["resultados"], 1) if r["id"] in expected), None)
            row["oracion_correcta"] = top["id"] == expected[0] and overlap(q["cita_textual"], top["oracion"]) >= SENTENCE_HIT
            # Sentence choice alone: run it on the expected article even when retrieval missed it.
            article = retriever.article(expected[0])
            query_vector = retriever.embedder.embed_query(q["pregunta"])
            alone, _ = best_sentence(query_vector, split_sentences(article.texto) or [article.texto], retriever)
            row["oracion_correcta_si_articulo_correcto"] = overlap(q["cita_textual"], alone) >= SENTENCE_HIT
        rows.append(row)

    answerable = [r for r in rows if r["esperados"]]
    outside = [r for r in rows if not r["esperados"]]
    threshold = choose_threshold([r["puntaje"] for r in answerable], [r["puntaje"] for r in outside])
    for r in rows:
        r["encontrado"] = r["puntaje"] >= threshold
        if r["esperados"]:
            r["resultado"] = ("acierto" if r["encontrado"] and r["posicion"] == 1 and r["oracion_correcta"]
                              else "articulo_en_top3" if r["encontrado"] and r["posicion"]
                              else "dijo_no_encontrar" if not r["encontrado"] else "fallo")
        else:
            r["resultado"] = "rechazo_correcto" if not r["encontrado"] else "respondio_fuera_de_alcance"

    n = len(answerable)
    return {
        "umbral": threshold,
        "metricas": {
            "articulo_correcto_primero": round(sum(r["posicion"] == 1 for r in answerable) / n, 4),
            "articulo_correcto_top3": round(sum(bool(r["posicion"]) for r in answerable) / n, 4),
            "oracion_correcta": round(sum(r["oracion_correcta"] for r in answerable) / n, 4),
            "oracion_correcta_si_articulo_correcto": round(sum(r["oracion_correcta_si_articulo_correcto"] for r in answerable) / n, 4),
            "respondibles_respondidas": round(sum(r["encontrado"] for r in answerable) / n, 4),
            "fuera_de_alcance_rechazadas": round(sum(not r["encontrado"] for r in outside) / len(outside), 4),
        },
        "conteos": {k: sum(r["resultado"] == k for r in rows) for k in
                    ["acierto", "articulo_en_top3", "fallo", "dijo_no_encontrar", "rechazo_correcto", "respondio_fuera_de_alcance"]},
        "detalle": rows,
    }


def main() -> None:
    questions = load_questions()
    articles = load_articles()
    full = load_retriever(variant="completo")
    quantized = load_retriever(variant="cuantizado")
    demo = load_retriever(variant="cuantizado", doc_variant="completo")
    configs = [
        ("BM25", Retriever(articles), "bm25"),
        ("BM25 + stemming", Retriever(articles, stem=True), "bm25"),
        ("Embeddings completos (641 MB)", full, "dense"),
        ("Embeddings cuantizados (162 MB)", quantized, "dense"),
        (DEMO, demo, "dense"),
        ("Híbrido RRF (BM25 + demo)", demo, "hybrid"),
    ]
    table = [{"configuracion": name, "metricas": retrieval_metrics(r, questions, mode)} for name, r, mode in configs]
    result = {
        "preguntas": len(questions),
        "respondibles": sum(bool(q["articulos_esperados"]) for q in questions),
        "fuera_de_alcance": sum(not q["articulos_esperados"] for q in questions),
        "criterio_oracion": SENTENCE_HIT,
        "recuperacion": table,
        "demo": DEMO,
        "respuestas": evaluate_answers(demo, questions),
    }
    (EVAL / "resultados.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in table:
        m = row["metricas"]
        print(f"{row['configuracion']:46s} R@1 {m['recall@1']:.2f}  R@3 {m['recall@3']:.2f}  R@5 {m['recall@5']:.2f}  MRR {m['mrr']:.2f}")
    print("Umbral:", result["respuestas"]["umbral"])
    for k, v in result["respuestas"]["metricas"].items():
        print(f"  {k}: {v:.2f}")
    print("  conteos:", result["respuestas"]["conteos"])


if __name__ == "__main__":
    main()
