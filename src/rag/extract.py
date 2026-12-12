"""Extractive answers without an LLM: the closest articles and, in each, the sentence that best answers.

Nothing is generated, so nothing can be invented: every highlighted sentence is literal text of the law.
When even the closest article scores below the threshold, the answer says it found nothing reliable.
"""

from __future__ import annotations

import re

import numpy as np

from rag.corpus import NOTE
from rag.retrieval import Retriever, tokenize

MIN_SENTENCE = 20


def split_sentences(texto: str) -> list[str]:
    """Sentences and list items ("a) ...") of an article, without InfoLEG amendment notes."""
    out = []
    for line in texto.split("\n"):
        line = NOTE.sub("", line).strip()
        for part in re.split(r"(?<=[.;])\s+(?=[A-ZÁÉÍÓÚÑ(])", line):
            part = part.strip()
            if len(part) >= MIN_SENTENCE:
                out.append(part)
    return out


def overlap(quote: str, sentence: str) -> float:
    """Share of the quote's content words that appear in the sentence (1.0 = all of them)."""
    words = tokenize(quote)
    present = set(tokenize(sentence))
    return sum(w in present for w in words) / len(words) if words else 0.0


def best_sentence(query_vector: np.ndarray, sentences: list[str], retriever: Retriever) -> tuple[str, float]:
    vectors = retriever.embedder.embed_documents(sentences)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ (query_vector / np.linalg.norm(query_vector))
    i = int(np.argmax(scores))
    return sentences[i], float(scores[i])


def answer(question: str, retriever: Retriever, k: int = 3, threshold: float = 0.0) -> dict:
    ranking = retriever.ranking(question, "dense", k)
    query_vector = retriever.embedder.embed_query(question)
    results = []
    for article_id, score in ranking:
        article = retriever.article(article_id)
        sentences = split_sentences(article.texto) or [article.texto]
        sentence, sentence_score = best_sentence(query_vector, sentences, retriever)
        results.append({"id": article.id, "cita": article.cita, "titulo": article.titulo, "seccion": article.seccion,
                        "puntaje": round(score, 4), "oracion": sentence, "puntaje_oracion": round(sentence_score, 4)})
    return {"encontrado": bool(results) and results[0]["puntaje"] >= threshold, "umbral": threshold,
            "resultados": results}
