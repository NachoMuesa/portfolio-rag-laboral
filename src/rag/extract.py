"""Extractive answers without an LLM: the closest articles and, in each, the sentence that best answers.

Nothing is generated: every highlighted sentence is literal text of the law (it can still be the wrong article).
When even the closest article scores below the threshold, the answer says it found nothing reliable.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from rag.corpus import NOTE, PROCESSED, Article
from rag.retrieval import Embedder, OnnxEmbedder, Retriever, load_retriever, tokenize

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


def article_sentences(article: Article) -> list[str]:
    return split_sentences(article.texto) or [article.texto]


def _normalized(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def build_sentence_index(retriever: Retriever, embedder: Embedder) -> dict[str, tuple[list[str], np.ndarray]]:
    """Vectors for every sentence of every article, computed once: at question time only the question is embedded."""
    index = {}
    for article in retriever.articles:
        sentences = article_sentences(article)
        index[article.id] = (sentences, _normalized(embedder.embed_documents(sentences)).astype(np.float32))
    return index


def sentence_for(query_vector: np.ndarray, article: Article, retriever: Retriever) -> tuple[str, float]:
    """The sentence of the article closest to the question: precomputed vectors when available, else embedded now."""
    if retriever.sentences and article.id in retriever.sentences:
        sentences, vectors = retriever.sentences[article.id]
    else:
        sentences = article_sentences(article)
        vectors = _normalized(retriever.embedder.embed_documents(sentences))
    scores = vectors @ (query_vector / np.linalg.norm(query_vector))
    i = int(np.argmax(scores))
    return sentences[i], float(scores[i])


def load_demo(processed: Path = PROCESSED) -> Retriever:
    """The configuration the demo runs: articles and sentences indexed with the full model, questions embedded
    with the quantized one. Sentence vectors are cached on disk like the article vectors."""
    retriever = load_retriever(variant="cuantizado", doc_variant="completo", processed=processed)
    texts = "\n".join(f"{a.id}\t{s}" for a in retriever.articles for s in article_sentences(a))
    cache = processed / f"oraciones_completo_{hashlib.sha256(texts.encode('utf-8')).hexdigest()[:16]}.npz"
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        ids, vectors = stored["ids"], stored["vectores"]
        index: dict[str, tuple[list[str], np.ndarray]] = {}
        for a in retriever.articles:
            rows = np.flatnonzero(ids == a.id)
            index[a.id] = (article_sentences(a), vectors[rows])
    else:
        for old in processed.glob("oraciones_completo_*.npz"):
            old.unlink()
        index = build_sentence_index(retriever, OnnxEmbedder("completo"))
        ids = np.array([a_id for a_id, (sents, _) in index.items() for _ in sents])
        np.savez(cache, ids=ids, vectores=np.vstack([v for _, v in index.values()]))
    retriever.sentences = index
    return retriever


def answer(question: str, retriever: Retriever, k: int = 3, threshold: float = 0.0) -> dict:
    ranking = retriever.ranking(question, "dense", k)
    query_vector = retriever.embedder.embed_query(question)
    results = []
    for article_id, score in ranking:
        article = retriever.article(article_id)
        sentence, sentence_score = sentence_for(query_vector, article, retriever)
        results.append({"id": article.id, "cita": article.cita, "titulo": article.titulo, "seccion": article.seccion,
                        "puntaje": round(score, 4), "oracion": sentence, "puntaje_oracion": round(sentence_score, 4)})
    return {"encontrado": bool(results) and results[0]["puntaje"] >= threshold, "umbral": threshold,
            "resultados": results}
