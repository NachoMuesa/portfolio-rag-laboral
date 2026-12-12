"""Find the articles that answer a question: BM25, dense embeddings, or both fused with RRF."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from rag.corpus import PROCESSED, Article

EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-base-es"
RRF_K = 60

STOPWORDS = set("""
a al algo algun alguna algunas alguno algunos ante antes asi aun cada como con contra cual cuales cuando de del
desde donde durante e el ella ellas ellos en entre era es esa esas ese eso esos esta estas este esto estos fue
fueron ha han hasta hay la las le les lo los mas me mi mis muy ni no nos o os otra otras otro otros para pero
por porque que quien se sea segun ser si sin sobre son su sus tambien te tengo ti tiene tu tus u un una uno unos
y ya yo
""".split())


_STEMMER = None


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Lowercase, strip accents and stopwords; optionally reduce words to their Snowball stem."""
    global _STEMMER
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS and len(t) > 1]
    if stem:
        if _STEMMER is None:
            import snowballstemmer

            _STEMMER = snowballstemmer.stemmer("spanish")
        tokens = _STEMMER.stemWords(tokens)
    return tokens


def document_text(article: Article) -> str:
    """What gets indexed: citation, title and body, so a question can match any of them."""
    return f"{article.cita}. {article.titulo}. {article.texto}" if article.titulo else f"{article.cita}. {article.texto}"


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


ONNX_FILES = {"completo": "onnx/model.onnx", "cuantizado": "onnx/model_quantized.onnx"}


class OnnxEmbedder:
    """The model's own ONNX export, mean-pooled and normalized: the same computation transformers.js does
    in the browser with `pooling: "mean", normalize: true`, so vectors built here match the demo's queries."""

    def __init__(self, variant: str = "cuantizado", model: str = EMBEDDING_MODEL) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.model_name = f"{model.split('/')[-1]}-{variant}"
        self._tokenizer = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
        self._session = ort.InferenceSession(hf_hub_download(model, ONNX_FILES[variant]),
                                             providers=["CPUExecutionProvider"])

    def _embed(self, text: str) -> np.ndarray:
        encoding = self._tokenizer.encode(text)
        ids = np.array([encoding.ids], dtype=np.int64)
        mask = np.array([encoding.attention_mask], dtype=np.int64)
        hidden = self._session.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
        vector = (hidden * mask[0][:, None]).sum(axis=0) / mask.sum()
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


@dataclass(frozen=True)
class Hit:
    article: Article
    score: float
    rank: int


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to every id it ranks."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: -scores[d])


class Retriever:
    def __init__(self, articles: list[Article], embedder: Embedder | None = None,
                 vectors: np.ndarray | None = None, stem: bool = False) -> None:
        self.articles = [a for a in articles if not a.derogado]
        self._by_id = {a.id: a for a in self.articles}
        self.stem = stem
        texts = [document_text(a) for a in self.articles]
        self._bm25 = BM25Okapi([tokenize(t, stem) for t in texts])
        self.embedder = embedder
        self._vectors = None
        # Optional precomputed sentence vectors per article id: {id: (sentences, normalized matrix)}.
        self.sentences: dict[str, tuple[list[str], np.ndarray]] | None = None
        if embedder is not None:
            matrix = vectors if vectors is not None else embedder.embed_documents(texts)
            self._vectors = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _bm25_ranking(self, query: str) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(tokenize(query, self.stem))
        order = np.argsort(-scores)
        return [(self.articles[i].id, float(scores[i])) for i in order if scores[i] > 0]

    def _dense_ranking(self, query: str) -> list[tuple[str, float]]:
        if self._vectors is None:
            raise ValueError("dense search needs an embedder")
        q = self.embedder.embed_query(query)
        scores = self._vectors @ (q / np.linalg.norm(q))
        order = np.argsort(-scores)
        return [(self.articles[i].id, float(scores[i])) for i in order]

    def ranking(self, query: str, mode: str = "hybrid", depth: int = 50) -> list[tuple[str, float]]:
        if mode == "bm25":
            return self._bm25_ranking(query)[:depth]
        if mode == "dense":
            return self._dense_ranking(query)[:depth]
        if mode == "hybrid":
            lists = [[d for d, _ in self._bm25_ranking(query)[:depth]], [d for d, _ in self._dense_ranking(query)[:depth]]]
            fused = rrf(lists)
            return [(d, 0.0) for d in fused[:depth]]
        raise ValueError(f"unknown mode: {mode}")

    def article(self, article_id: str) -> Article:
        return self._by_id[article_id]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        return [Hit(self._by_id[d], s, r) for r, (d, s) in enumerate(self.ranking(query, mode)[:k], start=1)]


def recall_at_k(ranked: list[list[str]], expected: list[list[str]], k: int) -> float:
    """Share of the expected articles found in the top k, averaged over questions."""
    values = [len(set(r[:k]) & set(e)) / len(e) for r, e in zip(ranked, expected) if e]
    return sum(values) / len(values)


def mrr(ranked: list[list[str]], expected: list[list[str]]) -> float:
    """Mean reciprocal rank of the first expected article (0 when it is not retrieved)."""
    values = []
    for r, e in zip(ranked, expected):
        if not e:
            continue
        values.append(next((1 / i for i, d in enumerate(r, start=1) if d in e), 0.0))
    return sum(values) / len(values)


def load_articles(path: Path = PROCESSED / "articulos.jsonl") -> list[Article]:
    fields = Article.__dataclass_fields__
    with path.open(encoding="utf-8") as fh:
        return [Article(**{k: v for k, v in json.loads(line).items() if k in fields}) for line in fh]


def load_retriever(with_embeddings: bool = True, variant: str = "cuantizado", doc_variant: str | None = None,
                   processed: Path = PROCESSED) -> Retriever:
    """Build the retriever, reusing document vectors cached on disk for the same corpus and model.

    `variant` embeds the questions; `doc_variant` (default: the same) embeds the articles. The demo indexes the
    articles once with the full model and embeds questions with the quantized one, which is what the browser runs.
    The cache is a local build artifact (git-ignored): it is rebuilt when the corpus or the model changes."""
    articles = load_articles(processed / "articulos.jsonl")
    if not with_embeddings:
        return Retriever(articles)
    doc_variant = doc_variant or variant
    query_embedder = OnnxEmbedder(variant)
    doc_embedder = query_embedder if doc_variant == variant else OnnxEmbedder(doc_variant)
    active = [a for a in articles if not a.derogado]
    digest = hashlib.sha256("\n".join(document_text(a) for a in active).encode("utf-8")).hexdigest()[:16]
    cache = processed / f"vectores_{doc_embedder.model_name}_{digest}.npy"
    if cache.exists():
        vectors = np.load(cache)
    else:
        for old in processed.glob(f"vectores_{doc_embedder.model_name}_*.npy"):
            old.unlink()
        vectors = doc_embedder.embed_documents([document_text(a) for a in active]).astype(np.float32)
        np.save(cache, vectors)
    return Retriever(articles, embedder=query_embedder, vectors=vectors)
