"""Retrieval over articles: BM25, dense vectors and their fusion, plus the retrieval metrics."""

import numpy as np

from rag.corpus import Article
from rag.retrieval import Retriever, mrr, recall_at_k, rrf, tokenize

ARTICLES = [
    Article("LCT", "245", "Indemnización por antigüedad o despido",
            "En los casos de despido sin justa causa el empleador deberá abonar una indemnización.", "", False),
    Article("LCT", "150", "Licencia ordinaria", "El trabajador gozará de un período mínimo de vacaciones anuales.", "", False),
    Article("LCT", "93", "", "(Artículo derogado por art. 4 de la Ley N° 25.013)", "", True),
    Article("Ley 11.544", "1", "", "La duración del trabajo no podrá exceder de ocho horas diarias.", "", False),
]


class FakeEmbedder:
    """Deterministic stand-in for the embedding model: one dimension per known concept."""

    CONCEPTS = [("despid", "echar", "indemniz"), ("vacacion", "descanso anual"), ("hora", "jornada")]

    def _vector(self, text: str) -> np.ndarray:
        text = text.lower()
        return np.array([float(any(word in text for word in group)) for group in self.CONCEPTS]) + 1e-6

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def test_tokenize_ignores_accents_case_and_stopwords() -> None:
    assert tokenize("¿Cuánto me corresponde de INDEMNIZACIÓN por el despido?") == [
        "cuanto", "corresponde", "indemnizacion", "despido"]


def test_bm25_finds_the_article_and_skips_repealed_ones() -> None:
    retriever = Retriever(ARTICLES)

    hits = retriever.search("indemnización por despido", k=3, mode="bm25")

    assert hits[0].article.id == "LCT art. 245"
    assert all(not h.article.derogado for h in hits)
    assert len(retriever.articles) == 3


def test_dense_search_matches_paraphrases_bm25_cannot() -> None:
    retriever = Retriever(ARTICLES, embedder=FakeEmbedder())

    assert retriever.search("me quieren echar del trabajo", k=1, mode="dense")[0].article.id == "LCT art. 245"
    assert retriever.search("¿Cuánto descanso anual tengo?", k=1, mode="hybrid")[0].article.id == "LCT art. 150"


def test_rrf_rewards_documents_ranked_high_by_both_lists() -> None:
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)

    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c"}


def test_recall_and_mrr() -> None:
    ranked = [["x", "a", "y"], ["b", "z", "w"], ["q", "r", "s"]]
    expected = [["a"], ["b", "c"], ["t"]]

    assert recall_at_k(ranked, expected, k=1) == (0 + 0.5 + 0) / 3
    assert recall_at_k(ranked, expected, k=3) == (1 + 0.5 + 0) / 3
    assert mrr(ranked, expected) == (1 / 2 + 1 + 0) / 3


def test_stemming_matches_inflected_forms() -> None:
    assert tokenize("indemnizaciones", stem=True) == tokenize("indemnización", stem=True)
    assert Retriever(ARTICLES, stem=True).search("indemnizaciones", k=1, mode="bm25")[0].article.id == "LCT art. 245"
