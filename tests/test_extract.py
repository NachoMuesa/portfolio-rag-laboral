"""Extractive answers: the sentence of each retrieved article that best matches the question."""

from rag.corpus import Article
from rag.extract import answer, overlap, split_sentences
from rag.retrieval import Retriever
from test_retrieval import FakeEmbedder

LONG = Article(
    "LCT", "150", "Licencia ordinaria",
    "El trabajador gozará de un período mínimo y continuado de descanso anual remunerado.\n"
    "a) De catorce (14) días corridos cuando la antigüedad no exceda de cinco (5) años;\n"
    "b) De veintiún (21) días corridos cuando siendo la antigüedad mayor de cinco (5) años no exceda de diez (10).\n"
    "(Artículo sustituido por art. 1° de la Ley N° 99.999 B.O. 1/1/2026)",
    "", False,
)
OTHER = Article("LCT", "245", "Indemnización", "En caso de despido sin causa corresponde una indemnización.", "", False)


def test_split_sentences_keeps_list_items_and_drops_amendment_notes() -> None:
    sentences = split_sentences(LONG.texto)

    assert sentences[0] == "El trabajador gozará de un período mínimo y continuado de descanso anual remunerado."
    assert sentences[1].startswith("a) De catorce (14) días corridos")
    assert not any("sustituido" in s for s in sentences)


def test_answer_highlights_best_sentence_with_citation() -> None:
    retriever = Retriever([LONG, OTHER], embedder=FakeEmbedder())

    result = answer("¿Cuántos días de vacaciones tengo?", retriever, k=2, threshold=0.0)

    assert result["encontrado"] is True
    top = result["resultados"][0]
    assert top["cita"] == "LCT, art. 150"
    assert top["oracion"] in split_sentences(LONG.texto)


def test_answer_says_not_found_below_threshold() -> None:
    retriever = Retriever([LONG, OTHER], embedder=FakeEmbedder())

    result = answer("¿Qué categoría de monotributo me toca?", retriever, k=2, threshold=0.99)

    assert result["encontrado"] is False
    assert result["resultados"]  # still shown, as the closest articles, so the user can judge


def test_overlap_measures_share_of_quote_words_in_sentence() -> None:
    assert overlap("catorce días corridos", "De catorce (14) días corridos cuando...") == 1.0
    assert overlap("veintiún días", "De catorce días") == 0.5


def test_precomputed_sentence_vectors_are_used_without_embedding_again() -> None:
    from rag.extract import build_sentence_index, sentence_for

    retriever = Retriever([LONG, OTHER], embedder=FakeEmbedder())
    retriever.sentences = build_sentence_index(retriever, FakeEmbedder())

    class NoEmbedding(FakeEmbedder):
        def embed_documents(self, texts):  # the precomputed index must make this unnecessary
            raise AssertionError("sentences were embedded at question time")

    retriever.embedder = NoEmbedding()
    query = FakeEmbedder().embed_query("¿Cuántos días de vacaciones tengo?")
    sentence, _ = sentence_for(query, LONG, retriever)

    assert sentence in split_sentences(LONG.texto)
