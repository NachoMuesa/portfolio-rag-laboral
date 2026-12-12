"""Parsing InfoLEG law pages into one record per article.

The fixture mimics the real pages: windows-1252 bytes, headings in the forms "Artículo 1° —",
"Art. 2° —", "Art. 92 bis. —" and "ARTICULO 3. —", section titles, derogated articles,
and in-text references such as "Artículo 44 de la Ley" that must not start a new article.
"""

from rag.corpus import parse_law

PAGE = """<html><head><meta charset="windows-1252"><script>var x = 'Art. 9 — no';</script></head><body>
<p>INFOLEG</p><p>LEY N° 20.744</p>
<p>TITULO I</p><p>Disposiciones Generales</p>
<p>Artículo 1° — Fuentes de regulación. El contrato de trabajo se rige por esta ley.</p>
<p>Art. 2° — Ambito de aplicación. La vigencia de esta ley quedará condicionada.</p>
<p>CAPITULO II</p><p>De la extinción</p>
<p>Art. 92 bis. — Período de prueba. El contrato se entenderá celebrado a prueba durante los primeros seis meses,
según lo previsto en el
Artículo 44 de la Ley 25.877.</p>
<p>(Artículo sustituido por art. 2° de la Ley N° 25.877 B.O. 19/3/2004)</p>
<p>Art. 93. — (Artículo derogado por art. 4 de la Ley N° 25.013 B.O. 24/9/1998)</p>
<p>ARTICULO 245. — Indemnización por antigüedad. En los casos de despido dispuesto por el empleador sin justa causa,
habiendo o no mediado preaviso, éste deberá abonar al trabajador una indemnización equivalente a UN (1) mes de sueldo.</p>
<p>Antecedentes Normativos</p><p>- Artículo 3 sustituido por art. 1 de la Ley 26.428</p>
</body></html>""".encode("cp1252")


def test_one_record_per_article_with_number_title_and_section() -> None:
    articles = parse_law(PAGE, ley="LCT")

    assert [a.numero for a in articles] == ["1", "2", "92 bis", "93", "245"]
    first = articles[0]
    assert first.ley == "LCT"
    assert first.titulo == "Fuentes de regulación"
    assert first.texto == "El contrato de trabajo se rige por esta ley."
    assert first.seccion == "TITULO I · Disposiciones Generales"
    assert articles[2].seccion == "TITULO I · Disposiciones Generales › CAPITULO II · De la extinción"


def test_in_text_references_and_notes_stay_inside_the_article() -> None:
    article = parse_law(PAGE, ley="LCT")[2]

    assert article.titulo == "Período de prueba"
    assert "Artículo 44 de la Ley 25.877." in article.texto
    assert article.texto.endswith("(Artículo sustituido por art. 2° de la Ley N° 25.877 B.O. 19/3/2004)")
    assert article.derogado is False


def test_derogated_articles_are_flagged_and_trailing_annexes_dropped() -> None:
    articles = parse_law(PAGE, ley="LCT")

    assert articles[3].derogado is True
    assert articles[4].titulo == "Indemnización por antigüedad"
    assert "Antecedentes" not in articles[4].texto
    assert articles[4].cita == "LCT, art. 245"


def test_untitled_articles_keep_full_text() -> None:
    page = "<p>Artículo 1° - La duración del trabajo no podrá exceder de ocho horas diarias.</p>".encode("cp1252")

    article = parse_law(page, ley="Ley 11.544")[0]

    assert article.titulo == ""
    assert article.texto == "La duración del trabajo no podrá exceder de ocho horas diarias."


REAL_LAYOUT = """<p>Art. 87. Responsabilidad por daños.</p><p>El trabajador responderá ante el empleador de los daños que cause.</p>
<p>Art. 165.</p><p>Comienzo del cómputo.</p><p>El término se computará desde el día siguiente.</p>
<p>Art. 183. —Distintas situaciones. Opción en favor de la mujer.</p><p>La mujer trabajadora podrá optar entre las siguientes situaciones:</p>
<p>Art. 184. — Son objetivos de esta ley:</p><p>a) Promover el empleo.</p>
<p>Art. 185. - Comuníquese al Poder Ejecutivo. -ALBERTO R PIERRI.-LUIS A. J. BRASESCO. -Esther H. Pereyra.</p>
<p>DADA EN LA SALA DE SESIONES DEL CONGRESO ARGENTINO, EN BUENOS AIRES.</p><p>ALBERTO R. PIERRI.</p>""".encode("cp1252")


def test_infoleg_layout_title_in_its_own_paragraph_and_headings_without_dash() -> None:
    articles = {a.numero: a for a in parse_law(REAL_LAYOUT, ley="LCT")}

    assert list(articles) == ["87", "165", "183", "184", "185"]
    assert articles["87"].titulo == "Responsabilidad por daños"
    assert articles["87"].texto == "El trabajador responderá ante el empleador de los daños que cause."
    assert articles["165"].titulo == "Comienzo del cómputo"
    assert articles["165"].texto == "El término se computará desde el día siguiente."
    assert articles["183"].titulo == "Distintas situaciones. Opción en favor de la mujer"
    assert articles["184"].titulo == ""
    assert articles["184"].texto == "Son objetivos de esta ley:\na) Promover el empleo."


def test_signatures_after_the_last_article_are_dropped() -> None:
    last = parse_law(REAL_LAYOUT, ley="LCT")[-1]

    assert last.texto == "Comuníquese al Poder Ejecutivo."


def test_repeal_note_with_space_after_parenthesis_is_flagged() -> None:
    page = ("<p>ARTICULO 8. — ( Artículo derogado por art. 99 de la Ley N° 27.742 B.O. 8/7/2024. "
            "Vigencia: a partir del día siguiente al de su publicación en el Boletín Oficial de la República Argentina.)</p>"
            ).encode("cp1252")

    assert parse_law(page, ley="Ley 24.013")[0].derogado is True
