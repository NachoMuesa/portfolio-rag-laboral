# Asistente de ley laboral argentina, con citas y evaluación

[![Publicación](https://github.com/NachoMuesa/portfolio-rag-laboral/actions/workflows/pages.yml/badge.svg)](https://github.com/NachoMuesa/portfolio-rag-laboral/actions/workflows/pages.yml)

**Pregunta:** ¿se puede armar un asistente que responda sobre la ley laboral citando el artículo exacto, sin inventar nada, y que muestre en qué porcentaje acierta?

**Resultado:** la demo corre entera en el navegador, sin servidor ni claves. En 47 preguntas de prueba encuentra el artículo correcto en primer lugar en el 53 % de los casos y entre los 3 que muestra en el 74 %. Cuando el artículo es el correcto, resalta la oración que responde en el 89 %. Rechaza 5 de 7 preguntas fuera de alcance. Los números se midieron en el navegador, con el mismo motor que usa la demo.

- **Demo:** https://nachomuesa.github.io/portfolio-rag-laboral/
- **Evaluación, con todos los fallos:** https://nachomuesa.github.io/portfolio-rag-laboral/evaluacion.html
- **Caso de estudio:** [`docs/caso-de-estudio.md`](docs/caso-de-estudio.md)

## Datos

| | |
|---|---|
| Fuente | InfoLEG (Ministerio de Justicia): [Ley 20.744 de Contrato de Trabajo](http://servicios.infoleg.gob.ar/infolegInternet/anexos/25000-29999/25552/texact.htm), [Ley 24.013](http://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/412/texact.htm) y [Ley 11.544](http://servicios.infoleg.gob.ar/infolegInternet/anexos/60000-64999/63368/texact.htm), textos actualizados |
| Tipo | Públicos y oficiales. Se permite su reproducción citando la fuente. |
| Tamaño | 461 artículos, 403 vigentes (58 derogados quedan fuera del índice). La LCT incluye las reformas hasta la Ley 27.802 (B.O. 6/3/2026). |
| Procedencia | `data/processed/fuentes.json` guarda URL, fecha de descarga y SHA-256 de cada página |
| Fuera a propósito | La Ley 25.323: el art. 100 de la Ley 27.742 la derogó completa e InfoLEG solo publica su texto original. |

## Cómo funciona

1. `rag.corpus` descarga las leyes y las separa en un registro por artículo, con título, sección y marca de derogado.
2. `rag.retrieval` convierte cada artículo en un vector con [`jina-embeddings-v2-base-es`](https://huggingface.co/jinaai/jina-embeddings-v2-base-es) (Apache 2.0).
3. `rag.extract` responde sin LLM: los 3 artículos más cercanos a la pregunta y, en cada uno, la oración más parecida. Las oraciones se indexan de antemano, así que cada pregunta solo necesita un vector. Si el mejor artículo queda debajo del umbral, dice que no encontró una respuesta segura.
4. En la demo, la pregunta se convierte en el navegador con la versión cuantizada del modelo (162 MB) usando [transformers.js](https://github.com/huggingface/transformers.js). La pregunta no sale de la computadora del visitante.

## Evaluación

`eval/preguntas.jsonl` tiene 54 preguntas: 47 con respuesta (con el artículo esperado y una cita textual verificada contra el texto oficial) y 7 fuera de alcance.

| Configuración | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0,30 | 0,47 | 0,54 | 0,42 |
| Embeddings completos (641 MB) | 0,56 | 0,81 | 0,85 | 0,72 |
| Embeddings cuantizados (162 MB) | 0,41 | 0,64 | 0,72 | 0,57 |
| Artículos con el modelo completo, pregunta con el cuantizado | 0,48 | 0,69 | 0,73 | 0,63 |
| **Demo medida en el navegador** | **0,50** | **0,71** | **0,71** | **0,63** |

La tabla completa (también BM25 con stemming e híbrido RRF) y cada pregunta con su resultado están en la [página de evaluación](https://nachomuesa.github.io/portfolio-rag-laboral/evaluacion.html).

## Cómo correrlo

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate en Linux/macOS)
pip install -r requirements.txt -r requirements-dev.txt

set PYTHONPATH=src                # Windows  (export PYTHONPATH=src en Linux/macOS)
python -m rag.corpus              # descarga y separa las leyes en artículos
python -m rag.corpus --offline    # reutiliza las páginas ya descargadas
pytest                            # tests del parser, la búsqueda y la respuesta extractiva
python -m rag.static_site         # genera la demo en site/ (abrir con python -m http.server -d site)

# Evaluación medida en el navegador real (necesita Node 22+ y Edge o Chrome):
python -m http.server 8767 -d site
node scripts/evaluar_navegador.mjs http://localhost:8767/ "<ruta al navegador>" eval/respuestas_navegador.json
python -m rag.evaluate            # calcula las métricas y escribe eval/resultados.json
```

## Estructura

```text
src/rag/corpus.py        descarga de InfoLEG y separación en artículos
src/rag/retrieval.py     BM25, embeddings ONNX y métricas de recuperación
src/rag/extract.py       respuesta extractiva: oración destacada y umbral de "no encontré"
src/rag/evaluate.py      evaluación sobre las preguntas de prueba
src/rag/static_site.py   arma la demo estática
web/                     página, motor de búsqueda en JavaScript (motor.js) y página de evaluación
scripts/                 evaluación dentro de un navegador real
eval/                    preguntas de prueba y resultados
```

## Límites

- No es asesoramiento legal. No incluye convenios colectivos, decretos reglamentarios ni jurisprudencia.
- No redacta respuestas: muestra texto literal de la ley. La redacción con un LLM y cita obligatoria queda preparada para cuando haya una clave de API; la clave iría en el gestor de secretos del hosting, nunca en el repositorio.
- El umbral de "no encontré" se eligió sobre las mismas preguntas que se usan para medirlo, así que su resultado es optimista.

## Licencia

El código está bajo licencia [MIT](LICENSE). Los textos legales son de InfoLEG y se reproducen citando la fuente; el modelo jina-embeddings-v2-base-es es Apache 2.0.
