# ¿Puede un asistente responder sobre la ley laboral sin inventar nada?

**Resultado en una frase:** un asistente que corre entero en el navegador encuentra el artículo correcto de la ley laboral entre los 3 que muestra en el 74 % de 47 preguntas de prueba, resalta la oración que responde y publica también cada caso en que falla.

**Rol / Stack / Contexto:** proyecto propio, de punta a punta (datos, búsqueda, evaluación, demo). Python (NumPy, onnxruntime, rank-bm25), embeddings `jina-embeddings-v2-base-es`, transformers.js en el navegador, GitHub Pages. Datos públicos de InfoLEG.

## Problema y métrica de éxito

Un dueño de pyme o un empleado tiene preguntas concretas ("¿cuánto dura el período de prueba?") y la respuesta está en una ley de casi 300 artículos. Un chat de IA genérico puede contestar con seguridad algo que la ley no dice, o citar una norma derogada. El objetivo: encontrar el artículo que responde, mostrar el texto literal con su cita y medir cuántas veces acierta.

Métricas: artículo correcto en 1.er lugar y entre los 3 que se muestran, oración correcta dentro del artículo y preguntas fuera de alcance rechazadas.

## Datos

Textos actualizados de InfoLEG: Ley de Contrato de Trabajo (con reformas hasta la Ley 27.802 de 2026), Ley 24.013 y Ley 11.544. Son públicos y se pueden reproducir citando la fuente. Quedan 461 artículos, de los cuales 403 están vigentes.

Preguntas de prueba: 54, escritas como las haría alguien sin formación legal. Hay 47 con respuesta, cada una con su artículo esperado y una cita textual verificada por script contra el texto oficial, y 7 fuera de alcance (monotributo, convenios, impuestos, salario mínimo vigente).

## Limpieza y transformación

- Las páginas de InfoLEG vienen en windows-1252 y con al menos cuatro formatos de encabezado ("Artículo 1° —", "Art. 2° —", "Art. 87." sin guion, "Art. 165." con el texto en el párrafo siguiente). El parser las separa en un registro por artículo con título y sección, y tiene tests para cada formato.
- **Normas derogadas:** la revisión de las preguntas encontró 10 artículos de la Ley 24.013 marcados como vigentes, cuyo texto decía "( Artículo derogado…" con un espacio que el parser no esperaba. Además, la Ley 25.323 (indemnización doble por trabajo no registrado) está derogada completa por el art. 100 de la Ley 27.742, e InfoLEG solo publica su texto original. Quedó fuera del corpus: incluirla habría hecho que el asistente respondiera con una ley que ya no rige.

## Análisis o modelo

Se compararon seis formas de buscar el artículo (tabla completa en el README):

- BM25 (palabras clave) rinde poco: la mayoría de las preguntas están dichas con otras palabras que la ley (Recall@3 0,47).
- Los embeddings completos son los mejores (Recall@3 0,81), pero el modelo pesa 641 MB, demasiado para descargar en una página.
- La versión cuantizada (162 MB) pierde bastante (Recall@3 0,64). Indexar los artículos con el modelo completo y convertir solo la pregunta con el cuantizado recupera parte (0,69) sin ajustar ningún parámetro.
- Combinar BM25 con embeddings (RRF) empeoró el primer lugar: BM25 mete artículos equivocados arriba.

La respuesta es extractiva, sin LLM: de cada artículo encontrado se resalta la oración más parecida a la pregunta. Como todo lo que se muestra es texto literal de la ley, no hay forma de que invente un contenido.

## Resultado y recomendación

Medido dentro de un navegador real, con el mismo motor que la demo:

- Artículo correcto en 1.er lugar: 53 % (25 de 47).
- Artículo correcto entre los 3 que muestra: 74 % (35 de 47).
- Oración correcta cuando el artículo es el correcto: 89 %.
- Preguntas fuera de alcance rechazadas: 5 de 7, a costa de rechazar 10 que sí tenían respuesta.

Sirve como buscador con citas, no como asesor: hay que leer el artículo. Para un uso real con clientes, el paso siguiente es un servidor con el modelo completo (Recall@3 0,81) y un LLM que redacte la respuesta solo con los artículos encontrados y con cita obligatoria.

## Desafíos y decisiones

- **El navegador no calcula igual que Python.** El modelo cuantizado en WebAssembly da vectores con coseno 0,97 respecto de los de Python sobre la misma pregunta. Por eso la evaluación publicada se corre dentro de un navegador headless con las 54 preguntas, y no se toma la de Python.
- **La primera versión se colgaba.** Al responder, la página convertía en vectores todas las oraciones de los 3 artículos encontrados, y eso bloqueaba el navegador unos 7 segundos. Ahora las oraciones se indexan una vez, al generar el sitio, con el modelo completo: cada pregunta tarda unos 0,2 segundos y la oración correcta subió del 83 % al 89 %.
- **Sin LLM, a propósito.** La demo tenía que ser gratis, pública y sin claves de API. La respuesta extractiva cumple las tres cosas y hace imposible la alucinación, a cambio de no redactar.
- **Ejemplos honestos.** Los botones de ejemplo son preguntas que la evaluación respondió bien, más una fuera de alcance que rechaza; los fallos están listados en la página de evaluación, no escondidos.

## Qué haría distinto

- Separar el conjunto de preguntas en dos: uno para elegir el umbral y otro para medirlo. Con 7 preguntas fuera de alcance, cada una mueve el porcentaje 14 puntos.
- Indexar también por oración con pesos aprendidos sobre un conjunto aparte; la prueba rápida mejoró poco y ajustarla sobre las mismas preguntas habría inflado el resultado.

## Links

Demo: https://nachomuesa.github.io/portfolio-rag-laboral/ · Evaluación: https://nachomuesa.github.io/portfolio-rag-laboral/evaluacion.html · Código: https://github.com/NachoMuesa/portfolio-rag-laboral
