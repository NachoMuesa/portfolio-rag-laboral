// Search logic shared by the page and the parity test: the same steps as rag.extract in Python.
// `embed(texts)` must return normalized vectors (Float32Array[]) from the quantized model.

// InfoLEG amendment notes, as rag.corpus.NOTE: "(Artículo sustituido por art. 2° de la Ley N° 25.877 B.O. 19/3/2004)".
const NOTE = /\(\s*[^()]*(?:derog|sustitu|incorpor|B\.O\.)[^()]*\)/gi;
const MIN_SENTENCE = 20;

export function splitSentences(texto) {
  const out = [];
  for (const raw of texto.split("\n")) {
    const line = raw.replace(NOTE, "").trim();
    for (const part of line.split(/(?<=[.;])\s+(?=[A-ZÁÉÍÓÚÑ(])/)) {
      const p = part.trim();
      if (p.length >= MIN_SENTENCE) out.push(p);
    }
  }
  return out;
}

function dot(a, b, offset = 0) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[offset + i];
  return s;
}

export function rank(queryVector, vectors, dimension, k) {
  const rows = vectors.length / dimension;
  const scores = new Array(rows);
  for (let r = 0; r < rows; r++) scores[r] = [r, dot(queryVector, vectors, r * dimension)];
  scores.sort((x, y) => y[1] - x[1]);
  return scores.slice(0, k);
}

async function bestSentence(queryVector, article, embed) {
  const sentences = splitSentences(article.texto);
  const candidates = sentences.length ? sentences : [article.texto];
  const vectors = await embed(candidates);
  let best = 0;
  vectors.forEach((v, i) => { if (dot(queryVector, v) > dot(queryVector, vectors[best])) best = i; });
  return candidates[best];
}

export async function answer(question, { articles, vectors, dimension, threshold, embed }, k = 3) {
  const [queryVector] = await embed([question]);
  const results = [];
  for (const [row, score] of rank(queryVector, vectors, dimension, k)) {
    const article = articles[row];
    results.push({ ...article, puntaje: score, oracion: await bestSentence(queryVector, article, embed) });
  }
  return { encontrado: results.length > 0 && results[0].puntaje >= threshold, umbral: threshold, resultados: results };
}

// The sentence the engine would highlight inside a given article (evaluation of sentence choice alone).
export async function sentenceIn(question, article, embed) {
  const [queryVector] = await embed([question]);
  return bestSentence(queryVector, article, embed);
}
