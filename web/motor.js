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

// Sentences come precomputed (datos/oraciones.*): `sentences` maps an article row to [[text, offset], ...]
// where offset points into `sentenceVectors`. Only the question is embedded at query time.
export function indexSentences(rows, dimension) {
  const byArticle = new Map();
  rows.forEach(([article, text], i) => {
    if (!byArticle.has(article)) byArticle.set(article, []);
    byArticle.get(article).push([text, i * dimension]);
  });
  return byArticle;
}

function bestSentence(queryVector, row, article, sentences, sentenceVectors) {
  const candidates = sentences.get(row) ?? [[article.texto, -1]];
  let best = candidates[0][0];
  let bestScore = -Infinity;
  for (const [text, offset] of candidates) {
    if (offset < 0) break;
    const score = dot(queryVector, sentenceVectors, offset);
    if (score > bestScore) { bestScore = score; best = text; }
  }
  return best;
}

export async function answer(question, { articles, vectors, dimension, threshold, embed, sentences, sentenceVectors }, k = 3) {
  const [queryVector] = await embed([question]);
  const results = rank(queryVector, vectors, dimension, k).map(([row, score]) => ({
    ...articles[row], puntaje: score, oracion: bestSentence(queryVector, row, articles[row], sentences, sentenceVectors),
  }));
  return { encontrado: results.length > 0 && results[0].puntaje >= threshold, umbral: threshold, resultados: results };
}

// The sentence the engine would highlight inside a given article (evaluation of sentence choice alone).
export async function sentenceIn(question, row, { articles, embed, sentences, sentenceVectors }) {
  const [queryVector] = await embed([question]);
  return bestSentence(queryVector, row, articles[row], sentences, sentenceVectors);
}
