// Page wiring: loads the data and the quantized model, then answers with motor.js (same logic as rag.extract).
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { answer, indexSentences, sentenceIn } from "./motor.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)} %`;
const state = { ready: false };
window.__asistente = state; // read by the end-to-end check in scripts/verificar_navegador.mjs

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function lawUrl(meta, article) {
  const law = article.id.split(" art. ")[0];
  return meta.fuentes.find((f) => f.ley === law)?.url;
}

function highlighted(texto, oracion) {
  const i = texto.indexOf(oracion);
  if (i < 0) return el("p", { class: "texto-completo" }, texto);
  return el("p", { class: "texto-completo" }, texto.slice(0, i), el("mark", {}, oracion), texto.slice(i + oracion.length));
}

function render(result, meta) {
  const box = $("respuesta");
  const nodes = [];
  if (!result.encontrado) {
    nodes.push(el("div", { class: "sin-respuesta" },
      el("strong", {}, "No encontré un artículo que responda con seguridad. "),
      `Puede que la normativa cargada no trate este tema. Estos son los artículos más cercanos; revísalos con cuidado.`));
  }
  result.resultados.forEach((r, i) => {
    const url = lawUrl(meta, r);
    nodes.push(el("article", { class: "resultado" },
      el("header", {},
        el("h3", {}, `${i + 1}. `, url ? el("a", { href: url, rel: "noopener" }, r.cita) : r.cita, r.titulo ? ` · ${r.titulo}` : ""),
        el("span", { class: "puntaje", title: "Similitud entre tu pregunta y el artículo (0 a 1)" }, `similitud ${r.puntaje.toFixed(2)}`)),
      r.seccion ? el("p", { class: "seccion" }, r.seccion) : null,
      el("blockquote", {}, r.oracion),
      el("details", {}, el("summary", {}, "Ver el artículo completo"), highlighted(r.texto, r.oracion))));
  });
  box.replaceChildren(...nodes);
}

async function main() {
  const [articles, meta, results, examples, buffer, sentenceRows, sentenceBuffer] = await Promise.all([
    fetch("datos/articulos.json").then((r) => r.json()),
    fetch("datos/meta.json").then((r) => r.json()),
    fetch("datos/resultados.json").then((r) => r.json()),
    fetch("datos/ejemplos.json").then((r) => r.json()),
    fetch("datos/vectores.bin").then((r) => r.arrayBuffer()),
    fetch("datos/oraciones.json").then((r) => r.json()),
    fetch("datos/oraciones.bin").then((r) => r.arrayBuffer()),
  ]);
  const vectors = new Float32Array(buffer);
  const sentences = indexSentences(sentenceRows, meta.vectores.dimension);
  const sentenceVectors = new Float32Array(sentenceBuffer);
  const m = results.respuestas.metricas;
  $("aviso-metrica").textContent = `En ${results.respondibles} preguntas de prueba encuentra el artículo correcto en 1.er lugar en el ` +
    `${pct(m.articulo_correcto_primero)} de los casos y entre los 3 primeros en el ${pct(m.articulo_correcto_top3)}.`;
  $("fuentes").textContent = "Fuentes: " + meta.fuentes.map((f) => `${f.nombre} (descargado ${String(f.downloaded_at).slice(0, 10)})`).join(" · ") +
    ". Reproducción permitida citando la fuente.";

  const files = {};
  const extractor = await pipeline("feature-extraction", meta.modelo, {
    dtype: meta.dtype_pregunta,
    device: "wasm", // explicit: the quantized model is measured on WebAssembly; WebGPU would change the numbers
    progress_callback: (p) => {
      if (p.status !== "progress" || !p.total) return;
      files[p.file] = [p.loaded, p.total];
      const [loaded, total] = Object.values(files).reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);
      $("modelo-barra").value = (loaded / total) * 100;
      $("modelo-texto").textContent = `Descargando el modelo de búsqueda: ${Math.round(loaded / 1e6)} de ${Math.round(total / 1e6)} MB (solo la primera vez).`;
    },
  });
  const embed = async (texts) => {
    const t = await extractor(texts, { pooling: "mean", normalize: true });
    const d = t.dims[1];
    return texts.map((_, i) => t.data.slice(i * d, (i + 1) * d));
  };
  const engine = { articles, vectors, dimension: meta.vectores.dimension, threshold: meta.umbral, embed, sentences, sentenceVectors };
  state.ask = (q) => answer(q, engine);
  // Raw output for scripts/evaluar_navegador.mjs: top 5 and the sentence chosen inside the expected article.
  state.raw = async (q, expectedId) => {
    const r = await answer(q, engine, 5);
    const row = articles.findIndex((a) => a.id === expectedId);
    return { resultados: r.resultados.map(({ id, puntaje, oracion }) => ({ id, puntaje, oracion })),
             oracion_sola: row >= 0 ? await sentenceIn(q, row, engine) : null };
  };
  state.ready = true;
  $("modelo").hidden = true;
  $("buscar").disabled = false;

  const ask = async (q) => {
    $("buscar").disabled = true;
    $("estado").textContent = "Buscando…";
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0))); // let the page paint before computing
    const t0 = performance.now();
    const result = await answer(q, engine);
    render(result, meta);
    $("estado").textContent = `${result.encontrado ? "Estos son" : "Sin respuesta segura. Estos son"} los 3 artículos más cercanos a “${q}” (${Math.round(performance.now() - t0)} ms).`;
    $("buscar").disabled = false;
  };
  $("form").addEventListener("submit", (e) => { e.preventDefault(); const q = $("q").value.trim(); if (q) ask(q); });
  $("ejemplos").replaceChildren(...examples.map((q) => {
    const b = el("button", { type: "button", class: "chip" }, q);
    b.addEventListener("click", () => { $("q").value = q; ask(q); });
    return b;
  }));
}

main().catch((error) => {
  $("modelo-texto").textContent = `No se pudo cargar el asistente (${error.message}). Prueba recargar la página.`;
  state.error = error.message;
});
