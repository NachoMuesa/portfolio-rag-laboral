// Evaluation page: everything comes from datos/resultados.json, written by `python -m rag.evaluate`.
const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)} %`;
const num = (x) => x.toFixed(2).replace(".", ",");

const OUTCOMES = {
  acierto: "Acierto: artículo 1.º y oración correcta",
  articulo_en_top3: "Artículo correcto entre los 3, sin acertar la oración del 1.º",
  fallo: "Falla: el artículo correcto no aparece",
  dijo_no_encontrar: "Dijo no encontrar, pero tenía respuesta",
  rechazo_correcto: "Fuera de alcance: dijo no encontrar (correcto)",
  respondio_fuera_de_alcance: "Fuera de alcance: respondió igual (error)",
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function metric(label, value, detail) {
  return el("article", { class: "metrica" }, el("p", { class: "etiqueta" }, label), el("p", { class: "valor" }, value), el("p", { class: "detalle" }, detail));
}

function ids(list, expected) {
  const span = el("span", { class: "ids" });
  list.forEach((id, i) => {
    if (i) span.append(", ");
    span.append(expected.includes(id) ? el("span", { class: "ok" }, id) : id);
  });
  return span;
}

async function main() {
  const data = await fetch("datos/resultados.json").then((r) => r.json());
  const a = data.respuestas;
  const m = a.metricas;
  const n = data.respondibles;
  const c = a.conteos;

  $("intro").textContent = `${data.preguntas} preguntas de prueba: ${n} con respuesta en la normativa cargada y ${data.fuera_de_alcance} fuera de alcance. ` +
    "Los números son los que da la demo tal como corre en tu navegador, no los del mejor modelo probado.";
  $("metricas").replaceChildren(
    metric("Artículo correcto en 1.er lugar", pct(m.articulo_correcto_primero), `${Math.round(m.articulo_correcto_primero * n)} de ${n} preguntas con respuesta`),
    metric("Artículo correcto entre los 3 que muestra", pct(m.articulo_correcto_top3), `${Math.round(m.articulo_correcto_top3 * n)} de ${n}`),
    metric("Oración correcta cuando el artículo es el correcto", pct(m.oracion_correcta_si_articulo_correcto), "la oración destacada contiene la cita esperada"),
    metric("Preguntas fuera de alcance rechazadas", `${c.rechazo_correcto} de ${data.fuera_de_alcance}`, `y ${c.dijo_no_encontrar} con respuesta que rechazó de más`),
  );
  $("nota-umbral").textContent = `El asistente dice “no encontré” cuando la similitud del mejor artículo queda debajo de ${num(a.umbral)}. ` +
    "Ese umbral se eligió sobre estas mismas preguntas, así que el resultado de rechazo es optimista; con 7 preguntas fuera de alcance, " +
    "cada una mueve el porcentaje 14 puntos. Las tarjetas cuentan una pregunta como acertada si aparece alguno de sus " +
    "artículos esperados; el recall de la tabla promedia cuántos de ellos aparecen, por eso puede dar un poco menos.";

  // Each cell carries its column name so narrow screens can stack rows as cards.
  const rotular = (id, row) => {
    const names = [...$(id).tHead.rows[0].cells].map((c) => c.textContent.trim());
    [...row.cells].forEach((td, i) => td.setAttribute("data-rotulo", names[i]));
    return row;
  };
  $("tabla-config").tBodies[0].replaceChildren(...data.recuperacion.map((row) => {
    const r = row.metricas;
    return rotular("tabla-config", el("tr", { class: row.configuracion === data.demo ? "demo" : "" },
      el("td", {}, row.configuracion),
      ...["recall@1", "recall@3", "recall@5", "mrr"].map((k) => el("td", { class: "num" }, num(r[k])))));
  }));

  const select = $("f-resultado");
  select.replaceChildren(el("option", { value: "" }, `Todas (${a.detalle.length})`),
    ...Object.entries(OUTCOMES).map(([k, label]) => el("option", { value: k }, `${label} (${c[k]})`)));
  const draw = () => {
    const rows = a.detalle.filter((r) => !select.value || r.resultado === select.value);
    $("tabla-casos").tBodies[0].replaceChildren(...rows.map((r) => rotular("tabla-casos", el("tr", {},
      el("td", {}, r.pregunta),
      el("td", {}, r.esperados.length ? el("span", { class: "ids" }, r.esperados.join(", ")) : "—"),
      el("td", {}, ids(r.recuperados, r.esperados), el("br"), el("span", { class: "puntaje" }, `similitud ${num(r.puntaje)}`)),
      el("td", {}, r.oracion),
      el("td", {}, el("span", { class: `etiqueta-resultado r-${r.resultado}` }, OUTCOMES[r.resultado]))))));
    $("f-estado").textContent = `${rows.length} preguntas`;
  };
  select.addEventListener("change", draw);
  draw();
}

main().catch((error) => { $("intro").textContent = `No se pudieron cargar los resultados (${error.message}).`; });
