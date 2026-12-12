// Evaluates the static demo inside a real browser (headless Edge or Chrome, through the DevTools protocol).
// The browser runs the quantized model on WebAssembly, whose int8 math differs slightly from onnxruntime on the
// CPU, so the published numbers come from here: every test question goes through the page's own engine and the
// raw answers are written for `python -m rag.evaluate`, which computes the metrics.
// Usage: node scripts/evaluar_navegador.mjs <url-of-served-site> <path-to-browser> <output.json>
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { writeFileSync } from "node:fs";

const [url, browser, output] = process.argv.slice(2);
const port = 9333;
const profile = mkdtempSync(join(tmpdir(), "verificar-"));
const proc = spawn(browser, ["--headless=new", "--disable-gpu", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let target;
for (let i = 0; i < 50 && !target; i++) {
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch { await sleep(200); }
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let seq = 0;
const pending = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); pending.get(m.id)?.(m); pending.delete(m.id); });
const send = (method, params = {}) => new Promise((r) => { const id = ++seq; pending.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;

let code = 1;
try {
  await send("Page.navigate", { url });
  const t0 = Date.now();
  let ready = false;
  while (!ready && Date.now() - t0 < 600000) {
    await sleep(1000);
    const s = await evaluate("JSON.stringify({ready: !!window.__asistente?.ready, error: window.__asistente?.error ?? null})");
    const parsed = s ? JSON.parse(s) : {};
    if (parsed.error) throw new Error(parsed.error);
    ready = parsed.ready;
  }
  if (!ready) throw new Error("el modelo no cargó en 10 minutos");
  console.log(`modelo listo en ${Math.round((Date.now() - t0) / 1000)} s`);
  const questions = await evaluate("fetch('datos/preguntas.json').then(r => r.json())");
  const respuestas = {};
  const tiempos = [];
  for (const [i, q] of questions.entries()) {
    const t = Date.now();
    respuestas[q.id] = await evaluate(`window.__asistente.raw(${JSON.stringify(q.pregunta)}, ${JSON.stringify(q.articulos_esperados[0] ?? null)})`);
    tiempos.push(Date.now() - t);
    if ((i + 1) % 10 === 0) console.log(`${i + 1} de ${questions.length}`);
  }
  const navegador = await evaluate("navigator.userAgent");
  const ordenados = [...tiempos].sort((a, b) => a - b);
  const ms = { primera: tiempos[0], mediana: ordenados[Math.floor(ordenados.length / 2)], maxima: ordenados.at(-1) };
  console.log(`ms por pregunta (respuesta + oración dentro del artículo esperado): ${JSON.stringify(ms)}`);
  writeFileSync(output, JSON.stringify({ navegador, fecha: new Date().toISOString(), ms_por_pregunta: ms, respuestas }, null, 1));
  console.log(`${Object.keys(respuestas).length} respuestas guardadas en ${output}`);
  code = 0;
} catch (error) {
  console.log("ERROR", error.message);
} finally {
  ws.close();
  proc.kill();
  await sleep(500);
  try { rmSync(profile, { recursive: true, force: true }); } catch {}
  process.exit(code);
}
