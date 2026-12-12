"""Build the static demo (runs in the visitor's browser) and its evaluation page for GitHub Pages.

Usage: `python -m rag.static_site [--out site]` after `python -m rag.corpus` and `python -m rag.evaluate`.
Copies `web/` and writes the data the page needs:
- `datos/articulos.json`: the articles in force, in the same order as the vectors;
- `datos/vectores.bin`: their vectors (float32, built once with the full model);
- `datos/oraciones.json` and `datos/oraciones.bin`: every sentence and its vector, so the page embeds only the question;
- `datos/meta.json`: model, threshold, sources and the vector layout;
- `datos/resultados.json`: the evaluation shown in `evaluacion.html`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from rag.corpus import PROCESSED, ROOT
from rag.extract import load_demo
from rag.retrieval import EMBEDDING_MODEL

WEB = ROOT / "web"
EVAL = ROOT / "eval"
# Example buttons: test questions the browser evaluation answered right (q14, q22, q05, q23, q40) and one it
# correctly refused as out of scope (q51). The failures are listed on the evaluation page, not hidden.
EXAMPLES = [
    "¿Cuántas horas por día y por semana se puede trabajar como máximo?",
    "Me nació un hijo, ¿cuántos días de licencia me corresponden?",
    "¿Cuánto dura el período de prueba de un empleado nuevo contratado por tiempo indeterminado?",
    "Me enfermé y mi antigüedad es de dos años, ¿cuánto tiempo me tienen que seguir pagando el sueldo?",
    "¿Por cuánto tiempo debo guardar los recibos de sueldo?",
    "¿Debo retener Impuesto a las Ganancias sobre el sueldo de mis empleados?",
]


def write_site(out: Path) -> Path:
    retriever = load_demo()
    results = json.loads((EVAL / "resultados.json").read_text(encoding="utf-8"))
    sources = json.loads((PROCESSED / "fuentes.json").read_text(encoding="utf-8"))

    # Empty the folder instead of deleting it, so a local preview server can keep it open.
    for child in out.glob("*") if out.exists() else []:
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    data = out / "datos"
    data.mkdir(exist_ok=True)

    articles = [{"id": a.id, "cita": a.cita, "titulo": a.titulo, "seccion": a.seccion, "texto": a.texto}
                for a in retriever.articles]
    (data / "articulos.json").write_text(json.dumps(articles, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    vectors = np.ascontiguousarray(retriever._vectors, dtype="<f4")
    (data / "vectores.bin").write_bytes(vectors.tobytes())
    # Every sentence with the row of its article, and its vector: the page only embeds the question.
    sentences = [[row, text] for row, a in enumerate(retriever.articles) for text in retriever.sentences[a.id][0]]
    sentence_vectors = np.ascontiguousarray(np.vstack([retriever.sentences[a.id][1] for a in retriever.articles]), dtype="<f4")
    (data / "oraciones.json").write_text(json.dumps(sentences, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (data / "oraciones.bin").write_bytes(sentence_vectors.tobytes())
    meta = {
        "modelo": EMBEDDING_MODEL,
        "dtype_pregunta": "q8",
        "vectores": {"filas": int(vectors.shape[0]), "dimension": int(vectors.shape[1]), "tipo": "float32 little-endian"},
        "oraciones": {"filas": int(sentence_vectors.shape[0]), "modelo_documentos": "completo"},
        "umbral": results["respuestas"]["umbral"],
        "fuentes": [{k: s.get(k) for k in ("ley", "nombre", "url", "last_modified", "downloaded_at", "sha256", "articulos", "derogados")}
                    for s in sources],
    }
    (data / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (data / "resultados.json").write_text(json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    (data / "ejemplos.json").write_text(json.dumps(EXAMPLES, ensure_ascii=False), encoding="utf-8")
    # The test questions, so scripts/evaluar_navegador.mjs can run them through the real page.
    questions = [json.loads(line) for line in (EVAL / "preguntas.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    (data / "preguntas.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    print(f"Sitio estático en {write_site(args.out)}")


if __name__ == "__main__":
    main()
