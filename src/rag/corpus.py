"""Download Argentine labor laws from InfoLEG and split them into one record per article.

Usage: `python -m rag.corpus [--offline]` (with `PYTHONPATH=src`).
Writes `data/processed/articulos.jsonl` and `data/processed/fuentes.json` (URL, date, SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

BASE = "http://servicios.infoleg.gob.ar/infolegInternet/anexos/"
# Ley 25.323 (doubled severance for unregistered work) is left out on purpose: art. 100 of Ley 27.742
# (B.O. 8/7/2024) repealed it in full, and InfoLEG only publishes its original text.
SOURCES = [
    {"id": "lct", "ley": "LCT", "nombre": "Ley 20.744 de Contrato de Trabajo (texto ordenado y actualizado)",
     "url": BASE + "25000-29999/25552/texact.htm"},
    {"id": "ley24013", "ley": "Ley 24.013", "nombre": "Ley 24.013 Nacional de Empleo (texto actualizado)",
     "url": BASE + "0-4999/412/texact.htm"},
    {"id": "ley11544", "ley": "Ley 11.544", "nombre": "Ley 11.544 de jornada de trabajo (texto actualizado)",
     "url": BASE + "60000-64999/63368/texact.htm"},
]

HEADING = re.compile(
    # The number must be followed by a period or a dash, so in-text references ("Artículo 44 de la Ley") never match.
    r"^(?:ART[IÍ]CULO|Art[ií]culo|Art\.)\s*(\d+)\s*[°º]?\s*(bis|ter|quater)?\s*(?:\.\s*[—–-]?|[—–-])\s*(.*)$", re.S
)
SECTION = re.compile(r"^(LIBRO|T[IÍ]TULO|CAP[IÍ]TULO|SECCI[OÓ]N)\s+([IVXLC]+|\d+|[ÚU]NIC[OA])\b\.?$", re.I)
SECTION_LEVEL = {"LIBRO": 0, "TITULO": 1, "TÍTULO": 1, "CAPITULO": 2, "CAPÍTULO": 2, "SECCION": 3, "SECCIÓN": 3}
# End of the law text: InfoLEG annexes, enactment formula and signatures.
STOP = re.compile(
    r"^(Antecedentes Normativos|Textos relacionados|DADA EN LA SALA|«?REGISTRAD[OA] BAJO|Por tanto:|NOTA: Los textos)",
    re.I,
)
# Signatures glued to the last article in the same paragraph: "Comuníquese al Poder Ejecutivo. -ALBERTO R PIERRI.-LUIS..."
SIGNATURES = re.compile(r"\s+-\s*[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ.]+(?: [A-ZÁÉÍÓÚÑ.]+)+\.?\s*-.*$", re.S)
# InfoLEG amendment notes: "(Artículo sustituido por art. 2° de la Ley N° 25.877 B.O. 19/3/2004)", "( Artículo derogado ...)".
NOTE = re.compile(r"\(\s*[^()]*(?:derog|sustitu|incorpor|B\.O\.)[^()]*\)", re.I)
MAX_TITLE_WORDS = 8


@dataclass(frozen=True)
class Article:
    ley: str
    numero: str
    titulo: str
    texto: str
    seccion: str
    derogado: bool

    @property
    def cita(self) -> str:
        return f"{self.ley}, art. {self.numero}"

    @property
    def id(self) -> str:
        return f"{self.ley} art. {self.numero}"


def _paragraphs(page: bytes) -> list[str]:
    text = page.decode("cp1252", errors="strict")
    text = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", text)
    text = re.sub(r"(?i)<\s*(br|/p|/div|/h\d|/li|/tr|p|div|h\d|li|tr)\b[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).replace("\xa0", " ")
    # A paragraph is a block between tags; line breaks inside it are just wrapping in the source HTML.
    blocks = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:ART[IÍ]CULO|Art[ií]culo|Art\.)\s*\d)", text):
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            blocks.append(block)
    return blocks


def _split_title(body: str) -> tuple[str, str]:
    """InfoLEG titles are a short first sentence ("Período de prueba.") followed by the article text."""
    match = re.match(r"^([^.()]{2,120}?)\.\s+(\S.*)$", body, re.S)
    if match and len(match.group(1).split()) <= MAX_TITLE_WORDS and match.group(1)[0].isupper():
        return match.group(1).strip(), match.group(2).strip()
    return "", body.strip()


def _looks_like_title(block: str) -> bool:
    return (block.endswith(".") and not block.startswith("(") and block[0].isupper()
            and len(block.split()) <= MAX_TITLE_WORDS + 4)


def _is_derogated(text: str) -> bool:
    without_notes = NOTE.sub("", text).strip(" .-—")
    return len(without_notes) < 15 and "derog" in text.lower()


def parse_law(page: bytes, ley: str) -> list[Article]:
    articles: list[dict] = []
    sections: dict[int, str] = {}
    pending_section: tuple[int, str] | None = None

    for block in _paragraphs(page):
        if STOP.match(block):
            break
        section = SECTION.match(block)
        if section:
            level = SECTION_LEVEL.get(section.group(1).upper(), 3)
            sections = {k: v for k, v in sections.items() if k < level}
            sections[level] = block
            pending_section = (level, block)
            continue
        if pending_section and not HEADING.match(block):
            level, label = pending_section
            sections[level] = f"{label} · {block}"
            pending_section = None
            continue
        pending_section = None

        heading = HEADING.match(block)
        if heading:
            numero = heading.group(1) + (f" {heading.group(2).lower()}" if heading.group(2) else "")
            articles.append({"ley": ley, "numero": numero, "texto": [heading.group(3).strip()],
                             "seccion": " › ".join(sections[k] for k in sorted(sections))})
        elif articles:
            articles[-1]["texto"].append(block)

    if articles:
        last = articles[-1]["texto"]
        last[-1] = SIGNATURES.sub("", last[-1])

    out = []
    for a in articles:
        blocks = [t for t in a["texto"] if t]
        titulo = ""
        if len(blocks) > 1 and _looks_like_title(blocks[0]):
            # Title in its own paragraph: a short sentence ending in a period, followed by the article body.
            titulo, blocks = blocks[0].rstrip(".").strip(), blocks[1:]
        elif blocks:
            # Title and body in the same paragraph: "Período de prueba. El contrato se entenderá..."
            titulo, blocks[0] = _split_title(blocks[0])
        texto = "\n".join(blocks)
        out.append(Article(a["ley"], a["numero"], titulo, texto, a["seccion"], _is_derogated(texto)))
    return out


def download(source: dict, raw: Path = RAW) -> dict:
    raw.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(source["url"], headers={"User-Agent": "Mozilla/5.0 (portfolio research)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
        last_modified = response.headers.get("Last-Modified")
    (raw / f"{source['id']}.htm").write_bytes(body)
    return {**source, "last_modified": last_modified, "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def build(offline: bool = False, raw: Path = RAW, processed: Path = PROCESSED) -> list[Article]:
    processed.mkdir(parents=True, exist_ok=True)
    meta_path = processed / "fuentes.json"
    previous = {m["id"]: m for m in json.loads(meta_path.read_text(encoding="utf-8"))} if meta_path.exists() else {}

    metas, articles = [], []
    for source in SOURCES:
        if offline:
            body = (raw / f"{source['id']}.htm").read_bytes()
            meta = previous.get(source["id"]) or {**source, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        else:
            meta = download(source, raw)
            body = (raw / f"{source['id']}.htm").read_bytes()
        parsed = parse_law(body, source["ley"])
        metas.append({**meta, "articulos": len(parsed), "derogados": sum(a.derogado for a in parsed)})
        articles += parsed

    with (processed / "articulos.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for a in articles:
            fh.write(json.dumps({"id": a.id, "cita": a.cita, **asdict(a)}, ensure_ascii=False) + "\n")
    meta_path.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")
    return articles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="reuse the files already in data/raw")
    args = parser.parse_args()
    articles = build(offline=args.offline)
    for law in dict.fromkeys(a.ley for a in articles):
        part = [a for a in articles if a.ley == law]
        print(f"{law}: {len(part)} artículos ({sum(a.derogado for a in part)} derogados)")


if __name__ == "__main__":
    main()
