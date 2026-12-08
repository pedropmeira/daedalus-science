"""Base de conhecimento local + busca opcional no arXiv.

As notas em knowledge/notes/*.md contêm princípios gerais (métodos, simetrias,
análise dimensional) — NÃO as respostas dos problemas de benchmark. Assim a
redescoberta continua sendo um teste honesto.
"""
from __future__ import annotations

import re
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

NOTES_DIR = Path(__file__).parent / "notes"


@dataclass
class Snippet:
    source: str
    title: str
    text: str
    score: float


def _norm(s: str) -> set[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return {w for w in re.findall(r"[a-z0-9]+", s) if len(w) > 2}


def search_notes(query: str, top_k: int = 3) -> list[Snippet]:
    q = _norm(query)
    out = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        kw_line = next((l for l in text.splitlines() if l.lower().startswith("palavras-chave:")), "")
        score = len(q & _norm(text)) + 2 * len(q & _norm(kw_line))
        if score > 0:
            body = "\n".join(l for l in text.splitlines()[1:] if not l.lower().startswith("palavras-chave:")).strip()
            out.append(Snippet(f"notes/{path.name}", title, body, float(score)))
    out.sort(key=lambda s: -s.score)
    return out[:top_k]


def search_arxiv(query: str, max_results: int = 3, timeout: int = 15) -> list[Snippet]:
    """Consulta a API pública do arXiv. Falhas de rede retornam lista vazia."""
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{query}", "start": 0, "max_results": max_results})
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            root = ET.fromstring(resp.read())
    except Exception:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in root.findall("a:entry", ns):
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
        link = entry.findtext("a:id", "", ns)
        out.append(Snippet(link, title, summary[:800], 0.0))
    return out
