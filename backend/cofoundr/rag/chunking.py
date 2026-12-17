"""Text extraction and structure-aware chunking.

Legal texts are split on their natural units (Article / Art. / Chapitre / Titre /
numbered headings) before packing into chunks, so an article is rarely cut in two.
Page numbers are preserved for citations.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(
    r"(?m)^(?=\s*(?:Art(?:icle)?\.?\s*\d+|Article\s+(?:premier|\d+)|CHAPITRE|Chapitre|TITRE|Titre|Section\s+\d+|\d{1,2}\.\s+[A-ZÉÈÀ]|الفصل|الباب))"
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    position: int


def extract_pages(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return [page.get_text("text") for page in doc]
    if suffix in (".txt", ".md"):
        return [path.read_text(encoding="utf-8", errors="ignore")]
    if suffix == ".docx":
        try:
            import docx  # python-docx (optional)
        except ImportError as exc:
            raise ValueError("Install python-docx to ingest .docx files") from exc
        return ["\n".join(p.text for p in docx.Document(str(path)).paragraphs)]
    raise ValueError(f"Unsupported file type: {suffix}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ")
    text = re.sub(r"-\n(?=[a-zà-ü])", "", text)        # de-hyphenate line breaks
    text = re.sub(r"(?m)^\s*(Page|page)\s+\d+(\s*/\s*\d+)?\s*$", "", text)  # page footers
    text = re.sub(r"(?m)^.*\s[—-]\s.*\s[—-]\sv[\d.]+\s*$", "", text)        # running document footers
    text = re.sub(r"(?m)^Document \S+ · version .*$", "", text)                 # internal document header line
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _units(page_text: str) -> list[str]:
    parts = [p.strip() for p in HEADING.split(page_text) if p and p.strip()]
    return parts or [page_text]


def chunk_document(doc_id: str, pages: list[str], size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    pos = 0
    for page_no, raw in enumerate(pages, start=1):
        text = normalize(raw)
        if len(text) < 30:
            continue
        buf = ""
        for unit in _units(text):
            if len(buf) + len(unit) + 1 <= size:
                buf = f"{buf}\n{unit}".strip()
                continue
            if buf:
                chunks.append(Chunk(f"{doc_id}::p{page_no}::{pos}", doc_id, page_no, buf, pos))
                pos += 1
            # unit longer than size -> sliding window on sentences
            while len(unit) > size:
                cut = unit.rfind(". ", 0, size)
                cut = cut + 1 if cut > size * 0.5 else size
                chunks.append(Chunk(f"{doc_id}::p{page_no}::{pos}", doc_id, page_no, unit[:cut].strip(), pos))
                pos += 1
                unit = unit[max(cut - overlap, 1):]
            buf = unit
        if buf:
            chunks.append(Chunk(f"{doc_id}::p{page_no}::{pos}", doc_id, page_no, buf, pos))
            pos += 1
    return chunks


def guess_doc_type(title: str, text: str) -> str:
    t = f"{title} {text[:1500]}".lower()
    rules = [("decree", ["décret", "decree", "أمر حكومي"]), ("circular", ["circulaire", "circular"]), ("law", ["loi n°", "loi organique", "law no", "قانون"]),
             ("contract", ["agreement", "contrat", "conditions générales"]), ("invoice", ["facture n°", "invoice no"]),
             ("financial_report", ["board report", "bilan", "rapport financier", "income statement"]), ("policy", ["politique", "policy"]),
             ("business_plan", ["business plan"])]
    for label, kws in rules:
        if any(k in t for k in kws):
            return label
    return "other"


def guess_language(text: str) -> str:
    sample = text[:3000]
    if sum(1 for c in sample if "؀" <= c <= "ۿ") > len(sample) * 0.2:
        return "ar"
    fr = len(re.findall(r"\b(le|la|les|des|du|est|et|pour|dans|une)\b", sample.lower()))
    en = len(re.findall(r"\b(the|and|of|is|for|in|to|with|a)\b", sample.lower()))
    return "fr" if fr >= en else "en"
