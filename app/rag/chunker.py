"""Clause-aware legal & regulatory corpus loader and document chunker."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    title_hi: str
    section_ref: str
    heading: str
    heading_hi: str
    jurisdiction: str
    regime: str
    authority: str
    effective_year: str
    source_url: str
    text: str
    text_hi: str
    keywords: list[str] = field(default_factory=list)
    ayurvedic_relevance: str = ""
    is_custom: bool = False

    def searchable_text(self) -> str:
        """Combined bilingual field representation for indexing."""
        kw = " ".join(self.keywords)
        return (
            f"{self.title} {self.title_hi} {self.section_ref} "
            f"{self.heading} {self.heading_hi} {self.jurisdiction} {self.regime} "
            f"{self.text} {self.text_hi} {self.ayurvedic_relevance} {kw}"
        )


@dataclass
class DocumentMetadata:
    doc_id: str
    title: str
    title_hi: str
    jurisdiction: str
    regime: str
    authority: str
    effective_year: str
    clause_count: int
    source_url: str
    is_custom: bool = False


def load_seeded_corpus(corpus_dir: Path) -> tuple[list[DocumentChunk], list[DocumentMetadata]]:
    """Load all structured legal/regulatory JSON files from corpus_dir."""
    chunks: list[DocumentChunk] = []
    docs: list[DocumentMetadata] = []

    if not corpus_dir.exists():
        return chunks, docs

    for path in sorted(corpus_dir.glob("*.json")):
        if "glossary" in path.name.lower():
            continue
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        doc_id = raw["doc_id"]
        clauses = raw.get("clauses", [])
        docs.append(
            DocumentMetadata(
                doc_id=doc_id,
                title=raw["title"],
                title_hi=raw.get("title_hi", raw["title"]),
                jurisdiction=raw["jurisdiction"],
                regime=raw["regime"],
                authority=raw["authority"],
                effective_year=str(raw.get("effective_year", "")),
                clause_count=len(clauses),
                source_url=raw.get("source_url", ""),
                is_custom=False,
            )
        )
        for idx, clause in enumerate(clauses):
            clause_id = clause.get("clause_id", f"clause_{idx+1}")
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::{clause_id}",
                    doc_id=doc_id,
                    title=raw["title"],
                    title_hi=raw.get("title_hi", raw["title"]),
                    section_ref=clause.get("section_ref", f"Clause {idx+1}"),
                    heading=clause.get("heading", raw["title"]),
                    heading_hi=clause.get("heading_hi", clause.get("heading", raw["title"])),
                    jurisdiction=raw["jurisdiction"],
                    regime=raw["regime"],
                    authority=raw["authority"],
                    effective_year=str(raw.get("effective_year", "")),
                    source_url=raw.get("source_url", ""),
                    text=clause["text"],
                    text_hi=clause.get("text_hi", ""),
                    keywords=clause.get("keywords", []),
                    ayurvedic_relevance=clause.get("ayurvedic_relevance", ""),
                    is_custom=False,
                )
            )
    return chunks, docs


def chunk_custom_document(
    *,
    title: str,
    title_hi: str,
    jurisdiction: str,
    regime: str,
    authority: str,
    effective_year: str,
    section_ref: str,
    source_url: str,
    content: str,
    max_words: int = 180,
    overlap_words: int = 30,
) -> tuple[list[DocumentChunk], DocumentMetadata]:
    """Split user-provided regulatory/legal text into bounded, metadata-preserving chunks."""
    doc_id = f"custom_{uuid.uuid4().hex[:10]}"
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", content.strip()) if p.strip()]
    if not paragraphs:
        paragraphs = [content.strip()]

    text_blocks: list[str] = []
    current_words: list[str] = []
    for para in paragraphs:
        words = para.split()
        if len(current_words) + len(words) <= max_words:
            current_words.extend(words)
        else:
            if current_words:
                text_blocks.append(" ".join(current_words))
                current_words = current_words[-overlap_words:] if overlap_words > 0 else []
            # If single paragraph exceeds max_words, slice cleanly
            if len(words) > max_words:
                step = max(max_words - overlap_words, 40)
                for start in range(0, len(words), step):
                    slice_words = words[start : start + max_words]
                    if slice_words:
                        text_blocks.append(" ".join(slice_words))
                current_words = []
            else:
                current_words.extend(words)

    if current_words:
        text_blocks.append(" ".join(current_words))

    chunks: list[DocumentChunk] = []
    for idx, block in enumerate(text_blocks, start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}::chunk_{idx}",
                doc_id=doc_id,
                title=title,
                title_hi=title_hi or title,
                section_ref=f"{section_ref} (Part {idx})" if len(text_blocks) > 1 else section_ref,
                heading=title,
                heading_hi=title_hi or title,
                jurisdiction=jurisdiction,
                regime=regime,
                authority=authority,
                effective_year=effective_year,
                source_url=source_url,
                text=block,
                text_hi="",
                keywords=[],
                ayurvedic_relevance="User-uploaded regulatory or IP reference document.",
                is_custom=True,
            )
        )

    meta = DocumentMetadata(
        doc_id=doc_id,
        title=title,
        title_hi=title_hi or title,
        jurisdiction=jurisdiction,
        regime=regime,
        authority=authority,
        effective_year=effective_year,
        clause_count=len(chunks),
        source_url=source_url,
        is_custom=True,
    )
    return chunks, meta
