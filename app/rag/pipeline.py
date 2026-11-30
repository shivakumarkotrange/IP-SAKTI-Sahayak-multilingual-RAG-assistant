"""End-to-end Sahayak RAG orchestrator."""

from __future__ import annotations

import time
from threading import Lock

from app.config import Settings
from app.models import (
    CitationSource,
    CorpusDocumentSummary,
    CustomDocumentRequest,
    GroundingReport,
    IngestResponse,
    QueryAnalysis,
    QueryRequest,
    QueryResponse,
)
from app.rag.chunker import (
    DocumentChunk,
    DocumentMetadata,
    chunk_custom_document,
    load_seeded_corpus,
)
from app.rag.generator import generate_answer
from app.rag.grounder import (
    build_abstention_message,
    should_abstain,
    verify_and_ground,
)
from app.rag.multilingual import MultilingualProcessor
from app.rag.retriever import HybridRetriever


class SahayakRAGPipeline:
    """Thread-safe multilingual RAG pipeline with dynamic document ingestion."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = Lock()
        glossary_path = settings.corpus_dir / "ayurveda_multilingual_glossary.json"
        self.multilingual = MultilingualProcessor(glossary_path)
        self.chunks, self.documents = load_seeded_corpus(settings.corpus_dir)
        self.retriever = HybridRetriever(self.chunks)

    def list_documents(self) -> list[CorpusDocumentSummary]:
        with self._lock:
            return [
                CorpusDocumentSummary(
                    doc_id=d.doc_id,
                    title=d.title,
                    title_hi=d.title_hi,
                    jurisdiction=d.jurisdiction,
                    regime=d.regime,
                    authority=d.authority,
                    effective_year=d.effective_year,
                    clause_count=d.clause_count,
                    source_url=d.source_url,
                    is_custom=d.is_custom,
                )
                for d in self.documents
            ]

    def available_jurisdictions(self) -> list[str]:
        with self._lock:
            return sorted({d.jurisdiction for d in self.documents})

    def available_regimes(self) -> list[str]:
        with self._lock:
            return sorted({d.regime for d in self.documents})

    def ingest_custom_document(self, req: CustomDocumentRequest) -> IngestResponse:
        new_chunks, meta = chunk_custom_document(
            title=req.title,
            title_hi=req.title_hi,
            jurisdiction=req.jurisdiction,
            regime=req.regime,
            authority=req.authority,
            effective_year=req.effective_year,
            section_ref=req.section_ref,
            source_url=req.source_url,
            content=req.content,
        )
        with self._lock:
            self.chunks.extend(new_chunks)
            self.documents.append(meta)
            self.retriever.rebuild(self.chunks)
            total = len(self.chunks)
        return IngestResponse(
            doc_id=meta.doc_id,
            chunks_added=len(new_chunks),
            total_chunks=total,
            message=f"Indexed '{meta.title}' into {len(new_chunks)} searchable clause chunks.",
        )

    def query(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        analyzed = self.multilingual.analyze(req.query, requested_language=req.language)

        with self._lock:
            retrieved = self.retriever.retrieve(
                analyzed,
                top_k=req.top_k,
                jurisdiction=req.jurisdiction,
                regime=req.regime,
            )

        analysis_model = QueryAnalysis(
            detected_language=analyzed.detected_language,
            response_language=analyzed.response_language,
            normalized_query=analyzed.normalized_query,
            expanded_terms=analyzed.expanded_terms[:20],
            matched_glossary=analyzed.matched_glossary,
            inferred_regimes=analyzed.inferred_regimes,
        )

        abstain, abstain_reason = should_abstain(retrieved, self.settings.min_relevance)
        if req.strict_grounding and abstain:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return QueryResponse(
                answer=build_abstention_message(req.query, analyzed.response_language),
                mode_used="abstention-gate",
                query_analysis=analysis_model,
                citations=[],
                grounding=GroundingReport(
                    abstained=True,
                    abstention_reason=abstain_reason,
                    hallucination_risk="abstained",
                    grounding_score=1.0,
                    citation_coverage=1.0,
                    total_claims=0,
                    verified_claims=0,
                ),
                latency_ms=elapsed,
            )

        raw_answer, mode_used = generate_answer(
            self.settings,
            analyzed,
            retrieved,
            provider_override=req.provider,
        )
        verified_answer, grounding_report = verify_and_ground(raw_answer, retrieved)

        citations: list[CitationSource] = []
        for idx, item in enumerate(retrieved, start=1):
            c: DocumentChunk = item.chunk
            citations.append(
                CitationSource(
                    citation_id=f"SRC-{idx}",
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    title_hi=c.title_hi,
                    section_ref=c.section_ref,
                    heading=c.heading,
                    heading_hi=c.heading_hi,
                    jurisdiction=c.jurisdiction,
                    regime=c.regime,
                    authority=c.authority,
                    effective_year=c.effective_year,
                    source_url=c.source_url,
                    excerpt=c.text,
                    excerpt_hi=c.text_hi,
                    ayurvedic_relevance=c.ayurvedic_relevance,
                    relevance_score=item.relevance_score,
                    bm25_score=item.bm25_score,
                    tfidf_score=item.tfidf_score,
                    dense_score=item.dense_score,
                )
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return QueryResponse(
            answer=verified_answer,
            mode_used=mode_used,
            query_analysis=analysis_model,
            citations=citations,
            grounding=grounding_report,
            latency_ms=elapsed,
        )
