"""Pydantic request and response schemas for IP-SAKTI Sahayak."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


LanguageChoice = Literal["auto", "en", "hi", "bilingual"]
ProviderChoice = Literal["auto", "local", "gemini", "openai"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000, description="User question in English, Hindi, or Hinglish")
    language: LanguageChoice = Field(default="auto", description="Preferred response language")
    jurisdiction: str | None = Field(default=None, description="Optional jurisdiction filter (e.g., India, International)")
    regime: str | None = Field(default=None, description="Optional regulatory/IP regime filter")
    top_k: int = Field(default=5, ge=1, le=10)
    provider: ProviderChoice = Field(default="auto", description="LLM backend override")
    strict_grounding: bool = Field(default=True, description="Enable abstention gate and citation verification")


class CitationSource(BaseModel):
    citation_id: str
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
    excerpt: str
    excerpt_hi: str
    ayurvedic_relevance: str
    relevance_score: float
    bm25_score: float
    tfidf_score: float
    dense_score: float = 0.0


class ClaimAudit(BaseModel):
    sentence: str
    cited_ids: list[str]
    supported: bool
    support_score: float
    issue: str | None = None


class GroundingReport(BaseModel):
    abstained: bool
    abstention_reason: str | None = None
    hallucination_risk: Literal["low", "medium", "high", "abstained"]
    grounding_score: float
    citation_coverage: float
    total_claims: int
    verified_claims: int
    invalid_citations_removed: list[str] = Field(default_factory=list)
    claim_audits: list[ClaimAudit] = Field(default_factory=list)


class QueryAnalysis(BaseModel):
    detected_language: Literal["en", "hi", "hi-latn"]
    response_language: Literal["en", "hi", "bilingual"]
    normalized_query: str
    expanded_terms: list[str]
    matched_glossary: dict[str, list[str]]
    inferred_regimes: list[str]


class QueryResponse(BaseModel):
    answer: str
    mode_used: str
    query_analysis: QueryAnalysis
    citations: list[CitationSource]
    grounding: GroundingReport
    latency_ms: float


class CustomDocumentRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=250)
    title_hi: str = Field(default="")
    jurisdiction: str = Field(default="Custom / User-Uploaded")
    regime: str = Field(default="Custom Regulatory Document")
    authority: str = Field(default="User Provided")
    effective_year: str = Field(default="2026")
    section_ref: str = Field(default="Uploaded Clause")
    source_url: str = Field(default="")
    content: str = Field(..., min_length=20, max_length=50000)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_added: int
    total_chunks: int
    message: str


class CorpusDocumentSummary(BaseModel):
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


class HealthResponse(BaseModel):
    status: str
    active_provider: str
    total_documents: int
    total_chunks: int
    supported_languages: list[str]
    available_jurisdictions: list[str]
    available_regimes: list[str]
