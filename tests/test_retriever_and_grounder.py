"""Tests for hybrid retrieval, abstention gate, and citation grounding verification."""

from app.config import Settings
from app.models import QueryRequest
from app.rag.grounder import verify_and_ground
from app.rag.pipeline import SahayakRAGPipeline
from app.rag.retriever import RetrievedChunk


def _make_pipeline() -> SahayakRAGPipeline:
    return SahayakRAGPipeline(Settings())


def test_retrieves_section_3p_and_3e_for_polyherbal_patent_query():
    pipeline = _make_pipeline()
    res = pipeline.query(
        QueryRequest(
            query="Can I patent a polyherbal Ayurvedic formulation under Section 3(p) and Section 3(e)?",
            provider="local",
        )
    )
    assert res.grounding.abstained is False
    assert res.grounding.hallucination_risk == "low"
    assert res.grounding.grounding_score >= 0.72
    section_refs = [c.section_ref for c in res.citations]
    assert any("3(p)" in s for s in section_refs)
    assert any("3(e)" in s for s in section_refs)
    assert "[SRC-1]" in res.answer


def test_hindi_query_retrieves_nba_and_responds_in_hindi():
    pipeline = _make_pipeline()
    res = pipeline.query(
        QueryRequest(
            query="आयुर्वेदिक आविष्कार पर पेटेंट के लिए NBA धारा 6 और Form III की क्या आवश्यकता है?",
            language="auto",
            provider="local",
        )
    )
    assert res.query_analysis.detected_language == "hi"
    assert res.query_analysis.response_language == "hi"
    assert res.grounding.abstained is False
    assert any("Section 6" in c.section_ref or "NBA" in c.section_ref for c in res.citations)
    assert res.grounding.verified_claims >= 1


def test_hinglish_query_triggers_bilingual_response():
    pipeline = _make_pipeline()
    res = pipeline.query(
        QueryRequest(
            query="Ayurvedic proprietary medicine licensing ke liye Rule 158(B) aur Schedule T GMP kya hai?",
            language="auto",
            provider="local",
        )
    )
    assert res.query_analysis.detected_language == "hi-latn"
    assert res.query_analysis.response_language == "bilingual"
    assert res.grounding.abstained is False
    assert any("158(B)" in c.section_ref for c in res.citations)


def test_abstention_gate_blocks_out_of_domain_query():
    pipeline = _make_pipeline()
    res = pipeline.query(
        QueryRequest(
            query="What is the weather forecast in Mumbai and how do I bake a chocolate cake?",
            provider="local",
            strict_grounding=True,
        )
    )
    assert res.grounding.abstained is True
    assert res.grounding.hallucination_risk == "abstained"
    assert res.citations == []
    assert "abstaining" in res.answer.lower() or "cannot answer" in res.answer.lower()


def test_citation_verifier_strips_fabricated_citation_ids():
    pipeline = _make_pipeline()
    analyzed = pipeline.multilingual.analyze("Section 3(p) traditional knowledge")
    retrieved: list[RetrievedChunk] = pipeline.retriever.retrieve(analyzed, top_k=2)
    fake_answer = (
        "Under Section 3(p) of the Patents Act, traditional knowledge is not patentable in India [SRC-1]. "
        "This bogus sentence cites a nonexistent source [SRC-99]."
    )
    cleaned, report = verify_and_ground(fake_answer, retrieved)
    assert "[SRC-99]" not in cleaned
    assert "[SRC-99]" in report.invalid_citations_removed
    assert report.verified_claims == 1
