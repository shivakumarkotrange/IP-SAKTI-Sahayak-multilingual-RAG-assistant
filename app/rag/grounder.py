"""Hallucination-control, abstention gate, and sentence-level citation verifier."""

from __future__ import annotations

import re

from app.models import ClaimAudit, GroundingReport
from app.rag.multilingual import tokenize_multilingual
from app.rag.retriever import RetrievedChunk

CITE_TAG_RE = re.compile(r"\[SRC-(\d+)\]")

STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in",
    "for", "on", "with", "by", "as", "at", "from", "that", "this", "it", "be",
    "under", "per", "may", "can", "must", "not", "no", "if", "any", "all",
    "के", "का", "की", "को", "में", "से", "पर", "और", "या", "है", "हैं", "होता",
    "लिए", "यह", "वह", "एक", "भी", "तथा", "एवं", "द्वारा", "अनुसार", "किया",
}


def should_abstain(
    retrieved: list[RetrievedChunk],
    min_relevance: float,
) -> tuple[bool, str | None]:
    """Abstain if no chunk clears minimum lexical-semantic evidence."""
    if not retrieved:
        return True, "No matching provisions found in the indexed Ayurveda IP & regulatory corpus."
    top = retrieved[0]
    if top.relevance_score < min_relevance or (top.bm25_score < 2.2 and top.tfidf_score < 0.09):
        return (
            True,
            f"Top retrieved relevance ({top.relevance_score:.2f}, BM25={top.bm25_score:.2f}, TF-IDF={top.tfidf_score:.2f}) "
            f"is below the grounding threshold ({min_relevance:.2f}); refusing to speculate beyond verified sources.",
        )
    return False, None


def build_abstention_message(query: str, response_language: str) -> str:
    """Return a clear, honest abstention response in the user's language."""
    if response_language == "hi":
        return (
            "सत्यापित स्रोतों में पर्याप्त प्रमाण न मिलने के कारण मैं इस प्रश्न का उत्तर अनुमान से नहीं दे सकता।\n\n"
            f"**आपका प्रश्न:** \"{query}\"\n\n"
            "**IP-SAKTI Sahayak केवल निम्नलिखित सत्यापित आयुर्वेद IP एवं विनियामक ढांचों पर आधारित स्रोत-उद्धृत मार्गदर्शन प्रदान करता है:**\n"
            "- भारतीय पेटेंट अधिनियम, 1970 (धारा 3(p), 3(e), 3(d), 3(j), 3(i), 10(4)(d)(ii))\n"
            "- पारंपरिक ज्ञान डिजिटल लाइब्रेरी (TKDL) एवं बायोपायरेसी रोकथाम\n"
            "- जैव विविधता अधिनियम, 2002 / संशोधन 2023 एवं NBA (Form I–IV, ABS)\n"
            "- औषधि एवं प्रसाधन सामग्री अधिनियम, 1940 व नियम 1945 (धारा 3(a)/3(h), नियम 158(B), अनुसूची T GMP, नियम 161, आयुर्वेद आहार 2022)\n"
            "- भौगोलिक संकेतक (GI) अधिनियम, ट्रेडमार्क अधिनियम, WIPO GRATK संधि (2024), नागोया प्रोटोकॉल और निर्यात (US FDA / EU THMPD)\n\n"
            "कृपया आयुर्वेदिक पेटेंट, लाइसेंसिंग, NBA स्वीकृति या विनियामक अनुपालन से जुड़ा प्रश्न पूछें या कस्टम दस्तावेज़ अपलोड करें।"
        )
    if response_language == "bilingual":
        return (
            "I cannot provide a verified answer because no retrieved statutory or regulatory source sufficiently supports this query (abstention triggered to prevent hallucination).\n\n"
            "सत्यापित स्रोतों में पर्याप्त प्रमाण न मिलने के कारण अनुमानित उत्तर नहीं दिया जा रहा है।\n\n"
            "**Covered Regimes / उपलब्ध विनियामक क्षेत्र:** Indian Patents Act (Sec 3(p)/3(e)/3(d)/10(4)(d)(ii)), TKDL, Biological Diversity Act & NBA (2002/2023), Drugs & Cosmetics Act / AYUSH (Sec 3(a)/3(h), Rule 158(B), Schedule T, Rule 161), FSSAI Ayurveda Aahara (2022), GI/Trademarks, WIPO GRATK Treaty (2024), Nagoya Protocol, and US/EU export pathways."
        )
    return (
        "I cannot answer this query from verified sources, so I am abstaining to prevent hallucination.\n\n"
        f"**Query:** \"{query}\"\n\n"
        "**IP-SAKTI Sahayak only answers within verified Ayurveda IP and regulatory regimes:**\n"
        "- **Indian Patents Act, 1970** (Sections 3(p), 3(e), 3(d), 3(j), 3(i), 10(4)(d)(ii), 25, 64)\n"
        "- **Traditional Knowledge Digital Library (TKDL)** & defensive prior-art protection\n"
        "- **Biological Diversity Act, 2002 & 2023 Amendment / NBA** (Sections 3, 6, 7, Form I–IV, ABS)\n"
        "- **Drugs & Cosmetics Act, 1940 & Rules 1945** (Sec 3(a)/3(h), Rule 158(B), Schedule T GMP, Rule 161, Schedule E(1), DMR Act, FSSAI Ayurveda Aahara 2022)\n"
        "- **Geographical Indications & Trademarks** + **International Regimes** (WIPO GRATK Treaty 2024, Nagoya Protocol, WTO TRIPS, US FDA DSHEA / EU THMPD)\n\n"
        "Try rephrasing within these domains, removing overly narrow filters, or uploading a relevant regulatory document."
    )


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in tokenize_multilingual(text)
        if len(tok) >= 2 and tok not in STOPWORDS
    }


def _split_claim_sentences(answer_text: str) -> list[tuple[str, list[int]]]:
    """Extract substantive sentences along with inherited line-level citation IDs."""
    lines = [ln.strip() for ln in answer_text.splitlines() if ln.strip()]
    claims: list[tuple[str, list[int]]] = []
    for line in lines:
        # Skip pure markdown headings or short separator labels
        if line.startswith("#") or line.startswith("---"):
            continue
        cleaned = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
        if len(cleaned) < 20:
            continue
        line_cites = [int(n) for n in CITE_TAG_RE.findall(cleaned)]
        # Split long paragraphs/bullets into sentences
        parts = re.split(r"(?<=[.!?।])\s+(?=[A-Z\u0900-\u097F*\[])", cleaned)
        for part in parts:
            part = part.strip()
            if len(part) >= 20:
                part_cites = [int(n) for n in CITE_TAG_RE.findall(part)]
                claims.append((part, part_cites if part_cites else line_cites))
    return claims


def verify_and_ground(
    answer_text: str,
    retrieved: list[RetrievedChunk],
) -> tuple[str, GroundingReport]:
    """Audit citations and claim support against retrieved chunks."""
    valid_max = len(retrieved)
    invalid_removed: list[str] = []

    def _sanitize_cite(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= valid_max:
            return match.group(0)
        tag = match.group(0)
        if tag not in invalid_removed:
            invalid_removed.append(tag)
        return ""

    sanitized_answer = CITE_TAG_RE.sub(_sanitize_cite, answer_text)
    sanitized_answer = re.sub(r" {2,}", " ", sanitized_answer).strip()

    chunk_token_sets: list[set[str]] = []
    for item in retrieved:
        c = item.chunk
        combined = (
            f"{c.title} {c.title_hi} {c.section_ref} {c.heading} {c.heading_hi} "
            f"{c.authority} {c.jurisdiction} {c.text} {c.text_hi}"
        )
        chunk_token_sets.append(_content_tokens(combined))

    claims = _split_claim_sentences(sanitized_answer)
    audits: list[ClaimAudit] = []
    cited_count = 0
    supported_count = 0

    for claim, cited_nums in claims:
        # Ignore explicit disclaimer/note lines when counting factual claims
        lower_claim = claim.lower()
        if lower_claim.startswith("note:") or lower_claim.startswith("disclaimer:") or lower_claim.startswith("नोट:"):
            continue

        cited_ids = [f"SRC-{n}" for n in cited_nums]
        if cited_ids:
            cited_count += 1

        claim_no_tags = CITE_TAG_RE.sub("", claim)
        claim_tokens = _content_tokens(claim_no_tags)

        best_overlap = 0.0
        target_indices = [n - 1 for n in cited_nums if 1 <= n <= valid_max]
        if not target_indices:
            target_indices = list(range(valid_max))

        for idx in target_indices:
            if not claim_tokens:
                continue
            overlap = len(claim_tokens.intersection(chunk_token_sets[idx])) / max(
                min(len(claim_tokens), 18), 1
            )
            best_overlap = max(best_overlap, min(overlap, 1.0))

        is_supported = bool(cited_ids) and best_overlap >= 0.22
        issue: str | None = None
        if not cited_ids:
            issue = "Missing explicit [SRC-k] citation"
        elif best_overlap < 0.22:
            issue = "Low lexical alignment with cited excerpt"

        if is_supported:
            supported_count += 1

        audits.append(
            ClaimAudit(
                sentence=claim,
                cited_ids=cited_ids,
                supported=is_supported,
                support_score=round(best_overlap, 3),
                issue=issue,
            )
        )

    total_claims = len(audits)
    if total_claims == 0:
        grounding_score = 1.0 if retrieved else 0.0
        citation_coverage = 1.0 if retrieved else 0.0
    else:
        citation_coverage = cited_count / total_claims
        avg_support = sum(a.support_score for a in audits) / total_claims
        verified_ratio = supported_count / total_claims
        grounding_score = min(
            1.0,
            (0.55 * verified_ratio) + (0.25 * citation_coverage) + (0.20 * min(avg_support * 1.6, 1.0)),
        )

    if invalid_removed:
        grounding_score = max(0.0, grounding_score - 0.12 * len(invalid_removed))

    if grounding_score >= 0.72 and not invalid_removed:
        risk = "low"
    elif grounding_score >= 0.45:
        risk = "medium"
    else:
        risk = "high"

    report = GroundingReport(
        abstained=False,
        abstention_reason=None,
        hallucination_risk=risk,  # type: ignore[arg-type]
        grounding_score=round(grounding_score, 3),
        citation_coverage=round(citation_coverage, 3),
        total_claims=total_claims,
        verified_claims=supported_count,
        invalid_citations_removed=invalid_removed,
        claim_audits=audits,
    )
    return sanitized_answer, report
