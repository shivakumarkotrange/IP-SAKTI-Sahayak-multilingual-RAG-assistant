"""Hybrid grounded response generator: Gemini API, OpenAI-compatible API, and deterministic local synthesizer."""

from __future__ import annotations

import logging
import re

import httpx

from app.config import Settings
from app.rag.multilingual import AnalyzedQuery
from app.rag.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


def _build_context_block(retrieved: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        hi_part = f"\nHindi Summary: {c.text_hi}" if c.text_hi else ""
        rel_part = f"\nAyurvedic Relevance: {c.ayurvedic_relevance}" if c.ayurvedic_relevance else ""
        blocks.append(
            f"[SRC-{idx}] {c.title} | {c.section_ref}\n"
            f"Jurisdiction: {c.jurisdiction} | Regime: {c.regime} | Authority: {c.authority} | Year: {c.effective_year}\n"
            f"Text: {c.text}{hi_part}{rel_part}"
        )
    return "\n\n---\n\n".join(blocks)


def _system_prompt(response_language: str) -> str:
    lang_instruction = {
        "en": "Respond in clear, precise English.",
        "hi": "Respond in clear, formal Hindi (Devanagari script), retaining exact English statutory section names (e.g., Section 3(p), Rule 158(B), Form III) in parentheses where helpful.",
        "bilingual": "Respond bilingually: provide the primary structured guidance in English followed by a concise Hindi (Devanagari) summary section, citing [SRC-k] in both.",
    }.get(response_language, "Respond in English.")

    return (
        "You are IP-SAKTI Sahayak, an authoritative, hallucination-controlled Intellectual Property and Regulatory Guidance Assistant for Ayurveda.\n"
        f"{lang_instruction}\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Rely ONLY on the provided [SRC-k] context excerpts. Never invent section numbers, penalties, deadlines, forms, or URLs not present in the context.\n"
        "2. Every factual or legal statement MUST end with one or more inline citation tags like [SRC-1] or [SRC-1][SRC-2].\n"
        "3. If a detail asked by the user is not covered in the provided excerpts, explicitly state that the retrieved sources do not cover that specific point.\n"
        "4. Present structured, actionable statutory guidance (applicable provisions, compliance steps, and key distinctions).\n"
        "5. End with a short 'Note: Informational regulatory guidance based on cited provisions; consult a registered patent agent or regulatory counsel for formal filings.'"
    )


def _pick_relevant_sentences(text: str, query_tokens: set[str], max_sentences: int = 2) -> str:
    """Select the most query-relevant sentences from a chunk without altering meaning."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s.strip()]
    if len(sentences) <= max_sentences:
        return text.strip()
    scored: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        lower_s = sent.lower()
        hits = sum(1 for tok in query_tokens if len(tok) >= 3 and tok in lower_s)
        scored.append((hits, -idx, sent))
    top_indices = sorted(
        [(-neg_idx) for _, neg_idx, _ in sorted(scored, reverse=True)[:max_sentences]]
    )
    return " ".join(sentences[i] for i in top_indices)


def generate_local_grounded(
    analyzed: AnalyzedQuery,
    retrieved: list[RetrievedChunk],
) -> str:
    """Deterministic, zero-hallucination extractive-structured synthesizer."""
    query_tok_set = set(analyzed.tokens + analyzed.expanded_terms)
    top_chunks = retrieved[: min(4, len(retrieved))]
    lang = analyzed.response_language

    if lang == "hi":
        lines = [
            f"### आयुर्वेद IP एवं विनियामक मार्गदर्शन (`{analyzed.original_query}`)",
            "",
        ]
        for idx, item in enumerate(top_chunks, start=1):
            c = item.chunk
            tag = f"[SRC-{idx}]"
            body = c.text_hi if c.text_hi else _pick_relevant_sentences(c.text, query_tok_set, 3)
            lines.append(f"- **{c.section_ref} — {c.heading_hi}** ({c.jurisdiction}): {body} {tag}")
        lines.extend(
            [
                "",
                "**प्रमुख विनियामक सारांश:**",
                " ".join(
                    f"{c.chunk.section_ref} ({c.chunk.authority}) के अंतर्गत उपरोक्त शर्तों का अनुपालन आवश्यक है [SRC-{i}]."
                    for i, c in enumerate(top_chunks[:2], start=1)
                ),
                "",
                "नोट: यह मार्गदर्शन केवल उद्धृत वैधानिक/नियामक स्रोतों पर आधारित सूचनात्मक सहायता है; औपचारिक आवेदन से पूर्व पंजीकृत पेटेंट एजेंट या विधिक विशेषज्ञ से परामर्श लें।",
            ]
        )
        return "\n".join(lines)

    if lang == "bilingual":
        lines = [
            f"### Grounded IP & Regulatory Guidance (`{analyzed.original_query}`)",
            "",
        ]
        for idx, item in enumerate(top_chunks, start=1):
            c = item.chunk
            tag = f"[SRC-{idx}]"
            excerpt = _pick_relevant_sentences(c.text, query_tok_set, 2)
            lines.append(f"- **{c.section_ref} ({c.jurisdiction} — {c.regime}):** {excerpt} {tag}")
        lines.extend(["", "### हिन्दी सारांश (Hindi Summary)", ""])
        for idx, item in enumerate(top_chunks, start=1):
            c = item.chunk
            tag = f"[SRC-{idx}]"
            hi_body = c.text_hi if c.text_hi else _pick_relevant_sentences(c.text, query_tok_set, 2)
            lines.append(f"- **{c.section_ref}:** {hi_body} {tag}")
        lines.extend(
            [
                "",
                "Note: Informational guidance grounded strictly in the cited statutory provisions; consult a registered patent agent or regulatory counsel for formal filings.",
            ]
        )
        return "\n".join(lines)

    # Default English response
    lines = [
        f"### Grounded Regulatory & IP Analysis",
        "",
    ]
    for idx, item in enumerate(top_chunks, start=1):
        c = item.chunk
        tag = f"[SRC-{idx}]"
        excerpt = _pick_relevant_sentences(c.text, query_tok_set, 3)
        lines.append(
            f"- **{c.section_ref} — {c.heading}** (*{c.jurisdiction} · {c.authority}*): {excerpt} {tag}"
        )

    lines.extend(["", "### Compliance & IP Takeaways", ""])
    for idx, item in enumerate(top_chunks[:3], start=1):
        c = item.chunk
        if c.ayurvedic_relevance:
            lines.append(
                f"- **Under {c.section_ref}:** {c.ayurvedic_relevance} [SRC-{idx}]"
            )

    lines.extend(
        [
            "",
            "Note: Informational guidance strictly grounded in the cited statutory and regulatory sources; consult a registered Indian patent agent or AYUSH regulatory counsel before filing.",
        ]
    )
    return "\n".join(lines)


def _call_gemini(
    settings: Settings,
    analyzed: AnalyzedQuery,
    retrieved: list[RetrievedChunk],
) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
    )
    context_block = _build_context_block(retrieved)
    user_prompt = (
        f"User Query ({analyzed.detected_language}): {analyzed.original_query}\n\n"
        f"Retrieved Authoritative Sources:\n{context_block}\n\n"
        "Provide a structured, accurate, strictly source-cited answer using ONLY these sources."
    )
    payload = {
        "system_instruction": {"parts": [{"text": _system_prompt(analyzed.response_language)}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1100},
    }
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Empty candidates returned by Gemini API")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise ValueError("Empty text returned by Gemini API")
    return text


def _call_openai_compatible(
    settings: Settings,
    analyzed: AnalyzedQuery,
    retrieved: list[RetrievedChunk],
) -> str:
    url = f"{settings.openai_base_url}/chat/completions"
    context_block = _build_context_block(retrieved)
    user_prompt = (
        f"User Query ({analyzed.detected_language}): {analyzed.original_query}\n\n"
        f"Retrieved Authoritative Sources:\n{context_block}\n\n"
        "Provide a structured, accurate, strictly source-cited answer using ONLY these sources."
    )
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openai_model,
        "temperature": 0.1,
        "max_tokens": 1100,
        "messages": [
            {"role": "system", "content": _system_prompt(analyzed.response_language)},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise ValueError("Empty choices returned by OpenAI-compatible API")
    text = choices[0].get("message", {}).get("content", "").strip()
    if not text:
        raise ValueError("Empty content returned by OpenAI-compatible API")
    return text


def generate_answer(
    settings: Settings,
    analyzed: AnalyzedQuery,
    retrieved: list[RetrievedChunk],
    provider_override: str | None = None,
) -> tuple[str, str]:
    """Generate grounded answer using configured LLM or deterministic local fallback."""
    chosen = settings.active_provider(provider_override)
    if chosen == "gemini":
        try:
            return _call_gemini(settings, analyzed, retrieved), f"gemini:{settings.gemini_model}"
        except Exception as exc:
            logger.warning("Gemini generation failed (%s); falling back to local grounded synthesizer.", exc)
            return generate_local_grounded(analyzed, retrieved), "local-fallback (gemini error)"
    if chosen == "openai":
        try:
            return _call_openai_compatible(settings, analyzed, retrieved), f"openai:{settings.openai_model}"
        except Exception as exc:
            logger.warning("OpenAI generation failed (%s); falling back to local grounded synthesizer.", exc)
            return generate_local_grounded(analyzed, retrieved), "local-fallback (openai error)"
    return generate_local_grounded(analyzed, retrieved), "local-grounded"
