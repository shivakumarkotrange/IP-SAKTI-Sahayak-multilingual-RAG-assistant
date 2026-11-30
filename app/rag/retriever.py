"""Hybrid multilingual retriever: BM25 + TF-IDF (word & char_wb) + optional Gemini embeddings + RRF."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.rag.chunker import DocumentChunk
from app.rag.multilingual import AnalyzedQuery, tokenize_multilingual

RETRIEVAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "if", "in", "is", "it", "may", "me", "my", "no",
    "not", "of", "on", "or", "per", "so", "that", "the", "this", "to",
    "under", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
    "क्या", "कैसे", "कब", "कहाँ", "कौन", "क्यों", "है", "हैं", "था", "थे",
    "का", "के", "की", "को", "में", "से", "पर", "और", "या", "यह", "वह",
    "एक", "भी", "हो", "होता", "होती", "लिए", "करें", "बताएं", "मैं",
}


def _filter_retrieval_tokens(tokens: list[str]) -> list[str]:
    return [t for t in tokens if len(t) >= 2 and t not in RETRIEVAL_STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    relevance_score: float
    bm25_score: float
    tfidf_score: float
    dense_score: float = 0.0


class BM25Index:
    """Lightweight Unicode-aware Okapi BM25 implementation."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.doc_lengths: list[int] = []

        df: Counter[str] = Counter()
        for tokens in corpus_tokens:
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
            self.doc_lengths.append(len(tokens))
            for tok in freq:
                df[tok] += 1

        self.avg_dl = sum(self.doc_lengths) / max(self.corpus_size, 1)
        for tok, count in df.items():
            # BM25+ smoothed IDF so common domain words still contribute positively
            self.idf[tok] = math.log(1.0 + (self.corpus_size - count + 0.5) / (count + 0.5))

    def score_all(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.corpus_size == 0:
            return scores
        q_counts = Counter(query_tokens)
        for idx in range(self.corpus_size):
            dl = self.doc_lengths[idx]
            freq_map = self.doc_freqs[idx]
            doc_score = 0.0
            for tok, q_weight in q_counts.items():
                tf = freq_map.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1.0)))
                # Dampen repeated query tokens gently
                doc_score += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-9)) * (1.0 + 0.2 * (q_weight - 1))
            scores[idx] = doc_score
        return scores


class HybridRetriever:
    """Combines BM25, word+char TF-IDF, keyword/section boosts, and RRF."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks: list[DocumentChunk] = []
        self.bm25: BM25Index | None = None
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.word_matrix = None
        self.char_matrix = None
        self.rebuild(chunks)

    def rebuild(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self.bm25 = None
            return

        docs_text = [c.searchable_text() for c in self.chunks]
        tokenized_docs = [_filter_retrieval_tokens(tokenize_multilingual(text)) for text in docs_text]
        self.bm25 = BM25Index(tokenized_docs)

        self.word_vectorizer = TfidfVectorizer(
            tokenizer=lambda t: _filter_retrieval_tokens(tokenize_multilingual(t)),
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.word_matrix = self.word_vectorizer.fit_transform(docs_text)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.char_matrix = self.char_vectorizer.fit_transform(docs_text)

    def _matches_filters(
        self,
        chunk: DocumentChunk,
        jurisdiction: str | None,
        regime: str | None,
    ) -> bool:
        if jurisdiction and jurisdiction.lower() != "all":
            if jurisdiction.lower() not in chunk.jurisdiction.lower():
                return False
        if regime and regime.lower() != "all":
            if regime.lower() not in chunk.regime.lower():
                return False
        return True

    def retrieve(
        self,
        analyzed: AnalyzedQuery,
        *,
        top_k: int = 5,
        jurisdiction: str | None = None,
        regime: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self.chunks or self.bm25 is None:
            return []

        expanded_text = analyzed.normalized_query
        if analyzed.expanded_terms:
            expanded_text = f"{expanded_text} {' '.join(analyzed.expanded_terms)}"

        query_tokens = _filter_retrieval_tokens(tokenize_multilingual(expanded_text))
        bm25_raw = self.bm25.score_all(query_tokens)

        q_word_vec = self.word_vectorizer.transform([expanded_text])
        word_sims = cosine_similarity(q_word_vec, self.word_matrix).flatten()

        q_char_vec = self.char_vectorizer.transform([expanded_text])
        char_sims = cosine_similarity(q_char_vec, self.char_matrix).flatten()

        tfidf_combined = (0.75 * word_sims) + (0.25 * char_sims)

        # Saturating BM25 normalization so weak accidental hits stay low
        bm25_norm = [
            (score / (score + 6.5)) if score > 0 else 0.0
            for score in bm25_raw
        ]

        # Exact section/heading/keyword match bonus
        q_lower = analyzed.normalized_query.lower()
        exact_bonus = np.zeros(len(self.chunks), dtype=float)
        for i, chunk in enumerate(self.chunks):
            sec_lower = chunk.section_ref.lower()
            # Boost if explicit section number like 3(p), 158(b), 10(4) appears
            sec_parts = [p for p in tokenize_multilingual(sec_lower) if len(p) >= 2 and any(c.isdigit() for c in p)]
            for part in sec_parts:
                if part in analyzed.tokens:
                    exact_bonus[i] += 0.18
            # Boost if chunk keywords match query or expanded terms
            for kw in chunk.keywords:
                if kw.lower() in q_lower:
                    exact_bonus[i] += 0.08
            # Soft boost if inferred regime matches
            if analyzed.inferred_regimes and chunk.regime in analyzed.inferred_regimes:
                exact_bonus[i] += 0.06
            exact_bonus[i] = min(exact_bonus[i], 0.35)

        # Compute RRF ranks on eligible indices
        eligible = [
            i for i, c in enumerate(self.chunks)
            if self._matches_filters(c, jurisdiction, regime)
        ]
        if not eligible:
            return []

        bm25_order = sorted(eligible, key=lambda idx: bm25_raw[idx], reverse=True)
        tfidf_order = sorted(eligible, key=lambda idx: float(tfidf_combined[idx]), reverse=True)

        rrf_scores: dict[int, float] = {idx: 0.0 for idx in eligible}
        k_rrf = 20.0
        for rank, idx in enumerate(bm25_order, start=1):
            if bm25_raw[idx] >= 1.5:
                rrf_scores[idx] += 1.0 / (k_rrf + rank)
        for rank, idx in enumerate(tfidf_order, start=1):
            if tfidf_combined[idx] >= 0.06:
                rrf_scores[idx] += 1.0 / (k_rrf + rank)

        max_rrf = max(rrf_scores.values()) if rrf_scores else 0.0
        results: list[RetrievedChunk] = []
        for idx in eligible:
            rrf_norm = (rrf_scores[idx] / max_rrf) if max_rrf > 0 else 0.0
            lexical_signal = (0.45 * float(tfidf_combined[idx])) + (0.40 * bm25_norm[idx]) + (0.15 * rrf_norm)
            # Gate exact bonus only when there is genuine lexical/BM25 evidence
            bonus = float(exact_bonus[idx]) if (bm25_raw[idx] >= 1.5 or tfidf_combined[idx] >= 0.08) else 0.0
            final_score = min(1.0, lexical_signal + bonus)

            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    relevance_score=round(final_score, 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    tfidf_score=round(float(tfidf_combined[idx]), 4),
                    dense_score=0.0,
                )
            )

        results.sort(key=lambda r: (r.relevance_score, r.tfidf_score, r.bm25_score), reverse=True)
        return results[:top_k]
