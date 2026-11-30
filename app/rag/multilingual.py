"""Multilingual query analysis, normalization, and Ayurveda-IP glossary expansion."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[a-zA-Z0-9]+(?:[().\-/][a-zA-Z0-9]+)*\)?")

HINGLISH_MARKERS = {
    "kya", "kaise", "hai", "hain", "ke", "ka", "ki", "liye", "mein", "me",
    "chahiye", "zaroori", "zaruri", "hota", "hoti", "sakte", "sakta", "karna",
    "karein", "karen", "batao", "bataiye", "samjhao", "dhara", "niyam", "kanoon",
    "anumati", "manzoori", "nuskha", "dawa", "dawai", "aushadhi", "bechna",
    "niryat", "videsh", "kab", "kaun", "kyon", "kyu",
}

REGIME_HINTS: dict[str, tuple[str, ...]] = {
    "Patent Law": ("patent", "section 3", "3(p)", "3(e)", "3(d)", "3(j)", "3(i)", "10(4)", "inventive", "novelty", "पेटेंट", "एकस्व", "धारा 3"),
    "Traditional Knowledge Protection": ("tkdl", "traditional knowledge", "prior art", "biopiracy", "charaka", "sushruta", "टीकेडीएल", "पारंपरिक ज्ञान", "पूर्व कला", "जैव चोरी"),
    "Biodiversity & Access-Benefit Sharing (ABS)": ("nba", "sbb", "biodiversity", "biological diversity", "abs", "form iii", "benefit sharing", "section 6", "section 7", "जैव विविधता", "एनबीए", "लाभ साझाकरण"),
    "Ayurveda Drug Manufacturing, Licensing & Labelling": ("drugs and cosmetics", "ayush", "158", "161", "schedule t", "schedule e", "gmp", "sla", "3(a)", "3(h)", "fssai", "ayurveda aahara", "advertisement", "आयुष", "लाइसेंस", "लेबलिंग", "आयुर्वेद आहार", "जीएमपी"),
    "Geographical Indications & Trademarks": ("geographical indication", "gi act", "trademark", "class 5", "brand", "भौगोलिक संकेतक", "ट्रेडमार्क"),
    "International IP & Access-Benefit Sharing": ("wipo", "gratk", "nagoya", "trips", "pic", "mat", "export", "fda", "dshea", "thmpd", "eu", "निर्यात", "नागोया", "डब्ल्यूआईपीओ", "ट्रिप्स"),
}


@dataclass
class AnalyzedQuery:
    original_query: str
    detected_language: Literal["en", "hi", "hi-latn"]
    response_language: Literal["en", "hi", "bilingual"]
    normalized_query: str
    tokens: list[str]
    expanded_terms: list[str]
    matched_glossary: dict[str, list[str]]
    inferred_regimes: list[str]


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize mixed Latin, numeric legal refs, and Devanagari scripts cleanly."""
    normalized = unicodedata.normalize("NFC", text).lower()
    raw_tokens = TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        # Also emit stripped sub-tokens for section references like 3(p) -> 3p, 3, p
        if any(ch in tok for ch in "().-/"):
            compact = re.sub(r"[().\-/]", "", tok)
            if compact and compact != tok:
                tokens.append(compact)
            for part in re.split(r"[().\-/]+", tok):
                if len(part) >= 1 and part != tok:
                    tokens.append(part)
    return tokens


class MultilingualProcessor:
    """Handles language detection, normalization, and cross-lingual Ayurveda/IP expansion."""

    def __init__(self, glossary_path: Path | None = None) -> None:
        self.glossary_entries: dict[str, list[str]] = {}
        if glossary_path and glossary_path.exists():
            data = json.loads(glossary_path.read_text(encoding="utf-8"))
            for section in data.values():
                if isinstance(section, dict):
                    for key, values in section.items():
                        self.glossary_entries[key.lower()] = [v.lower() for v in values]

    def detect_language(self, text: str) -> Literal["en", "hi", "hi-latn"]:
        dev_chars = len(DEVANAGARI_RE.findall(text))
        latin_chars = len(re.findall(r"[a-zA-Z]", text))
        if dev_chars >= 2 and dev_chars >= latin_chars * 0.2:
            return "hi"
        words = set(re.findall(r"[a-zA-Z]+", text.lower()))
        hinglish_hits = len(words.intersection(HINGLISH_MARKERS))
        if hinglish_hits >= 2 or (hinglish_hits == 1 and len(words) <= 6):
            return "hi-latn"
        return "en"

    def resolve_response_language(
        self,
        detected: Literal["en", "hi", "hi-latn"],
        requested: str,
    ) -> Literal["en", "hi", "bilingual"]:
        if requested in ("en", "hi", "bilingual"):
            return requested  # type: ignore[return-value]
        if detected == "hi":
            return "hi"
        if detected == "hi-latn":
            return "bilingual"
        return "en"

    def normalize_query(self, text: str) -> str:
        clean = unicodedata.normalize("NFC", text).strip()
        # Normalize common section shorthand: "sec 3p", "section 3 p", "धारा 3(p)"
        clean = re.sub(r"\bsec\.?\s*", "section ", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bsection\s+(\d+)\s*\(([a-z0-9]+)\)", r"section \1(\2)", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bsection\s+(\d+)([a-z])\b", r"section \1(\2)", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\brule\s+(\d+)\s*\(?([a-z])\)?\b", r"rule \1(\2)", clean, flags=re.IGNORECASE)
        return clean

    def analyze(self, query: str, requested_language: str = "auto") -> AnalyzedQuery:
        detected = self.detect_language(query)
        response_lang = self.resolve_response_language(detected, requested_language)
        normalized = self.normalize_query(query)
        lowered = normalized.lower()
        tokens = tokenize_multilingual(normalized)

        matched_glossary: dict[str, list[str]] = {}
        expanded_set: list[str] = []
        seen_expanded: set[str] = set()

        for term, expansions in self.glossary_entries.items():
            # Match multi-word phrases or word-boundary terms
            is_devanagari = bool(DEVANAGARI_RE.search(term))
            matched = False
            if is_devanagari:
                matched = term in lowered
            elif " " in term:
                matched = term in lowered
            else:
                matched = bool(re.search(rf"\b{re.escape(term)}\b", lowered))

            if matched:
                matched_glossary[term] = expansions
                for exp in expansions:
                    if exp not in seen_expanded:
                        seen_expanded.add(exp)
                        expanded_set.append(exp)

        inferred_regimes: list[str] = []
        combined_search_text = f"{lowered} {' '.join(expanded_set)}"
        for regime, hints in REGIME_HINTS.items():
            if any(hint in combined_search_text for hint in hints):
                inferred_regimes.append(regime)

        return AnalyzedQuery(
            original_query=query,
            detected_language=detected,
            response_language=response_lang,
            normalized_query=normalized,
            tokens=tokens,
            expanded_terms=expanded_set,
            matched_glossary=matched_glossary,
            inferred_regimes=inferred_regimes,
        )
