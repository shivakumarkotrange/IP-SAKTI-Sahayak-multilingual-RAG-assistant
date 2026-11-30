"""Tests for multilingual query detection, normalization, and Ayurveda-IP glossary expansion."""

from pathlib import Path

from app.rag.multilingual import MultilingualProcessor, tokenize_multilingual

GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus" / "ayurveda_multilingual_glossary.json"


def test_detects_english_hindi_and_hinglish():
    proc = MultilingualProcessor(GLOSSARY_PATH)
    assert proc.detect_language("Can I patent an Ayurvedic formulation under Section 3(p)?") == "en"
    assert proc.detect_language("आयुर्वेदिक औषधि पर पेटेंट के लिए धारा 3(p) क्या कहती है?") == "hi"
    assert proc.detect_language("Ayurvedic dawa ke liye NBA anumati kab zaroori hai?") == "hi-latn"


def test_normalizes_section_shorthand():
    proc = MultilingualProcessor(GLOSSARY_PATH)
    analyzed = proc.analyze("Explain sec 3p and rule 158b for Ayurveda.")
    assert "section 3(p)" in analyzed.normalized_query.lower()
    assert "rule 158(b)" in analyzed.normalized_query.lower()


def test_cross_lingual_glossary_expansion_for_hindi_and_ayurvedic_terms():
    proc = MultilingualProcessor(GLOSSARY_PATH)
    analyzed = proc.analyze("हल्दी और अश्वगंधा के पारंपरिक ज्ञान पर पेटेंट और जैव विविधता नियम क्या हैं?")
    assert analyzed.detected_language == "hi"
    assert analyzed.response_language == "hi"
    assert "turmeric" in analyzed.expanded_terms
    assert "traditional knowledge" in analyzed.expanded_terms
    assert "biodiversity" in analyzed.expanded_terms
    assert "Patent Law" in analyzed.inferred_regimes


def test_devanagari_tokenizer_preserves_words_and_section_parts():
    tokens = tokenize_multilingual("धारा 3(p) और पारंपरिक ज्ञान")
    assert "धारा" in tokens
    assert "3(p)" in tokens
    assert "3p" in tokens
    assert "पारंपरिक" in tokens
