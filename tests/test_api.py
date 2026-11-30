"""FastAPI endpoint integration tests for IP-SAKTI Sahayak."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app

client = TestClient(app)


def test_platform_port_overrides_application_port(monkeypatch):
    monkeypatch.setenv("SAHAYAK_PORT", "8000")
    monkeypatch.setenv("PORT", "8080")

    assert Settings().port == 8080


def test_frontend_pages_served():
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "IP-SAKTI Sahayak" in home_res.text

    showcase_res = client.get("/showcase")
    assert showcase_res.status_code == 200
    assert "Interactive 6-Stage Hallucination-Controlled RAG Architecture" in showcase_res.text


def test_health_and_corpus_endpoints():
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "ok"
    assert health_data["total_documents"] >= 6
    assert health_data["total_chunks"] >= 15

    corpus_res = client.get("/api/corpus")
    assert corpus_res.status_code == 200
    docs = corpus_res.json()
    assert any(d["doc_id"] == "india_patents_act_1970" for d in docs)


def test_query_endpoint_with_jurisdiction_filter():
    res = client.post(
        "/api/query",
        json={
            "query": "What does the 2024 WIPO GRATK Treaty require for genetic resources disclosure?",
            "jurisdiction": "International",
            "provider": "local",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["grounding"]["abstained"] is False
    assert len(data["citations"]) >= 1
    assert "Genetic Resources" in data["citations"][0]["section_ref"] or "GRATK" in data["citations"][0]["excerpt"]


def test_custom_document_ingest_and_retrieval():
    ingest_res = client.post(
        "/api/ingest",
        json={
            "title": "AYUSH Telemedicine & Digital Labelling Pilot Note 2026",
            "jurisdiction": "India",
            "regime": "AYUSH Pilot Circular",
            "authority": "Ministry of AYUSH",
            "section_ref": "Pilot Clause 4.2",
            "content": (
                "Pilot Clause 4.2 specifies that QR-code digital e-leaflets for classical Ayurvedic churnas "
                "must link directly to the Rule 161 batch certificate and display the State Licensing Authority registration number."
            ),
        },
    )
    assert ingest_res.status_code == 200
    ingest_data = ingest_res.json()
    assert ingest_data["chunks_added"] >= 1

    query_res = client.post(
        "/api/query",
        json={
            "query": "What does Pilot Clause 4.2 say about QR-code digital e-leaflets for Ayurvedic churnas?",
            "provider": "local",
        },
    )
    assert query_res.status_code == 200
    qdata = query_res.json()
    assert qdata["grounding"]["abstained"] is False
    assert any("Pilot Clause 4.2" in c["section_ref"] for c in qdata["citations"])
