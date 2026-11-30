# IP-SAKTI Sahayak

**IP-SAKTI Sahayak** is a multilingual, source-cited, hallucination-controlled Retrieval-Augmented Generation (RAG) assistant for **Intellectual Property (IP)** and **regulatory guidance in Ayurveda** across Indian and international frameworks.

## Key Capabilities

- **Multilingual Query & Response (`app/rag/multilingual.py`)**
  - Supports **English**, **Hindi (Devanagari)**, and **Romanized Hindi / Hinglish**, plus **Bilingual (EN + हिन्दी)** output.
  - Normalizes legal shorthand (`sec 3p` → `Section 3(p)`, `rule 158b` → `Rule 158(B)`) and expands Ayurvedic & IP terms via a curated bilingual glossary (`data/corpus/ayurveda_multilingual_glossary.json`).
- **Hybrid Multilingual Retrieval (`app/rag/retriever.py`)**
  - Combines **Unicode-aware Okapi BM25**, **word + character n-gram TF-IDF cosine similarity**, statutory section/keyword boosting, and **Reciprocal Rank Fusion (RRF)** with jurisdiction and regime filtering.
- **Hallucination Control & Citation Verification (`app/rag/grounder.py`)**
  - **Abstention Gate**: Refuses to speculate when retrieval relevance falls below the grounding threshold (out-of-domain queries return an honest abstention).
  - **Sentence-Level Citation Verifier**: Strips fabricated `[SRC-k]` tags and scores every generated claim against its cited statutory excerpt (`GroundingReport`).
- **Hybrid Generation (`app/rag/generator.py`)**
  - Works **out-of-the-box with zero API keys** via deterministic local grounded synthesis (`local-grounded`).
  - Seamlessly upgrades to **Google Gemini** (`GEMINI_API_KEY`) or any **OpenAI-compatible API** (`OPENAI_API_KEY`) with automatic fallback on error.
- **Dynamic Corpus Ingestion (`POST /api/ingest`, `POST /api/ingest-file`)**
  - Upload custom `.txt`, `.md`, or `.json` circulars/guidelines directly from the web UI or API.

## Seeded Knowledge Base (`data/corpus/`)

- **Indian Patents Act, 1970**: Sections `3(p)`, `3(e)`, `3(d)`, `3(j)`, `3(i)`, `10(4)(d)(ii)`, `25`, `64`, and IPO Traditional Knowledge Examination Guidelines.
- **Traditional Knowledge Digital Library (TKDL)**: CSIR–Ministry of AYUSH prior-art codification, international patent office access agreements, and defensive vs. positive protection.
- **Biological Diversity Act, 2002 & 2023 Amendment / NBA**: Sections 3, 6, 7, Form I–IV, ABS Guidelines 2014, 2023 AYUSH practitioner & codified TK exemptions, and decriminalization.
- **Drugs and Cosmetics Act, 1940 & Rules 1945 (Chapter IVA)**: Classical (`Sec 3(a)`) vs. Patent/Proprietary (`Sec 3(h)`), `Rule 158(B)`, `Schedule T` GMP, `Rule 161` & `Schedule E(1)`, DMR Act 1954, and FSSAI *Ayurveda Aahara* Regulations (2022).
- **Geographical Indications Act, 1999 & Trade Marks Act, 1999** (Class 5 / Class 3).
- **International Regimes**: WIPO GRATK Treaty (2024), Nagoya Protocol (PIC/MAT/IRCC), WTO TRIPS Art. 27, and US FDA (DSHEA / Botanicals) & EU THMPD export bridges.

## Quick Start

1. **Create and activate a virtual environment**:
   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. *(Optional)* Copy `.env.example` to `.env` and add `GEMINI_API_KEY` or `OPENAI_API_KEY`. Without keys, the app uses local grounded generation.
3. **Run the server** (defaults to `http://127.0.0.1:8000`):
   ```powershell
   .\.venv\Scripts\python.exe -m app
   ```
4. Open **http://127.0.0.1:8000** in your browser (or Swagger docs at **http://127.0.0.1:8000/docs**).

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Deploy with Docker

The included Dockerfile builds a production container, binds to `0.0.0.0`, honors the hosting platform's `PORT` environment variable, and includes a health check at `/api/health`.

```powershell
docker build -t ip-sakti-sahayak .
docker run --rm -p 8000:8000 ip-sakti-sahayak
```

For a Docker-compatible hosting provider, configure the service to build from this repository's Dockerfile and use its assigned `PORT` (if applicable). Add optional LLM API keys as environment variables in the provider dashboard; do not commit `.env` or secrets. The app works without external keys using local grounded generation.

Custom documents added through the ingestion API are held in memory and are not persisted across restarts or shared between replicas. Use a single replica unless persistent/shared document storage is added.

## Deploy with Vercel

The project includes Vercel configuration for its FastAPI entrypoint. From the project root, authenticate with the Vercel CLI and deploy:

```powershell
vercel login
vercel link
vercel --prod
```

Set optional LLM API keys in the Vercel project’s Environment Variables settings. Custom documents ingested at runtime are not persistent in Vercel Functions.
