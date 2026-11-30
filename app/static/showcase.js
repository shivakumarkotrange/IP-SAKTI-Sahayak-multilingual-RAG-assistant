const STAGE_DETAILS = {
  1: {
    title: "Stage 1 — Multilingual NLP & Ayurveda Glossary Expansion (app/rag/multilingual.py)",
    body: "Detects English, Hindi (Devanagari), and Hinglish scripts automatically. Normalizes legal shorthand (e.g., 'sec 3p' → 'section 3(p)', 'rule 158b' → 'rule 158(b)') and expands classical/regional terms (हल्दी, अश्वगंधा, वत्सनाभ, धारा, अनुमति) into statutory English & Hindi equivalents before search.",
  },
  2: {
    title: "Stage 2 — Hybrid Multilingual Retriever & RRF (app/rag/retriever.py)",
    body: "Scores every clause using Unicode-aware Okapi BM25 (stopword-filtered, saturating normalization), word + character n-gram TF-IDF cosine similarity, Reciprocal Rank Fusion (RRF), and gated statutory section/keyword boosts while honoring Jurisdiction and Regime filters.",
  },
  3: {
    title: "Stage 3 — Pre-Generation Abstention Gate (app/rag/grounder.py)",
    body: "Checks top retrieval relevance, BM25 score, and TF-IDF signal against grounding thresholds. Out-of-domain or unsupported queries trigger an immediate safe abstention instead of letting an LLM guess legal advice.",
  },
  4: {
    title: "Stage 4 — Hybrid Grounded Generator (app/rag/generator.py)",
    body: "Runs out-of-the-box with zero external API keys via deterministic local extractive synthesis (`local-grounded`), or upgrades seamlessly to Gemini / OpenAI-compatible models with strict citation-only prompting and automatic fallback on API errors.",
  },
  5: {
    title: "Stage 5 — Post-Generation Citation Verifier (app/rag/grounder.py)",
    body: "Sanitizes out-of-range or fabricated [SRC-k] tags, splits responses into claim sentences, checks that each claim cites a retrieved clause, and scores lexical overlap to produce a transparent GroundingReport.",
  },
  6: {
    title: "Stage 6 — Source-Cited Interactive UI (app/static/)",
    body: "Renders clickable [SRC-k] citation pills linked directly to statutory excerpt cards, displays the Hallucination Risk badge and multilingual audit, and supports live ingestion of new circulars via /api/ingest and /api/ingest-file.",
  },
};

const PALETTE = ["#1d5c42", "#c77b1e", "#2f855a", "#6b4c9a", "#2b6cb0", "#b83280", "#4a5568"];

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function selectStage(stageId) {
  document.querySelectorAll(".stage-node").forEach((node) => {
    node.classList.toggle("active", node.getAttribute("data-stage") === String(stageId));
  });
  const info = STAGE_DETAILS[stageId] || STAGE_DETAILS[1];
  document.getElementById("stageDetailBox").innerHTML = `
    <h4>${escapeHtml(info.title)}</h4>
    <p>${escapeHtml(info.body)}</p>
  `;
}

function renderRegimeDonut(docs) {
  const counts = {};
  let total = 0;
  for (const d of docs) {
    counts[d.regime] = (counts[d.regime] || 0) + d.clause_count;
    total += d.clause_count;
  }

  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const svg = document.getElementById("regimeDonutSvg");
  const legend = document.getElementById("regimeLegend");

  const cx = 110;
  const cy = 110;
  const r = 78;
  const circ = 2 * Math.PI * r;
  let offset = 0;

  let circles = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#eee8da" stroke-width="26" />`;
  let legendHtml = "";

  entries.forEach(([regime, count], i) => {
    const color = PALETTE[i % PALETTE.length];
    const segLen = (count / Math.max(total, 1)) * circ;
    circles += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="26"
      stroke-dasharray="${segLen.toFixed(2)} ${(circ - segLen).toFixed(2)}"
      stroke-dashoffset="${(-offset).toFixed(2)}"
      transform="rotate(-90 ${cx} ${cy})" />`;
    offset += segLen;

    legendHtml += `
      <li>
        <span class="legend-left">
          <span class="legend-swatch" style="background:${color}"></span>
          <span>${escapeHtml(regime)}</span>
        </span>
        <strong>${count} clauses</strong>
      </li>`;
  });

  circles += `
    <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="24" font-weight="800" fill="#1d5c42">${total}</text>
    <text x="${cx}" y="${cy + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#5a6961">Total Clauses</text>
  `;

  svg.innerHTML = circles;
  legend.innerHTML = legendHtml;
}

function renderCorpusMatrix(docs) {
  const grid = document.getElementById("corpusMatrix");
  grid.innerHTML = docs
    .map(
      (d) => `
      <div class="matrix-item">
        <span class="badge">${escapeHtml(d.jurisdiction)} · ${d.clause_count} clauses</span>
        <h4>${escapeHtml(d.title)}</h4>
        <p><strong>Regime:</strong> ${escapeHtml(d.regime)}</p>
        <p><strong>Authority:</strong> ${escapeHtml(d.authority)}</p>
      </div>`
    )
    .join("");
}

function buildGaugeSvg(scorePct, risk, abstained) {
  const r = 46;
  const circ = Math.PI * r; // semi-circle
  const dash = (scorePct / 100) * circ;
  const color = abstained ? "#a32020" : risk === "low" ? "#1d5c42" : "#c77b1e";
  return `
    <svg viewBox="0 0 130 85" width="145" height="92" role="img" aria-label="Grounding Score Gauge">
      <path d="M 19 68 A 46 46 0 0 1 111 68" fill="none" stroke="#e8e2d5" stroke-width="12" stroke-linecap="round" />
      <path d="M 19 68 A 46 46 0 0 1 111 68" fill="none" stroke="${color}" stroke-width="12" stroke-linecap="round"
        stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}" />
      <text x="65" y="58" text-anchor="middle" font-size="19" font-weight="800" fill="${color}">${scorePct}%</text>
      <text x="65" y="76" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5a6961">${abstained ? "ABSTAINED" : "RISK: " + risk.toUpperCase()}</text>
    </svg>`;
}

async function runSimQuery(q) {
  const out = document.getElementById("simOutput");
  out.innerHTML = `<div class="sim-placeholder">Running multilingual retrieval &amp; citation audit...</div>`;
  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, language: "auto", provider: "local", strict_grounding: true, top_k: 4 }),
    });
    const data = await res.json();
    const g = data.grounding;
    const qa = data.query_analysis;
    const scorePct = Math.round(g.grounding_score * 100);

    const citeChips = data.citations
      .map((c) => `<span style="display:inline-block;background:#fdf3e3;border:1px solid #ecc68c;border-radius:6px;padding:2px 7px;margin:2px;font-size:0.75rem;"><strong>[${escapeHtml(c.citation_id)}]</strong> ${escapeHtml(c.section_ref)} (${Math.round(c.relevance_score * 100)}%)</span>`)
      .join("");

    out.innerHTML = `
      <div class="sim-result-grid">
        <div class="gauge-box">
          ${buildGaugeSvg(scorePct, g.hallucination_risk, g.abstained)}
          <div style="font-size:0.78rem;color:#5a6961;margin-top:4px;">
            Lang: <strong>${escapeHtml(qa.detected_language)} → ${escapeHtml(qa.response_language)}</strong><br/>
            Claims Verified: <strong>${g.verified_claims}/${g.total_claims}</strong><br/>
            Latency: <strong>${data.latency_ms} ms</strong>
          </div>
        </div>
        <div class="sim-answer-box">
          <div style="margin-bottom:8px;"><strong>Query:</strong> ${escapeHtml(q)}</div>
          <div style="white-space:pre-line;margin-bottom:10px;">${escapeHtml(data.answer)}</div>
          <div>${citeChips || "<em>No citations emitted — safe abstention triggered.</em>"}</div>
        </div>
      </div>`;
  } catch (err) {
    out.innerHTML = `<div style="color:#a32020;">Error running query: ${escapeHtml(err.message)}</div>`;
  }
}

async function initShowcase() {
  selectStage(1);
  document.querySelectorAll(".stage-node").forEach((node) => {
    node.addEventListener("click", () => selectStage(node.getAttribute("data-stage")));
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectStage(node.getAttribute("data-stage"));
      }
    });
  });

  document.querySelectorAll(".sim-btn").forEach((btn) => {
    btn.addEventListener("click", () => runSimQuery(btn.getAttribute("data-q")));
  });

  const [healthRes, corpusRes] = await Promise.all([fetch("/api/health"), fetch("/api/corpus")]);
  const health = await healthRes.json();
  const docs = await corpusRes.json();

  document.getElementById("kpiDocs").textContent = health.total_documents;
  document.getElementById("kpiClauses").textContent = health.total_chunks;
  renderRegimeDonut(docs);
  renderCorpusMatrix(docs);
}

initShowcase();
