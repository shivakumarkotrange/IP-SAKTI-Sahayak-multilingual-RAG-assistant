const state = {
  uiLang: "en",
  lastResponse: null,
};

const UI_STRINGS = {
  en: {
    subtitle: "Multilingual, Source-Cited Ayurveda IP & Regulatory Guidance Assistant",
    corpusBtn: "Corpus Library",
    addDocBtn: "+ Add Document",
    controlsHeading: "Query & Guardrail Controls",
    respLangLabel: "Response Language",
    jurisdictionLabel: "Jurisdiction",
    regimeLabel: "IP / Regulatory Regime",
    providerLabel: "Generation Mode",
    strictLabel: "Strict Abstention Gate & Citation Audit",
    samplesHeading: "Sample Queries",
    welcomeTitle: "Ask any question on Ayurveda Intellectual Property & Regulatory Compliance",
    welcomeBody:
      "Every answer is retrieved from verified statutory and regulatory clauses, tagged with clickable [SRC-k] citations, and audited sentence-by-sentence against source excerpts. If evidence is insufficient, Sahayak explicitly abstains instead of guessing.",
    composerHint: "Supports cross-lingual Ayurveda & IP terms (e.g., हल्दी, अश्वगंधा, धारा 3(p), Form III)",
    askBtn: "Ask Sahayak →",
    sourcesHeading: "Cited Sources & Audit",
    emptyInspector:
      "Run a query to inspect retrieved statutory clauses, multilingual query expansions, and sentence-level grounding scores.",
    corpusModalTitle: "Indexed Statutory & Regulatory Corpus",
    ingestModalTitle: "Add Custom Regulatory Notice or Guideline",
  },
  hi: {
    subtitle: "बहुभाषी, स्रोत-उद्धृत आयुर्वेद बौद्धिक संपदा एवं विनियामक मार्गदर्शन सहायक",
    corpusBtn: "संग्रह पुस्तकालय",
    addDocBtn: "+ दस्तावेज़ जोड़ें",
    controlsHeading: "प्रश्न एवं सुरक्षा नियंत्रण",
    respLangLabel: "उत्तर की भाषा",
    jurisdictionLabel: "अधिकार क्षेत्र (Jurisdiction)",
    regimeLabel: "IP / विनियामक क्षेत्र",
    providerLabel: "जेनरेशन मोड",
    strictLabel: "सख्त एब्सटेंशन गेट एवं उद्धरण ऑडिट",
    samplesHeading: "उदाहरण प्रश्न",
    welcomeTitle: "आयुर्वेद बौद्धिक संपदा (IP) और विनियामक अनुपालन पर कोई भी प्रश्न पूछें",
    welcomeBody:
      "प्रत्येक उत्तर सत्यापित वैधानिक प्रावधानों से प्राप्त किया जाता है, क्लिक करने योग्य [SRC-k] उद्धरणों के साथ आता है, और भ्रम (hallucination) रोकने हेतु वाक्य-दर-वाक्य सत्यापित होता है।",
    composerHint: "अंग्रेजी, हिन्दी और हिंग्लिश शब्दों का समर्थन (जैसे हल्दी, अश्वगंधा, धारा 3(p), Form III)",
    askBtn: "सहायक से पूछें →",
    sourcesHeading: "उद्धृत स्रोत एवं ऑडिट",
    emptyInspector:
      "खोजे गए वैधानिक अनुच्छेद, बहुभाषी विस्तार और ग्राउंडिंग स्कोर देखने के लिए कोई प्रश्न पूछें।",
    corpusModalTitle: "अनुक्रमित वैधानिक एवं विनियामक संग्रह",
    ingestModalTitle: "कस्टम विनियामक सूचना या दिशानिर्देश जोड़ें",
  },
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderFormattedAnswer(text) {
  const escaped = escapeHtml(text);
  const lines = escaped.split("\n");
  let html = "";
  let inList = false;

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      continue;
    }
    if (line.startsWith("### ")) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      html += `<h3>${formatInline(line.slice(4))}</h3>`;
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${formatInline(line.slice(2))}</li>`;
    } else {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      html += `<p>${formatInline(line)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function formatInline(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\[SRC-(\d+)\]/g, '<button type="button" class="cite-pill" data-src="SRC-$1">[SRC-$1]</button>');
}

async function refreshHealth() {
  const res = await fetch("/api/health");
  const data = await res.json();
  document.getElementById("healthText").textContent =
    `${data.active_provider} · ${data.total_documents} docs · ${data.total_chunks} clauses`;

  const jSelect = document.getElementById("jurisdictionSelect");
  const curJ = jSelect.value;
  jSelect.innerHTML = '<option value="">All Jurisdictions</option>';
  for (const j of data.available_jurisdictions) {
    const opt = document.createElement("option");
    opt.value = j;
    opt.textContent = j;
    jSelect.appendChild(opt);
  }
  jSelect.value = curJ;

  const rSelect = document.getElementById("regimeSelect");
  const curR = rSelect.value;
  rSelect.innerHTML = '<option value="">All Regimes</option>';
  for (const r of data.available_regimes) {
    const opt = document.createElement("option");
    opt.value = r;
    opt.textContent = r;
    rSelect.appendChild(opt);
  }
  rSelect.value = curR;
}

function appendUserMessage(query) {
  const container = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className = "msg-user";
  div.textContent = query;
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

function appendAssistantResponse(data) {
  state.lastResponse = data;
  const container = document.getElementById("chatMessages");
  const card = document.createElement("div");
  card.className = "msg-assistant";

  const g = data.grounding;
  const qa = data.query_analysis;
  const riskClass = `risk-${g.hallucination_risk}`;
  const riskLabel = g.abstained
    ? "ABSTAINED (Hallucination Blocked)"
    : `Risk: ${g.hallucination_risk.toUpperCase()} · Grounding ${(g.grounding_score * 100).toFixed(0)}%`;

  const claimsHtml = g.claim_audits
    .map(
      (c) => `
      <div class="audit-row">
        <div><strong>${c.supported ? "✅ Verified" : "⚠️ Flagged"}</strong> (${(c.support_score * 100).toFixed(0)}% overlap) ${
          c.cited_ids.length ? `· Cited: ${c.cited_ids.join(", ")}` : "· No citation"
        }</div>
        <div>${escapeHtml(c.sentence)}</div>
        ${c.issue ? `<div style="color:#9b1c1c;">Issue: ${escapeHtml(c.issue)}</div>` : ""}
      </div>`
    )
    .join("");

  const expansions = qa.expanded_terms.length
    ? qa.expanded_terms.slice(0, 10).map((t) => escapeHtml(t)).join(", ")
    : "None needed";

  card.innerHTML = `
    <div class="msg-meta-bar">
      <span class="risk-badge ${riskClass}">${riskLabel}</span>
      <span class="meta-chip">Lang: ${escapeHtml(qa.detected_language)} → ${escapeHtml(qa.response_language)}</span>
      <span class="meta-chip">Mode: ${escapeHtml(data.mode_used)}</span>
      <span class="meta-chip">${data.latency_ms} ms</span>
    </div>
    <div class="answer-body">${renderFormattedAnswer(data.answer)}</div>
    <details class="audit-details">
      <summary>Grounding &amp; Multilingual Audit (${g.verified_claims}/${g.total_claims} claims verified · ${data.citations.length} sources)</summary>
      <div class="audit-row">
        <div><strong>Normalized Query:</strong> ${escapeHtml(qa.normalized_query)}</div>
        <div><strong>Cross-lingual Expansion:</strong> ${expansions}</div>
        <div><strong>Inferred Regimes:</strong> ${qa.inferred_regimes.length ? escapeHtml(qa.inferred_regimes.join(" | ")) : "General"}</div>
      </div>
      ${claimsHtml}
    </details>
  `;

  container.appendChild(card);
  container.scrollTop = container.scrollHeight;
  renderInspector(data);
}

function renderInspector(data) {
  const badge = document.getElementById("citationCountBadge");
  const body = document.getElementById("inspectorContent");
  badge.textContent = `${data.citations.length} sources`;

  if (!data.citations.length) {
    body.innerHTML = `
      <div class="empty-inspector">
        <strong>Abstention Triggered:</strong><br/>
        ${escapeHtml(data.grounding.abstention_reason || "No sufficiently relevant statutory excerpts matched this query.")}
      </div>`;
    return;
  }

  body.innerHTML = data.citations
    .map(
      (src) => `
      <div class="source-card" id="card-${escapeHtml(src.citation_id)}">
        <div class="source-top">
          <span class="source-id">[${escapeHtml(src.citation_id)}]</span>
          <span class="source-score">Relevance ${(src.relevance_score * 100).toFixed(0)}% (BM25 ${src.bm25_score.toFixed(2)} · TF-IDF ${src.tfidf_score.toFixed(2)})</span>
        </div>
        <div class="source-title">${escapeHtml(src.section_ref)} — ${escapeHtml(src.heading)}</div>
        <div class="source-meta">${escapeHtml(src.title)} · ${escapeHtml(src.jurisdiction)} · ${escapeHtml(src.authority)} (${escapeHtml(src.effective_year)})</div>
        <p class="source-excerpt">${escapeHtml(src.excerpt)}</p>
        ${src.excerpt_hi ? `<div class="source-excerpt-hi">${escapeHtml(src.excerpt_hi)}</div>` : ""}
        ${src.source_url ? `<a class="source-link" href="${escapeHtml(src.source_url)}" target="_blank" rel="noopener noreferrer">Official Reference ↗</a>` : ""}
      </div>`
    )
    .join("");
}

async function runQuery(queryText) {
  const btn = document.getElementById("submitBtn");
  btn.disabled = true;
  appendUserMessage(queryText);

  try {
    const payload = {
      query: queryText,
      language: document.getElementById("langSelect").value,
      jurisdiction: document.getElementById("jurisdictionSelect").value || null,
      regime: document.getElementById("regimeSelect").value || null,
      provider: document.getElementById("providerSelect").value,
      strict_grounding: document.getElementById("strictGroundingToggle").checked,
      top_k: 5,
    };
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Request failed");
    }
    appendAssistantResponse(data);
  } catch (err) {
    const container = document.getElementById("chatMessages");
    const errDiv = document.createElement("div");
    errDiv.className = "msg-assistant";
    errDiv.innerHTML = `<strong style="color:#9b1c1c;">Error:</strong> ${escapeHtml(err.message)}`;
    container.appendChild(errDiv);
  } finally {
    btn.disabled = false;
  }
}

function toggleUiLanguage() {
  state.uiLang = state.uiLang === "en" ? "hi" : "en";
  const dict = UI_STRINGS[state.uiLang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });
}

async function openCorpusModal() {
  const res = await fetch("/api/corpus");
  const docs = await res.json();
  const list = document.getElementById("corpusList");
  list.innerHTML = docs
    .map(
      (d) => `
      <div class="corpus-item">
        <h4>${escapeHtml(d.title)}</h4>
        <p><strong>हिन्दी:</strong> ${escapeHtml(d.title_hi)}</p>
        <p><strong>Jurisdiction:</strong> ${escapeHtml(d.jurisdiction)}</p>
        <p><strong>Regime:</strong> ${escapeHtml(d.regime)}</p>
        <p><strong>Authority:</strong> ${escapeHtml(d.authority)}</p>
        <p><strong>Clauses:</strong> ${d.clause_count} · <strong>Year:</strong> ${escapeHtml(d.effective_year)} ${d.is_custom ? "· <em>Custom</em>" : ""}</p>
      </div>`
    )
    .join("");
  document.getElementById("corpusModal").classList.remove("hidden");
}

function setupEvents() {
  document.getElementById("uiLangToggle").addEventListener("click", toggleUiLanguage);
  document.getElementById("openCorpusBtn").addEventListener("click", openCorpusModal);
  document.getElementById("openIngestBtn").addEventListener("click", () => {
    document.getElementById("ingestStatus").classList.add("hidden");
    document.getElementById("ingestModal").classList.remove("hidden");
  });

  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => {
      document.getElementById(el.getAttribute("data-close")).classList.add("hidden");
    });
  });

  document.getElementById("queryForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("queryInput");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    runQuery(q);
  });

  document.getElementById("queryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("queryForm").requestSubmit();
    }
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-query");
      runQuery(q);
    });
  });

  document.getElementById("chatMessages").addEventListener("click", (e) => {
    const pill = e.target.closest(".cite-pill");
    if (!pill) return;
    const srcId = pill.getAttribute("data-src");
    const card = document.getElementById(`card-${srcId}`);
    if (!card) return;
    document.querySelectorAll(".source-card.highlighted").forEach((c) => c.classList.remove("highlighted"));
    card.classList.add("highlighted");
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });

  document.querySelectorAll(".tab-btn").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.getAttribute("data-tab");
      document.getElementById("ingestTextForm").classList.toggle("hidden", target !== "pasteTab");
      document.getElementById("ingestFileForm").classList.toggle("hidden", target !== "fileTab");
    });
  });

  document.getElementById("ingestTextForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("ingestStatus");
    status.classList.remove("hidden", "error");
    status.textContent = "Indexing document...";
    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: document.getElementById("docTitle").value,
          jurisdiction: document.getElementById("docJurisdiction").value,
          regime: document.getElementById("docRegime").value,
          authority: document.getElementById("docAuthority").value,
          section_ref: document.getElementById("docSection").value,
          content: document.getElementById("docContent").value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to index");
      status.textContent = data.message;
      e.target.reset();
      await refreshHealth();
    } catch (err) {
      status.classList.add("error");
      status.textContent = err.message;
    }
  });

  document.getElementById("ingestFileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("ingestStatus");
    status.classList.remove("hidden", "error");
    status.textContent = "Uploading and indexing file...";
    try {
      const formData = new FormData();
      formData.append("file", document.getElementById("docFile").files[0]);
      formData.append("title", document.getElementById("fileTitle").value);
      formData.append("jurisdiction", document.getElementById("fileJurisdiction").value);
      formData.append("regime", document.getElementById("fileRegime").value);
      const res = await fetch("/api/ingest-file", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      status.textContent = data.message;
      e.target.reset();
      await refreshHealth();
    } catch (err) {
      status.classList.add("error");
      status.textContent = err.message;
    }
  });
}

setupEvents();
refreshHealth();
