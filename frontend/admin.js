// frontend/admin.js
// Protected Admin Operations Console Client for Knowledge RAG

document.addEventListener("DOMContentLoaded", () => {
  const tabButtons = document.querySelectorAll(".nav-tab");
  const tabPanes = document.querySelectorAll(".tab-pane");

  // Sidebar & Auth Elements
  const adminUsernameLabel = document.getElementById("admin-username-label");
  const btnAdminLogout = document.getElementById("btn-admin-logout");
  const statusBox = document.getElementById("system-status-box");
  const statusText = document.getElementById("system-status-text");
  const modeRadios = document.querySelectorAll("input[name='index_mode']");

  // Upload & Ingestion Elements
  const pdfUpload = document.getElementById("pdf-upload");
  const btnUpload = document.getElementById("btn-upload");
  const btnIndex = document.getElementById("btn-index");
  const ingestStatus = document.getElementById("ingest-status");

  // Evaluation Elements
  const metricAvgFaith = document.getElementById("metric-avg-faith");
  const metricAvgRel = document.getElementById("metric-avg-rel");
  const metricAvgUtil = document.getElementById("metric-avg-util");
  const metricAvgLatency = document.getElementById("metric-avg-latency");
  const metricTotalEval = document.getElementById("metric-total-eval");
  const evalChunksLlama = document.getElementById("eval-chunks-llamaparse");
  const evalChunksPypdf = document.getElementById("eval-chunks-pypdf");
  const evalHistoryList = document.getElementById("eval-history-list");
  const btnClearEval = document.getElementById("btn-clear-eval");

  // Admin Eval Runner
  const adminEvalForm = document.getElementById("admin-eval-form");
  const adminEvalInput = document.getElementById("admin-eval-input");
  const btnRunAdminEval = document.getElementById("btn-run-admin-eval");
  const adminEvalStatus = document.getElementById("admin-eval-status");

  // Reviewer Elements
  const btnRefreshReviewer = document.getElementById("btn-refresh-reviewer");
  const reviewerText = document.getElementById("reviewer-briefing-text");
  const rev503 = document.getElementById("rev-503");
  const revTimeouts = document.getElementById("rev-timeouts");
  const revGroq = document.getElementById("rev-groq");
  const revUnindexed = document.getElementById("rev-unindexed");

  // Corpus Health Elements
  const btnRefreshCorpus = document.getElementById("btn-refresh-corpus");
  const corpusUnindexedMds = document.getElementById("corpus-unindexed-mds");
  const corpusUnindexedPdfs = document.getElementById("corpus-unindexed-pdfs");

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function getActiveMode() {
    const checked = document.querySelector("input[name='index_mode']:checked");
    return checked ? checked.value : "llamaparse";
  }

  async function adminFetch(url, options = {}) {
    const res = await fetch(url, options);
    if (res.status === 401) {
      window.location.href = "/admin/login";
      throw new Error("Session expired.");
    }
    return res;
  }

  function updateRadioSelection() {
    modeRadios.forEach((r) => {
      const label = r.closest(".radio-label");
      if (label) label.classList.toggle("selected", r.checked);
    });
  }

  modeRadios.forEach((r) => {
    r.addEventListener("change", () => {
      updateRadioSelection();
      checkStatus();
    });
  });

  // Tab Navigation
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      tabPanes.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");

      const pane = document.getElementById(`tab-${btn.dataset.tab}`);
      if (pane) pane.classList.add("active");

      if (btn.dataset.tab === "eval") {
        loadEvaluationHistory();
      } else if (btn.dataset.tab === "reviewer") {
        loadReviewerBriefing();
      } else if (btn.dataset.tab === "corpus") {
        loadCorpusHealth();
      }
    });
  });

  async function loadAdminSession() {
    try {
      const res = await adminFetch("/api/admin/me");
      const data = await res.json();
      if (adminUsernameLabel && data.username) {
        adminUsernameLabel.textContent = data.username;
      }
    } catch {
      // Redirect handled in adminFetch
    }
  }

  async function checkStatus() {
    try {
      const mode = getActiveMode();
      const res = await adminFetch(`/api/admin/status?mode=${mode}`);
      const data = await res.json();

      if (!data.index_ready) {
        statusBox.className = "status-box alert";
        statusText.textContent = `No index for ${mode}. Indexing required.`;
      } else if (data.unindexed_pdfs > 0 || data.unindexed_mds > 0) {
        statusBox.className = "status-box alert";
        statusText.textContent = `Alert: ${data.unindexed_pdfs + data.unindexed_mds} unindexed document(s).`;
      } else {
        statusBox.className = "status-box";
        statusText.textContent = "System Status: Online & Ready";
      }
    } catch {
      statusBox.className = "status-box alert";
      statusText.textContent = "Status: Connection offline";
    }
  }

  // Upload PDFs
  btnUpload.addEventListener("click", async () => {
    if (!pdfUpload.files.length) {
      ingestStatus.textContent = "Select PDF files first.";
      ingestStatus.className = "helper-text error";
      return;
    }

    const formData = new FormData();
    for (let i = 0; i < pdfUpload.files.length; i++) {
      formData.append("files", pdfUpload.files[i]);
    }

    ingestStatus.textContent = "Uploading PDF files...";
    ingestStatus.className = "helper-text";

    try {
      const res = await adminFetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      ingestStatus.textContent = `Uploaded ${data.saved_count || data.count || 0} file(s). Ready to index.`;
      ingestStatus.className = "helper-text ok";
      pdfUpload.value = "";
      checkStatus();
      loadCorpusHealth();
    } catch (err) {
      console.error("Upload failed:", err);
      ingestStatus.textContent = "Upload could not be completed. Please try again.";
      ingestStatus.className = "helper-text error";
    }
  });

  // Index Documents
  btnIndex.addEventListener("click", async () => {
    const mode = getActiveMode();
    ingestStatus.textContent = `Running ${mode} indexing pipeline...`;
    ingestStatus.className = "helper-text";
    btnIndex.disabled = true;

    try {
      const formData = new FormData();
      formData.append("mode", mode);

      const res = await adminFetch(`/api/index?mode=${mode}`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (data.error) {
        console.error("Indexing error:", data.error);
        ingestStatus.textContent = "Indexing could not be completed. Check server logs.";
        ingestStatus.className = "helper-text error";
      } else {
        ingestStatus.textContent = data.message || "Indexing complete.";
        ingestStatus.className = "helper-text ok";
      }
      checkStatus();
      loadEvaluationHistory();
      loadCorpusHealth();
    } catch (err) {
      console.error("Indexing failed:", err);
      ingestStatus.textContent = "Indexing could not be completed. Please try again.";
      ingestStatus.className = "helper-text error";
    } finally {
      btnIndex.disabled = false;
    }
  });

  // Load Evaluation History
  async function loadEvaluationHistory() {
    try {
      const res = await adminFetch("/api/evaluation/history");
      const data = await res.json();
      const evalHistory = data.history || [];

      if (data.chunk_counts) {
        if (evalChunksLlama) {
          const lp = Number(data.chunk_counts.llamaparse ?? 0);
          evalChunksLlama.textContent = Number.isFinite(lp) ? lp.toLocaleString() : "--";
        }
        if (evalChunksPypdf) {
          const pp = Number(data.chunk_counts.pypdf ?? 0);
          evalChunksPypdf.textContent = Number.isFinite(pp) ? pp.toLocaleString() : "--";
        }
      }

      const serverLatencies = Array.isArray(data.latencies)
        ? data.latencies.filter((v) => typeof v === "number" && !isNaN(v))
        : [];
      metricAvgLatency.textContent = serverLatencies.length > 3
        ? `${(serverLatencies.reduce((acc, v) => acc + v, 0) / serverLatencies.length / 1000).toFixed(2)}s`
        : "--s";

      if (!evalHistory.length) {
        metricAvgFaith.textContent = "--%";
        metricAvgRel.textContent = "--%";
        metricAvgUtil.textContent = "--%";
        metricTotalEval.textContent = "0";
        evalHistoryList.innerHTML = `<p class="empty-state">No queries evaluated in this session yet. Use the runner above to score a query.</p>`;
        return;
      }

      const total = evalHistory.length;
      let sumFaith = 0, sumRel = 0, sumUtil = 0;
      let validFaith = 0, validRel = 0, validUtil = 0;

      evalHistory.forEach((item) => {
        if (typeof item.faithfulness === "number" && !isNaN(item.faithfulness)) {
          sumFaith += item.faithfulness;
          validFaith++;
        }
        if (typeof item.answer_relevancy === "number" && !isNaN(item.answer_relevancy)) {
          sumRel += item.answer_relevancy;
          validRel++;
        }
        if (typeof item.context_utilization === "number" && !isNaN(item.context_utilization)) {
          sumUtil += item.context_utilization;
          validUtil++;
        }
      });

      metricAvgFaith.textContent = validFaith > 0 ? `${Math.round((sumFaith / validFaith) * 100)}%` : "--%";
      metricAvgRel.textContent = validRel > 0 ? `${Math.round((sumRel / validRel) * 100)}%` : "--%";
      metricAvgUtil.textContent = validUtil > 0 ? `${Math.round((sumUtil / validUtil) * 100)}%` : "--%";
      metricTotalEval.textContent = total;

      evalHistoryList.innerHTML = evalHistory
        .slice()
        .reverse()
        .map((entry) => {
          let pBadge = "";
          if (entry.provider === "groq") {
            pBadge = `<span class="provider-pill groq">Groq</span>`;
          } else if (entry.provider === "nvidia") {
            pBadge = `<span class="provider-pill nvidia">NVIDIA</span>`;
          }
          const latSec = entry.latency_ms !== undefined && entry.latency_ms !== null
            ? `${(Number(entry.latency_ms) / 1000).toFixed(2)}s`
            : "--";
          return `
            <div class="eval-history-card">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; margin-bottom:8px;">
                <div class="eval-query-text" style="margin-bottom:0;">${escapeHtml(entry.query || "Query")}</div>
                ${pBadge}
              </div>
              <div class="eval-scores-row">
                <span>Faithfulness: ${entry.faithfulness !== undefined ? Math.round(entry.faithfulness * 100) + "%" : "--"}</span>
                <span>Relevancy: ${entry.answer_relevancy !== undefined ? Math.round(entry.answer_relevancy * 100) + "%" : "--"}</span>
                <span>Context: ${entry.context_utilization !== undefined ? Math.round(entry.context_utilization * 100) + "%" : "--"}</span>
                <span>Latency: ${latSec}</span>
              </div>
            </div>
          `;
        })
        .join("");
    } catch (err) {
      console.error("Failed to load evaluation metrics:", err);
      evalHistoryList.innerHTML = `<p class="empty-state">Unable to load evaluation metrics right now.</p>`;
    }
  }

  // Run Live RAGAS Evaluation from Admin Console
  if (adminEvalForm) {
    adminEvalForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = adminEvalInput.value.trim();
      if (!query) return;

      btnRunAdminEval.disabled = true;
      adminEvalStatus.textContent = `Running RAG + live RAGAS evaluation (${getActiveMode()})...`;
      adminEvalStatus.className = "helper-text";

      try {
        const res = await adminFetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: query,
            mode: getActiveMode(),
            enable_eval: true,
          }),
        });
        const data = await res.json();
        if (data.error) {
          adminEvalStatus.textContent = "Evaluation could not be completed. Check server logs.";
          adminEvalStatus.className = "helper-text error";
        } else if (data.evaluation) {
          const f = Math.round((data.evaluation.faithfulness || 0) * 100);
          const r = Math.round((data.evaluation.answer_relevancy || 0) * 100);
          const c = Math.round((data.evaluation.context_utilization || 0) * 100);
          adminEvalStatus.textContent = `Evaluated: Faithfulness ${f}% | Relevancy ${r}% | Context ${c}%`;
          adminEvalStatus.className = "helper-text ok";
          adminEvalInput.value = "";
        } else {
          adminEvalStatus.textContent = `Completed with status '${data.status}' (RAGAS skipped on non-grounded output).`;
          adminEvalStatus.className = "helper-text";
        }
        await loadEvaluationHistory();
      } catch (err) {
        console.error("Admin eval failed:", err);
        adminEvalStatus.textContent = "Evaluation request failed. Please try again.";
        adminEvalStatus.className = "helper-text error";
      } finally {
        btnRunAdminEval.disabled = false;
      }
    });
  }

  if (btnClearEval) {
    btnClearEval.addEventListener("click", async () => {
      try {
        await adminFetch("/api/admin/evaluation/history", { method: "DELETE" });
        await loadEvaluationHistory();
      } catch (err) {
        console.error("Failed to reset metrics:", err);
      }
    });
  }

  // Load Reviewer Briefing
  async function loadReviewerBriefing() {
    reviewerText.textContent = "Scanning telemetry logs, failover events, and unindexed documents...";
    try {
      const res = await adminFetch("/api/reviewer/briefing");
      const data = await res.json();

      if (data.telemetry) {
        rev503.textContent = data.telemetry.http_503_count || 0;
        revTimeouts.textContent = data.telemetry.timeout_count || 0;
        revGroq.textContent = data.telemetry.groq_failover_count || 0;
      }
      if (data.corpus) {
        revUnindexed.textContent = data.corpus.total_unindexed ?? 0;
      }

      reviewerText.textContent = data.briefing || "No telemetry briefing available.";
    } catch (err) {
      console.error("Failed to load reviewer briefing:", err);
      reviewerText.textContent = "Unable to load reviewer briefing right now.";
    }
  }

  // Load Corpus Health Details
  async function loadCorpusHealth() {
    try {
      const res = await adminFetch("/api/reviewer/briefing");
      const data = await res.json();
      const corpus = data.corpus || {};
      const mds = corpus.unindexed_mds || [];
      const pdfs = corpus.unindexed_pdfs || [];

      if (corpusUnindexedMds) {
        corpusUnindexedMds.innerHTML = mds.length
          ? mds.map((f) => `<div class="corpus-file-item">${escapeHtml(f)}</div>`).join("")
          : `<p class="empty-state">All LlamaParse markdown files are indexed.</p>`;
      }
      if (corpusUnindexedPdfs) {
        corpusUnindexedPdfs.innerHTML = pdfs.length
          ? pdfs.map((f) => `<div class="corpus-file-item">${escapeHtml(f)}</div>`).join("")
          : `<p class="empty-state">All PDFs in docs/ are indexed.</p>`;
      }
    } catch {
      if (corpusUnindexedMds) corpusUnindexedMds.innerHTML = `<p class="empty-state">Unable to inspect corpus.</p>`;
      if (corpusUnindexedPdfs) corpusUnindexedPdfs.innerHTML = `<p class="empty-state">Unable to inspect corpus.</p>`;
    }
  }

  if (btnRefreshReviewer) btnRefreshReviewer.addEventListener("click", loadReviewerBriefing);
  if (btnRefreshCorpus) btnRefreshCorpus.addEventListener("click", loadCorpusHealth);

  if (btnAdminLogout) {
    btnAdminLogout.addEventListener("click", async () => {
      try {
        await fetch("/api/admin/logout", { method: "POST" });
      } finally {
        window.location.href = "/admin/login";
      }
    });
  }

  // Initialize Admin Console
  updateRadioSelection();
  loadAdminSession();
  checkStatus();
  loadEvaluationHistory();
});
