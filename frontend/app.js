// frontend/app.js
// Client Application for Knowledge RAG with Pitch-Black / Charcoal LinkHub Theme

document.addEventListener("DOMContentLoaded", () => {
  // Elements
  const greetingEl = document.getElementById("greeting");
  const tabButtons = document.querySelectorAll(".nav-tab");
  const tabPanes = document.querySelectorAll(".tab-pane");

  // Chat Elements
  const chatForm = document.getElementById("chat-form");
  const userInput = document.getElementById("user-input");
  const inputSuggestionOverlay = document.getElementById("input-suggestion-overlay");
  const chatMessages = document.getElementById("chat-messages");
  const btnSend = document.getElementById("btn-send");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const chatHistoryStatus = document.getElementById("chat-history-status");

  // Settings & Ingestion Elements
  const modeRadios = document.querySelectorAll("input[name='index_mode']");
  const toggleSources = document.getElementById("toggle-sources");
  const toggleEval = document.getElementById("toggle-eval");
  const btnUpload = document.getElementById("btn-upload");
  const pdfUpload = document.getElementById("pdf-upload");
  const btnIndex = document.getElementById("btn-index");
  const ingestStatus = document.getElementById("ingest-status");

  // Status Elements
  const statusBox = document.getElementById("system-status-box");
  const statusText = document.getElementById("system-status-text");

  // Reviewer Elements
  const btnRefreshReviewer = document.getElementById("btn-refresh-reviewer");
  const reviewerText = document.getElementById("reviewer-briefing-text");
  const rev503 = document.getElementById("rev-503");
  const revTimeouts = document.getElementById("rev-timeouts");
  const revGroq = document.getElementById("rev-groq");
  const revUnindexed = document.getElementById("rev-unindexed");

  // Evaluation Elements
  const metricAvgFaith = document.getElementById("metric-avg-faith");
  const metricAvgRel = document.getElementById("metric-avg-rel");
  const metricAvgUtil = document.getElementById("metric-avg-util");
  const metricAvgLatency = document.getElementById("metric-avg-latency");
  const metricTotalEval = document.getElementById("metric-total-eval");
  const evalChunksLlama = document.getElementById("eval-chunks-llamaparse");
  const evalChunksPypdf = document.getElementById("eval-chunks-pypdf");
  const evalHistoryList = document.getElementById("eval-history-list");

  // State
  let evalHistory = [];

  // Greeting
  function updateGreeting() {
    const hour = new Date().getHours();
    if (hour < 12) greetingEl.textContent = "Good morning.";
    else if (hour < 17) greetingEl.textContent = "Good afternoon.";
    else greetingEl.textContent = "Good evening.";
  }
  updateGreeting();

  // Tab Navigation
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      tabPanes.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      const targetPane = document.getElementById(`tab-${btn.dataset.tab}`);
      if (targetPane) {
        targetPane.classList.add("active");
      }

      if (btn.dataset.tab === "eval") {
        loadEvaluationHistory();
      } else if (btn.dataset.tab === "reviewer") {
        loadReviewerBriefing();
      }
    });
  });

  function getActiveMode() {
    const checked = document.querySelector("input[name='index_mode']:checked");
    return checked ? checked.value : "llamaparse";
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // System Status Check
  async function checkStatus() {
    try {
      const mode = getActiveMode();
      const res = await fetch(`/api/status?mode=${mode}`);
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

  function updateRadioSelection() {
    modeRadios.forEach((r) => {
      const label = r.closest(".radio-label");
      if (label) {
        label.classList.toggle("selected", r.checked);
      }
    });
  }

  modeRadios.forEach((r) => {
    r.addEventListener("change", () => {
      updateRadioSelection();
      checkStatus();
    });
  });
  updateRadioSelection();
  checkStatus();

  // Markdown & Structured Response Renderer (ChatGPT Style)
  function renderChatGPTMarkdown(text) {
    if (!text) return "";

    let raw = escapeHtml(text);

    // 1. Inline Citations
    raw = raw.replace(/\[Source:\s*([^\]]+)\]/gi, (match, src) => {
      return `<span class="inline-citation">Source: ${src.trim()}</span>`;
    });

    // 2. Fenced Code Blocks
    raw = raw.replace(/```([a-zA-Z0-9_\-\+]*)\n([\s\S]*?)```/g, (match, lang, code) => {
      const langLabel = lang.trim() || "code";
      return `<div class="code-block"><div class="code-header"><span>${langLabel}</span><button type="button" class="code-copy-btn">Copy code</button></div><pre><code>${code.trim()}</code></pre></div>`;
    });

    // 3. Inline Code
    raw = raw.replace(/`([^`]+)`/g, "<code>$1</code>");

    // 4. Headings
    raw = raw.replace(/^### (.*$)/gim, "<h4>$1</h4>");
    raw = raw.replace(/^## (.*$)/gim, "<h3>$1</h3>");
    raw = raw.replace(/^# (.*$)/gim, "<h2>$1</h2>");

    // 5. Bold & Italics
    raw = raw.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    raw = raw.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    // 6. Structured Steps & Lifecycles (matching ChatGPT screenshot)
    const lines = raw.split("\n");
    const processed = [];
    let currentCardItems = [];
    let inStepCard = false;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      const stepMatch = line.match(/^(\d+)[\.\s]+(.*?)(?::\s*(.*))?$/);

      if (stepMatch && !line.startsWith("<h") && stepMatch[2].length > 1 && !line.includes("<div class=\"code-block")) {
        const num = stepMatch[1];
        let title = stepMatch[2];
        let desc = stepMatch[3] || "";

        if (!desc && i + 1 < lines.length && lines[i + 1].trim() && !lines[i + 1].trim().match(/^\d+[\.\s]+/)) {
          desc = lines[i + 1].trim();
          i++;
        }

        currentCardItems.push({ num, title, desc });
        inStepCard = true;
      } else {
        if (inStepCard && currentCardItems.length >= 2) {
          const cardHtml = `
            <div class="structured-card">
              <div class="structured-card-header">Agentic Architecture Steps</div>
              ${currentCardItems.map(item => `
                <div class="step-item">
                  <span class="step-num">${item.num}</span>
                  <div class="step-content">
                    <span class="step-title">${item.title}</span>
                    ${item.desc ? `<span class="step-desc">${item.desc}</span>` : ""}
                  </div>
                </div>
              `).join("")}
            </div>
          `;
          processed.push(cardHtml);
          currentCardItems = [];
          inStepCard = false;
        } else if (inStepCard) {
          currentCardItems.forEach(item => {
            processed.push(`<p><strong>${item.num}. ${item.title}</strong>${item.desc ? ` - ${item.desc}` : ""}</p>`);
          });
          currentCardItems = [];
          inStepCard = false;
        }

        if (line) {
          const quickPointMatch = line.match(/^(?:[-*]\s+)?(?:<strong>)?(Quick Point|Why It Matters|Point to Remember)(?::<\/strong>|<\/strong>\s*:|:)\s*(.+)$/i);
          if (quickPointMatch) {
            processed.push(
              `<div class="quick-point-callout"><span class="quick-point-label">${quickPointMatch[1]}</span><span class="quick-point-text">${quickPointMatch[2]}</span></div>`
            );
          } else if (line.startsWith("- ") || line.startsWith("* ")) {
            processed.push(`<li>${line.substring(2)}</li>`);
          } else if (!line.startsWith("<h") && !line.startsWith("<div") && !line.startsWith("</div") && !line.startsWith("<pre")) {
            processed.push(`<p>${line}</p>`);
          } else {
            processed.push(line);
          }
        }
      }
    }

    if (inStepCard && currentCardItems.length >= 2) {
      const cardHtml = `
        <div class="structured-card">
          <div class="structured-card-header">Agentic Architecture Steps</div>
          ${currentCardItems.map(item => `
            <div class="step-item">
              <span class="step-num">${item.num}</span>
              <div class="step-content">
                <span class="step-title">${item.title}</span>
                ${item.desc ? `<span class="step-desc">${item.desc}</span>` : ""}
              </div>
            </div>
          `).join("")}
        </div>
      `;
      processed.push(cardHtml);
    } else if (inStepCard) {
      currentCardItems.forEach(item => {
        processed.push(`<p><strong>${item.num}. ${item.title}</strong>${item.desc ? ` - ${item.desc}` : ""}</p>`);
      });
    }

    return processed.join("");
  }

  // Copy helper
  chatMessages.addEventListener("click", (e) => {
    const copyBtn = e.target.closest(".btn-copy");
    if (copyBtn) {
      const textToCopy = copyBtn.dataset.answer || "";
      if (textToCopy) {
        navigator.clipboard.writeText(textToCopy);
        const original = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = original;
        }, 2000);
      }
      return;
    }

    const codeCopy = e.target.closest(".code-copy-btn");
    if (codeCopy) {
      const block = codeCopy.closest(".code-block");
      const code = block ? block.querySelector("pre code")?.innerText : "";
      if (code) {
        navigator.clipboard.writeText(code);
        codeCopy.textContent = "Copied!";
        setTimeout(() => {
          codeCopy.textContent = "Copy code";
        }, 2000);
      }
    }
  });

  // Persistent Chat History Configuration (Keeps last 10 queries across reloads)
  const CHAT_STORAGE_KEY = "knowledge_rag_chat_history_v1";
  const MAX_SAVED_CHATS = 10;

  function removeWelcomeMessage() {
    const welcome = document.getElementById("welcome-message");
    if (welcome) welcome.remove();
  }

  function updateChatHistoryCounter(count) {
    if (!chatHistoryStatus) return;
    if (count === 0) {
      chatHistoryStatus.textContent = "0/10 past queries stored";
    } else {
      chatHistoryStatus.textContent = `${count}/${MAX_SAVED_CHATS} past queries preserved`;
    }
  }

  function getSavedHistory() {
    try {
      const raw = localStorage.getItem(CHAT_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
      console.warn("Failed to parse local chat history:", e);
      return [];
    }
  }

  function getSafeErrorMessage(errorObj, fallbackMessage) {
    const fallback = fallbackMessage || "Something went wrong while processing your request. Please try again.";
    if (!errorObj) return fallback;
    if (errorObj.is_timeout) return "The request timed out while waiting for a response. Please try again.";
    if (errorObj.is_overloaded) return "The AI service is temporarily busy. Please try again shortly.";

    const raw = typeof errorObj === "string"
      ? errorObj
      : (errorObj.user_message || errorObj.details || "");
    if (!raw) return fallback;

    // Never expose Python exceptions, stack traces, memory addresses, or internal URLs in the UI
    const isSystemError = /\b(?:RuntimeError|ValueError|TypeError|KeyError|AttributeError|IndexError|OSError|ConnectionError|TimeoutError|ReadTimeout|HTTPError|Exception|Traceback)\b|0x[0-9a-f]+|https?:\/\/|C:\\|\/src\//i.test(raw);
    return isSystemError ? fallback : raw;
  }

  function saveChatTurn(query, responseData) {
    if (!responseData || responseData.error) return;
    try {
      const history = getSavedHistory();
      history.push({
        id: "turn-" + Date.now(),
        query: query,
        response: responseData,
        timestamp: Date.now()
      });
      // Maintain at most the 10 most recent queries
      const trimmed = history.slice(-MAX_SAVED_CHATS);
      localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(trimmed));
      updateChatHistoryCounter(trimmed.length);
    } catch (e) {
      console.warn("Failed to save chat turn to localStorage:", e);
    }
  }

  function renderUserRow(query) {
    removeWelcomeMessage();
    const userRow = document.createElement("div");
    userRow.className = "message-row user-row";
    userRow.innerHTML = `<div class="user-bubble">${escapeHtml(query)}</div>`;
    chatMessages.appendChild(userRow);
    return userRow;
  }

  function renderAssistantRow(data, isRestoring = false, originalQuery = "") {
    const assistantRow = document.createElement("div");
    assistantRow.className = "message-row assistant-row";

    if (data.error) {
      const safeMsg = getSafeErrorMessage(data.error, "Unable to generate an answer right now. Please try again.");
      assistantRow.innerHTML = `
        <div class="message-body assistant-body" style="color:var(--danger);">
          <p>${escapeHtml(safeMsg)}</p>
        </div>
      `;
    } else {
      const formattedAnswer = renderChatGPTMarkdown(data.answer || "");

      // Grounded Sources Accordion
      let sourcesHtml = "";
      const canShowSources = data.grounded && data.status === "ok" && data.sources && data.sources.length > 0;
      if (canShowSources) {
        const sourceItems = data.sources
          .map((s, idx) => `
            <div class="source-chunk">
              <strong>Source [${idx + 1}]</strong> (${escapeHtml(s.source || "Document")}):
              <div class="source-content">${escapeHtml(s.snippet || s.content || s.text || "")}</div>
            </div>
          `)
          .join("");

        sourcesHtml = `
          <div class="source-accordion">
            <details>
              <summary>View ${data.sources.length} Grounded Source Chunks</summary>
              ${sourceItems}
            </details>
          </div>
        `;
      }

      // Live RAGAS Evaluation Badge
      let evalHtml = "";
      if (data.evaluation) {
        const f = data.evaluation.faithfulness !== undefined ? `${Math.round(data.evaluation.faithfulness * 100)}%` : "--";
        const r = data.evaluation.answer_relevancy !== undefined ? `${Math.round(data.evaluation.answer_relevancy * 100)}%` : "--";
        const u = data.evaluation.context_utilization !== undefined ? `${Math.round(data.evaluation.context_utilization * 100)}%` : "--";

        evalHtml = `
          <div class="bubble-eval">
            <span class="eval-pill">Faithfulness: ${f}</span>
            <span class="eval-pill">Relevancy: ${r}</span>
            <span class="eval-pill">Context Utilization: ${u}</span>
          </div>
        `;

        const evalQuery = originalQuery || data.query || "";
        if (evalQuery && !evalHistory.some(h => h.query === evalQuery && h.latency_ms === data.latency_ms)) {
          evalHistory.push({
            query: evalQuery,
            ...data.evaluation,
            latency_ms: data.latency_ms,
          });
        }
      }

      const latencyHtml = data.latency_ms !== undefined && data.latency_ms !== null
        ? `<span class="msg-latency-tag">${(Number(data.latency_ms) / 1000).toFixed(2)}s</span>`
        : "";

      // Provider Badge Pill (NVIDIA NIM vs Groq Failover)
      let providerHtml = "";
      if (data.provider === "groq") {
        providerHtml = `<span class="provider-pill groq">Groq Failover</span>`;
      } else if (data.provider === "nvidia") {
        providerHtml = `<span class="provider-pill nvidia">NVIDIA NIM</span>`;
      }

      assistantRow.innerHTML = `
        <div class="message-body assistant-body">
          ${formattedAnswer}
        </div>
        <div class="assistant-footer">
          <button type="button" class="msg-action-btn btn-copy" data-answer="${escapeHtml(data.answer || "")}">Copy</button>
          ${providerHtml}
          ${latencyHtml}
          ${sourcesHtml}
          ${evalHtml}
        </div>
      `;
    }

    chatMessages.appendChild(assistantRow);
    return assistantRow;
  }

  async function loadChatHistory() {
    let history = getSavedHistory();

    // Hydrate from server if local storage is unpopulated
    if (!history || history.length === 0) {
      try {
        const res = await fetch("/api/chat/history");
        if (res.ok) {
          const srvData = await res.json();
          if (srvData && Array.isArray(srvData.history) && srvData.history.length > 0) {
            history = srvData.history.slice(-MAX_SAVED_CHATS);
            localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(history));
          }
        }
      } catch (e) {
        // Fallback silently if offline
      }
    }

    // Filter out any previously cached error turns so old system errors do not reappear
    const cleanHistory = (history || []).filter((turn) => turn && turn.response && !turn.response.error);
    if (cleanHistory.length !== (history || []).length) {
      try {
        localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(cleanHistory));
      } catch (e) {
        // Ignore storage write errors
      }
      history = cleanHistory;
    }

    if (!history || history.length === 0) {
      updateChatHistoryCounter(0);
      return;
    }

    removeWelcomeMessage();
    chatMessages.innerHTML = "";

    history.forEach((turn) => {
      if (turn.query) {
        renderUserRow(turn.query);
      }
      if (turn.response) {
        renderAssistantRow(turn.response, true, turn.query);
      }
    });

    updateChatHistoryCounter(history.length);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  async function clearChatHistory() {
    localStorage.removeItem(CHAT_STORAGE_KEY);
    evalHistory = [];
    chatMessages.innerHTML = `
      <div class="message-row assistant-row" id="welcome-message">
        <div class="message-body assistant-body">
          <p>Welcome to Knowledge RAG. Ask any question about your indexed machine learning and agent research papers.</p>
        </div>
      </div>
    `;
    updateChatHistoryCounter(0);
    try {
      await fetch("/api/chat/history", { method: "DELETE" });
    } catch (e) {
      // Ignore background clear failure
    }
  }

  if (btnClearChat) {
    btnClearChat.addEventListener("click", () => {
      clearChatHistory();
    });
  }

  // Restore chat history on initial page load / refresh
  loadChatHistory();

  // Top 5 Suggested Questions Input Placeholder Loop (2s display -> disappear -> next)
  const SUGGESTED_QUESTIONS = [
    "What is Retrieval-Augmented Generation (RAG), and how does it work?",
    "What is Self-RAG, and how does it decide when retrieval is necessary?",
    "What is A-RAG, and how do its hierarchical retrieval interfaces work?",
    "How do ReAct and Reflexion differ in agent reasoning and feedback?",
    "What is ToolLLM, and how does it enable LLMs to master real-world APIs?",
  ];

  function startInputSuggestionLoop() {
    if (!inputSuggestionOverlay || !userInput) return;

    let suggestionIdx = 0;
    let holdTimer = null;
    let nextTimer = null;

    function syncVisibility() {
      inputSuggestionOverlay.classList.toggle("is-typed", userInput.value.length > 0);
    }

    function showNextSuggestion() {
      clearTimeout(holdTimer);
      clearTimeout(nextTimer);

      inputSuggestionOverlay.classList.remove("disappearing", "visible");
      inputSuggestionOverlay.textContent = SUGGESTED_QUESTIONS[suggestionIdx];
      void inputSuggestionOverlay.offsetWidth;

      // Trigger smooth appear on next animation frame
      requestAnimationFrame(() => {
        inputSuggestionOverlay.classList.add("visible");
      });

      // Keep visible for 2 seconds, then disappear cleanly before advancing
      holdTimer = setTimeout(() => {
        inputSuggestionOverlay.classList.remove("visible");
        inputSuggestionOverlay.classList.add("disappearing");

        nextTimer = setTimeout(() => {
          suggestionIdx = (suggestionIdx + 1) % SUGGESTED_QUESTIONS.length;
          showNextSuggestion();
        }, 500);
      }, 2000);
    }

    userInput.addEventListener("input", syncVisibility);
    syncVisibility();
    showNextSuggestion();
  }

  startInputSuggestionLoop();

  // Chat Submission
  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = userInput.value.trim();
    if (!query) return;

    // Render user query pill
    renderUserRow(query);
    userInput.value = "";
    userInput.dispatchEvent(new Event("input"));
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // Append Loading Assistant Message
    const loaderId = "loader-" + Date.now();
    const loaderRow = document.createElement("div");
    loaderRow.id = loaderId;
    loaderRow.className = "message-row assistant-row";
    loaderRow.innerHTML = `<div class="message-body assistant-body"><p>Thinking and grounding answer...</p></div>`;
    chatMessages.appendChild(loaderRow);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    btnSend.disabled = true;

    try {
      const mode = getActiveMode();
      const enableEval = toggleEval.checked;

      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: query,
          mode: mode,
          enable_eval: enableEval,
        }),
      });

      const data = await res.json();
      const loader = document.getElementById(loaderId);
      if (loader) loader.remove();

      renderAssistantRow(data, false, query);

      // Save to persistent storage (keeps last 10 queries)
      saveChatTurn(query, data);
    } catch (err) {
      console.error("Chat request failed:", err);
      const loader = document.getElementById(loaderId);
      if (loader) loader.remove();

      const errRow = document.createElement("div");
      errRow.className = "message-row assistant-row";
      errRow.innerHTML = `
        <div class="message-body assistant-body" style="color:var(--danger);">
          <p>Unable to reach the server right now. Please try again.</p>
        </div>
      `;
      chatMessages.appendChild(errRow);
    } finally {
      btnSend.disabled = false;
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
  });

  // PDF Upload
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
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      ingestStatus.textContent = `Uploaded ${data.saved_count || data.count || 0} file(s). Ready to index.`;
      ingestStatus.className = "helper-text ok";
      pdfUpload.value = "";
      checkStatus();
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

      const res = await fetch(`/api/index?mode=${mode}`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (data.error) {
        console.error("Indexing error:", data.error);
        ingestStatus.textContent = getSafeErrorMessage(data.error, "Indexing could not be completed. Check server logs.");
        ingestStatus.className = "helper-text error";
      } else {
        ingestStatus.textContent = data.message || "Indexing complete.";
        ingestStatus.className = "helper-text ok";
      }
      checkStatus();
    } catch (err) {
      console.error("Indexing request failed:", err);
      ingestStatus.textContent = "Indexing could not be completed. Please try again.";
      ingestStatus.className = "helper-text error";
    } finally {
      btnIndex.disabled = false;
    }
  });

  // Load Evaluation History
  async function loadEvaluationHistory() {
    try {
      const res = await fetch("/api/evaluation/history");
      const data = await res.json();
      evalHistory = data.history || [];

      // Populate available vector store chunk counts for LlamaParse and PyPDF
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

      // Calculate Avg Latency across all chat queries (without requiring eval toggle), once > 3 queries exist
      const serverLatencies = Array.isArray(data.latencies)
        ? data.latencies.filter((v) => typeof v === "number" && !isNaN(v))
        : [];
      const localLatencies = getSavedHistory()
        .map((turn) => turn?.response?.latency_ms)
        .filter((v) => typeof v === "number" && !isNaN(v));
      const allLatencies = serverLatencies.length >= localLatencies.length
        ? serverLatencies
        : localLatencies;

      metricAvgLatency.textContent = allLatencies.length > 3
        ? `${(allLatencies.reduce((acc, v) => acc + v, 0) / allLatencies.length / 1000).toFixed(2)}s`
        : "--s";

      if (!evalHistory.length) {
        metricAvgFaith.textContent = "--%";
        metricAvgRel.textContent = "--%";
        metricAvgUtil.textContent = "--%";
        metricTotalEval.textContent = "0";
        evalHistoryList.innerHTML = `<p class="empty-state">No queries evaluated yet. Enable 'Run live RAGAS evaluation' in the sidebar to score responses.</p>`;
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
                <span>Latency: ${entry.latency_ms || "--"}ms</span>
              </div>
            </div>
          `;
        })
        .join("");
    } catch (err) {
      console.error("Error loading evaluation metrics:", err);
      evalHistoryList.innerHTML = `<p class="empty-state">Unable to load evaluation metrics right now.</p>`;
    }
  }

  // Load Reviewer Briefing
  async function loadReviewerBriefing() {
    reviewerText.textContent = "Scanning telemetry logs, failover events, and unindexed documents...";
    try {
      const res = await fetch("/api/reviewer/briefing");
      const data = await res.json();

      if (data.telemetry) {
        rev503.textContent = data.telemetry.http_503_count || 0;
        revTimeouts.textContent = data.telemetry.timeout_count || 0;
        revGroq.textContent = data.telemetry.groq_failover_count || 0;
      }
      if (data.corpus) {
        revUnindexed.textContent = data.corpus.unindexed_markdown || 0;
      }

      reviewerText.textContent = data.briefing || "No telemetry briefing available.";
    } catch (err) {
      console.error("Failed to load reviewer briefing:", err);
      reviewerText.textContent = "Unable to load reviewer briefing right now.";
    }
  }

  btnRefreshReviewer.addEventListener("click", loadReviewerBriefing);
});
