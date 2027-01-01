// frontend/app.js
// Public ChatGPT-Style User Client for Knowledge RAG (Max 10 messages per chat session)

document.addEventListener("DOMContentLoaded", () => {
  // Layout & Navigation Elements
  const chatStage = document.getElementById("chat-stage");
  const chatMessages = document.getElementById("chat-messages");
  const chatForm = document.getElementById("chat-form");
  const userInput = document.getElementById("user-input");
  const inputSuggestionOverlay = document.getElementById("input-suggestion-overlay");
  const btnSend = document.getElementById("btn-send");

  // Limit Alert & Sidebar Elements
  const chatLimitAlert = document.getElementById("chat-limit-alert");
  const btnLimitNewChat = document.getElementById("btn-limit-new-chat");
  const btnNewChat = document.getElementById("btn-new-chat");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const toggleSources = document.getElementById("toggle-sources");
  const sidebarHistoryList = document.getElementById("sidebar-history-list");
  const chatHistoryStatus = document.getElementById("chat-history-status");
  const starterButtons = document.querySelectorAll(".starter-item");

  // Minimal Public Health Indicator
  const healthDot = document.getElementById("health-dot");
  const healthLabel = document.getElementById("health-label");

  const LEGACY_STORAGE_KEY = "knowledge_rag_chat_history_v1";
  const CHATS_STORAGE_KEY = "knowledge_rag_chats_v2";
  const ACTIVE_CHAT_KEY = "knowledge_rag_active_chat_v2";
  const MAX_MESSAGES_PER_CHAT = 10;
  const MAX_SAVED_SESSIONS = 15;

  let chats = [];
  let activeChatId = null;

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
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

    const isSystemError = /\b(?:RuntimeError|ValueError|TypeError|KeyError|AttributeError|IndexError|OSError|ConnectionError|TimeoutError|ReadTimeout|HTTPError|Exception|Traceback)\b|0x[0-9a-f]+|https?:\/\/|C:\\|\/src\//i.test(raw);
    return isSystemError ? fallback : raw;
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health?mode=llamaparse");
      const data = await res.json();
      if (data && data.index_ready) {
        healthDot.classList.remove("offline");
        healthLabel.textContent = "Knowledge RAG";
      } else {
        healthDot.classList.add("offline");
        healthLabel.textContent = "Knowledge RAG (Index Pending)";
      }
    } catch {
      healthDot.classList.add("offline");
      healthLabel.textContent = "Knowledge RAG (Offline)";
    }
  }
  checkHealth();

  // Markdown & Structured Response Renderer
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

    // 6. Structured Steps & Quick Point Callouts
    const lines = raw.split("\n");
    const processed = [];
    let currentCardItems = [];
    let inStepCard = false;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      const stepMatch = line.match(/^(\d+)[\.\s]+(.*?)(?::\s*(.*))?$/);

      if (stepMatch && !line.startsWith("<h") && stepMatch[2].length > 1 && !line.includes("<div class=\"code-block")) {
        const num = stepMatch[1];
        const title = stepMatch[2];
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
              <div class="structured-card-header">Steps</div>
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
          <div class="structured-card-header">Steps</div>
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

  // Copy helpers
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

  // Chat Session Persistence (Multiple Chats, Max 10 Messages Inside Each)
  function persistChats() {
    try {
      const trimmedChats = chats.slice(-MAX_SAVED_SESSIONS);
      localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(trimmedChats));
      if (activeChatId) {
        localStorage.setItem(ACTIVE_CHAT_KEY, activeChatId);
      } else {
        localStorage.removeItem(ACTIVE_CHAT_KEY);
      }
    } catch {
      // Ignore storage write errors
    }
  }

  function loadStoredChats() {
    try {
      const rawV2 = localStorage.getItem(CHATS_STORAGE_KEY);
      if (rawV2) {
        const parsed = JSON.parse(rawV2);
        if (Array.isArray(parsed)) {
          chats = parsed.map((c) => ({
            ...c,
            turns: Array.isArray(c.turns)
              ? c.turns.filter((t) => t && t.response && !t.response.error).slice(0, MAX_MESSAGES_PER_CHAT)
              : [],
          })).filter((c) => c.turns.length > 0);
        }
      } else {
        // Migrate legacy flat turns into a single grouped chat
        const rawV1 = localStorage.getItem(LEGACY_STORAGE_KEY);
        if (rawV1) {
          const oldTurns = JSON.parse(rawV1);
          if (Array.isArray(oldTurns)) {
            const cleanTurns = oldTurns
              .filter((t) => t && t.query && t.response && !t.response.error)
              .slice(-MAX_MESSAGES_PER_CHAT);
            if (cleanTurns.length > 0) {
              const firstChatId = "chat-" + Date.now();
              chats = [{
                id: firstChatId,
                title: cleanTurns[0].query,
                turns: cleanTurns,
                createdAt: Date.now(),
                updatedAt: Date.now(),
              }];
              activeChatId = firstChatId;
            }
          }
          localStorage.removeItem(LEGACY_STORAGE_KEY);
          persistChats();
        }
      }

      const savedActive = localStorage.getItem(ACTIVE_CHAT_KEY);
      if (savedActive && chats.some((c) => c.id === savedActive)) {
        activeChatId = savedActive;
      } else if (!activeChatId && chats.length > 0) {
        activeChatId = chats[chats.length - 1].id;
      }
    } catch {
      chats = [];
      activeChatId = null;
    }
  }

  function getActiveChat() {
    return chats.find((c) => c.id === activeChatId) || null;
  }

  function updateChatLimitUI(activeChat) {
    const count = activeChat ? activeChat.turns.length : 0;
    const isFull = count >= MAX_MESSAGES_PER_CHAT;

    if (chatHistoryStatus) {
      chatHistoryStatus.textContent = `${count}/${MAX_MESSAGES_PER_CHAT}`;
    }
    if (chatLimitAlert) {
      chatLimitAlert.hidden = !isFull;
    }
    if (chatForm) {
      chatForm.classList.toggle("is-locked", isFull);
    }
    if (userInput) {
      userInput.disabled = isFull;
    }
    if (btnSend) {
      btnSend.disabled = isFull;
    }
    if (inputSuggestionOverlay) {
      inputSuggestionOverlay.classList.toggle("is-typed", isFull || userInput.value.length > 0);
    }
  }

  function renderSidebarChats() {
    if (!sidebarHistoryList) return;

    if (!chats.length) {
      sidebarHistoryList.innerHTML = `<div class="sidebar-empty-hint">No chats yet.</div>`;
      return;
    }

    sidebarHistoryList.innerHTML = chats
      .slice()
      .reverse()
      .map((chat) => {
        const isActive = chat.id === activeChatId;
        const count = chat.turns.length;
        const fullClass = count >= MAX_MESSAGES_PER_CHAT ? " full" : "";
        return `
          <button type="button" class="sidebar-history-item${isActive ? " active" : ""}" data-chat-id="${escapeHtml(chat.id)}" title="${escapeHtml(chat.title || "Chat")}">
            <span class="sidebar-chat-title">${escapeHtml(chat.title || "New chat")}</span>
            <span class="sidebar-chat-count${fullClass}">${count}/${MAX_MESSAGES_PER_CHAT}</span>
          </button>
        `;
      })
      .join("");
  }

  function setStageEmpty(isEmpty) {
    if (chatStage) {
      chatStage.classList.toggle("is-empty", isEmpty);
    }
  }

  function renderUserRow(query) {
    setStageEmpty(false);
    const userRow = document.createElement("div");
    userRow.className = "message-row user-row";
    userRow.innerHTML = `<div class="user-bubble">${escapeHtml(query)}</div>`;
    chatMessages.appendChild(userRow);
    return userRow;
  }

  function renderAssistantRow(data) {
    setStageEmpty(false);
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

      let sourcesHtml = "";
      const showSources = toggleSources ? toggleSources.checked : true;
      const canShowSources = showSources && data.grounded && data.status === "ok" && data.sources && data.sources.length > 0;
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

      const latencyHtml = data.latency_ms !== undefined && data.latency_ms !== null
        ? `<span class="msg-latency-tag">${(Number(data.latency_ms) / 1000).toFixed(2)}s</span>`
        : "";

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
        </div>
      `;
    }

    chatMessages.appendChild(assistantRow);
    return assistantRow;
  }

  function renderActiveChat() {
    const activeChat = getActiveChat();
    chatMessages.innerHTML = "";

    if (!activeChat || activeChat.turns.length === 0) {
      setStageEmpty(true);
    } else {
      setStageEmpty(false);
      activeChat.turns.forEach((turn) => {
        if (turn.query) renderUserRow(turn.query);
        if (turn.response) renderAssistantRow(turn.response);
      });
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    renderSidebarChats();
    updateChatLimitUI(activeChat);
  }

  function startNewChat() {
    activeChatId = null;
    persistChats();
    renderActiveChat();
    userInput.value = "";
    userInput.dispatchEvent(new Event("input"));
    userInput.focus();
  }

  if (sidebarHistoryList) {
    sidebarHistoryList.addEventListener("click", (e) => {
      const btn = e.target.closest(".sidebar-history-item");
      if (!btn) return;
      const targetId = btn.dataset.chatId;
      if (targetId && chats.some((c) => c.id === targetId)) {
        activeChatId = targetId;
        persistChats();
        renderActiveChat();
      }
    });
  }

  if (toggleSources) {
    toggleSources.addEventListener("change", () => {
      if (!chatStage.classList.contains("is-empty")) {
        renderActiveChat();
      }
    });
  }

  if (btnNewChat) {
    btnNewChat.addEventListener("click", startNewChat);
  }

  if (btnLimitNewChat) {
    btnLimitNewChat.addEventListener("click", startNewChat);
  }

  if (btnClearChat) {
    btnClearChat.addEventListener("click", async () => {
      chats = [];
      activeChatId = null;
      localStorage.removeItem(LEGACY_STORAGE_KEY);
      localStorage.removeItem(CHATS_STORAGE_KEY);
      localStorage.removeItem(ACTIVE_CHAT_KEY);
      renderActiveChat();
      try {
        await fetch("/api/chat/history", { method: "DELETE" });
      } catch {
        // Ignore background clear errors
      }
    });
  }

  loadStoredChats();
  renderActiveChat();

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
      const isLocked = userInput.disabled;
      inputSuggestionOverlay.classList.toggle("is-typed", isLocked || userInput.value.length > 0);
    }

    function showNextSuggestion() {
      clearTimeout(holdTimer);
      clearTimeout(nextTimer);

      inputSuggestionOverlay.classList.remove("disappearing", "visible");
      inputSuggestionOverlay.textContent = SUGGESTED_QUESTIONS[suggestionIdx];
      void inputSuggestionOverlay.offsetWidth;

      requestAnimationFrame(() => {
        inputSuggestionOverlay.classList.add("visible");
      });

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

  async function submitQuery(queryText) {
    const query = (queryText || "").trim();
    if (!query) return;

    let activeChat = getActiveChat();
    if (activeChat && activeChat.turns.length >= MAX_MESSAGES_PER_CHAT) {
      updateChatLimitUI(activeChat);
      return;
    }

    renderUserRow(query);
    userInput.value = "";
    userInput.dispatchEvent(new Event("input"));
    chatMessages.scrollTop = chatMessages.scrollHeight;

    const loaderId = "loader-" + Date.now();
    const loaderRow = document.createElement("div");
    loaderRow.id = loaderId;
    loaderRow.className = "message-row assistant-row";
    loaderRow.innerHTML = `<div class="message-body assistant-body"><p>Thinking and grounding answer...</p></div>`;
    chatMessages.appendChild(loaderRow);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    btnSend.disabled = true;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: query,
          mode: "llamaparse",
          enable_eval: false,
        }),
      });

      const data = await res.json();
      const loader = document.getElementById(loaderId);
      if (loader) loader.remove();

      renderAssistantRow(data);

      if (data && !data.error) {
        if (!activeChat) {
          const newId = "chat-" + Date.now();
          activeChat = {
            id: newId,
            title: query,
            turns: [],
            createdAt: Date.now(),
            updatedAt: Date.now(),
          };
          chats.push(activeChat);
          activeChatId = newId;
        }
        activeChat.turns.push({
          query: query,
          response: data,
          timestamp: Date.now(),
        });
        activeChat.updatedAt = Date.now();
        persistChats();
        renderSidebarChats();
      }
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
      updateChatLimitUI(getActiveChat());
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuery(userInput.value);
  });

  starterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (userInput.disabled) return;
      userInput.value = btn.dataset.query || "";
      userInput.dispatchEvent(new Event("input"));
      userInput.focus();
    });
  });
});
