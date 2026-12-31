const API_URL = "";
let currentMode = "chat";
let currentConversationId = null;

// WebSocket connection management variables
let chatSocket = null;
let activeStreamMessageId = null;
let activeStreamText = "";
let activeStreamStepperSteps = [];
let activeLoadingId = null;
let activeStreamConversationId = null;
let isStreamInFlight = false;

// Async race-condition sequence tokens
let _switchConvSeq = 0;
let _fetchFilesSeq = 0;
let _loadConvsSeq = 0;

// ==========================================
// 0. XSS SANITIZATION HELPERS
// ==========================================
const ALLOWED_SANITIZE_URI_REGEXP = /^(?:(?:https?|media):|\/(?![/\\])|#)/i;
const BLOCKED_DATA_URI_ATTRS = new Set(['src', 'href', 'xlink:href', 'action', 'formaction', 'poster']);
const _domPurifyHookedInstances = new WeakSet();
let _imageModalHideTimer = null;
let _kgModalHideTimer = null;

function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function hasUnsafePathTraversal(rawPath) {
    let decoded = rawPath;
    for (let i = 0; i < 2; i++) {
        try {
            const next = decodeURIComponent(decoded);
            if (next === decoded) break;
            decoded = next;
        } catch (_) {
            break;
        }
    }
    if (decoded.includes("\\") || decoded.includes("\x00")) return true;
    const withoutQuery = decoded.split(/[?#]/, 1)[0];
    const segments = withoutQuery.split("/");
    return segments.some(seg => seg === ".." || seg === ".");
}

function sanitizeUrl(rawUrl) {
    if (rawUrl === null || rawUrl === undefined) return "";
    const trimmed = String(rawUrl).trim();
    if (!trimmed) return "";
    // Strip control characters and ASCII whitespace before scheme checks (blocks java\tscript:)
    const stripped = trimmed.replace(/[\u0000-\u0020\u007f]+/g, "");
    if (!stripped) return "";
    if (stripped.startsWith("/") && !stripped.startsWith("//") && !stripped.startsWith("/\\")) {
        // Inline dot-segment traversal check (blocks /storage/../auth/logout) while keeping sanitizeUrl self-contained
        let decoded = stripped;
        for (let i = 0; i < 2; i++) {
            try {
                const next = decodeURIComponent(decoded);
                if (next === decoded) break;
                decoded = next;
            } catch (_) {
                break;
            }
        }
        if (decoded.includes("\\") || decoded.includes("\x00")) return "";
        if (decoded.split(/[?#]/, 1)[0].split("/").some(seg => seg === ".." || seg === ".")) return "";
        return trimmed;
    }
    const schemeMatch = stripped.match(/^([a-z][a-z0-9+.-]*):/i);
    if (schemeMatch) {
        const scheme = schemeMatch[1].toLowerCase();
        if (scheme === "http" || scheme === "https" || scheme === "media") {
            return trimmed;
        }
        return "";
    }
    return "";
}

function ensureDomPurifyHooks(purify) {
    if (!purify || typeof purify.addHook !== "function" || _domPurifyHookedInstances.has(purify)) {
        return;
    }
    purify.addHook('uponSanitizeAttribute', (node, data) => {
        const attrName = (data && typeof data.attrName === "string") ? data.attrName.toLowerCase() : "";
        if (!BLOCKED_DATA_URI_ATTRS.has(attrName)) return;
        const rawValue = (data && typeof data.attrValue === "string") ? data.attrValue : "";
        const normalized = rawValue.replace(/[\u0000-\u0020\u007f]+/g, "");
        if (/^data:/i.test(normalized)) {
            data.keepAttr = false;
        }
    });
    _domPurifyHookedInstances.add(purify);
}

function sanitizeHtml(html) {
    if (html === null || html === undefined) return "";
    const raw = String(html);
    if (typeof DOMPurify !== "undefined" && typeof DOMPurify.sanitize === "function") {
        ensureDomPurifyHooks(DOMPurify);
        return DOMPurify.sanitize(raw, {
            ALLOWED_URI_REGEXP: ALLOWED_SANITIZE_URI_REGEXP,
            FORBID_TAGS: ['script', 'style', 'iframe', 'object', 'embed', 'form'],
            FORBID_ATTR: ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onanimationstart']
        });
    }
    return escapeHtml(raw);
}

// Inject cursor typing styles dynamically
(function injectCursorStyles() {
    const style = document.createElement('style');
    style.textContent = `
        .stream-cursor {
            display: inline-block;
            width: 7px;
            height: 15px;
            background-color: #8b5cf6;
            border-radius: 2px;
            margin-left: 4px;
            vertical-align: -2px;
            animation: cursorBlink 0.8s infinite;
        }
        .dark .stream-cursor {
            background-color: #a78bfa;
        }
        @keyframes cursorBlink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0; }
        }
    `;
    document.head.appendChild(style);
})();

let reconnectAttempts = 0;
const MAX_RECONNECT_ATTEMPTS = 5;

function connectWebSocket() {
    if (chatSocket && (chatSocket.readyState === WebSocket.OPEN || chatSocket.readyState === WebSocket.CONNECTING)) {
        return;
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    let wsHost = window.location.host;
    if (API_URL) {
        try {
            const urlObj = new URL(API_URL);
            wsHost = urlObj.host;
        } catch(e) {}
    }
    const wsUrl = `${protocol}//${wsHost}/tools/ws/chat`;
    console.log("Connecting to WebSocket:", wsUrl);

    chatSocket = new WebSocket(wsUrl);

    chatSocket.onopen = () => {
        console.log("WebSocket connection established");
        reconnectAttempts = 0; // Reset counter on successful connection
    };

    chatSocket.onclose = async (event) => {
        console.log("WebSocket connection closed, code =", event.code, "reason =", event.reason);
        // Never leave send button locked or spinner stuck if the socket drops mid-turn
        if (activeLoadingId) {
            removeLoading(activeLoadingId);
            activeLoadingId = null;
        }
        isStreamInFlight = false;
        activeStreamConversationId = null;
        activeStreamMessageId = null;
        activeStreamText = "";
        activeStreamStepperSteps = [];

        // Immediate exit if closed due to explicit policy violation
        if (event.code === 1008 || event.code === 4001) {
            console.warn("WebSocket closed due to policy violation or missing identity.");
            return;
        }

        // Check if user session is still valid before attempting reconnection
        try {
            const authCheck = await fetch(`${API_URL}/auth/me`);
            if (!authCheck.ok) {
                console.warn("Session expired or invalid (HTTP " + authCheck.status + "). Showing login overlay and halting reconnect.");
                const loginOverlay = document.getElementById('login-overlay');
                if (loginOverlay) loginOverlay.classList.remove('hidden');
                const userProfile = document.getElementById('user-profile');
                if (userProfile) userProfile.classList.add('hidden');
                return;
            }
        } catch (err) {
            console.error("Auth check failed during WS reconnect:", err);
        }

        // Limit maximum reconnection attempts with backoff
        if (reconnectAttempts < MAX_RECONNECT_ATTEMPTS) {
            reconnectAttempts++;
            const delay = Math.min(3000 * reconnectAttempts, 15000);
            console.log(`Reconnecting WebSocket in ${delay / 1000}s (attempt ${reconnectAttempts}/${MAX_RECONNECT_ATTEMPTS})...`);
            setTimeout(connectWebSocket, delay);
        } else {
            console.warn("Max WebSocket reconnection attempts reached. Halting automatic reconnect.");
        }
    };

    chatSocket.onerror = (error) => {
        console.error("WebSocket error:", error);
    };

    chatSocket.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            const belongsToActiveConv =
                activeStreamConversationId === null || activeStreamConversationId === currentConversationId;

            if (data.type === "start") {
                if (activeLoadingId) {
                    removeLoading(activeLoadingId);
                    activeLoadingId = null;
                }
                activeStreamText = "";
                activeStreamStepperSteps = [];
                if (belongsToActiveConv) {
                    activeStreamMessageId = "stream-" + Date.now();
                    appendBotStreamMessage(activeStreamMessageId);
                } else {
                    activeStreamMessageId = null;
                }
            } else if (data.type === "research_step") {
                if (belongsToActiveConv && activeStreamMessageId) {
                    handleResearchStep(data);
                }
            } else if (data.type === "title_updated") {
                if (data.conversation_id && data.title) {
                    updateConversationTitleInUI(data.conversation_id, data.title);
                }
            } else if (data.type === "chunk") {
                activeStreamText += data.text || "";
                if (belongsToActiveConv && activeStreamMessageId) {
                    updateBotStreamMessage(activeStreamMessageId, activeStreamText, false);
                }
            } else if (data.type === "replace") {
                if (activeStreamMessageId && belongsToActiveConv) {
                    activeStreamText = data.text || "";
                    updateBotStreamMessage(activeStreamMessageId, activeStreamText, false);
                } else {
                    activeStreamText = data.text || "";
                }
            } else if (data.type === "end") {
                try {
                    if (belongsToActiveConv && activeStreamMessageId) {
                        if (!document.getElementById(activeStreamMessageId)) {
                            appendBotStreamMessage(activeStreamMessageId);
                        }
                        finalizeResearchStepper(activeStreamMessageId);
                        updateBotStreamMessage(activeStreamMessageId, data.text || activeStreamText, true);
                    }
                } finally {
                    activeStreamMessageId = null;
                    activeStreamText = "";
                    activeStreamStepperSteps = [];
                    activeStreamConversationId = null;
                    isStreamInFlight = false;
                }
            } else if (data.type === "error") {
                try {
                    if (activeLoadingId) {
                        removeLoading(activeLoadingId);
                        activeLoadingId = null;
                    }
                    if (belongsToActiveConv) {
                        if (activeStreamMessageId && document.getElementById(activeStreamMessageId)) {
                            updateBotStreamMessage(activeStreamMessageId, "**Error:** " + data.message, true);
                        } else {
                            appendMessage("bot", "**Error:** " + data.message);
                        }
                        showToast(data.message || "Execution error", "error");
                    }
                } finally {
                    activeStreamMessageId = null;
                    activeStreamText = "";
                    activeStreamStepperSteps = [];
                    activeStreamConversationId = null;
                    isStreamInFlight = false;
                }
            }
        } catch (e) {
            console.error("Error processing websocket message:", e);
        }
    };
}

// ==========================================
// 1. INITIALIZATION & AUTO-RESET
// ==========================================
window.addEventListener('DOMContentLoaded', async () => {
    console.log("Page loaded, fetching session data...");

    try {
        // Check authentication status first
        const authResponse = await fetch(`${API_URL}/auth/me`);
        if (!authResponse.ok) {
            // Not authenticated, show login overlay
            document.getElementById('login-overlay').classList.remove('hidden');
            return; // Stop initialization
        }

        // Authenticated! Show user profile and continue
        const userData = await authResponse.json();
        const userNameEl = document.getElementById('user-name');
        if (userNameEl && userData.first_name) {
            userNameEl.textContent = userData.first_name;
        }
        document.getElementById('user-profile').classList.remove('hidden');
        document.getElementById('login-overlay').classList.add('hidden');

        await loadConversations();
        connectWebSocket();
    } catch (e) {
        console.error("Failed to load session:", e);
    }
});

// ==========================================

// ==========================================
// 1.5 CONVERSATION MANAGEMENT
// ==========================================
async function loadConversations() {
    const reqSeq = ++_loadConvsSeq;
    try {
        const response = await fetch(`${API_URL}/tools/conversations`);
        const data = await response.json();
        if (reqSeq !== _loadConvsSeq) return;
        const list = document.getElementById("conversation-list");
        if (!list) return;
        list.innerHTML = "";

        if (data.data && data.data.length > 0) {
            data.data.forEach(conv => {
                const wrapper = document.createElement("div");
                wrapper.id = `conversation-${conv.id}`;
                wrapper.dataset.convId = conv.id;
                wrapper.className = `group flex items-center justify-between p-2 rounded-lg transition-all duration-200 cursor-pointer ${currentConversationId === conv.id ? 'bg-brand-50 border border-brand-200 dark:bg-brand-900/20 dark:border-brand-500/30 shadow-sm' : 'hover:bg-gray-50 dark:hover:bg-white/5 border border-transparent'}`;

                const btn = document.createElement("button");
                btn.className = `conv-title-btn flex-1 text-left text-xs font-bold tracking-wider truncate mr-2 ${currentConversationId === conv.id ? 'text-brand-600 dark:text-brand-400' : 'text-gray-500 dark:text-gray-400 group-hover:text-gray-800 dark:group-hover:text-gray-200'}`;
                btn.textContent = conv.title;
                btn.onclick = () => switchConversation(conv.id);

                const actions = document.createElement("div");
                actions.className = "hidden group-hover:flex items-center gap-1 flex-shrink-0";

                const renameBtn = document.createElement("button");
                renameBtn.className = "text-gray-400 hover:text-brand-500 transition-colors p-1";
                renameBtn.innerHTML = '<span class="material-symbols-rounded text-[14px]">edit</span>';
                renameBtn.onclick = (e) => { e.stopPropagation(); renameConversation(conv.id, conv.title); };

                const deleteBtn = document.createElement("button");
                deleteBtn.className = "text-gray-400 hover:text-rose-500 transition-colors p-1";
                deleteBtn.innerHTML = '<span class="material-symbols-rounded text-[14px]">delete</span>';
                deleteBtn.onclick = (e) => { e.stopPropagation(); deleteConversation(conv.id); };

                actions.appendChild(renameBtn);
                actions.appendChild(deleteBtn);

                wrapper.appendChild(btn);
                wrapper.appendChild(actions);
                list.appendChild(wrapper);
            });
            if (!currentConversationId) {
                switchConversation(data.data[0].id);
            }
        } else {
            showStartChatScreen();
        }
    } catch (e) {
        console.error(e);
    }
}

function updateConversationTitleInUI(conversationId, newTitle) {
    if (!conversationId || !newTitle) return;
    const wrapper = document.getElementById(`conversation-${conversationId}`) || 
                    document.querySelector(`[data-conv-id="${conversationId}"]`);
    if (wrapper) {
        const titleBtn = wrapper.querySelector(".conv-title-btn") || wrapper.querySelector("button");
        if (titleBtn) {
            titleBtn.classList.remove("conv-title-morph");
            void titleBtn.offsetWidth; // Force reflow for re-triggering animation
            titleBtn.textContent = newTitle;
            titleBtn.classList.add("conv-title-morph");
            setTimeout(() => titleBtn.classList.remove("conv-title-morph"), 800);
        }
    }
}

async function renameConversation(id, currentTitle) {
    const isDark = document.documentElement.classList.contains('dark');
    const { value: newTitle } = await Swal.fire({
        title: 'Rename Research Chat',
        input: 'text',
        inputValue: currentTitle,
        inputPlaceholder: 'Enter chat title...',
        showCancelButton: true,
        confirmButtonText: 'Save',
        confirmButtonColor: '#8b5cf6',
        cancelButtonColor: isDark ? '#1e293b' : '#f1f5f9',
        reverseButtons: true,
        inputValidator: (value) => {
            if (!value || !value.trim()) return 'Title cannot be empty!';
        }
    });

    if (newTitle && newTitle.trim() !== currentTitle) {
        try {
            const response = await fetch(`${API_URL}/tools/conversations/${id}`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: newTitle.trim() })
            });
            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                showToast(errData.message || "Failed to rename chat", "error");
                return;
            }
            showToast("Chat renamed", "success");
            await loadConversationsWithoutSwitching();
        } catch (e) {
            console.error(e);
            showToast("Failed to rename chat", "error");
        }
    }
}

async function deleteConversation(id) {
    const isDark = document.documentElement.classList.contains('dark');
    const result = await Swal.fire({
        title: 'Delete Chat Session?',
        html: `
            <p class="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                This will permanently delete this conversation and its entire research message history.
            </p>
        `,
        icon: 'warning',
        showCancelButton: true,
        confirmButtonColor: '#e11d48',
        cancelButtonColor: isDark ? '#1e293b' : '#f1f5f9',
        confirmButtonText: 'Yes, Delete',
        cancelButtonText: 'Cancel',
        reverseButtons: true,
        focusCancel: true
    });

    if (result.isConfirmed) {
        try {
            const response = await fetch(`${API_URL}/tools/conversations/${id}`, { method: "DELETE" });
            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                showToast(errData.message || "Failed to delete chat", "error");
                return;
            }
            showToast("Chat deleted", "info");

            if (currentConversationId === id) {
                currentConversationId = null;
                await loadConversations();
            } else {
                await loadConversationsWithoutSwitching();
            }
        } catch (e) {
            console.error(e);
            showToast("Failed to delete chat", "error");
        }
    }
}

async function createNewConversation() {
    const { value: title, isDismissed } = await Swal.fire({
        title: 'New Research Chat',
        text: 'Enter a name for this session:',
        input: 'text',
        inputPlaceholder: 'e.g. Market Analysis, Project Research...',
        inputValue: 'New Chat',
        showCancelButton: true,
        confirmButtonText: 'Create Session',
        confirmButtonColor: '#8b5cf6',
        cancelButtonText: 'Cancel',
        cancelButtonColor: '#64748b',
        customClass: {
            popup: 'rounded-2xl dark:bg-slate-900 dark:text-white',
            input: 'rounded-xl text-sm border-slate-300 dark:border-white/10 dark:bg-slate-800 dark:text-white'
        },
        inputValidator: (value) => {
            if (!value || !value.trim()) {
                return 'Please enter a name for the chat session!';
            }
        }
    });

    if (isDismissed || !title) return;

    try {
        const response = await fetch(`${API_URL}/tools/conversations`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: title.trim() })
        });
        const data = await response.json();
        if (response.ok && data.status === 200) {
            currentConversationId = data.data.id;
            await loadConversationsWithoutSwitching();
            await switchConversation(data.data.id);
            showToast(`Created session: "${title.trim()}"`, "success");
        } else {
            showToast(data.message || "Failed to create conversation", "error");
        }
    } catch (e) {
        console.error(e);
        showToast("Failed to create conversation", "error");
    }
}

async function switchConversation(id) {
    const reqSeq = ++_switchConvSeq;
    currentConversationId = id;
    const history = document.getElementById("chat-history");
    history.innerHTML = "";

    // Immediately clear stale sidebar files so users can never delete Conv A's file under Conv B's ID
    const fileListEl = document.getElementById("file-list");
    const fileTitleEl = document.getElementById("file-list-title");
    if (fileListEl) fileListEl.innerHTML = "";
    if (fileTitleEl) fileTitleEl.classList.add("hidden");

    // Enable inputs since a chat is active
    updateInputsState(true);

    const panel = document.getElementById("chat-input-panel");
    if (panel) panel.classList.remove("hidden");

    await loadConversationsWithoutSwitching();
    if (reqSeq !== _switchConvSeq || currentConversationId !== id) return;

    try {
        const response = await fetch(`${API_URL}/tools/conversations/${id}`);
        const data = await response.json();
        if (reqSeq !== _switchConvSeq || currentConversationId !== id) return;
        if (data.status === 200 && data.data) {
            data.data.forEach(msg => {
                appendMessage(msg.role, msg.content, false);
            });
        }
    } catch (e) {
        console.error(e);
    }

    if (reqSeq !== _switchConvSeq || currentConversationId !== id) return;
    // Restore active streaming bubble when user switches away and back mid-stream
    if (isStreamInFlight && activeStreamConversationId === id) {
        if (!activeStreamMessageId) {
            activeStreamMessageId = "stream-" + Date.now();
        }
        if (!document.getElementById(activeStreamMessageId)) {
            appendBotStreamMessage(activeStreamMessageId);
        }
        updateBotStreamMessage(activeStreamMessageId, activeStreamText, false);
    }

    // Fetch and populate active files for this conversation
    await fetchActiveFiles(id);
    if (reqSeq !== _switchConvSeq || currentConversationId !== id) return;
    if (typeof updateKnowledgeGraphBadge === 'function') {
        updateKnowledgeGraphBadge(id);
    }
}

async function fetchActiveFiles(conversationId) {
    if (!conversationId) return;
    const reqSeq = ++_fetchFilesSeq;

    const list = document.getElementById("file-list");
    const title = document.getElementById("file-list-title");

    // Clear current list
    list.innerHTML = "";
    title.classList.add("hidden");

    try {
        const response = await fetch(`${API_URL}/ingestion/files/${conversationId}`);
        const data = await response.json();
        if (reqSeq !== _fetchFilesSeq || currentConversationId !== conversationId) return;
        if (data.status === 200 && data.data && data.data.files.length > 0) {
            title.classList.remove("hidden");
            data.data.files.forEach(filename => {
                addFileCard(filename);
            });
        }
    } catch (e) {
        console.error("Failed to fetch active files:", e);
    }
}

function showStartChatScreen() {
    currentConversationId = null;

    const history = document.getElementById("chat-history");
    history.innerHTML = `
        <div class="flex flex-col items-center justify-center h-full text-center max-w-2xl mx-auto space-y-6" id="welcome-screen">
            <div class="w-16 h-16 bg-brand-500/5 dark:bg-gradient-to-tr dark:from-brand-600/20 dark:to-indigo-500/20 border border-brand-500/20 dark:border-brand-500/30 rounded-2xl flex items-center justify-center shadow-inner animate-pulse">
                <span class="material-symbols-rounded text-brand-600 dark:text-brand-400 text-3xl">chat</span>
            </div>
            <div class="space-y-2">
                <h2 class="font-display font-bold text-2xl text-slate-800 dark:text-white tracking-wide">Start a New Research Session</h2>
                <p class="text-xs text-slate-500 dark:text-slate-400 leading-relaxed max-w-md mx-auto">Create a workspace session to begin uploading files, pasting context, and running analyses.</p>
            </div>
            
            <button onclick="createNewConversation()" class="flex items-center gap-2 px-6 py-3 rounded-2xl bg-brand-600 hover:bg-brand-700 text-white font-bold text-xs shadow-md shadow-brand-600/20 active:scale-95 transition-all">
                <span class="material-symbols-rounded text-sm">add</span>
                Start Chat
            </button>
        </div>
    `;

    const fileTitle = document.getElementById("file-list-title");
    if (fileTitle) fileTitle.classList.add("hidden");
    const fileList = document.getElementById("file-list");
    if (fileList) fileList.innerHTML = "";

    const panel = document.getElementById("chat-input-panel");
    if (panel) panel.classList.add("hidden");

    updateInputsState(false);
}

function updateInputsState(hasChat) {
    const userInput = document.getElementById("user-input");
    const sendBtn = userInput ? userInput.nextElementSibling : null;
    const dropZone = document.getElementById("drop-zone");
    const pasteArea = document.getElementById("paste-area");
    const pasteBtn = document.getElementById("paste-submit");

    if (userInput) {
        userInput.disabled = !hasChat;
        if (!hasChat) {
            userInput.placeholder = "Start a chat session first to begin...";
        } else {
            userInput.placeholder = "Formulate queries or tasks for your loaded knowledge...";
        }
    }
    if (sendBtn) {
        sendBtn.disabled = !hasChat;
        if (!hasChat) {
            sendBtn.classList.add("opacity-50", "pointer-events-none");
        } else {
            sendBtn.classList.remove("opacity-50", "pointer-events-none");
        }
    }

    if (dropZone) {
        if (!hasChat) {
            dropZone.classList.add("opacity-40", "pointer-events-none");
        } else {
            dropZone.classList.remove("opacity-40", "pointer-events-none");
        }
    }

    if (pasteArea) {
        pasteArea.disabled = !hasChat;
        if (!hasChat) {
            pasteArea.placeholder = "Start a chat session first to paste data...";
        } else {
            pasteArea.placeholder = "Paste structural data, notes, or articles here...";
        }
    }
    if (pasteBtn) {
        if (!hasChat) {
            pasteBtn.classList.add("opacity-50", "pointer-events-none");
        } else {
            pasteBtn.classList.remove("opacity-50", "pointer-events-none");
        }
    }
}

async function loadConversationsWithoutSwitching() {
    const reqSeq = ++_loadConvsSeq;
    try {
        const response = await fetch(`${API_URL}/tools/conversations`);
        const data = await response.json();
        if (reqSeq !== _loadConvsSeq) return;
        const list = document.getElementById("conversation-list");
        if (!list) return;
        list.innerHTML = "";

        if (data.data) {
            data.data.forEach(conv => {
                const wrapper = document.createElement("div");
                wrapper.id = `conversation-${conv.id}`;
                wrapper.dataset.convId = conv.id;
                wrapper.className = `group flex items-center justify-between p-2 rounded-lg transition-all duration-200 cursor-pointer ${currentConversationId === conv.id ? 'bg-brand-50 border border-brand-200 dark:bg-brand-900/20 dark:border-brand-500/30 shadow-sm' : 'hover:bg-gray-50 dark:hover:bg-white/5 border border-transparent'}`;

                const btn = document.createElement("button");
                btn.className = `conv-title-btn flex-1 text-left text-xs font-bold tracking-wider truncate mr-2 ${currentConversationId === conv.id ? 'text-brand-600 dark:text-brand-400' : 'text-gray-500 dark:text-gray-400 group-hover:text-gray-800 dark:group-hover:text-gray-200'}`;
                btn.textContent = conv.title;
                btn.onclick = () => switchConversation(conv.id);

                const actions = document.createElement("div");
                actions.className = "hidden group-hover:flex items-center gap-1 flex-shrink-0";

                const renameBtn = document.createElement("button");
                renameBtn.className = "text-gray-400 hover:text-brand-500 transition-colors p-1";
                renameBtn.innerHTML = '<span class="material-symbols-rounded text-[14px]">edit</span>';
                renameBtn.onclick = (e) => { e.stopPropagation(); renameConversation(conv.id, conv.title); };

                const deleteBtn = document.createElement("button");
                deleteBtn.className = "text-gray-400 hover:text-rose-500 transition-colors p-1";
                deleteBtn.innerHTML = '<span class="material-symbols-rounded text-[14px]">delete</span>';
                deleteBtn.onclick = (e) => { e.stopPropagation(); deleteConversation(conv.id); };

                actions.appendChild(renameBtn);
                actions.appendChild(deleteBtn);

                wrapper.appendChild(btn);
                wrapper.appendChild(actions);
                list.appendChild(wrapper);
            });
        }
    } catch (e) {
        console.error(e);
    }
}

// 2. TOAST NOTIFICATION SYSTEM & PUSH ALERTS
// ==========================================
function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const toast = document.createElement("div");

    const colors = {
        success: "bg-emerald-50 text-emerald-800 border-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:border-emerald-500/20",
        error: "bg-rose-50 text-rose-800 border-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:border-rose-500/20",
        info: "bg-white text-slate-800 border-slate-200 dark:bg-slate-900/90 dark:text-white dark:border-white/10 shadow-2xl backdrop-blur-md"
    };
    const icon = { success: "check_circle", error: "error", info: "info" };

    const safeType = Object.prototype.hasOwnProperty.call(colors, type) ? type : "info";
    toast.className = `flex items-center gap-3 px-4 py-3 rounded-xl border ${colors[safeType]} shadow-lg min-w-[300px] transform transition-all duration-300 translate-x-full opacity-0`;

    const iconEl = document.createElement("span");
    iconEl.className = "material-symbols-rounded text-lg";
    iconEl.textContent = icon[safeType];

    const messageEl = document.createElement("p");
    messageEl.className = "text-xs font-semibold";
    messageEl.textContent = message;

    toast.appendChild(iconEl);
    toast.appendChild(messageEl);

    container.appendChild(toast);

    // Send Native Desktop Push Notification if the tab is hidden or minimized
    if (document.hidden && window.Notification && Notification.permission === "granted") {
        try {
            new Notification("Content Research Agent Update", {
                body: message,
                tag: "rag-studio-notification"
            });
        } catch (e) {
            console.error("Failed to fire native push notification:", e);
        }
    }

    // Animate In
    requestAnimationFrame(() => toast.classList.remove("translate-x-full", "opacity-0"));

    // Animate Out after 4s
    setTimeout(() => {
        toast.classList.add("translate-x-full", "opacity-0");
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ==========================================
// 3. SIDEBAR FILE MANAGEMENT
// ==========================================
function addFileCard(filename) {
    const list = document.getElementById("file-list");
    const title = document.getElementById("file-list-title");

    if (title) title.classList.remove("hidden");
    if (!list) return;

    // Prevent duplicate DOM cards
    const existing = Array.from(list.querySelectorAll("p[title]")).find(p => p.getAttribute("title") === filename);
    if (existing) return;

    const meta = getIngestChannelMeta(filename);

    const card = document.createElement("div");
    card.className = "apple-card-spring glass-card border border-slate-200/90 dark:border-white/10 rounded-2xl p-2.5 flex items-center gap-2.5 animate-in fade-in slide-in-from-bottom-2 duration-300 hover:border-indigo-400/50 hover:shadow-[0_2px_12px_rgba(0,0,0,0.04)] transition-all group/card relative overflow-hidden";
    card.innerHTML = `
        <div class="w-7 h-7 rounded-xl ${meta.tagBg} flex items-center justify-center shrink-0">
            <span class="material-symbols-rounded ${meta.iconColor} text-base">${meta.icon}</span>
        </div>
        <div class="flex-1 min-w-0">
            <div class="flex items-center gap-1.5">
                <p class="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate pr-6" title="${escapeHtml(filename)}">${escapeHtml(meta.cleanName)}</p>
            </div>
            <div class="flex items-center gap-1.5 mt-0.5">
                <span class="text-[8.5px] font-bold px-1.5 py-0.2 rounded-md ${meta.tagBg} uppercase tracking-wider">${meta.tag}</span>
                <span class="text-[9px] text-emerald-600 dark:text-emerald-400 flex items-center gap-1 font-semibold">
                    <span class="w-1.5 h-1.5 bg-emerald-500 rounded-full"></span> Ready
                </span>
            </div>
        </div>
        <button type="button"
                class="delete-file-btn absolute right-2.5 top-1/2 -translate-y-1/2 p-1.5 rounded-lg text-slate-400 hover:text-rose-500 hover:bg-rose-500/10 opacity-0 group-hover/card:opacity-100 transition-all duration-200" 
                title="Remove File">
            <span class="material-symbols-rounded text-base">delete</span>
        </button>
    `;
    const deleteBtn = card.querySelector(".delete-file-btn");
    if (deleteBtn) {
        deleteBtn.addEventListener("click", (e) => deleteFileWorkspace(e, filename, card));
    }
    list.appendChild(card);
    card.scrollIntoView({ behavior: 'smooth', block: 'end' });
}

async function deleteFileWorkspace(event, filename, cardElement) {
    event.stopPropagation();

    const isDark = document.documentElement.classList.contains('dark');
    
    // Format human-friendly display name and channel styling
    let cleanName = filename;
    let icon = "description";
    let iconColor = "text-brand-500";
    let iconBg = "bg-brand-500/10 border-brand-500/20";

    if (filename.startsWith("youtube_")) {
        icon = "smart_display";
        iconColor = "text-rose-500";
        iconBg = "bg-rose-500/10 border-rose-500/20";
        const parts = filename.replace(/^youtube_[^_]+_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    } else if (filename.startsWith("web_")) {
        icon = "public";
        iconColor = "text-teal-500";
        iconBg = "bg-teal-500/10 border-teal-500/20";
        const parts = filename.replace(/^web_[^_]+_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    } else if (filename.startsWith("github_")) {
        icon = "terminal";
        iconColor = "text-purple-500";
        iconBg = "bg-purple-500/10 border-purple-500/20";
        const parts = filename.replace(/^github_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, "/");
    }

    const result = await Swal.fire({
        title: 'Delete Document?',
        html: `
            <p class="text-xs text-slate-500 dark:text-slate-400 mb-3.5 leading-relaxed">
                Are you sure you want to remove this document from your workspace knowledge base?
            </p>
            <div class="p-3 rounded-2xl bg-slate-100/90 dark:bg-slate-800/90 border border-slate-200/80 dark:border-white/10 flex items-center gap-3 text-left shadow-sm">
                <div class="w-9 h-9 rounded-xl ${iconBg} border flex items-center justify-center shrink-0">
                    <span class="material-symbols-rounded ${iconColor} text-lg">${icon}</span>
                </div>
                <div class="min-w-0 flex-1">
                    <p class="text-xs font-bold text-slate-800 dark:text-slate-100 truncate" title="${escapeHtml(filename)}">${escapeHtml(cleanName)}</p>
                    <p class="text-[10px] text-slate-400 dark:text-slate-500 font-mono truncate mt-0.5">${escapeHtml(filename)}</p>
                </div>
            </div>
        `,
        icon: 'warning',
        showCancelButton: true,
        confirmButtonColor: '#e11d48',
        cancelButtonColor: isDark ? '#1e293b' : '#f1f5f9',
        confirmButtonText: 'Yes, Delete',
        cancelButtonText: 'Cancel',
        reverseButtons: true,
        focusCancel: true
    });

    if (result.isConfirmed) {
        showToast(`Removing ${filename}...`, "info");
        try {
            let url = `${API_URL}/ingestion/file?filename=${encodeURIComponent(filename)}`;
            if (currentConversationId) {
                url += `&conversation_id=${currentConversationId}`;
            }
            const response = await fetch(url, {
                method: "DELETE"
            });
            const data = await response.json();

            if (response.ok && data.status === 200) {
                showToast(data.message, "success");

                // Animate the card slide out and remove it
                cardElement.classList.add("translate-x-full", "opacity-0");
                setTimeout(() => {
                    cardElement.remove();

                    // Hide header list if empty
                    const list = document.getElementById("file-list");
                    const title = document.getElementById("file-list-title");
                    if (list.children.length === 0) {
                        title.classList.add("hidden");
                    }
                }, 300);
            } else {
                throw new Error(data.message || "Failed to delete file from workspace");
            }
        } catch (error) {
            showToast(error.message, "error");
        }
    }
}

// ==========================================
// 4. INGESTION (UPLOAD & PASTE)
// ==========================================
let isUploadingFile = false;

async function handleFileUpload(files) {
    if (!files || files.length === 0) return;
    if (isUploadingFile) return;
    isUploadingFile = true;

    const fileList = Array.from(files);

    try {
        for (const file of fileList) {
            // If no conversation is selected, auto-create one first
            if (!currentConversationId) {
                try {
                    const resp = await fetch(`${API_URL}/tools/conversations`, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ title: file.name.replace(/\.[^/.]+$/, "") || "New Chat" })
                    });
                    const convData = await resp.json();
                    if (convData.status === 200 && convData.data) {
                        currentConversationId = convData.data.id;
                        await loadConversationsWithoutSwitching();
                        await switchConversation(currentConversationId);
                    }
                } catch (err) {
                    console.error("Failed to auto-create conversation for upload:", err);
                }
            }

            const formData = new FormData();
            formData.append("file", file);
            if (currentConversationId) {
                formData.append("conversation_id", currentConversationId);
            }

            showToast(`Uploading ${file.name}...`, "info");

            try {
                const response = await fetch(`${API_URL}/ingestion/upload`, { method: "POST", body: formData });
                const data = await response.json();

                if (response.ok && data.status === 200) {
                    if (data.data && data.data.already_indexed) {
                        showToast(`✨ ${data.data.filename || file.name} already in Knowledge Base — reused embeddings (0 tokens used)`, "success");
                        addFileCard(data.data.filename);
                        if (typeof updateKnowledgeGraphBadge === 'function') {
                            updateKnowledgeGraphBadge(currentConversationId);
                        }
                        continue;
                    }
                    showToast("Upload accepted! Processing in background...", "info");
                    if (data.data && data.data.task_id) {
                        trackIngestionProgress(data.data.task_id, data.data.filename);
                    } else {
                        addFileCard(data.data.filename);
                    }
                } else {
                    throw new Error(data.message || "Failed to upload file");
                }
            } catch (error) {
                showToast(error.message, "error");
            }
        }
    } finally {
        isUploadingFile = false;
        const fileInput = document.getElementById("file-upload");
        if (fileInput) fileInput.value = "";
    }
}

// ==========================================
// REAL-TIME INGESTION STREAMING (SSE) - APPLE MINIMALIST
// ==========================================

function getIngestChannelMeta(filename) {
    let cleanName = filename;
    let tag = "FILE";
    let icon = "description";
    let iconColor = "text-indigo-600 dark:text-indigo-400";
    let tagBg = "bg-indigo-50 dark:bg-indigo-500/10 border border-indigo-200/80 dark:border-indigo-500/20 text-indigo-700 dark:text-indigo-300";

    const ext = filename.split('.').pop().toLowerCase();

    if (filename.startsWith("youtube_")) {
        tag = "YouTube";
        icon = "smart_display";
        iconColor = "text-rose-600 dark:text-rose-400";
        tagBg = "bg-rose-50 dark:bg-rose-500/10 border border-rose-200/80 dark:border-rose-500/20 text-rose-700 dark:text-rose-300";
        const parts = filename.replace(/^youtube_[^_]+_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    } else if (filename.startsWith("web_")) {
        tag = "Web";
        icon = "public";
        iconColor = "text-sky-600 dark:text-sky-400";
        tagBg = "bg-sky-50 dark:bg-sky-500/10 border border-sky-200/80 dark:border-sky-500/20 text-sky-700 dark:text-sky-300";
        const parts = filename.replace(/^web_[^_]+_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    } else if (filename.startsWith("github_")) {
        tag = "GitHub";
        icon = "terminal";
        iconColor = "text-purple-600 dark:text-purple-400";
        tagBg = "bg-purple-50 dark:bg-purple-500/10 border border-purple-200/80 dark:border-purple-500/20 text-purple-700 dark:text-purple-300";
        const parts = filename.replace(/^github_/, "").replace(/_\d+\.md$/, "");
        cleanName = parts.replace(/_/g, "/");
    } else if (ext === "pdf") {
        tag = "PDF";
        icon = "picture_as_pdf";
        iconColor = "text-indigo-600 dark:text-indigo-400";
        tagBg = "bg-indigo-50 dark:bg-indigo-500/10 border border-indigo-200/80 dark:border-indigo-500/20 text-indigo-700 dark:text-indigo-300";
    } else if (["docx", "doc", "txt", "md"].includes(ext)) {
        tag = "Doc";
        icon = "article";
        iconColor = "text-blue-600 dark:text-blue-400";
        tagBg = "bg-blue-50 dark:bg-blue-500/10 border border-blue-200/80 dark:border-blue-500/20 text-blue-700 dark:text-blue-300";
    } else if (["xlsx", "xls", "csv"].includes(ext)) {
        tag = "Data";
        icon = "table_chart";
        iconColor = "text-emerald-600 dark:text-emerald-400";
        tagBg = "bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200/80 dark:border-emerald-500/20 text-emerald-700 dark:text-emerald-300";
    } else if (["png", "jpg", "jpeg", "webp", "gif"].includes(ext)) {
        tag = "Image";
        icon = "image";
        iconColor = "text-amber-600 dark:text-amber-400";
        tagBg = "bg-amber-50 dark:bg-amber-500/10 border border-amber-200/80 dark:border-amber-500/20 text-amber-700 dark:text-amber-300";
    } else if (["mp3", "wav", "m4a"].includes(ext)) {
        tag = "Audio";
        icon = "audiotrack";
        iconColor = "text-violet-600 dark:text-violet-400";
        tagBg = "bg-violet-50 dark:bg-violet-500/10 border border-violet-200/80 dark:border-violet-500/20 text-violet-700 dark:text-violet-300";
    } else if (["mp4", "mov", "mkv"].includes(ext)) {
        tag = "Video";
        icon = "video_library";
        iconColor = "text-cyan-600 dark:text-cyan-400";
        tagBg = "bg-cyan-50 dark:bg-cyan-500/10 border border-cyan-200/80 dark:border-cyan-500/20 text-cyan-700 dark:text-cyan-300";
    }

    return { cleanName, tag, icon, iconColor, tagBg };
}

function updateActiveIngestionTrayCount() {
    const tray = document.getElementById("active-ingestions-tray");
    const list = document.getElementById("active-ingestions-list");
    const countBadge = document.getElementById("active-ingestions-count");
    if (!tray || !list) return;

    const count = list.children.length;
    if (count > 0) {
        tray.classList.remove("hidden");
        if (countBadge) countBadge.textContent = `${count} Active`;
    } else {
        tray.classList.add("hidden");
    }
}

function updateCardPipelineStepper(card, stage, progress) {
    if (!card) return;
    const stepElements = card.querySelectorAll("[data-step]");
    if (!stepElements || stepElements.length < 4) return;

    const upperStage = (stage || "").toUpperCase();
    const pct = typeof progress === 'number' ? progress : 0;

    // Determine state for each step: 0 = pending, 1 = active, 2 = done
    let stepStates = [0, 0, 0, 0];
    let activeStepNum = 1;

    if (upperStage === "COMPLETED" || pct >= 100) {
        stepStates = [2, 2, 2, 2];
        activeStepNum = 4;
    } else if (upperStage === "GRAPH_RAG" || pct >= 85) {
        stepStates = [2, 2, 2, 1]; // Parse, Split, Embed done; Graph active
        activeStepNum = 4;
    } else if (upperStage === "VECTORIZING" || pct >= 65) {
        stepStates = [2, 2, 1, 0]; // Parse, Split done; Embed active
        activeStepNum = 3;
    } else if (upperStage === "CHUNKING" || upperStage === "STORING_DOCS" || pct >= 35) {
        stepStates = [2, 1, 0, 0]; // Parse done; Split active
        activeStepNum = 2;
    } else {
        // QUEUED, EXTRACTING, or pct < 35
        stepStates = [1, 0, 0, 0]; // Parse active
        activeStepNum = 1;
    }

    // Update Stage Counter Chip in Subtitle row
    const stageChip = card.querySelector(".task-stage-chip");
    if (stageChip) {
        const stepNames = ["Parsing Content", "Splitting Chunks", "Generating Embeddings", "Extracting Graph"];
        if (pct >= 100 || upperStage === "COMPLETED") {
            stageChip.textContent = "All 4 steps complete ✓";
            stageChip.className = "task-stage-chip font-medium text-emerald-600 dark:text-emerald-400";
        } else {
            stageChip.textContent = `Stage ${activeStepNum}/4 • ${stepNames[activeStepNum - 1]}`;
            stageChip.className = "task-stage-chip font-medium text-indigo-600 dark:text-indigo-400 truncate";
        }
    }

    stepElements.forEach((el, idx) => {
        const state = stepStates[idx];
        const dot = el.querySelector(".stage-dot");
        const stepNum = idx + 1;

        if (state === 2) {
            // Completed (Apple Mint)
            el.className = "stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-semibold transition-all duration-300 text-emerald-700 dark:text-emerald-300 bg-emerald-50/90 dark:bg-emerald-500/15 border border-emerald-200/70 dark:border-emerald-500/25";
            if (dot) {
                dot.className = "stage-dot w-3.5 h-3.5 rounded-full bg-emerald-500 text-white flex items-center justify-center text-[9px] font-bold shrink-0";
                dot.innerHTML = `<span class="material-symbols-rounded text-[10px] leading-none">check</span>`;
            }
        } else if (state === 1) {
            // Active (Apple Soft Indigo Pulsing)
            el.className = "stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-semibold transition-all duration-300 text-indigo-700 dark:text-indigo-300 bg-indigo-50/90 dark:bg-indigo-500/15 border border-indigo-200/80 dark:border-indigo-500/30 shadow-2xs";
            if (dot) {
                dot.className = "stage-dot w-3.5 h-3.5 rounded-full bg-indigo-600 dark:bg-indigo-500 text-white flex items-center justify-center text-[8.5px] font-bold animate-pulse shrink-0";
                dot.textContent = stepNum;
            }
        } else {
            // Pending (Muted Pastel Slate)
            el.className = "stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-medium transition-all duration-300 text-slate-400 dark:text-slate-500 bg-transparent border border-transparent";
            if (dot) {
                dot.className = "stage-dot w-3.5 h-3.5 rounded-full bg-slate-200/70 dark:bg-white/5 text-slate-400 dark:text-slate-500 flex items-center justify-center text-[8.5px] font-medium shrink-0";
                dot.textContent = stepNum;
            }
        }
    });
}

function trackIngestionProgress(taskId, filename, originConversationId = currentConversationId) {
    const list = document.getElementById("active-ingestions-list");
    const meta = getIngestChannelMeta(filename);

    const cardId = `ingestion-task-${taskId}`;
    let card = document.getElementById(cardId);
    if (!card && list) {
        card = document.createElement("div");
        card.id = cardId;
        card.className = "apple-card-spring p-3 rounded-2xl bg-white/95 dark:bg-slate-900/85 border border-slate-200/90 dark:border-white/10 shadow-[0_4px_20px_-4px_rgba(0,0,0,0.04)] dark:shadow-[0_4px_24px_-6px_rgba(0,0,0,0.4)] backdrop-blur-xl mb-2.5 relative overflow-hidden group";
        card.innerHTML = `
            <!-- Row 1: Icon + Clean Full Filename + Progress Percent -->
            <div class="flex items-center justify-between gap-2 mb-1.5">
                <div class="flex items-center gap-2 min-w-0 flex-1">
                    <div class="w-6 h-6 rounded-lg ${meta.tagBg} flex items-center justify-center shrink-0 shadow-2xs">
                        <span class="material-symbols-rounded ${meta.iconColor} text-sm">${meta.icon}</span>
                    </div>
                    <p class="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate" title="${escapeHtml(filename)}">${escapeHtml(meta.cleanName)}</p>
                </div>
                <span class="task-pct px-2 py-0.5 rounded-full bg-indigo-50 dark:bg-indigo-500/10 border border-indigo-200/60 dark:border-indigo-500/20 text-[10px] font-mono font-bold text-indigo-600 dark:text-indigo-400 shrink-0">5%</span>
            </div>

            <!-- Row 2: Subtitle Row with Tag, Live Stage Chip, and Timer -->
            <div class="flex items-center justify-between text-[9px] text-slate-400 dark:text-slate-500 mb-2 px-0.5">
                <div class="flex items-center gap-1.5 min-w-0">
                    <span class="px-1.5 py-0.2 rounded-md ${meta.tagBg} font-bold tracking-wider uppercase text-[8px] shrink-0">${meta.tag}</span>
                    <span class="task-stage-chip font-medium text-indigo-600 dark:text-indigo-400 truncate">Stage 1/4 • Parsing</span>
                </div>
                <span class="task-timer font-mono font-medium shrink-0">0.0s</span>
            </div>

            <!-- Apple Liquid Progress Bar -->
            <div class="w-full h-1.5 bg-slate-100 dark:bg-white/5 rounded-full overflow-hidden p-[1px] my-2">
                <div class="task-bar apple-progress-bar" style="width: 5%"></div>
            </div>

            <!-- 4-Stage Micro-Pipeline Stepper -->
            <div class="task-stepper grid grid-cols-4 gap-1 p-1 rounded-xl bg-slate-100/70 dark:bg-white/[0.03] border border-slate-200/60 dark:border-white/5 my-2">
                <div data-step="1" class="stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-semibold transition-all duration-300 text-indigo-700 dark:text-indigo-300 bg-indigo-50/90 dark:bg-indigo-500/15 border border-indigo-200/80 dark:border-indigo-500/30 shadow-2xs">
                    <span class="stage-dot w-3.5 h-3.5 rounded-full bg-indigo-600 dark:bg-indigo-500 text-white flex items-center justify-center text-[8.5px] font-bold animate-pulse shrink-0">1</span>
                    <span class="stage-label">Parse</span>
                </div>
                <div data-step="2" class="stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-medium transition-all duration-300 text-slate-400 dark:text-slate-500 bg-transparent border border-transparent">
                    <span class="stage-dot w-3.5 h-3.5 rounded-full bg-slate-200/70 dark:bg-white/5 text-slate-400 dark:text-slate-500 flex items-center justify-center text-[8.5px] font-medium shrink-0">2</span>
                    <span class="stage-label">Split</span>
                </div>
                <div data-step="3" class="stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-medium transition-all duration-300 text-slate-400 dark:text-slate-500 bg-transparent border border-transparent">
                    <span class="stage-dot w-3.5 h-3.5 rounded-full bg-slate-200/70 dark:bg-white/5 text-slate-400 dark:text-slate-500 flex items-center justify-center text-[8.5px] font-medium shrink-0">3</span>
                    <span class="stage-label">Embed</span>
                </div>
                <div data-step="4" class="stage-step flex items-center justify-center gap-1 py-1 px-1 rounded-lg text-[9px] font-medium transition-all duration-300 text-slate-400 dark:text-slate-500 bg-transparent border border-transparent">
                    <span class="stage-dot w-3.5 h-3.5 rounded-full bg-slate-200/70 dark:bg-white/5 text-slate-400 dark:text-slate-500 flex items-center justify-center text-[8.5px] font-medium shrink-0">4</span>
                    <span class="stage-label">Graph</span>
                </div>
            </div>

            <!-- Footer: Live Stage Message & Spinner -->
            <div class="flex items-center justify-between gap-2 text-[10.5px] text-slate-500 dark:text-slate-400 pt-0.5">
                <span class="task-msg flex-1 min-w-0 truncate">Queued for indexing...</span>
                <div class="flex items-center gap-1.5 shrink-0">
                    <span class="task-icon material-symbols-rounded text-xs text-indigo-500 animate-spin">progress_activity</span>
                </div>
            </div>
        `;
        list.appendChild(card);
        updateActiveIngestionTrayCount();
    }

    const startTime = performance.now();
    let isCompleted = false;
    let sseSource = null;

    const timerInterval = setInterval(() => {
        if (isCompleted) {
            clearInterval(timerInterval);
            return;
        }
        const currentCard = document.getElementById(cardId);
        if (!currentCard) {
            clearInterval(timerInterval);
            return;
        }
        const timerEl = currentCard.querySelector(".task-timer");
        if (timerEl) {
            const secs = ((performance.now() - startTime) / 1000).toFixed(1);
            timerEl.textContent = `${secs}s`;
        }
    }, 100);

    try {
        const streamUrl = `${API_URL}/ingestion/stream/${taskId}`;
        sseSource = new EventSource(streamUrl);

        sseSource.addEventListener("progress", (e) => {
            if (!e.data) return;
            try {
                const data = JSON.parse(e.data);
                const currentCard = document.getElementById(cardId);
                if (!currentCard) return;

                const pctEl = currentCard.querySelector(".task-pct");
                const barEl = currentCard.querySelector(".task-bar");
                const msgEl = currentCard.querySelector(".task-msg");

                if (pctEl && data.progress >= 0) pctEl.textContent = `${data.progress}%`;
                if (barEl && data.progress >= 0) barEl.style.width = `${data.progress}%`;
                if (msgEl && data.message) msgEl.textContent = data.message;

                updateCardPipelineStepper(currentCard, data.stage, data.progress);
            } catch (err) {
                console.error("Error parsing progress SSE event:", err);
            }
        });

        const handleSseComplete = (e) => {
            if (isCompleted) return;
            isCompleted = true;
            clearInterval(timerInterval);
            if (sseSource) sseSource.close();

            let data = {};
            try { if (e.data) data = JSON.parse(e.data); } catch (_) {}

            const totalSecs = ((performance.now() - startTime) / 1000).toFixed(1);
            const currentCard = document.getElementById(cardId);
            if (currentCard) {
                const pctEl = currentCard.querySelector(".task-pct");
                const barEl = currentCard.querySelector(".task-bar");
                const msgEl = currentCard.querySelector(".task-msg");
                const iconEl = currentCard.querySelector(".task-icon");
                const timerEl = currentCard.querySelector(".task-timer");

                if (timerEl) {
                    timerEl.textContent = `⏱ ${totalSecs}s`;
                    timerEl.className = "task-timer text-[10px] font-mono text-emerald-600 dark:text-emerald-400 font-semibold";
                }
                if (pctEl) {
                    pctEl.textContent = "✓ Ready";
                    pctEl.className = "task-pct px-2 py-0.5 rounded-full bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200/80 dark:border-emerald-500/20 text-[10px] font-semibold text-emerald-600 dark:text-emerald-400";
                }
                if (barEl) {
                    barEl.style.width = "100%";
                    barEl.className = "task-bar apple-progress-bar apple-progress-bar-success";
                }
                if (msgEl) msgEl.textContent = data.message || "Indexing complete";
                if (iconEl) {
                    iconEl.textContent = "check_circle";
                    iconEl.className = "task-icon material-symbols-rounded text-xs text-emerald-500 shrink-0";
                }

                currentCard.className = "apple-card-spring p-3 rounded-2xl bg-emerald-50/40 dark:bg-emerald-950/20 border border-emerald-300/80 dark:border-emerald-500/30 shadow-[0_4px_20px_-4px_rgba(16,185,129,0.1)] backdrop-blur-xl mb-2.5 relative overflow-hidden group";
                updateCardPipelineStepper(currentCard, "COMPLETED", 100);

                showToast(`Indexed ${meta.cleanName} (${data.chunks_processed || 0} chunks in ${totalSecs}s)`, "success");
                if (currentConversationId === originConversationId) {
                    addFileCard(filename);
                    if (typeof updateKnowledgeGraphBadge === 'function') {
                        updateKnowledgeGraphBadge(originConversationId);
                    }
                }

                setTimeout(() => {
                    currentCard.style.transform = "translateY(-6px) scale(0.98)";
                    currentCard.style.opacity = "0";
                    setTimeout(() => {
                        currentCard.remove();
                        updateActiveIngestionTrayCount();
                    }, 400);
                }, 1200);
            }
        };
        sseSource.addEventListener("complete", handleSseComplete);
        sseSource.addEventListener("completed", handleSseComplete);

        const handleSseError = (e) => {
            if (isCompleted) return;
            isCompleted = true;
            clearInterval(timerInterval);
            if (sseSource) sseSource.close();

            // Check if server emitted an explicit terminal FAILED JSON event
            if (e && typeof e.data === "string" && e.data.trim()) {
                try {
                    const errPayload = JSON.parse(e.data);
                    if (errPayload && errPayload.status === "FAILED") {
                        const msg = errPayload.error_message || errPayload.message || "Ingestion failed";
                        showToast(`Failed to process ${filename}: ${msg}`, "error");
                        const currentCard = document.getElementById(cardId);
                        if (currentCard) {
                            currentCard.className = "apple-card-spring p-3 rounded-2xl bg-rose-50/60 dark:bg-rose-950/30 border border-rose-300/80 dark:border-rose-500/30 shadow-sm backdrop-blur-xl mb-2.5 relative overflow-hidden group";
                            const msgEl = currentCard.querySelector(".task-msg");
                            if (msgEl) msgEl.textContent = msg;
                            const iconEl = currentCard.querySelector(".task-icon");
                            if (iconEl) {
                                iconEl.textContent = "error";
                                iconEl.className = "task-icon material-symbols-rounded text-xs text-rose-500 shrink-0";
                            }
                            const pctEl = currentCard.querySelector(".task-pct");
                            if (pctEl) {
                                pctEl.textContent = "Failed";
                                pctEl.className = "task-pct px-2 py-0.5 rounded-full bg-rose-100 dark:bg-rose-500/20 text-rose-600 dark:text-rose-400 text-[10px] font-bold";
                            }
                            setTimeout(() => {
                                currentCard.remove();
                                updateActiveIngestionTrayCount();
                            }, 5000);
                        }
                        return;
                    }
                } catch (_) {}
            }

            console.warn("SSE connection error for task", taskId, e);
            // Seamless fallback to polling (preserving origin conversation and current progress)
            pollTaskStatus(taskId, filename, startTime, originConversationId);
        };
        sseSource.addEventListener("error", handleSseError);
        sseSource.addEventListener("failed", handleSseError);

    } catch (err) {
        console.warn("Could not initiate EventSource, falling back to polling:", err);
        clearInterval(timerInterval);
        pollTaskStatus(taskId, filename, startTime, originConversationId);
    }
}

async function pollTaskStatus(taskId, filename, existingStartTime, originConversationId = currentConversationId) {
    const pollInterval = 2000;
    const maxRetries = 150; // up to 5 minutes
    let retries = 0;
    const cardId = `ingestion-task-${taskId}`;
    const startTime = existingStartTime || performance.now();
    const meta = getIngestChannelMeta(filename);
    const existingCard = document.getElementById(cardId);
    const existingBar = existingCard ? existingCard.querySelector(".task-bar") : null;
    let maxPctSeen = existingBar ? (parseInt(existingBar.style.width, 10) || 20) : 20;

    const poll = async () => {
        try {
            const resp = await fetch(`${API_URL}/ingestion/status/${taskId}`);
            const data = await resp.json();
            if (resp.ok && data.status === 200 && data.data) {
                const task = data.data;
                const currentCard = document.getElementById(cardId);

                if (currentCard) {
                    const timerEl = currentCard.querySelector(".task-timer");
                    if (timerEl) {
                        const secs = ((performance.now() - startTime) / 1000).toFixed(1);
                        timerEl.textContent = `${secs}s`;
                    }
                }

                if (task.status === "COMPLETED") {
                    const totalSecs = ((performance.now() - startTime) / 1000).toFixed(1);
                    if (currentCard) {
                        const pctEl = currentCard.querySelector(".task-pct");
                        const barEl = currentCard.querySelector(".task-bar");
                        const msgEl = currentCard.querySelector(".task-msg");
                        const iconEl = currentCard.querySelector(".task-icon");
                        const timerEl = currentCard.querySelector(".task-timer");

                        if (timerEl) {
                            timerEl.textContent = `⏱ ${totalSecs}s`;
                            timerEl.className = "task-timer text-[10px] font-mono text-emerald-600 dark:text-emerald-400 font-semibold";
                        }
                        if (pctEl) {
                            pctEl.textContent = "✓ Ready";
                            pctEl.className = "task-pct px-2 py-0.5 rounded-full bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200/80 dark:border-emerald-500/20 text-[10px] font-semibold text-emerald-600 dark:text-emerald-400";
                        }
                        if (barEl) {
                            barEl.style.width = "100%";
                            barEl.className = "task-bar apple-progress-bar apple-progress-bar-success";
                        }
                        if (msgEl) msgEl.textContent = `Indexed ${task.chunks_processed || 0} chunks`;
                        if (iconEl) {
                            iconEl.textContent = "check_circle";
                            iconEl.className = "task-icon material-symbols-rounded text-xs text-emerald-500 shrink-0";
                        }

                        currentCard.className = "apple-card-spring p-3 rounded-2xl bg-emerald-50/40 dark:bg-emerald-950/20 border border-emerald-300/80 dark:border-emerald-500/30 shadow-[0_4px_20px_-4px_rgba(16,185,129,0.1)] backdrop-blur-xl mb-2.5 relative overflow-hidden group";
                        updateCardPipelineStepper(currentCard, "COMPLETED", 100);

                        showToast(`Indexed ${meta.cleanName} (${task.chunks_processed || 0} chunks in ${totalSecs}s)`, "success");
                        if (currentConversationId === originConversationId) {
                            addFileCard(filename);
                            if (typeof updateKnowledgeGraphBadge === 'function') {
                                updateKnowledgeGraphBadge(originConversationId);
                            }
                        }

                        setTimeout(() => {
                            currentCard.style.transform = "translateY(-6px) scale(0.98)";
                            currentCard.style.opacity = "0";
                            setTimeout(() => {
                                currentCard.remove();
                                updateActiveIngestionTrayCount();
                            }, 400);
                        }, 1200);
                    } else {
                        showToast(`Successfully indexed ${filename} (${task.chunks_processed || 0} chunks)`, "success");
                        if (currentConversationId === originConversationId) {
                            addFileCard(filename);
                            if (typeof updateKnowledgeGraphBadge === 'function') {
                                updateKnowledgeGraphBadge(originConversationId);
                            }
                        }
                    }
                    return;
                } else if (task.status === "FAILED") {
                    showToast(`Failed to process ${filename}: ${task.error_message || 'Processing error'}`, "error");
                    if (currentCard) {
                        currentCard.className = "apple-card-spring p-3 rounded-2xl bg-rose-50/60 dark:bg-rose-950/30 border border-rose-300/80 dark:border-rose-500/30 shadow-sm backdrop-blur-xl mb-2.5 relative overflow-hidden group";
                        const msgEl = currentCard.querySelector(".task-msg");
                        if (msgEl) msgEl.textContent = task.error_message || "Ingestion failed";
                        const iconEl = currentCard.querySelector(".task-icon");
                        if (iconEl) {
                            iconEl.textContent = "error";
                            iconEl.className = "task-icon material-symbols-rounded text-xs text-rose-500 shrink-0";
                        }
                        const pctEl = currentCard.querySelector(".task-pct");
                        if (pctEl) {
                            pctEl.textContent = "Failed";
                            pctEl.className = "task-pct px-2 py-0.5 rounded-full bg-rose-100 dark:bg-rose-500/20 text-rose-600 dark:text-rose-400 text-[10px] font-bold";
                        }
                        setTimeout(() => {
                            currentCard.remove();
                            updateActiveIngestionTrayCount();
                        }, 5000);
                    }
                    return;
                } else {
                    // Task still processing (never regress progress bar backwards)
                    if (currentCard) {
                        maxPctSeen = Math.max(maxPctSeen, Math.min(85, 20 + retries * 5));
                        const pctEl = currentCard.querySelector(".task-pct");
                        const barEl = currentCard.querySelector(".task-bar");
                        if (pctEl) pctEl.textContent = `${maxPctSeen}%`;
                        if (barEl) barEl.style.width = `${maxPctSeen}%`;
                        updateCardPipelineStepper(currentCard, "PROCESSING", maxPctSeen);
                    }
                }
            }
        } catch (e) {
            console.error("Error polling task status:", e);
        }

        retries++;
        if (retries < maxRetries) {
            setTimeout(poll, pollInterval);
        } else {
            showToast(`Processing timed out for ${filename}`, "error");
            const currentCard = document.getElementById(cardId);
            if (currentCard) {
                currentCard.remove();
                updateActiveIngestionTrayCount();
            }
        }
    };

    setTimeout(poll, 1000);
}

async function handlePaste() {
    const text = document.getElementById("paste-area").value;
    if (!text.trim()) { showToast("Please enter some text", "error"); return; }

    // If no conversation is selected, auto-create one first
    if (!currentConversationId) {
        try {
            const resp = await fetch(`${API_URL}/tools/conversations`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: "Pasted Context Chat" })
            });
            const convData = await resp.json();
            if (convData.status === 200 && convData.data) {
                currentConversationId = convData.data.id;
                await loadConversationsWithoutSwitching();
                await switchConversation(currentConversationId);
            }
        } catch (err) {
            console.error("Failed to auto-create conversation for paste:", err);
        }
    }

    try {
        const bodyData = { text: text };
        if (currentConversationId) {
            bodyData.conversation_id = currentConversationId;
        }

        const response = await fetch(`${API_URL}/ingestion/paste`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(bodyData)
        });
        const data = await response.json();
        if (response.ok && data.status === 200) {
            if (data.data && data.data.already_indexed) {
                showToast(`✨ Snippet content already in Knowledge Base — reused embeddings (0 tokens used)`, "success");
                document.getElementById("paste-area").value = "";
                addFileCard(data.data.filename);
                if (typeof updateKnowledgeGraphBadge === 'function') {
                    updateKnowledgeGraphBadge(currentConversationId);
                }
                return;
            }
            showToast("Content accepted! Processing in background...", "info");
            document.getElementById("paste-area").value = "";
            if (data.data && data.data.task_id) {
                trackIngestionProgress(data.data.task_id, data.data.filename);
            } else {
                addFileCard(data.data.filename);
            }
        } else {
            throw new Error(data.message || "Failed to process text");
        }
    } catch (e) { showToast(e.message, "error"); }
}

// ==========================================
// MULTI-CHANNEL INGESTION (WEB, YOUTUBE, GITHUB)
// ==========================================

async function ensureConversationForIngest(defaultTitle = "New Research Chat") {
    if (!currentConversationId) {
        try {
            const resp = await fetch(`${API_URL}/tools/conversations`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: defaultTitle })
            });
            const convData = await resp.json();
            if (convData.status === 200 && convData.data) {
                currentConversationId = convData.data.id;
                await loadConversationsWithoutSwitching();
                await switchConversation(currentConversationId);
            }
        } catch (err) {
            console.error("Failed to auto-create conversation for ingest:", err);
        }
    }
    return currentConversationId;
}

function switchIngestTab(tab) {
    const tabs = ['file', 'web', 'youtube', 'github'];
    tabs.forEach(t => {
        const btn = document.getElementById(`ingest-tab-btn-${t}`);
        const panel = document.getElementById(`ingest-panel-${t}`);
        if (!btn || !panel) return;

        if (t === tab) {
            btn.className = "py-1.5 px-1 rounded-xl bg-white dark:bg-white/10 text-indigo-600 dark:text-white shadow-[0_2px_8px_rgba(0,0,0,0.06)] dark:shadow-[0_2px_10px_rgba(0,0,0,0.4)] flex flex-col items-center gap-0.5 transition-all font-semibold";
            panel.classList.remove("hidden");
            panel.classList.add("block");
        } else {
            btn.className = "py-1.5 px-1 rounded-xl text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-white/40 dark:hover:bg-white/5 flex flex-col items-center gap-0.5 transition-all";
            panel.classList.remove("block");
            panel.classList.add("hidden");
        }
    });
}

function clearIngestInput(inputId) {
    const el = document.getElementById(inputId);
    if (el) {
        el.value = "";
        el.focus();
        const clearBtn = el.parentElement ? el.parentElement.querySelector(".clear-btn") : null;
        if (clearBtn) clearBtn.classList.add("hidden");
    }
}

// Bind live clear button toggling on URL inputs
document.addEventListener("DOMContentLoaded", () => {
    ['ingest-web-url', 'ingest-youtube-url', 'ingest-github-url'].forEach(id => {
        const el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', () => {
            const clearBtn = el.parentElement ? el.parentElement.querySelector(".clear-btn") : null;
            if (clearBtn) {
                if (el.value.trim().length > 0) {
                    clearBtn.classList.remove("hidden");
                } else {
                    clearBtn.classList.add("hidden");
                }
            }
        });
    });
});

async function handleUrlIngest() {
    const input = document.getElementById("ingest-web-url");
    const submitBtn = document.getElementById("ingest-web-submit");
    if (!input) return;

    const url = input.value.trim();
    if (!url) {
        showToast("Please enter a valid webpage URL", "error");
        return;
    }

    try {
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<span class="material-symbols-rounded text-xs animate-spin">progress_activity</span>';
        }

        await ensureConversationForIngest("Web Article Research");

        const response = await fetch(`${API_URL}/ingestion/url`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url: url, conversation_id: currentConversationId })
        });

        const data = await response.json();
        if (response.ok && data.status === 200) {
            if (data.data && data.data.already_indexed) {
                showToast(`✨ Web article already in Knowledge Base — reused embeddings (0 tokens used)`, "success");
                input.value = "";
                const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
                if (clearBtn) clearBtn.classList.add("hidden");
                addFileCard(data.data.filename);
                if (typeof updateKnowledgeGraphBadge === 'function') {
                    updateKnowledgeGraphBadge(currentConversationId);
                }
                return;
            }
            showToast("Web article accepted! Indexing in background...", "info");
            input.value = "";
            const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
            if (clearBtn) clearBtn.classList.add("hidden");
            if (data.data && data.data.task_id) {
                trackIngestionProgress(data.data.task_id, data.data.filename);
            }
        } else {
            throw new Error(data.message || data.detail || "Failed to ingest web article");
        }
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<span>Scrape</span><span class="material-symbols-rounded text-xs">arrow_forward</span>';
        }
    }
}

async function handleYouTubeIngest() {
    const input = document.getElementById("ingest-youtube-url");
    const submitBtn = document.getElementById("ingest-youtube-submit");
    if (!input) return;

    const url = input.value.trim();
    if (!url) {
        showToast("Please enter a valid YouTube URL", "error");
        return;
    }

    try {
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<span class="material-symbols-rounded text-xs animate-spin">progress_activity</span>';
        }

        await ensureConversationForIngest("YouTube Video Research");

        const response = await fetch(`${API_URL}/ingestion/youtube`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url: url, conversation_id: currentConversationId })
        });

        const data = await response.json();
        if (response.ok && data.status === 200) {
            if (data.data && data.data.already_indexed) {
                showToast(`✨ YouTube video already indexed — reused embeddings (0 tokens used)`, "success");
                input.value = "";
                const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
                if (clearBtn) clearBtn.classList.add("hidden");
                addFileCard(data.data.filename);
                if (typeof updateKnowledgeGraphBadge === 'function') {
                    updateKnowledgeGraphBadge(currentConversationId);
                }
                return;
            }
            showToast("YouTube video accepted! Indexing transcript in background...", "info");
            input.value = "";
            const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
            if (clearBtn) clearBtn.classList.add("hidden");
            if (data.data && data.data.task_id) {
                trackIngestionProgress(data.data.task_id, data.data.filename);
            }
        } else {
            throw new Error(data.message || data.detail || "Failed to ingest YouTube video");
        }
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<span>Fetch</span><span class="material-symbols-rounded text-xs">arrow_forward</span>';
        }
    }
}

async function handleGitHubIngest() {
    const input = document.getElementById("ingest-github-url");
    const submitBtn = document.getElementById("ingest-github-submit");
    if (!input) return;

    const url = input.value.trim();
    if (!url) {
        showToast("Please enter a valid GitHub repository URL", "error");
        return;
    }

    try {
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<span class="material-symbols-rounded text-xs animate-spin">progress_activity</span>';
        }

        await ensureConversationForIngest("GitHub Repository Research");

        const response = await fetch(`${API_URL}/ingestion/github`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url: url, conversation_id: currentConversationId })
        });

        const data = await response.json();
        if (response.ok && data.status === 200) {
            if (data.data && data.data.already_indexed) {
                showToast(`✨ Repository docs already in Knowledge Base — reused embeddings (0 tokens used)`, "success");
                input.value = "";
                const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
                if (clearBtn) clearBtn.classList.add("hidden");
                addFileCard(data.data.filename);
                if (typeof updateKnowledgeGraphBadge === 'function') {
                    updateKnowledgeGraphBadge(currentConversationId);
                }
                return;
            }
            showToast("GitHub repository accepted! Indexing docs in background...", "info");
            input.value = "";
            const clearBtn = input.parentElement ? input.parentElement.querySelector(".clear-btn") : null;
            if (clearBtn) clearBtn.classList.add("hidden");
            if (data.data && data.data.task_id) {
                trackIngestionProgress(data.data.task_id, data.data.filename);
            }
        } else {
            throw new Error(data.message || data.detail || "Failed to ingest GitHub repository");
        }
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<span>Ingest</span><span class="material-symbols-rounded text-xs">arrow_forward</span>';
        }
    }
}

// ==========================================
// 5. SESSION RESET (SWEETALERT2)
// ==========================================
async function resetSession() {
    const isDark = document.documentElement.classList.contains('dark');
    const result = await Swal.fire({
        title: 'Clear Studio Workspace?',
        html: `
            <p class="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                This will clear all uploaded documents, scraped articles, and active chat history from this workspace.
            </p>
        `,
        icon: 'warning',
        showCancelButton: true,
        confirmButtonColor: '#e11d48',
        cancelButtonColor: isDark ? '#1e293b' : '#f1f5f9',
        confirmButtonText: 'Yes, Clear All',
        cancelButtonText: 'Cancel',
        reverseButtons: true,
        focusCancel: true
    });

    if (result.isConfirmed) {
        Swal.fire({
            title: 'Cleaning up...',
            html: '<span class="text-xs text-slate-400">Removing workspace assets...</span>',
            didOpen: () => { Swal.showLoading() },
            allowOutsideClick: false,
            showConfirmButton: false
        });

        try {
            let url = `${API_URL}/ingestion/reset`;
            if (currentConversationId) {
                url += `?conversation_id=${currentConversationId}`;
            }
            const response = await fetch(url, { method: "POST" });
            const data = await response.json();
            if (!response.ok || data.status !== 200) throw new Error(data.message || "Could not reset session.");

            // UI Cleanup + reset any in-flight stream state so sends are never left stuck
            if (activeLoadingId) {
                removeLoading(activeLoadingId);
                activeLoadingId = null;
            }
            isStreamInFlight = false;
            activeStreamConversationId = null;
            activeStreamMessageId = null;
            activeStreamText = "";
            activeStreamStepperSteps = [];

            document.getElementById("chat-history").innerHTML = "";
            document.getElementById("file-list").innerHTML = "";
            document.getElementById("file-list-title").classList.add("hidden");

            // Re-add welcome screen (dark/light aware)
            const history = document.getElementById("chat-history");
            history.innerHTML = `
                <div class="flex flex-col items-center justify-center h-full text-center space-y-4 opacity-80" id="welcome-screen">
                    <div class="w-16 h-16 bg-brand-500/10 border border-brand-500/20 rounded-2xl flex items-center justify-center mb-2">
                        <span class="material-symbols-rounded text-brand-600 dark:text-brand-400 text-4xl">smart_toy</span>
                    </div>
                    <h2 class="text-xl font-semibold text-slate-800 dark:text-white">What shall we analyze today?</h2>
                    <p class="text-sm text-slate-500 dark:text-slate-400 max-w-md">Upload a document to unlock specialized tools like Summarization, Comparison, and Data Extraction.</p>
                </div>
            `;

            Swal.fire({
                icon: 'success',
                title: 'Workspace Cleared',
                toast: true,
                position: 'top-end',
                showConfirmButton: false,
                timer: 2000,
                timerProgressBar: true,
                customClass: { popup: 'rounded-xl shadow-lg border border-green-100 flex items-center gap-2', title: 'text-sm font-bold text-gray-800' }
            });

        } catch (e) {
            Swal.fire({ icon: 'error', title: 'Error', text: 'Could not reset session.', confirmButtonColor: '#3b82f6', customClass: { popup: 'rounded-2xl' } });
        }
    }
}

// ==========================================
// 6. MODE SELECTION
// ==========================================
function setMode(mode) {
    currentMode = mode;

    const activeClasses = ['active', 'bg-brand-600', 'bg-brand-500', 'bg-indigo-600', 'text-white', 'shadow-md', 'shadow-lg', 'shadow-brand-500/25', 'shadow-indigo-500/25'];
    const inactiveClasses = ['text-slate-600', 'dark:text-slate-400', 'hover:text-slate-900', 'dark:hover:text-white'];

    document.querySelectorAll('.mode-btn').forEach(btn => {
        btn.classList.remove(...activeClasses);
        btn.classList.add(...inactiveClasses);
    });

    const activeBtn = document.querySelector(`.mode-btn[data-mode="${mode}"]`);
    if (activeBtn) {
        activeBtn.classList.remove(...inactiveClasses);
        if (mode === 'deep_research') {
            activeBtn.classList.add('active', 'bg-indigo-600', 'text-white', 'shadow-md', 'shadow-indigo-500/25');
        } else {
            activeBtn.classList.add('active', 'bg-brand-600', 'text-white', 'shadow-md');
        }
    }

    const labels = {
        chat: "Auto Routing (AI Decides)",
        deep_research: "Deep Research (Autonomous Multi-Hop)",
        summarize: "Strict Summarization",
        compare: "Multi-Doc Comparison",
        extract: "Structured Data Extraction",
        insight: "Strategic Insights"
    };
    const modeLabel = document.getElementById("mode-label");
    if (modeLabel) {
        modeLabel.textContent = labels[mode] || mode;
    }
    showToast(`Switched to ${mode === 'deep_research' ? 'Deep Research' : mode.charAt(0).toUpperCase() + mode.slice(1)} mode`, "info");
}

// ==========================================
// 7. CHAT LOGIC
// ==========================================
function handleEnter(e) { if (e.key === "Enter") sendMessage(); }

async function sendMessage() {
    const inputField = document.getElementById("user-input");
    const message = inputField.value.trim();
    if (!message) return;

    if (isStreamInFlight) {
        showToast("Please wait for the current response to finish.", "info");
        return;
    }

    if (!chatSocket || chatSocket.readyState !== WebSocket.OPEN) {
        showToast("Connecting to server... Please wait a moment and try again.", "warning");
        connectWebSocket();
        return;
    }

    const welcome = document.getElementById("welcome-screen");
    if (welcome) welcome.remove();

    appendMessage("user", message);
    inputField.value = "";
    activeStreamConversationId = currentConversationId;
    isStreamInFlight = true;
    activeLoadingId = appendLoading();

    try {
        const payload = { 
            message: message,
            conversation_id: currentConversationId,
            mode: currentMode
        };
        chatSocket.send(JSON.stringify(payload));
    } catch (error) {
        if (activeLoadingId) {
            removeLoading(activeLoadingId);
            activeLoadingId = null;
        }
        activeStreamConversationId = null;
        isStreamInFlight = false;
        appendMessage("bot", "**Error:** Could not connect to the agent.");
        showToast("Failed to send message", "error");
    }
}

function appendBotStreamMessage(id) {
    const history = document.getElementById("chat-history");
    const div = document.createElement("div");
    div.id = id;
    div.className = "flex gap-4 max-w-5xl mx-auto";
    div.innerHTML = `
        <div class="w-9 h-9 rounded-xl bg-brand-500/10 border border-brand-500/20 text-brand-500 dark:text-brand-400 flex items-center justify-center flex-shrink-0 shadow-md">
            <span class="material-symbols-rounded text-lg">terminal</span>
        </div>
        <div class="flex-1 min-w-0 max-w-4xl">
            <!-- Real-time Deep Research Stepper Container -->
            <div class="research-stepper-container hidden mb-3.5"></div>
            <div class="message-content glass-card border border-slate-200/80 dark:border-white/5 text-slate-800 dark:text-slate-200 w-full overflow-hidden px-6 py-5 rounded-2xl rounded-tl-none text-[13.5px] leading-relaxed prose prose-p:my-1.5 prose-ul:my-1 break-words">
                <p></p>
            </div>
            <div class="action-panel flex justify-end gap-2 mt-2 hidden">
                <button class="copy-report-btn flex items-center gap-1.5 px-3 py-1.5 text-[10px] font-bold text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-white/5 hover:bg-slate-200 dark:hover:bg-white/10 border border-slate-200 dark:border-white/5 hover:border-brand-500/20 rounded-lg transition-all group cursor-pointer"
                        title="Copy Markdown">
                    <span class="material-symbols-rounded text-sm text-slate-500 group-hover:text-brand-500 dark:group-hover:text-brand-400 transition">content_copy</span>
                    Copy
                </button>
                <button class="download-report-btn flex items-center gap-1.5 px-3 py-1.5 text-[10px] font-bold text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-white/5 hover:bg-slate-200 dark:hover:bg-white/10 border border-slate-200 dark:border-white/5 hover:border-brand-500/20 rounded-lg transition-all group cursor-pointer"
                        title="Download as Markdown">
                    <span class="material-symbols-rounded text-sm text-slate-500 group-hover:text-brand-500 dark:group-hover:text-brand-400 transition">download</span>
                    Download Report
                </button>
            </div>
        </div>
    `;
    history.appendChild(div);

    // Apply Framer Motion smooth entrance
    if (window.Motion && typeof window.Motion.animate === "function") {
        window.Motion.animate(div, { opacity: [0, 1], y: [10, 0] }, { duration: 0.3, easing: [0.16, 1, 0.3, 1] });
    }

    history.scrollTop = history.scrollHeight;
    return div;
}

// ==========================================
// DEEP RESEARCH STEPPER & ACCORDION
// ==========================================
function handleResearchStep(stepData) {
    if (!activeStreamMessageId) return;
    const div = document.getElementById(activeStreamMessageId);
    if (!div) return;

    const container = div.querySelector(".research-stepper-container");
    if (!container) return;

    // Check if this step already exists
    const existingIndex = activeStreamStepperSteps.findIndex(s => s.step_id === stepData.step_id);
    if (existingIndex >= 0) {
        activeStreamStepperSteps[existingIndex] = {
            ...activeStreamStepperSteps[existingIndex],
            ...stepData
        };
    } else {
        activeStreamStepperSteps.push({
            step_id: stepData.step_id,
            title: stepData.title || "Research Step",
            detail: stepData.detail || "",
            status: stepData.status || "active"
        });
    }

    renderLiveStepper(container, activeStreamStepperSteps);
    triggerSmoothScroll();
}

function renderLiveStepper(container, steps) {
    if (!container || !steps.length) return;
    container.classList.remove("hidden");

    const completedCount = steps.filter(s => s.status === "completed").length;
    const isOngoing = steps.some(s => s.status === "active");

    const stepsHtml = steps.map((step) => {
        const isDone = step.status === "completed";
        const iconHtml = isDone
            ? `<div class="w-5 h-5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-500 flex items-center justify-center shrink-0">
                 <span class="material-symbols-rounded text-xs">check</span>
               </div>`
            : `<div class="w-5 h-5 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-indigo-500 flex items-center justify-center shrink-0 relative">
                 <span class="animate-ping absolute inline-flex h-2.5 w-2.5 rounded-full bg-indigo-400 opacity-75"></span>
                 <span class="material-symbols-rounded text-xs animate-spin">progress_activity</span>
               </div>`;

        const titleClass = isDone
            ? "text-slate-700 dark:text-slate-300 font-medium"
            : "text-indigo-600 dark:text-indigo-400 font-bold";

        const detailClass = isDone
            ? "text-slate-400 dark:text-slate-500"
            : "text-slate-600 dark:text-slate-300 font-medium";

        return `
            <div class="flex items-start gap-2.5 transition-all duration-300">
                ${iconHtml}
                <div class="min-w-0 flex-1">
                    <p class="text-xs ${titleClass} leading-tight">${escapeHtml(step.title)}</p>
                    ${step.detail ? `<p class="text-[11px] ${detailClass} mt-0.5 leading-snug break-words whitespace-pre-line">${escapeHtml(step.detail)}</p>` : ''}
                </div>
            </div>
        `;
    }).join("");

    container.innerHTML = `
        <div class="p-4 rounded-2xl bg-indigo-50/70 dark:bg-indigo-950/20 border border-indigo-200/80 dark:border-indigo-500/20 shadow-sm transition-all duration-300">
            <div class="flex items-center justify-between mb-3 pb-2.5 border-b border-indigo-100 dark:border-indigo-500/10">
                <div class="flex items-center gap-2">
                    <span class="relative flex h-2 w-2">
                        ${isOngoing ? '<span class="animate-ping absolute inline-flex h-full w-full rounded-full bg-indigo-400 opacity-75"></span>' : ''}
                        <span class="relative inline-flex rounded-full h-2 w-2 ${isOngoing ? 'bg-indigo-500' : 'bg-emerald-500'}"></span>
                    </span>
                    <span class="text-[11px] font-bold uppercase tracking-wider text-indigo-700 dark:text-indigo-300 flex items-center gap-1.5">
                        <span class="material-symbols-rounded text-sm">troubleshoot</span> Deep Research Mode
                    </span>
                </div>
                <span class="text-[10px] font-semibold text-slate-500 dark:text-slate-400 px-2 py-0.5 rounded-full bg-indigo-100/60 dark:bg-indigo-900/40">
                    ${completedCount}/${steps.length} Steps
                </span>
            </div>
            <div class="space-y-3">
                ${stepsHtml}
            </div>
        </div>
    `;
}

function finalizeResearchStepper(msgId) {
    if (!msgId || !activeStreamStepperSteps.length) return;
    const div = document.getElementById(msgId);
    if (!div) return;

    const container = div.querySelector(".research-stepper-container");
    if (!container) return;

    const steps = [...activeStreamStepperSteps];
    const totalSteps = steps.length;

    const stepsRowsHtml = steps.map((step) => `
        <div class="flex items-start gap-2.5 py-1.5 border-b border-slate-100 dark:border-white/5 last:border-0">
            <span class="material-symbols-rounded text-emerald-500 text-sm shrink-0 mt-0.5">check_circle</span>
            <div class="min-w-0 flex-1">
                <p class="text-xs font-semibold text-slate-700 dark:text-slate-200">${escapeHtml(step.title)}</p>
                ${step.detail ? `<p class="text-[11px] text-slate-400 dark:text-slate-500 mt-0.5 whitespace-pre-line">${escapeHtml(step.detail)}</p>` : ''}
            </div>
        </div>
    `).join("");

    container.innerHTML = `
        <div class="research-accordion-wrapper transition-all duration-300">
            <div onclick="toggleResearchAccordion(this)" 
                 class="flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-slate-100/90 dark:bg-slate-800/80 border border-slate-200/80 dark:border-white/10 hover:border-indigo-500/30 transition-all cursor-pointer select-none group shadow-sm">
                <div class="flex items-center gap-2">
                    <span class="w-5 h-5 rounded-full bg-emerald-500/15 text-emerald-500 flex items-center justify-center shrink-0">
                        <span class="material-symbols-rounded text-xs">check</span>
                    </span>
                    <span class="text-xs font-bold text-slate-800 dark:text-slate-100">Research Complete</span>
                    <span class="text-[11px] text-slate-500 dark:text-slate-400 font-medium">• ${totalSteps} multi-hop steps verified</span>
                </div>
                <div class="flex items-center gap-1 text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 group-hover:underline">
                    <span class="accordion-label">View Steps</span>
                    <span class="material-symbols-rounded text-sm transform transition-transform duration-200 accordion-arrow">expand_more</span>
                </div>
            </div>
            <div class="research-accordion-body hidden mt-2 p-3.5 rounded-xl bg-slate-50/90 dark:bg-slate-900/60 border border-slate-200/70 dark:border-white/5 space-y-1">
                ${stepsRowsHtml}
            </div>
        </div>
    `;
}

function toggleResearchAccordion(trigger) {
    const wrapper = trigger.closest(".research-accordion-wrapper");
    if (!wrapper) return;
    const body = wrapper.querySelector(".research-accordion-body");
    const arrow = wrapper.querySelector(".accordion-arrow");
    const label = wrapper.querySelector(".accordion-label");
    if (!body) return;

    const isClosed = body.classList.contains("hidden");
    if (isClosed) {
        body.classList.remove("hidden");
        if (arrow) arrow.classList.add("rotate-180");
        if (label) label.textContent = "Hide Steps";
    } else {
        body.classList.add("hidden");
        if (arrow) arrow.classList.remove("rotate-180");
        if (label) label.textContent = "View Steps";
    }
}

let streamRenderRaf = null;
let pendingStreamPayload = null;
let smoothScrollRaf = null;

function triggerSmoothScroll() {
    const history = document.getElementById("chat-history");
    if (!history) return;
    
    const isNearBottom = history.scrollHeight - history.scrollTop - history.clientHeight < 400;
    if (!isNearBottom) return;

    if (smoothScrollRaf) cancelAnimationFrame(smoothScrollRaf);

    const step = () => {
        const target = history.scrollHeight - history.clientHeight;
        const diff = target - history.scrollTop;
        if (diff > 1) {
            history.scrollTop += Math.max(16, Math.ceil(diff * 0.65));
            smoothScrollRaf = requestAnimationFrame(step);
        } else {
            history.scrollTop = target;
            smoothScrollRaf = null;
        }
    };
    smoothScrollRaf = requestAnimationFrame(step);
}

function updateBotStreamMessage(id, text, isDone = false) {
    const div = document.getElementById(id);
    if (!div) return;

    if (isDone) {
        if (streamRenderRaf) {
            cancelAnimationFrame(streamRenderRaf);
            streamRenderRaf = null;
        }
        renderStreamContent(div, text, true);
        return;
    }

    pendingStreamPayload = { div, text };
    if (!streamRenderRaf) {
        streamRenderRaf = requestAnimationFrame(() => {
            streamRenderRaf = null;
            if (pendingStreamPayload) {
                renderStreamContent(pendingStreamPayload.div, pendingStreamPayload.text, false);
            }
        });
    }
}

function formatTableCellContent(html) {
    if (!html || !html.includes("<table")) return html;
    
    // Normalize every table cell so bullets, spacing, and paragraphs are 100% consistent
    return html.replace(/<td\b([^>]*)>([\s\S]*?)<\/td>/gi, (match, attrs, content) => {
        let trimmed = content.trim();
        // Remove leading or trailing <br> tags that cause empty gaps
        trimmed = trimmed.replace(/^(?:<br\s*\/?>\s*)+|(?:<br\s*\/?>\s*)+$/gi, '');
        // Collapse multiple consecutive <br> tags into a single clean separator
        trimmed = trimmed.replace(/(?:<br\s*\/?>\s*)+/gi, '<br>');

        // If the cell contains bullet markers (• or &bull;)
        if (trimmed.includes('•') || trimmed.includes('&bull;')) {
            const items = trimmed
                .split(/<br\s*\/?>|\n/)
                .map(item => item.trim())
                .filter(item => item.length > 0);

            const listItems = items.map(item => {
                const cleanItem = item.replace(/^(?:&bull;|•|[-*])\s*/, '').trim();
                return `<li class="table-cell-item">${cleanItem}</li>`;
            }).join('');

            return `<td${attrs}><ul class="table-cell-list">${listItems}</ul></td>`;
        }

        return `<td${attrs}><div class="table-cell-text">${trimmed}</div></td>`;
    });
}

function renderMarkdownWithTables(text) {
    if (!text) return "";
    let html = marked.parse(text);
    if (html.includes("<table")) {
        // 1. Format cell content into semantic bullet lists and uniform text
        html = formatTableCellContent(html);
        // 2. Wrap the entire table in our responsive card container
        html = html.replace(/<table(?:\s+[^>]*)?>[\s\S]*?<\/table>/gi, (match) => {
            return `<div class="table-responsive-wrapper">${match}</div>`;
        });
    }
    return sanitizeHtml(html);
}

function renderStreamContent(div, text, isDone) {
    const messageContentDiv = div.querySelector(".message-content");
    const actionPanel = div.querySelector(".action-panel");
    if (!messageContentDiv) return;

    const processedText = prepareMarkdownText(text);

    if (isDone) {
        messageContentDiv.innerHTML = renderMarkdownWithTables(processedText || "*(Empty response)*");

        // Ensure any dynamically created tables are wrapped if marked streaming split them
        messageContentDiv.querySelectorAll("table").forEach(table => {
            if (!table.parentElement.classList.contains("table-responsive-wrapper")) {
                const wrap = document.createElement("div");
                wrap.className = "table-responsive-wrapper";
                table.parentNode.insertBefore(wrap, table);
                wrap.appendChild(table);
            }
        });

        // Attach interactive styling and lightbox modal click handler to any rendered <img> elements
        messageContentDiv.querySelectorAll("img").forEach(img => {
            img.className = "rounded-2xl border border-slate-200 dark:border-white/10 shadow-lg my-3 max-h-80 max-w-full object-contain cursor-pointer transition-all duration-200 hover:scale-[1.015] hover:shadow-brand-500/20";
            img.title = "Click to view full size";
            img.onclick = () => openImageModal(img.src, img.alt);
            img.onerror = () => { img.style.display = 'none'; };
        });

        // Show download button with Motion spring animation
        if (actionPanel) {
            actionPanel.classList.remove("hidden");
            if (window.Motion && typeof window.Motion.animate === "function") {
                window.Motion.animate(actionPanel, { opacity: [0, 1], y: [4, 0] }, { duration: 0.25, easing: "ease-out" });
            }
            const copyBtnEl = actionPanel.querySelector('.copy-report-btn');
            if (copyBtnEl) {
                copyBtnEl.onclick = () => copyMessageText(text);
            }
            const downloadBtnEl = actionPanel.querySelector('.download-report-btn');
            if (downloadBtnEl) {
                downloadBtnEl.onclick = () => downloadReportDirect(text);
            }
        }
    } else {
        if (processedText) {
            let parsedHtml = renderMarkdownWithTables(processedText);
            // Append inline cursor safely before closing tag (handle trailing whitespace/newlines from DOMPurify)
            if (/<\/p>\s*$/.test(parsedHtml)) {
                parsedHtml = parsedHtml.replace(/<\/p>\s*$/, '<span class="stream-cursor"></span></p>');
            } else if (/<\/li>\s*$/.test(parsedHtml)) {
                parsedHtml = parsedHtml.replace(/<\/li>\s*$/, '<span class="stream-cursor"></span></li>');
            } else {
                parsedHtml += '<span class="stream-cursor"></span>';
            }
            messageContentDiv.innerHTML = parsedHtml;
        } else {
            messageContentDiv.innerHTML = '<span class="inline-flex items-center gap-1.5 text-xs text-slate-400 dark:text-slate-500 italic"><span class="w-2 h-2 rounded-full bg-brand-500 animate-ping"></span> Thinking & analyzing...</span>';
        }
    }

    triggerSmoothScroll();
}

// ==========================================
// 8. UI HELPERS (APPEND MESSAGE & LOADING)
// ==========================================
function prepareMarkdownText(text) {
    if (!text) return "";
    
    let cleaned = text;

    // 1. Normalize Unicode typography & invisible characters that cause awkward gaps/spacing
    cleaned = cleaned
        .replace(/[\u202f\u00a0]/g, " ")   // Narrow no-break & non-breaking spaces -> standard space
        .replace(/[\u2010\u2011]/g, "-")   // Non-breaking hyphens -> standard hyphen
        .replace(/\u2013/g, "-")           // En-dash -> standard hyphen
        .replace(/\u200b/g, "");           // Zero-width space -> remove

    // 2. Strip <think>...</think> blocks cleanly (never leak unclosed reasoning mid-stream)
    const hasUnclosedThink = /<think>/i.test(cleaned) && !/<\/think>/i.test(cleaned);
    if (hasUnclosedThink) {
        const beforeThink = cleaned.replace(/<think>[\s\S]*$/i, "").trim();
        if (!beforeThink) return "";
        cleaned = beforeThink;
    } else {
        const withoutThink = cleaned.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
        cleaned = withoutThink.length > 0 ? withoutThink : cleaned.replace(/<\/?think>/gi, "").trim();
    }

    // Strip redundant outer ```markdown ... ``` or ```md ... ``` wrapper ONLY (preserve plain code blocks)
    const outerCodeBlockRegex = /^```(?:markdown|md)\s*\n([\s\S]*?)\n```$/i;
    const match = cleaned.match(outerCodeBlockRegex);
    if (match && !match[1].includes("```")) {
        cleaned = match[1].trim();
    }

    // Pre-process markdown images while skipping fenced code blocks and inline code spans
    let result = "";
    let idx = 0;
    while (idx < cleaned.length) {
        // Skip fenced code blocks ```...```
        if (cleaned.startsWith("```", idx)) {
            const closeFence = cleaned.indexOf("```", idx + 3);
            if (closeFence === -1) {
                result += cleaned.slice(idx);
                break;
            }
            result += cleaned.slice(idx, closeFence + 3);
            idx = closeFence + 3;
            continue;
        }
        // Skip inline code spans `...`
        if (cleaned[idx] === "`") {
            const closeTick = cleaned.indexOf("`", idx + 1);
            if (closeTick !== -1) {
                result += cleaned.slice(idx, closeTick + 1);
                idx = closeTick + 1;
                continue;
            }
        }
        if (cleaned.startsWith("![", idx)) {
            const altEnd = cleaned.indexOf("](", idx + 2);
            if (altEnd !== -1) {
                const alt = cleaned.slice(idx + 2, altEnd);
                if (!alt.includes("]") && !alt.includes("\n")) {
                    let p = altEnd + 2;
                    let depth = 1;
                    while (p < cleaned.length && depth > 0) {
                        if (cleaned[p] === "\\") {
                            p += 2;
                            continue;
                        }
                        if (cleaned[p] === "(") depth++;
                        else if (cleaned[p] === ")") depth--;
                        p++;
                    }
                    if (depth === 0) {
                        const rawUrl = cleaned.slice(altEnd + 2, p - 1);
                        let cleanUrl = rawUrl.trim().replace(/ /g, '%20');
                        const schemeMatch = cleanUrl.replace(/[\u0000-\u0020\u007f]+/g, '').match(/^([a-z][a-z0-9+.-]*):/i);
                        if (schemeMatch) {
                            cleanUrl = sanitizeUrl(cleanUrl);
                        } else if (cleanUrl.startsWith('//') || cleanUrl.startsWith('/\\')) {
                            cleanUrl = '';
                        } else if (!cleanUrl.startsWith('/storage/') && !cleanUrl.startsWith('/static/')) {
                            if (cleanUrl.startsWith('/')) {
                                cleanUrl = cleanUrl.substring(1);
                            }
                            cleanUrl = sanitizeUrl('/storage/' + cleanUrl);
                        } else {
                            cleanUrl = sanitizeUrl(cleanUrl);
                        }
                        if (cleanUrl) {
                            result += `![${alt}](${cleanUrl})`;
                        }
                        idx = p;
                        continue;
                    }
                }
            }
        }
        result += cleaned[idx];
        idx++;
    }
    return result;
}

function openImageModal(src, alt) {
    const safeSrc = sanitizeUrl(src);
    if (!safeSrc) return;
    const modal = document.getElementById("image-modal");
    const img = document.getElementById("image-modal-img");
    const caption = document.getElementById("image-modal-caption");
    if (!modal || !img) return;

    if (_imageModalHideTimer) {
        clearTimeout(_imageModalHideTimer);
        _imageModalHideTimer = null;
    }
    img.src = safeSrc;
    caption.textContent = alt || "Keyframe Image";
    modal.classList.remove("hidden");
    setTimeout(() => {
        modal.classList.remove("opacity-0");
    }, 10);
}

function closeImageModal() {
    const modal = document.getElementById("image-modal");
    if (!modal) return;
    if (_imageModalHideTimer) clearTimeout(_imageModalHideTimer);
    modal.classList.add("opacity-0");
    _imageModalHideTimer = setTimeout(() => {
        modal.classList.add("hidden");
        _imageModalHideTimer = null;
    }, 300);
}

const VIDEO_MEDIA_EXTENSIONS = new Set([".mp4", ".mov", ".mkv", ".webm"]);
let _mediaModalHideTimer = null;
let _pendingMediaSeek = null;

function clearPendingMediaSeek() {
    if (_pendingMediaSeek) {
        _pendingMediaSeek.el.removeEventListener("loadedmetadata", _pendingMediaSeek.handler);
        _pendingMediaSeek = null;
    }
}

function formatMediaTimestamp(seconds) {
    const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${mins}:${pad(secs)}`;
}

function parseMediaHref(mediaHref) {
    if (typeof mediaHref !== "string") return null;
    const trimmed = mediaHref.trim();
    if (!trimmed || !/^media:\/\//i.test(trimmed)) return null;

    const withoutScheme = trimmed.slice("media://".length);
    const hashIndex = withoutScheme.indexOf("#");
    const rawPath = hashIndex === -1 ? withoutScheme : withoutScheme.slice(0, hashIndex);
    const fragment = hashIndex === -1 ? "" : withoutScheme.slice(hashIndex + 1);

    if (!rawPath) return null;

    let decodedPath;
    try {
        decodedPath = decodeURIComponent(rawPath);
    } catch (e) {
        return null;
    }

    if (/[\u0000-\u001f\u007f\\]/.test(rawPath) || /[\u0000-\u001f\u007f\\]/.test(decodedPath)) {
        return null;
    }
    if (rawPath.startsWith("//") || decodedPath.startsWith("//") || rawPath.includes("//") || decodedPath.includes("//")) {
        return null;
    }

    const rawSegments = rawPath.split("/");
    const decodedSegments = decodedPath.split("/");
    if (rawSegments.includes("..") || decodedSegments.includes("..") || rawSegments.includes(".") || decodedSegments.includes(".")) {
        return null;
    }

    let cleanPath = rawPath.startsWith("/") ? rawPath.slice(1) : rawPath;
    while (cleanPath.startsWith("storage/")) {
        cleanPath = cleanPath.slice("storage/".length);
    }
    if (!cleanPath || cleanPath.endsWith("/")) return null;

    const compactPath = cleanPath.replace(/[\u0000-\u0020\u007f]+/g, "");
    if (/^[a-z][a-z0-9+.-]*:/i.test(compactPath)) {
        return null;
    }

    let decodedClean = decodedPath.startsWith("/") ? decodedPath.slice(1) : decodedPath;
    while (decodedClean.startsWith("storage/")) {
        decodedClean = decodedClean.slice("storage/".length);
    }
    if (!decodedClean || decodedClean.endsWith("/")) return null;
    const compactDecoded = decodedClean.replace(/[\u0000-\u0020\u007f]+/g, "");
    if (/^[a-z][a-z0-9+.-]*:/i.test(compactDecoded)) {
        return null;
    }

    const resolvedUrl = sanitizeUrl("/storage/" + cleanPath);
    if (!resolvedUrl || !resolvedUrl.startsWith("/storage/")) return null;

    let startSeconds = 0;
    if (fragment) {
        const tMatch = fragment.match(/(?:^|[&,])t=([^&,]+)/i);
        if (tMatch) {
            const rawTime = tMatch[1].trim();
            if (/^\d+:\d{1,2}(?::\d{1,2})?$/.test(rawTime)) {
                const parts = rawTime.split(":").map(Number);
                if (parts.length === 2) {
                    startSeconds = parts[0] * 60 + parts[1];
                } else if (parts.length === 3) {
                    startSeconds = parts[0] * 3600 + parts[1] * 60 + parts[2];
                }
            } else {
                const cleanedTime = rawTime.replace(/s$/i, "");
                const parsedTime = Number(cleanedTime);
                if (Number.isFinite(parsedTime) && parsedTime >= 0) {
                    startSeconds = parsedTime;
                }
            }
        }
    }

    const filename = decodedClean.split("/").pop() || cleanPath.split("/").pop() || "";
    if (!filename) return null;
    const dotIndex = filename.lastIndexOf(".");
    const ext = dotIndex !== -1 ? filename.slice(dotIndex).toLowerCase() : "";

    return {
        src: resolvedUrl,
        filename: filename,
        startSeconds: startSeconds,
        isVideo: VIDEO_MEDIA_EXTENSIONS.has(ext)
    };
}

function openMediaModal(mediaHref, label) {
    const parsed = parseMediaHref(mediaHref);
    if (!parsed) {
        showToast("Invalid or unsafe media link.", "error");
        return;
    }

    const modal = document.getElementById("media-modal");
    const titleEl = document.getElementById("media-modal-title");
    const timestampEl = document.getElementById("media-modal-timestamp");
    const videoEl = document.getElementById("media-modal-video");
    const audioEl = document.getElementById("media-modal-audio");
    if (!modal || !videoEl || !audioEl) return;

    if (_mediaModalHideTimer) {
        clearTimeout(_mediaModalHideTimer);
        _mediaModalHideTimer = null;
    }
    clearPendingMediaSeek();

    if (titleEl) {
        titleEl.textContent = parsed.filename || (label ? String(label).trim() : "") || "Media Clip";
    }
    if (timestampEl) {
        timestampEl.textContent = formatMediaTimestamp(parsed.startSeconds);
    }

    const activeEl = parsed.isVideo ? videoEl : audioEl;
    const inactiveEl = parsed.isVideo ? audioEl : videoEl;

    inactiveEl.pause();
    inactiveEl.removeAttribute("src");
    inactiveEl.load();
    inactiveEl.classList.add("hidden");

    activeEl.pause();
    activeEl.classList.remove("hidden");
    activeEl.src = parsed.src;
    if (parsed.startSeconds > 0) {
        const seekHandler = () => {
            _pendingMediaSeek = null;
            try {
                activeEl.currentTime = parsed.startSeconds;
            } catch (e) {}
        };
        _pendingMediaSeek = { el: activeEl, handler: seekHandler };
        activeEl.addEventListener("loadedmetadata", seekHandler, { once: true });
    }
    activeEl.load();
    activeEl.play().catch(() => {});

    modal.classList.remove("hidden");
    setTimeout(() => {
        modal.classList.remove("opacity-0");
    }, 10);
}

function closeMediaModal() {
    clearPendingMediaSeek();
    const modal = document.getElementById("media-modal");
    const videoEl = document.getElementById("media-modal-video");
    const audioEl = document.getElementById("media-modal-audio");
    [videoEl, audioEl].forEach((el) => {
        if (!el) return;
        el.pause();
        el.removeAttribute("src");
        el.load();
    });
    if (!modal) return;
    modal.classList.add("opacity-0");
    if (_mediaModalHideTimer) {
        clearTimeout(_mediaModalHideTimer);
    }
    _mediaModalHideTimer = setTimeout(() => {
        modal.classList.add("hidden");
        _mediaModalHideTimer = null;
    }, 300);
}

function appendMessage(role, text) {
    const history = document.getElementById("chat-history");
    const isBot = role === "bot";
    const div = document.createElement("div");

    div.className = `msg-animate flex gap-4 max-w-5xl mx-auto ${isBot ? "" : "flex-row-reverse"}`;
    
    const processedText = isBot ? prepareMarkdownText(text) : text;
    const contentHtml = isBot ? renderMarkdownWithTables(processedText) : escapeHtml(text).replace(/\n/g, '<br>');

    div.innerHTML = `
        <div class="w-9 h-9 rounded-xl ${isBot ? "bg-brand-500/10 border border-brand-500/20 text-brand-500 dark:text-brand-400" : "bg-slate-800 border border-white/5 text-slate-300"} flex items-center justify-center flex-shrink-0 shadow-md">
            <span class="material-symbols-rounded text-lg">${isBot ? "terminal" : "person"}</span>
        </div>
        <div class="${isBot ? "flex-1 min-w-0" : ""} max-w-4xl">
            <div class="${isBot ? "glass-card border border-slate-200/80 dark:border-white/5 text-slate-800 dark:text-slate-200 w-full overflow-hidden" : "bg-gradient-to-r from-brand-600 to-indigo-600 text-white shadow-xl shadow-brand-600/10 w-fit ml-auto"} px-6 py-5 rounded-2xl ${isBot ? "rounded-tl-none" : "rounded-tr-none"} text-[13.5px] leading-relaxed prose prose-p:my-1.5 prose-ul:my-1 break-words">
                ${contentHtml}
            </div>
            ${isBot ? `
                <div class="flex justify-end gap-2 mt-2">
                    <button class="copy-report-btn flex items-center gap-1.5 px-3 py-1.5 text-[10px] font-bold text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-white/5 hover:bg-slate-200 dark:hover:bg-white/10 border border-slate-200 dark:border-white/5 hover:border-brand-500/20 rounded-lg transition-all group cursor-pointer"
                            title="Copy Markdown">
                        <span class="material-symbols-rounded text-sm text-slate-500 group-hover:text-brand-500 dark:group-hover:text-brand-400 transition">content_copy</span>
                        Copy
                    </button>
                    <button class="download-report-btn flex items-center gap-1.5 px-3 py-1.5 text-[10px] font-bold text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-white/5 hover:bg-slate-200 dark:hover:bg-white/10 border border-slate-200 dark:border-white/5 hover:border-brand-500/20 rounded-lg transition-all group cursor-pointer"
                            title="Download as Markdown">
                        <span class="material-symbols-rounded text-sm text-slate-500 group-hover:text-brand-500 dark:group-hover:text-brand-400 transition">download</span>
                        Download Report
                    </button>
                </div>
            ` : ''}
        </div>
    `;
    
    // Bind click event directly to prevent inline onclick string escaping syntax errors
    if (isBot) {
        const copyBtnEl = div.querySelector('.copy-report-btn');
        if (copyBtnEl) {
            copyBtnEl.onclick = () => copyMessageText(text);
        }
        const downloadBtnEl = div.querySelector('.download-report-btn');
        if (downloadBtnEl) {
            downloadBtnEl.onclick = () => downloadReportDirect(text);
        }
    }

    // Attach interactive styling and lightbox modal click handler to any rendered <img> elements
    div.querySelectorAll("img").forEach(img => {
        img.className = "rounded-2xl border border-slate-200 dark:border-white/10 shadow-lg my-3 max-h-80 max-w-full object-contain cursor-pointer transition-all duration-200 hover:scale-[1.015] hover:shadow-brand-500/20";
        img.title = "Click to view full size";
        img.onclick = () => openImageModal(img.src, img.alt);
        img.onerror = () => { img.style.display = 'none'; };
    });

    history.appendChild(div);
    history.scrollTop = history.scrollHeight;
}

function appendLoading() {
    const history = document.getElementById("chat-history");
    const id = "loading-" + Date.now();
    const div = document.createElement("div");
    div.id = id;
    div.className = "msg-animate flex gap-4 max-w-5xl mx-auto";
    div.innerHTML = `
        <div class="w-9 h-9 rounded-xl bg-brand-500/10 border border-brand-500/20 text-brand-500 dark:text-brand-400 flex items-center justify-center flex-shrink-0">
            <span class="material-symbols-rounded text-lg">terminal</span>
        </div>
        <div class="glass-card px-5 py-4 rounded-2xl rounded-tl-none border border-slate-200/80 dark:border-white/5 flex items-center gap-2">
            <span class="text-xs text-slate-500 dark:text-slate-400 font-bold uppercase tracking-wider">Analyzing</span>
            <div class="flex gap-1.5">
                <div class="w-1.5 h-1.5 bg-brand-500 rounded-full animate-bounce"></div>
                <div class="w-1.5 h-1.5 bg-brand-500 rounded-full animate-bounce" style="animation-delay: 0.1s"></div>
                <div class="w-1.5 h-1.5 bg-brand-500 rounded-full animate-bounce" style="animation-delay: 0.2s"></div>
            </div>
        </div>
    `;
    history.appendChild(div);
    history.scrollTop = history.scrollHeight;
    return id;
}

function removeLoading(id) { const el = document.getElementById(id); if (el) el.remove(); }

// ==========================================
// 9. DOWNLOAD HELPER
// ==========================================
async function copyMessageText(text) {
    if (!text) {
        showToast("No content to copy", "error");
        return;
    }
    try {
        await navigator.clipboard.writeText(text);
        showToast("Copied response to clipboard", "success");
    } catch (e) {
        showToast("Failed to copy to clipboard", "error");
    }
}

function downloadReportDirect(text) {
    try {
        if (!text) {
            showToast("No content to download", "error");
            return;
        }
        const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
        const url = URL.createObjectURL(blob);

        const a = document.createElement("a");
        a.href = url;
        const timestamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
        a.download = `Research_Report_${timestamp}.md`;

        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1000);

        showToast("Report downloaded successfully", "success");
    } catch (e) {
        console.error("Download failed:", e);
        showToast("Failed to download report", "error");
    }
}

function downloadReport(encodedText) {
    try {
        const text = decodeURIComponent(encodedText);
        downloadReportDirect(text);
    } catch (e) {
        downloadReportDirect(encodedText);
    }
}

// ==========================================
// 10. SAMPLE PROMPT TRIGGERS & DRAG-DROP
// ==========================================
function clickSamplePrompt(text) {
    const input = document.getElementById("user-input");
    if (!input) return;
    input.value = text;
    sendMessage();
}

window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    const overlay = document.getElementById('drag-overlay');
    const card = document.getElementById('drag-overlay-card');
    if (overlay && card) {
        overlay.classList.remove('opacity-0', 'pointer-events-none', 'scale-95');
        card.classList.remove('scale-95');
    }
});

window.addEventListener('dragover', (e) => {
    e.preventDefault();
});

window.addEventListener('dragleave', (e) => {
    if (e.relatedTarget === null || e.fromElement === null) {
        dismissDragOverlay();
    }
});

window.addEventListener('drop', (e) => {
    e.preventDefault();
    dismissDragOverlay();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFileUpload(e.dataTransfer.files);
    }
});

function dismissDragOverlay() {
    const overlay = document.getElementById('drag-overlay');
    const card = document.getElementById('drag-overlay-card');
    if (overlay && card) {
        overlay.classList.add('opacity-0', 'pointer-events-none', 'scale-95');
        card.classList.add('scale-95');
    }
}
// Cmd+K shortcut to focus input
document.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        const input = document.getElementById('user-input');
        if (input) input.focus();
    }
});

// Explicitly bind file input change listener for robust Safari compatibility
document.addEventListener("DOMContentLoaded", () => {
    const fileInput = document.getElementById("file-upload");
    if (fileInput) {
        fileInput.addEventListener("change", (e) => {
            if (e.target && e.target.files && e.target.files.length > 0) {
                handleFileUpload(e.target.files);
            }
        });
    }

    const chatHistory = document.getElementById("chat-history");
    if (chatHistory) {
        chatHistory.addEventListener("click", (event) => {
            const link = event.target && typeof event.target.closest === "function"
                ? event.target.closest('a[href^="media://"]')
                : null;
            if (!link || !chatHistory.contains(link)) return;
            event.preventDefault();
            openMediaModal(link.getAttribute("href"), link.textContent);
        });
    }
});

// ==========================================
// AUTHENTICATION
// ==========================================
async function logout() {
    // Navigate directly (not via fetch) so the browser follows the identity provider
    // logout redirect natively without triggering CORS restrictions.
    window.location.href = `${API_URL}/auth/logout`;
}

// ==========================================
// INTERACTIVE KNOWLEDGE GRAPH VIEWER
// ==========================================

let kgNetwork = null;
let kgData = null;
let kgCurrentScope = 'chat'; // 'chat' or 'workspace'
let kgSelectedNode = null;
let kgPhysicsEnabled = true;
let kgVisNodes = null;
let kgVisEdges = null;

async function updateKnowledgeGraphBadge(conversationId = null) {
    const badge = document.getElementById("kg-header-badge");
    if (!badge) return;
    try {
        const convId = conversationId || currentConversationId;
        const url = convId ? `${API_URL}/tools/graph?conversation_id=${convId}` : `${API_URL}/tools/graph`;
        const res = await fetch(url);
        const json = await res.json();
        if (json.status === 200 && json.data && json.data.stats) {
            const count = json.data.stats.total_edges || 0;
            if (count > 0) {
                badge.textContent = count;
                badge.classList.remove("hidden");
            } else {
                badge.classList.add("hidden");
            }
        }
    } catch (e) {
        // Silently ignore badge fetch errors
    }
}

async function openKnowledgeGraphModal() {
    const modal = document.getElementById("kg-modal");
    if (!modal) return;
    if (_kgModalHideTimer) {
        clearTimeout(_kgModalHideTimer);
        _kgModalHideTimer = null;
    }

    modal.classList.remove("hidden");
    requestAnimationFrame(() => {
        modal.classList.remove("opacity-0");
    });

    // Default to 'chat' scope if a conversation is active, else 'workspace'
    if (!currentConversationId && kgCurrentScope === 'chat') {
        kgCurrentScope = 'workspace';
    }
    updateScopeButtonsUI();

    await loadAndRenderGraph();
}

function closeKnowledgeGraphModal() {
    const modal = document.getElementById("kg-modal");
    if (!modal) return;

    if (_kgModalHideTimer) clearTimeout(_kgModalHideTimer);
    closeKgInspector();
    modal.classList.add("opacity-0");
    _kgModalHideTimer = setTimeout(() => {
        modal.classList.add("hidden");
        _kgModalHideTimer = null;
    }, 300);
}

function updateScopeButtonsUI() {
    const chatBtn = document.getElementById("kg-scope-chat");
    const wsBtn = document.getElementById("kg-scope-workspace");
    if (!chatBtn || !wsBtn) return;

    if (kgCurrentScope === 'chat') {
        chatBtn.className = "px-2.5 py-1 rounded-lg font-semibold text-brand-600 dark:text-white bg-white dark:bg-slate-700 shadow-sm transition-all text-xs";
        wsBtn.className = "px-2.5 py-1 rounded-lg font-semibold text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition-all text-xs";
    } else {
        wsBtn.className = "px-2.5 py-1 rounded-lg font-semibold text-brand-600 dark:text-white bg-white dark:bg-slate-700 shadow-sm transition-all text-xs";
        chatBtn.className = "px-2.5 py-1 rounded-lg font-semibold text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition-all text-xs";
    }
}

async function switchKnowledgeGraphScope(scope) {
    if (kgCurrentScope === scope) return;
    kgCurrentScope = scope;
    updateScopeButtonsUI();
    await loadAndRenderGraph();
}

async function loadAndRenderGraph() {
    const spinner = document.getElementById("kg-loading-spinner");
    const emptyState = document.getElementById("kg-empty-state");
    const statsPill = document.getElementById("kg-stats-pill");
    const container = document.getElementById("kg-network-canvas");

    if (spinner) spinner.classList.remove("hidden");
    if (emptyState) emptyState.classList.add("hidden");
    const searchInput = document.getElementById("kg-search-input");
    if (searchInput) searchInput.value = "";
    closeKgInspector();

    try {
        const convId = (kgCurrentScope === 'chat') ? currentConversationId : null;
        const url = convId ? `${API_URL}/tools/graph?conversation_id=${convId}` : `${API_URL}/tools/graph`;
        
        const response = await fetch(url);
        const result = await response.json();

        if (result.status !== 200 || !result.data) {
            throw new Error(result.message || "Failed to load graph data");
        }

        kgData = result.data;
        const nodes = kgData.nodes || [];
        const edges = kgData.edges || [];
        const stats = kgData.stats || {};

        if (statsPill) {
            statsPill.textContent = `${nodes.length} Nodes • ${edges.length} Edges`;
        }

        // Populate Predicate Filter Dropdown
        const predicateFilter = document.getElementById("kg-predicate-filter");
        if (predicateFilter) {
            predicateFilter.innerHTML = '<option value="ALL">All Relationships</option>';
            if (stats.predicates) {
                stats.predicates.forEach(pred => {
                    const opt = document.createElement("option");
                    opt.value = pred;
                    opt.textContent = pred;
                    predicateFilter.appendChild(opt);
                });
            }
            predicateFilter.value = "ALL";
        }

        if (nodes.length === 0) {
            if (emptyState) emptyState.classList.remove("hidden");
            if (kgNetwork) {
                kgNetwork.destroy();
                kgNetwork = null;
            }
            return;
        }

        renderVisNetwork(container, nodes, edges);

    } catch (err) {
        console.error("Error loading knowledge graph:", err);
        showToast("Failed to fetch knowledge graph data", "error");
        if (emptyState) emptyState.classList.remove("hidden");
    } finally {
        if (spinner) spinner.classList.add("hidden");
    }
}

function renderVisNetwork(container, rawNodes, rawEdges) {
    if (typeof vis === 'undefined') {
        console.error("vis-network library is not loaded.");
        return;
    }

    const isDarkMode = document.documentElement.classList.contains('dark');
    const labelColor = isDarkMode ? '#e2e8f0' : '#1e293b';
    const edgeColor = isDarkMode ? '#64748b' : '#94a3b8';
    const edgeHighlight = '#8b5cf6';
    const edgeLabelBg = isDarkMode ? '#0f172a' : '#ffffff';

    // Format nodes for Vis.js
    const formattedNodes = rawNodes.map(n => {
        let bgColor = n.color || '#6366f1';
        let borderColor = '#818cf8';
        if (n.group === 'core') {
            bgColor = '#6366f1';
            borderColor = '#a5b4fc';
        } else if (n.group === 'source') {
            bgColor = '#3b82f6';
            borderColor = '#93c5fd';
        } else if (n.group === 'leaf') {
            bgColor = '#10b981';
            borderColor = '#6ee7b7';
        } else {
            bgColor = '#8b5cf6';
            borderColor = '#c4b5fd';
        }

        return {
            id: n.id,
            label: n.label,
            title: `${n.label} (Degree: ${n.degree})`,
            value: n.size || 20,
            color: {
                background: bgColor,
                border: borderColor,
                highlight: {
                    background: '#a855f7',
                    border: '#d8b4fe'
                },
                hover: {
                    background: '#7c3aed',
                    border: '#c4b5fd'
                }
            },
            font: {
                color: labelColor,
                size: 13,
                face: 'Plus Jakarta Sans',
                strokeWidth: 2,
                strokeColor: isDarkMode ? '#0f172a' : '#ffffff'
            },
            shadow: {
                enabled: true,
                color: 'rgba(0, 0, 0, 0.25)',
                size: 8,
                x: 0,
                y: 3
            },
            raw: n
        };
    });

    // Format edges for Vis.js
    const formattedEdges = rawEdges.map(e => ({
        id: e.id,
        from: e.from,
        to: e.to,
        label: e.label,
        title: `${e.from} → ${e.label} → ${e.to}`,
        arrows: {
            to: {
                enabled: true,
                scaleFactor: 0.7
            }
        },
        color: {
            color: edgeColor,
            highlight: edgeHighlight,
            hover: '#a855f7',
            opacity: 0.75
        },
        font: {
            color: isDarkMode ? '#94a3b8' : '#64748b',
            size: 10,
            face: 'Plus Jakarta Sans',
            background: edgeLabelBg,
            strokeWidth: 0
        },
        smooth: {
            type: 'continuous',
            roundness: 0.25
        },
        raw: e
    }));

    kgVisNodes = new vis.DataSet(formattedNodes);
    kgVisEdges = new vis.DataSet(formattedEdges);

    const visData = {
        nodes: kgVisNodes,
        edges: kgVisEdges
    };

    const options = {
        nodes: {
            shape: 'dot',
            scaling: {
                min: 16,
                max: 36
            }
        },
        edges: {
            width: 1.5,
            selectionWidth: 2.5,
            hoverWidth: 2.5
        },
        physics: {
            enabled: kgPhysicsEnabled,
            solver: 'forceAtlas2Based',
            forceAtlas2Based: {
                gravitationalConstant: -40,
                centralGravity: 0.015,
                springLength: 95,
                springConstant: 0.08,
                damping: 0.45,
                avoidOverlap: 0.5
            },
            stabilization: {
                enabled: true,
                iterations: 150,
                updateInterval: 25
            }
        },
        interaction: {
            hover: true,
            tooltipDelay: 150,
            navigationButtons: false,
            keyboard: false,
            zoomView: true,
            dragView: true
        }
    };

    if (kgNetwork) {
        kgNetwork.destroy();
    }

    // Re-enable physics for fresh graph layouts so nodes stabilize cleanly instead of stacking
    kgPhysicsEnabled = true;
    options.physics.enabled = true;
    if (typeof updatePhysicsButtonUI === 'function') {
        updatePhysicsButtonUI();
    }

    kgNetwork = new vis.Network(container, visData, options);

    // After stabilization, automatically pause physics to keep layout stable
    kgNetwork.once('stabilizationIterationsDone', () => {
        if (kgNetwork && kgPhysicsEnabled) {
            kgNetwork.setOptions({ physics: { enabled: false } });
            kgPhysicsEnabled = false;
            updatePhysicsButtonUI();
        }
    });

    // Handle node click event -> Open Inspector Drawer
    kgNetwork.on('selectNode', (params) => {
        if (params.nodes && params.nodes.length > 0) {
            const nodeId = params.nodes[0];
            const nodeData = kgVisNodes.get(nodeId);
            if (nodeData) {
                openKgNodeInspector(nodeData.raw);
            }
        }
    });

    // Handle edge click event -> Show edge details
    kgNetwork.on('selectEdge', (params) => {
        if ((!params.nodes || params.nodes.length === 0) && params.edges && params.edges.length > 0) {
            const edgeId = params.edges[0];
            const edgeData = kgVisEdges.get(edgeId);
            if (edgeData) {
                openKgEdgeInspector(edgeData.raw);
            }
        }
    });

    // Handle background click -> Close Inspector Drawer
    kgNetwork.on('deselectNode', () => {
        closeKgInspector();
    });

    kgNetwork.on('deselectEdge', () => {
        closeKgInspector();
    });
}

function openKgNodeInspector(node) {
    const drawer = document.getElementById("kg-inspector-drawer");
    const content = document.getElementById("kg-inspector-content");
    if (!drawer || !content || !node) return;

    kgSelectedNode = node;

    // Find all connected edges
    const incoming = (kgData.edges || []).filter(e => e.to === node.id);
    const outgoing = (kgData.edges || []).filter(e => e.from === node.id);

    let sourcesHtml = '';
    if (node.sources && node.sources.length > 0) {
        sourcesHtml = `
            <div>
                <label class="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">Source Documents</label>
                <div class="flex flex-wrap gap-1.5">
                    ${node.sources.map(s => `
                        <span class="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-white/5 font-mono text-[10px]">
                            <span class="material-symbols-rounded text-xs text-brand-500">description</span>
                            ${escapeHtml(s)}
                        </span>
                    `).join('')}
                </div>
            </div>
        `;
    }

    content.innerHTML = `
        <div>
            <div class="flex items-center justify-between mb-1">
                <span class="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-brand-500/10 text-brand-600 dark:text-brand-400 border border-brand-500/20">${escapeHtml(node.group)}</span>
                <span class="text-[11px] font-mono text-slate-500">Degree: ${escapeHtml(node.degree)}</span>
            </div>
            <h3 class="text-base font-bold text-slate-900 dark:text-slate-100 font-display break-words">${escapeHtml(node.label)}</h3>
        </div>

        <div class="grid grid-cols-2 gap-2 text-center">
            <div class="p-2.5 rounded-xl bg-slate-100 dark:bg-slate-800/80 border border-slate-200/60 dark:border-white/5">
                <span class="text-[10px] font-semibold text-slate-500 dark:text-slate-400 block uppercase">Incoming</span>
                <span class="text-sm font-bold text-slate-800 dark:text-slate-200 font-mono">${escapeHtml(node.in_degree)}</span>
            </div>
            <div class="p-2.5 rounded-xl bg-slate-100 dark:bg-slate-800/80 border border-slate-200/60 dark:border-white/5">
                <span class="text-[10px] font-semibold text-slate-500 dark:text-slate-400 block uppercase">Outgoing</span>
                <span class="text-sm font-bold text-slate-800 dark:text-slate-200 font-mono">${escapeHtml(node.out_degree)}</span>
            </div>
        </div>

        ${sourcesHtml}

        <div>
            <label class="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1.5">Outgoing Relationships (${outgoing.length})</label>
            <div class="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                ${outgoing.length > 0 ? outgoing.map(e => `
                    <div class="p-2 rounded-lg bg-slate-50 dark:bg-slate-800/50 border border-slate-200/50 dark:border-white/5 text-[11px]">
                        <span class="font-semibold text-brand-600 dark:text-brand-400">[${escapeHtml(e.predicate)}]</span>
                        <span class="text-slate-700 dark:text-slate-300"> → ${escapeHtml(e.to)}</span>
                    </div>
                `).join('') : '<span class="text-slate-400 italic text-[11px]">No outgoing connections</span>'}
            </div>
        </div>

        <div>
            <label class="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1.5">Incoming Relationships (${incoming.length})</label>
            <div class="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                ${incoming.length > 0 ? incoming.map(e => `
                    <div class="p-2 rounded-lg bg-slate-50 dark:bg-slate-800/50 border border-slate-200/50 dark:border-white/5 text-[11px]">
                        <span class="text-slate-700 dark:text-slate-300">${escapeHtml(e.from)} → </span>
                        <span class="font-semibold text-brand-600 dark:text-brand-400">[${escapeHtml(e.predicate)}]</span>
                    </div>
                `).join('') : '<span class="text-slate-400 italic text-[11px]">No incoming connections</span>'}
            </div>
        </div>
    `;

    drawer.classList.remove("translate-x-full");
}

function openKgEdgeInspector(edge) {
    const drawer = document.getElementById("kg-inspector-drawer");
    const content = document.getElementById("kg-inspector-content");
    if (!drawer || !content || !edge) return;

    kgSelectedNode = { id: edge.from, label: edge.from };

    content.innerHTML = `
        <div>
            <span class="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-purple-500/10 text-purple-600 dark:text-purple-400 border border-purple-500/20">Relationship</span>
            <h3 class="text-sm font-bold text-slate-900 dark:text-slate-100 font-display mt-2 break-words">
                ${escapeHtml(edge.from)}
                <span class="text-brand-500 block font-normal text-xs my-1">-- [ ${escapeHtml(edge.predicate)} ] --></span>
                ${escapeHtml(edge.to)}
            </h3>
        </div>

        ${edge.source_doc ? `
            <div>
                <label class="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">Source Document</label>
                <span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-white/5 font-mono text-[11px]">
                    <span class="material-symbols-rounded text-xs text-brand-500">description</span>
                    ${escapeHtml(edge.source_doc)}
                </span>
            </div>
        ` : ''}

        ${edge.snippet ? `
            <div>
                <label class="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">Document Chunk Excerpt</label>
                <div class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-white/5 text-[11px] text-slate-600 dark:text-slate-300 font-mono leading-relaxed whitespace-pre-wrap">
                    ${escapeHtml(edge.snippet)}
                </div>
            </div>
        ` : ''}
    `;

    drawer.classList.remove("translate-x-full");
}

function closeKgInspector() {
    const drawer = document.getElementById("kg-inspector-drawer");
    if (drawer) drawer.classList.add("translate-x-full");
    kgSelectedNode = null;
}

function applyKnowledgeGraphTheme() {
    if (!kgNetwork || !kgVisNodes || !kgVisEdges) return;
    const isDarkMode = document.documentElement.classList.contains('dark');
    const labelColor = isDarkMode ? '#e2e8f0' : '#1e293b';
    const strokeColor = isDarkMode ? '#0f172a' : '#ffffff';
    const edgeColor = isDarkMode ? '#64748b' : '#94a3b8';
    const edgeFontColor = isDarkMode ? '#94a3b8' : '#64748b';
    const edgeLabelBg = isDarkMode ? '#0f172a' : '#ffffff';

    kgVisNodes.forEach(node => {
        kgVisNodes.update({
            id: node.id,
            font: {
                ...(node.font || {}),
                color: labelColor,
                strokeColor: strokeColor
            }
        });
    });

    kgVisEdges.forEach(edge => {
        kgVisEdges.update({
            id: edge.id,
            color: {
                ...(edge.color || {}),
                color: edgeColor
            },
            font: {
                ...(edge.font || {}),
                color: edgeFontColor,
                background: edgeLabelBg
            }
        });
    });
}

function filterGraphBySearch(query) {
    if (!kgNetwork || !kgVisNodes) return;
    const q = (query || "").trim().toLowerCase();
    if (!q) {
        kgNetwork.unselectAll();
        resetGraphCamera();
        return;
    }

    const allNodes = kgVisNodes.get();
    const matches = allNodes.filter(n => n.label.toLowerCase().includes(q));
    if (matches.length > 0) {
        const matchIds = matches.map(m => m.id);
        kgNetwork.selectNodes(matchIds);
        if (matches.length === 1) {
            kgNetwork.focus(matches[0].id, {
                scale: 1.3,
                animation: { duration: 400, easingFunction: 'easeInOutQuad' }
            });
            openKgNodeInspector(matches[0].raw);
        } else {
            kgNetwork.fit({
                nodes: matchIds,
                animation: { duration: 400, easingFunction: 'easeInOutQuad' }
            });
            openKgNodeInspector(matches[0].raw);
        }
    }
}

function filterGraphByPredicate(predicate) {
    if (!kgVisEdges || !kgData) return;

    if (predicate === 'ALL') {
        kgVisEdges.forEach(e => {
            kgVisEdges.update({ id: e.id, hidden: false });
        });
    } else {
        kgVisEdges.forEach(e => {
            const isMatch = (e.raw && e.raw.predicate === predicate);
            kgVisEdges.update({ id: e.id, hidden: !isMatch });
        });
    }
}

function toggleGraphPhysics() {
    if (!kgNetwork) return;
    kgPhysicsEnabled = !kgPhysicsEnabled;
    kgNetwork.setOptions({ physics: { enabled: kgPhysicsEnabled } });
    updatePhysicsButtonUI();
}

function updatePhysicsButtonUI() {
    const icon = document.getElementById("kg-physics-icon");
    const btn = document.getElementById("kg-physics-btn");
    if (!icon || !btn) return;

    if (kgPhysicsEnabled) {
        icon.textContent = "pause";
        btn.title = "Pause Layout Physics (Stabilize)";
    } else {
        icon.textContent = "play_arrow";
        btn.title = "Resume Layout Physics";
    }
}

function resetGraphCamera() {
    if (!kgNetwork) return;
    kgNetwork.fit({
        animation: {
            duration: 400,
            easingFunction: 'easeInOutQuad'
        }
    });
}

function askAgentAboutKgEntity() {
    if (!kgSelectedNode) return;
    const entityName = kgSelectedNode.label || kgSelectedNode.id;
    closeKnowledgeGraphModal();

    const input = document.getElementById("user-input");
    if (input) {
        input.value = `Tell me about "${entityName}" and explain its relationships and role based on the ingested documents.`;
        input.focus();
    }
}

// Global escape key listener to close open modals
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        const mediaModal = document.getElementById("media-modal");
        if (mediaModal && !mediaModal.classList.contains("hidden")) {
            closeMediaModal();
        }
        const imageModal = document.getElementById("image-modal");
        if (imageModal && !imageModal.classList.contains("hidden")) {
            closeImageModal();
        }
        const modal = document.getElementById("kg-modal");
        if (modal && !modal.classList.contains("hidden")) {
            closeKnowledgeGraphModal();
        }
    }
});


