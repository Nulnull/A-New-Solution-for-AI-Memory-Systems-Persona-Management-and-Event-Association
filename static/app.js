/**
 * AI Chat App — Frontend Application Logic
 * Style: Cassette Futurism
 * v1.3: Multi-Session Management + Chat History Persistence + Custom Avatars
 */

// ─── State ─────────────────────────────────────────────────────────
const state = {
  ws: null,
  connected: false,
  initialized: false,
  status: 'Connecting...',
  timerRemaining: 0,
  timerTotal: 30,
  timerPaused: false,
  currentTopicId: null,
  topicCount: 0,
  messages: [],       
  quotedSegment: null, 
  debugOpen: false,
  debugTab: 'reply_model',
  debugRaw: {},
  aiSegments: {},
  // Image upload state
  pendingImage: null,
  // Sticker mapping
  stickerMap: {},
  // ★ Session state
  currentSessionId: null,
  sessions: [],
  sidebarOpen: true,
  // ★ Inline rename state
  renamingSessionId: null,
  // ★ Avatar state (读取本地缓存)
  avatarMap: JSON.parse(localStorage.getItem('session_avatars') || '{}'),
  // ★ Persona state
  isPersonaReady: true,  // starts true, locked during init
  // ★ Group Chat state
  isGroupSession: false,
  groupConfig: null,
  activeAgentTab: 'main',  // for right panel agent tab switching
};

// ─── API Helpers ───────────────────────────────────────────────────
async function api(path, method = 'GET', body = null) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch('/api' + path, opts);
  return res.json();
}

// ─── Load available stickers ───────────────────────────────────────
async function loadStickers() {
  try {
    const data = await api('/stickers');
    state.stickerMap = data.stickers || {};
  } catch (e) {
    console.warn('Failed to load stickers:', e);
    state.stickerMap = {};
  }
}

// ─── WebSocket ─────────────────────────────────────────────────────
function connectWS() {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  state.ws = new WebSocket(`${protocol}://${location.host}/ws`);

  state.ws.onopen = () => {
    state.connected = true;
    updateStatus('ONLINE', 'green');
  };

  state.ws.onclose = () => {
    state.connected = false;
    updateStatus('OFFLINE', 'red');
    setTimeout(connectWS, 3000);
  };

  state.ws.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      handleWSEvent(msg);
    } catch (e) {
      console.error('WS parse error:', e);
    }
  };
}

function wsSend(data) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(data));
  }
}

// ─── Event Handling ────────────────────────────────────────────────
function handleWSEvent(msg) {
  const { event, ...data } = msg;

  switch (event) {
    case 'initialized':
      state.initialized = true;
      if (data.session_id) state.currentSessionId = data.session_id;
      updateStatus('SYS_READY', 'green');
      break;

    case 'status':
      let style = data.style;
      if (!style && data.text === 'Thinking...') style = 'yellow';
      updateStatus(data.text || '', style);
      break;

    case 'timer':
      state.timerRemaining = data.remaining;
      state.timerTotal = data.total;
      state.timerPaused = !!data.paused;
      updateTimer();
      break;

    case 'new_topic':
      state.topicCount++;
      state.currentTopicId = data.topic_id;
      const empty = document.querySelector('#chatMessages .empty-state');
      if (empty) empty.remove();
      break;

    case 'user_message':
      renderUserMessage(data.message);
      break;

    case 'ai_segment':
      renderAISegment(data.topic_id, data.segment);
      break;

    case 'memory_updated':
      refreshMemoryPanels(data);
      break;
      
    case 'debug_model':
      state.debugRaw[data.model] = data.raw;
      updateDebugDot(data.model);
      if (state.debugOpen && state.debugTab === data.model) {
        renderDebugContent();
      }
      break;

    // ★ Persona system: unlock input when persona is ready
    case 'persona_ready':
      unlockPersonaInput();
      break;

    // ★ NEW: Knowledge Graph update notification
    case 'graph_updated':
      updateGraphStats(data);
      // Auto-refresh if graph tab is active
      if (document.getElementById('tab-graph')?.classList.contains('active')) {
        loadGraphDefault();
      }
      break;

    // ★ GROUP CHAT events
    case 'group_ai_segment':
      renderGroupAISegment(data);
      break;

    case 'group_route':
      console.log('Group route result:', data.result);
      break;

    case 'debate_interrupted':
      flashStatus(`DEBATE INTERRUPTED (round ${data.round})`, 'yellow', 2000);
      break;

    case 'debate_complete':
      flashStatus(`DEBATE COMPLETE (${data.total_turns} turns)`, 'green', 2000);
      break;
      // ★ STREAMING events
    case 'ai_stream_start':
      renderStreamStart(data.topic_id, data.segment_id);
      break;

    case 'ai_stream_delta':
      renderStreamDelta(data.segment_id, data.delta);
      break;

    case 'ai_stream_end':
      renderStreamEnd(data.topic_id, data.segment_id, data.segment);
      break;

    // ★ DREAMING events
    case 'dreaming_start':
      flashStatus('💤 DREAMING — consolidating memories...', 'yellow', 0);
      console.log('Dream cycle started for session:', data.session_id);
      break;

    case 'dreaming_done':
      flashStatus(
        `💤 Dream done: ${data.merges||0} merges, ${data.contradictions||0} contradictions, ${data.inferences||0} inferences`,
        'green', 5000
      );
      console.log('Dream cycle complete:', data);
      loadDreamingStatus();
      break;

    case 'dreaming_contradiction':
      console.warn('Dream contradiction:', data.id_a, 'vs', data.id_b, '-', data.description);
      break;
  }
}

// ─── UI Updates ────────────────────────────────────────────────────

function updateStatus(text, style) {
  state.status = text;
  const textEl = document.getElementById('statusText');
  const led = document.getElementById('statusLed');
  
  if (textEl) textEl.textContent = text.toUpperCase();

  if (led) {
    led.className = 'led-indicator';
    if (style === 'green' || text === 'Ready' || text === 'ONLINE') {
      led.classList.add('led-on');
      led.style.background = 'var(--green)';
      led.style.boxShadow = '0 0 8px var(--green)';
    } else if (style === 'yellow') {
      led.classList.add('led-on');
      led.style.background = 'var(--amber)';
      led.style.boxShadow = '0 0 8px var(--amber)';
    } else if (style === 'red') {
      led.classList.add('led-on');
      led.style.background = 'var(--red)';
      led.style.boxShadow = '0 0 8px var(--red)';
    }
  }
}

function flashStatus(text, style, durationMs) {
  updateStatus(text, style || null);
  if (durationMs) {
    setTimeout(() => updateStatus('SYS_READY', 'green'), durationMs);
  }
}

function updateTimer() {
  const fill = document.getElementById('timerFill');
  if (!fill) return;
  const pct = state.timerTotal > 0
    ? ((state.timerTotal - state.timerRemaining) / state.timerTotal) * 100
    : 0;
  fill.style.width = pct + '%';

  if (state.timerPaused) {
    fill.style.opacity = '0.3';
    fill.style.backgroundImage = 'repeating-linear-gradient(45deg, #000, #000 10px, var(--amber) 10px, var(--amber) 20px)';
  } else {
    fill.style.opacity = '0.7';
    fill.style.backgroundImage = 'none';
  }

  const label = document.getElementById('timerLabel');
  if (label) {
    if (state.timerRemaining > 0) {
      const pauseTag = state.timerPaused ? ' [PAUSED]' : '';
      label.textContent = `T-${Math.ceil(state.timerRemaining).toString().padStart(2, '0')}${pauseTag}`;
    } else {
      label.textContent = 'T-00';
    }
  }
}

// ─── Sticker Processing ───────────────────────────────────────────

function processStickerTags(text) {
  const stickerPattern = /\[([^\]]+)\]/g;
  const stickers = [];
  let match;

  while ((match = stickerPattern.exec(text)) !== null) {
    const name = match[1];
    if (name in state.stickerMap) {
      stickers.push(name);
    }
  }

  let cleanedText = text;
  for (const name of stickers) {
    cleanedText = cleanedText.replace(`[${name}]`, '');
  }
  cleanedText = cleanedText.trim();

  return { html: cleanedText, stickers };
}

// ─── Chat Rendering ────────────────────────────────────────────────

function renderUserMessage(msg) {
  const container = document.getElementById('chatMessages');

  // Hidden message (image description)
  if (msg.is_hidden) {
    if (msg.image_url) {
      const el = document.createElement('div');
      el.className = 'message user hidden-image';
      el.innerHTML = `
        <div class="message-label">OP_USER <span style="color:var(--accent)">[IMG]</span></div>
        <img class="message-image-thumb" src="${escHtml(msg.image_url)}" 
             alt="uploaded image" onclick="window.open('${escHtml(msg.image_url)}','_blank')">
      `;
      const empty = container.querySelector('.empty-state');
      if (empty) empty.remove();
      container.appendChild(el);
      scrollToBottom();
    }
    return;
  }

  const el = document.createElement('div');
  el.className = 'message user';
  el.id = `msg-${msg.id}`;
  el.dataset.index = msg.index;

  let quoteHtml = '';
  if (msg.quoted_ai_text) {
    quoteHtml = `<div class="quote-bar"><span class="quote-label">>> REF:</span> ${escHtml(msg.quoted_ai_text.substring(0, 50))}...</div>`;
  }

  let imageHtml = '';
  if (msg.image_url) {
    imageHtml = `<img class="message-image-thumb" src="${escHtml(msg.image_url)}" 
                      alt="attached" onclick="window.open('${escHtml(msg.image_url)}','_blank')">`;
  }

  el.innerHTML = `
    <div class="message-label">OP_USER <span class="msg-index">[${msg.index}]</span></div>
    ${quoteHtml}
    ${imageHtml}
    <div class="bubble">
      ${escHtml(msg.text)}
    </div>
  `;
  
  const empty = container.querySelector('.empty-state');
  if (empty) empty.remove();

  container.appendChild(el);
  scrollToBottom();
}

// ─── Streaming AI Rendering ─────────────────────────────────────────

function renderStreamStart(topicId, segmentId) {
  const container = document.getElementById('chatMessages');
  const empty = container.querySelector('.empty-state');
  if (empty) empty.remove();

  const el = document.createElement('div');
  el.className = 'message ai streaming';
  el.id = `seg-${segmentId}`;

  // Apply custom avatar
  const avatarFile = state.avatarMap[state.currentSessionId];
  if (avatarFile) {
    el.style.setProperty('--ai-avatar', `url('./avatars/${avatarFile}')`);
  }

  el.innerHTML = `
    <div class="message-label">CORE_AI <span class="streaming-indicator">● STREAMING</span></div>
    <div class="bubble stream-bubble"></div>
  `;
  container.appendChild(el);
  scrollToBottom();
}

function renderStreamDelta(segmentId, delta) {
  const el = document.getElementById(`seg-${segmentId}`);
  if (!el) return;
  const bubble = el.querySelector('.stream-bubble');
  if (!bubble) return;

  // Append text (escape HTML for safety)
  const span = document.createElement('span');
  span.textContent = delta;
  bubble.appendChild(span);
  scrollToBottom();
}

function renderStreamEnd(topicId, segmentId, segment) {
  const el = document.getElementById(`seg-${segmentId}`);
  if (!el) return;

  // Store in aiSegments for quote functionality
  if (segment && segment.id) {
    state.aiSegments[segment.id] = { id: segment.id, text: segment.text || '' };
  }

  // Remove streaming class and indicator
  el.classList.remove('streaming');

  // Rebuild with final structured content (quotes, stickers, actions)
  const { html: cleanedText, stickers } = processStickerTags(segment.text || '');

  let quotesHtml = '';
  if (segment.quotes && segment.quotes.length > 0) {
    for (const q of segment.quotes) {
      const label = q.user_msg_index ? `REF[${q.user_msg_index}]` : 'REF[SYS]';
      const text = q.original_text || '';
      quotesHtml += `
        <div class="quote-bar" onclick="scrollToMessage(${q.user_msg_index})">
          <span class="quote-label">${label}:</span> ${escHtml(text.substring(0, 60))}
        </div>`;
    }
  }

  let stickerHtml = '';
  if (stickers.length > 0) {
    stickerHtml = '<div class="sticker-container">';
    for (const name of stickers) {
      const filename = state.stickerMap[name] || (name + '.jpg');
      stickerHtml += `<img src="/static/stickers/${encodeURIComponent(filename)}" class="sticker-img" alt="${escHtml(name)}" title="${escHtml(name)}">`;
    }
    stickerHtml += '</div>';
  }

  // Apply custom avatar
  const avatarFile = state.avatarMap[state.currentSessionId];
  if (avatarFile) {
    el.style.setProperty('--ai-avatar', `url('./avatars/${avatarFile}')`);
  }

  el.innerHTML = `
    <div class="message-label">CORE_AI</div>
    ${quotesHtml}
    <div class="bubble">${escHtml(cleanedText)}</div>
    ${stickerHtml}
    <div class="message-actions">
      <button class="msg-action-btn btn-quote-ai" data-seg-id="${segment.id}">[QUOTE]</button>
      <button class="msg-action-btn btn-save-style" data-seg-id="${segment.id}">[SAVE]</button>
    </div>
  `;

  const quoteBtn = el.querySelector('.btn-quote-ai');
  const styleBtn = el.querySelector('.btn-save-style');
  if (quoteBtn) quoteBtn.addEventListener('click', () => quoteAISegment(segment.id));
  if (styleBtn) styleBtn.addEventListener('click', () => saveAsStyle(segment.id));

  scrollToBottom();
}

function renderAISegment(topicId, segment) {
  state.aiSegments[segment.id] = { id: segment.id, text: segment.text };

  const container = document.getElementById('chatMessages');
  const el = document.createElement('div');

  el.className = 'message ai';
  el.id = `seg-${segment.id}`;
  
  // ★ 修改：应用当前会话的自定义头像
  const avatarFile = state.avatarMap[state.currentSessionId];
  if (avatarFile) {
    el.style.setProperty('--ai-avatar', `url('./avatars/${avatarFile}')`);
  }
  // ★ 结束

  let quotesHtml = '';
  if (segment.quotes && segment.quotes.length > 0) {
    for (const q of segment.quotes) {
      const label = q.user_msg_index ? `REF[${q.user_msg_index}]` : 'REF[SYS]';
      const text = q.original_text || '';
      quotesHtml += `
        <div class="quote-bar" onclick="scrollToMessage(${q.user_msg_index})">
          <span class="quote-label">${label}:</span> ${escHtml(text.substring(0, 60))}
        </div>`;
    }
  }

  const { html: cleanedText, stickers } = processStickerTags(segment.text);

  let stickerHtml = '';
  if (stickers.length > 0) {
    stickerHtml = '<div class="sticker-container">';
    for (const name of stickers) {
      const filename = state.stickerMap[name] || (name + '.jpg');
      stickerHtml += `<img src="/static/stickers/${encodeURIComponent(filename)}" class="sticker-img" alt="${escHtml(name)}" title="${escHtml(name)}">`;
    }
    stickerHtml += '</div>';
  }

  const bubbleContent = escHtml(cleanedText);

  el.innerHTML = `
    <div class="message-label">CORE_AI</div>
    ${quotesHtml}
    <div class="bubble">${bubbleContent}</div>
    ${stickerHtml}
    <div class="message-actions">
      <button class="msg-action-btn btn-quote-ai" data-seg-id="${segment.id}">[QUOTE]</button>
      <button class="msg-action-btn btn-save-style" data-seg-id="${segment.id}">[SAVE]</button>
    </div>
  `;

  const quoteBtn = el.querySelector('.btn-quote-ai');
  const styleBtn = el.querySelector('.btn-save-style');

  quoteBtn.addEventListener('click', () => quoteAISegment(segment.id));
  styleBtn.addEventListener('click', () => saveAsStyle(segment.id));

  container.appendChild(el);
  scrollToBottom();
}

function scrollToBottom() {
  const container = document.getElementById('chatMessages');
  container.scrollTop = container.scrollHeight;
}

function scrollToMessage(index) {
  const msgs = document.querySelectorAll('.message.user');
  for (const m of msgs) {
    if (parseInt(m.dataset.index) === index) {
      m.scrollIntoView({ behavior: 'smooth', block: 'center' });
      const bubble = m.querySelector('.bubble');
      if (bubble) {
        bubble.style.borderColor = '#fff';
        setTimeout(() => bubble.style.borderColor = '', 1000);
      }
      break;
    }
  }
}

// ─── History Replay (load persisted chat messages) ────────────────

function renderHistoryMessage(chatMsg) {
  /**
   * Render a ChatMessage from the DB history into the chat UI.
   * chatMsg: { id, session_id, role, agent_id, content, message_type, meta_data, timestamp }
   */
  // ★ Group chat: check if this is an agent message
  if (chatMsg.agent_id && chatMsg.agent_id !== 'main' && chatMsg.role === 'ai') {
    renderHistoryGroupMessage(chatMsg);
    return;
  }

  const container = document.getElementById('chatMessages');
  let meta = {};
  try { meta = JSON.parse(chatMsg.meta_data || '{}'); } catch (e) {}

  if (chatMsg.role === 'user') {
    const isHidden = chatMsg.message_type === 'image';

    if (isHidden && meta.image_url) {
      // Image thumbnail
      const el = document.createElement('div');
      el.className = 'message user hidden-image';
      el.innerHTML = `
        <div class="message-label">OP_USER <span style="color:var(--accent)">[IMG]</span></div>
        <img class="message-image-thumb" src="${escHtml(meta.image_url)}" 
             alt="uploaded image" onclick="window.open('${escHtml(meta.image_url)}','_blank')">
      `;
      container.appendChild(el);
    } else if (!isHidden) {
      const el = document.createElement('div');
      el.className = 'message user';
      el.id = `msg-${chatMsg.id}`;
      
      let quoteHtml = '';
      if (meta.quoted_ai_text) {
        quoteHtml = `<div class="quote-bar"><span class="quote-label">>> REF:</span> ${escHtml(meta.quoted_ai_text.substring(0, 50))}...</div>`;
      }

      let imageHtml = '';
      if (meta.image_url) {
        imageHtml = `<img class="message-image-thumb" src="${escHtml(meta.image_url)}" 
                          alt="attached" onclick="window.open('${escHtml(meta.image_url)}','_blank')">`;
      }

      el.innerHTML = `
        <div class="message-label">OP_USER</div>
        ${quoteHtml}
        ${imageHtml}
        <div class="bubble">${escHtml(chatMsg.content)}</div>
      `;
      container.appendChild(el);
    }
  } else if (chatMsg.role === 'ai') {
    // Store in aiSegments for quote functionality
    state.aiSegments[chatMsg.id] = { id: chatMsg.id, text: chatMsg.content };

    const el = document.createElement('div');
    el.className = 'message ai';
    el.id = `seg-${chatMsg.id}`;

    // ★ 修改：应用当前会话的自定义头像（历史记录）
    // 优先使用消息自带的session_id，否则使用当前session_id
    const sid = chatMsg.session_id || state.currentSessionId;
    const avatarFile = state.avatarMap[sid];
    if (avatarFile) {
      el.style.setProperty('--ai-avatar', `url('./avatars/${avatarFile}')`);
    }
    // ★ 结束

    let quotesHtml = '';
    if (meta.quotes && meta.quotes.length > 0) {
      for (const q of meta.quotes) {
        const label = q.user_msg_index ? `REF[${q.user_msg_index}]` : 'REF[SYS]';
        const text = q.original_text || '';
        quotesHtml += `
          <div class="quote-bar">
            <span class="quote-label">${label}:</span> ${escHtml(text.substring(0, 60))}
          </div>`;
      }
    }

    const { html: cleanedText, stickers } = processStickerTags(chatMsg.content);

    let stickerHtml = '';
    if (stickers.length > 0) {
      stickerHtml = '<div class="sticker-container">';
      for (const name of stickers) {
        const filename = state.stickerMap[name] || (name + '.jpg');
        stickerHtml += `<img src="/static/stickers/${encodeURIComponent(filename)}" class="sticker-img" alt="${escHtml(name)}" title="${escHtml(name)}">`;
      }
      stickerHtml += '</div>';
    }

    el.innerHTML = `
      <div class="message-label">CORE_AI</div>
      ${quotesHtml}
      <div class="bubble">${escHtml(cleanedText)}</div>
      ${stickerHtml}
      <div class="message-actions">
        <button class="msg-action-btn btn-quote-ai" data-seg-id="${chatMsg.id}">[QUOTE]</button>
        <button class="msg-action-btn btn-save-style" data-seg-id="${chatMsg.id}">[SAVE]</button>
      </div>
    `;

    const quoteBtn = el.querySelector('.btn-quote-ai');
    const styleBtn = el.querySelector('.btn-save-style');
    quoteBtn.addEventListener('click', () => quoteAISegment(chatMsg.id));
    styleBtn.addEventListener('click', () => saveAsStyle(chatMsg.id));

    container.appendChild(el);
  }
}

async function loadSessionHistory(sessionId) {
  try {
    const data = await api(`/sessions/${sessionId}/history`);
    const container = document.getElementById('chatMessages');
    
    // Clear current chat
    container.innerHTML = '';
    state.aiSegments = {};
    state.topicCount = 0;
    state.currentTopicId = null;

    // ★ Update group chat UI based on session type
    if (data.session) {
      updateGroupChatUI(data.session);
      document.getElementById('sessionTitle').textContent = data.session.title;
    }

    if (data.messages && data.messages.length > 0) {
      for (const msg of data.messages) {
        renderHistoryMessage(msg);
      }
      scrollToBottom();
    } else {
      const groupHint = state.isGroupSession
        ? '<br><span style="font-size:11px;color:var(--accent)">👥 Group Chat mode — agents will discuss your messages!</span>'
        : '';
      container.innerHTML = `
        <div class="empty-state">
          <span class="icon">🎶</span>
          Start typing below. Press Enter to send each line.<br>
          AI will wait for you to finish before replying.
          ${groupHint}
        </div>`;
    }
  } catch (e) {
    console.error('Failed to load session history:', e);
  }
}


// ─── Session Management (Sidebar) ─────────────────────────────────

function toggleSidebar() {
  state.sidebarOpen = !state.sidebarOpen;
  const sidebar = document.getElementById('sessionSidebar');
  const handle = document.getElementById('sidebarHandle');
  
  if (state.sidebarOpen) {
    sidebar.classList.add('open');
    handle.classList.remove('visible');
  } else {
    sidebar.classList.remove('open');
    handle.classList.add('visible');
  }
}

async function loadSessions() {
  try {
    const data = await api('/sessions');
    state.sessions = data.sessions || [];
    state.currentSessionId = data.current_session_id || null;
    renderSessionList();
  } catch (e) {
    console.error('Failed to load sessions:', e);
  }
}

function renderSessionList() {
  const container = document.getElementById('sessionList');
  if (!container) return;

  if (!state.sessions || state.sessions.length === 0) {
    container.innerHTML = '<div class="session-empty">No chats yet</div>';
    return;
  }

  container.innerHTML = state.sessions.map(s => {
    const isActive = s.id === state.currentSessionId;
    const d = new Date(s.last_active_at);
    const timeStr = `${(d.getMonth()+1).toString().padStart(2,'0')}/${d.getDate().toString().padStart(2,'0')} ${d.getHours().toString().padStart(2,'0')}:${d.getMinutes().toString().padStart(2,'0')}`;
    
    // ★ 获取头像 (默认用 ai.png)
    const avatarFile = state.avatarMap[s.id] || 'aiori.png'; 
    // ★ 关键修改：路径改为 /static/avatars/
    const avatarPath = `/static/avatars/${avatarFile}`;
    const groupTag = s.is_group ? '<span class="group-tag">👥</span>' : '';

    return `
      <div class="session-item ${isActive ? 'active' : ''}" data-id="${s.id}" onclick="onSessionItemClick(event, '${s.id}')">
        
        <div class="session-avatar-icon" style="background-image: url('${avatarPath}')"></div>

        <div class="session-info-col">
          <div class="session-item-title" id="session-title-${s.id}">${groupTag}${escHtml(s.title)}</div>
          <div class="session-item-time">${timeStr}</div>
        </div>

        <div class="session-item-actions">
          <button class="session-action-btn" onclick="event.stopPropagation();setSessionAvatar('${s.id}')" title="Set AI Avatar">☺</button>
          <button class="session-action-btn rename-btn" onclick="event.stopPropagation();startInlineRename('${s.id}')" title="Rename">✎</button>
          ${!isActive ? `<button class="session-action-btn delete-btn" onclick="event.stopPropagation();deleteSession('${s.id}')" title="Delete">×</button>` : ''}
        </div>
      </div>
    `;
  }).join('');
}

function onSessionItemClick(event, sessionId) {
  // Don't switch session if we're in rename mode for this item
  if (state.renamingSessionId === sessionId) return;
  switchSession(sessionId);
}

async function createNewSession() {
  try {
    const data = await api('/sessions', 'POST', { title: 'New Chat' });
    if (data.ok && data.session) {
      await switchSession(data.session.id);
    }
  } catch (e) {
    console.error('Failed to create session:', e);
    flashStatus('ERR_CREATE_SESSION', 'red', 2000);
  }
}

async function switchSession(sessionId) {
  if (sessionId === state.currentSessionId) return;

  // Cancel any active rename
  cancelInlineRename();

  flashStatus('SWITCHING...', 'yellow');
  try {
    await api('/sessions/switch', 'POST', { session_id: sessionId });
    state.currentSessionId = sessionId;
    
    // Reload everything for the new session
    await loadSessionHistory(sessionId);
    await loadSessions();
    loadSTM();
    loadLTM();
    loadMTM();
    loadStyleMemories();
    
    // ★ Trigger persona init for the new session
    triggerPersonaInit();
    
    flashStatus('SYS_READY', 'green', 1500);
  } catch (e) {
    console.error('Failed to switch session:', e);
    flashStatus('ERR_SWITCH', 'red', 2000);
  }
}

async function deleteSession(sessionId) {
  if (!confirm('Delete this chat and all its memories?')) return;
  try {
    await api('/sessions/delete', 'POST', { session_id: sessionId });
    await loadSessions();
    flashStatus('SESSION_DELETED', 'green', 1500);
  } catch (e) {
    console.error('Failed to delete session:', e);
    flashStatus('ERR_DELETE', 'red', 2000);
  }
}

// ─── Inline Rename (Sidebar) ──────────────────────────────────────

function startInlineRename(sessionId) {
  // Cancel any existing rename first
  cancelInlineRename();

  state.renamingSessionId = sessionId;

  const titleEl = document.getElementById(`session-title-${sessionId}`);
  if (!titleEl) return;

  const currentTitle = titleEl.textContent || 'New Chat';

  // Replace the title text with an input field
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'session-rename-input';
  input.value = currentTitle;
  input.setAttribute('data-session-id', sessionId);
  input.setAttribute('data-original-title', currentTitle);

  // Handle Enter to commit, Escape to cancel
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      commitInlineRename(sessionId, input.value.trim());
    } else if (e.key === 'Escape') {
      e.preventDefault();
      cancelInlineRename();
    }
  });

  // Handle blur (click away) to commit
  input.addEventListener('blur', () => {
    // Small delay to allow click events to fire first
    setTimeout(() => {
      if (state.renamingSessionId === sessionId) {
        commitInlineRename(sessionId, input.value.trim());
      }
    }, 150);
  });

  titleEl.innerHTML = '';
  titleEl.appendChild(input);
  input.focus();
  input.select();
}

async function commitInlineRename(sessionId, newTitle) {
  if (!newTitle) {
    cancelInlineRename();
    return;
  }

  const input = document.querySelector(`.session-rename-input[data-session-id="${sessionId}"]`);
  const originalTitle = input ? input.getAttribute('data-original-title') : '';

  state.renamingSessionId = null;

  if (newTitle === originalTitle) {
    // No change, just restore
    await loadSessions();
    return;
  }

  try {
    await api('/sessions/rename', 'POST', { session_id: sessionId, title: newTitle });

    // Update header title if it's the current session
    if (sessionId === state.currentSessionId) {
      document.getElementById('sessionTitle').textContent = newTitle;
    }

    await loadSessions();
    flashStatus('RENAMED', 'green', 1000);
  } catch (e) {
    console.error('Failed to rename session:', e);
    flashStatus('ERR_RENAME', 'red', 2000);
    await loadSessions();
  }
}

function cancelInlineRename() {
  if (!state.renamingSessionId) return;
  state.renamingSessionId = null;
  // Re-render the session list to restore original title
  renderSessionList();
}

// ─── Header Title Rename (click on chat title) ─────────────────────

async function renameCurrentSession() {
  const titleEl = document.getElementById('sessionTitle');
  const currentTitle = titleEl.textContent || 'New Chat';
  const newTitle = prompt('Rename this chat:', currentTitle);
  if (!newTitle || newTitle === currentTitle) return;

  try {
    await api('/sessions/rename', 'POST', { session_id: state.currentSessionId, title: newTitle });
    titleEl.textContent = newTitle;
    await loadSessions();
    flashStatus('RENAMED', 'green', 1000);
  } catch (e) {
    console.error('Failed to rename session:', e);
  }
}

// ─── Input Handling ────────────────────────────────────────────────
let _isTyping = false;

function initInput() {
  const input = document.getElementById('chatInput');

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  input.addEventListener('input', () => {
    const hasContent = input.value.length > 0;
    if (hasContent && !_isTyping) {
      _isTyping = true;
      wsSend({ action: 'typing_start' });
    } else if (!hasContent && _isTyping) {
      _isTyping = false;
      wsSend({ action: 'typing_stop' });
    }
  });

  // Paste image support
  input.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;

    for (const item of items) {
      if (item.type.startsWith('image/')) {
        e.preventDefault();
        const file = item.getAsFile();
        if (file) {
          processImageFile(file);
        }
        return;
      }
    }
  });
}

function sendMessage() {
  const input = document.getElementById('chatInput');
  const text = input.value.trim();
  if (!text) return;

  const payload = {
    action: 'send_message',
    text: text,
  };

  if (state.quotedSegment) {
    payload.quoted_ai_segment_id = state.quotedSegment.id;
    payload.quoted_ai_text = state.quotedSegment.text;
  }

  if (state.pendingImage) {
    payload.image_description = state.pendingImage.description;
    payload.image_url = state.pendingImage.image_url;
  }

  wsSend(payload);
  input.value = '';
  _isTyping = false;
  clearQuote();
  clearImage();

  // Update session list (to refresh last_active_at ordering) after a short delay
  setTimeout(loadSessions, 2000);
}

function quoteAISegment(segId) {
  const seg = state.aiSegments[segId];
  if (!seg) return;
  state.quotedSegment = { id: seg.id, text: seg.text };
  const preview = document.getElementById('quotePreview');
  preview.classList.add('active');
  const displayText = seg.text.substring(0, 100) + (seg.text.length > 100 ? '...' : '');
  preview.querySelector('.quote-text').textContent = displayText;
  document.getElementById('chatInput').focus();
}

function clearQuote() {
  state.quotedSegment = null;
  const preview = document.getElementById('quotePreview');
  preview.classList.remove('active');
}

async function saveAsStyle(segId) {
  const seg = state.aiSegments[segId];
  if (!seg) return;
  try {
    await api('/memory/style/add', 'POST', { text: seg.text, weight: 1.0 });
    loadStyleMemories();
    flashStatus('PATTERN_SAVED', 'green', 1500);
  } catch (e) {
    console.error('Failed to save style:', e);
    flashStatus('ERR_SAVE_FAIL', 'red', 2000);
  }
}

// ─── Image Upload Logic ───────────────────────────────────────────

const MAX_IMAGE_SIZE = 2 * 1024 * 1024; // 2MB

function handleImageSelect(inputEl) {
  const file = inputEl.files && inputEl.files[0];
  if (file) {
    processImageFile(file);
  }
  inputEl.value = '';
}

async function processImageFile(file) {
  if (!file.type.startsWith('image/')) {
    flashStatus('ERR: NOT AN IMAGE', 'red', 2000);
    return;
  }

  if (file.size > MAX_IMAGE_SIZE) {
    flashStatus('ERR: IMAGE > 2MB', 'red', 2000);
    return;
  }

  const preview = document.getElementById('imagePreview');
  const fileNameEl = document.getElementById('imageFileName');
  const statusEl = document.getElementById('imageStatus');

  fileNameEl.textContent = file.name || 'clipboard-image.png';
  statusEl.textContent = '识别中...';
  statusEl.className = 'image-preview-status analyzing';
  preview.classList.add('active');

  try {
    const formData = new FormData();
    formData.append('file', file, file.name || 'clipboard-image.png');

    const res = await fetch('/api/upload/image', {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();

    state.pendingImage = {
      image_url: data.image_url,
      description: data.description,
      filename: data.filename,
    };

    statusEl.textContent = '✓ 识别完成';
    statusEl.className = 'image-preview-status ready';

    if (data.description) {
      state.debugRaw['vision_model'] = { description: data.description };
      updateDebugDot('vision_model');
    }

    document.getElementById('chatInput').focus();

  } catch (err) {
    console.error('Image upload failed:', err);
    flashStatus(`IMG_UPLOAD_FAIL: ${err.message}`, 'red', 3000);
    clearImage();
  }
}

function clearImage() {
  state.pendingImage = null;
  const preview = document.getElementById('imagePreview');
  preview.classList.remove('active');
  const statusEl = document.getElementById('imageStatus');
  statusEl.textContent = '';
  statusEl.className = 'image-preview-status';
}

// ─── Memory Panels ─────────────────────────────────────────────────
function initTabs() {
  document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.tab;
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
      tab.classList.add('active');
      document.getElementById(`tab-${target}`).classList.add('active');

      // ★ Load persona when switching to persona tab
      if (target === 'persona') {
        loadPersona();
      }

      // ★ NEW: Load graph when switching to graph tab
      if (target === 'graph') {
        loadGraphDefault();
      }
    });
  });
}

async function loadSTM() {
  const data = await api('/memory/stm');
  renderMemoryList('stmList', data, 'stm');
}

async function loadLTM() {
  const data = await api('/memory/ltm');
  renderMemoryList('ltmList', data, 'ltm');
}

async function loadMTM() {
  const data = await api('/memory/mtm');
  renderMTMList('mtmList', data);
}

async function loadStyleMemories() {
  const data = await api('/memory/style');
  renderStyleList('slmList', data);
}

function refreshMemoryPanels(data) {
  if (data && data.stm) renderMemoryList('stmList', data.stm, 'stm');
  if (data && data.ltm) renderMemoryList('ltmList', data.ltm, 'ltm');
  if (data && data.mtm) renderMTMList('mtmList', data.mtm);
  loadSTM();
  loadLTM();
  loadMTM();
}

function renderMemoryList(containerId, items, type) {
  const container = document.getElementById(containerId);
  if (!container) return;

  if (!items || items.length === 0) {
    container.innerHTML = `<div class="empty-state" style="font-size:10px;padding:10px;">[EMPTY_BUFFER]</div>`;
    return;
  }

  container.innerHTML = items.map(item => {
    const scoreClass = item.importance >= 70 ? 'high' : item.importance <= 30 ? 'low' : '';
    const blockedStyle = item.blocked ? 'opacity:0.3;' : '';
    const d = new Date(item.timestamp);
    const time = `${(d.getMonth()+1).toString().padStart(2,'0')}/${d.getDate().toString().padStart(2,'0')} ${d.getHours()}:${d.getMinutes().toString().padStart(2,'0')}`;

    let actions = '';
    if (type === 'stm') {
      actions = `
        <button class="btn btn-ghost btn-small" onclick="memAction('block','${item.id}',${!item.blocked})">${item.blocked ? 'UNBLOCK' : 'BLOCK'}</button>
        <button class="btn btn-primary btn-small" onclick="memAction('promote','${item.id}')">^LTM</button>
        <button class="btn btn-danger btn-small" onclick="memAction('delete','${item.id}')">X</button>
      `;
    } else {
      actions = `
        <button class="btn btn-ghost btn-small" onclick="memAction('block','${item.id}',${!item.blocked})">${item.blocked ? 'UNBLOCK' : 'BLOCK'}</button>
        <button class="btn btn-ghost btn-small" onclick="memAction('demote','${item.id}')">vSTM</button>
        <button class="btn btn-danger btn-small" onclick="memAction('delete','${item.id}')">X</button>
      `;
    }

    return `
      <div class="memory-item" style="${blockedStyle}">
        <div class="memory-item-header">
          <div><span class="memory-score ${scoreClass}">IMP:${item.importance}</span> <span style="font-size:9px;color:#555">${time}</span></div>
        </div>
        <div class="memory-content">${escHtml(item.content)}</div>
        <div class="memory-actions">${actions}</div>
      </div>
    `;
  }).join('');
}

// ─── MTM Rendering ────────────────────────────────────────────────

function getHeatClass(score) {
  if (score > 80) return 'hot';
  if (score > 50) return 'warm';
  if (score > 20) return 'cool';
  return 'cold';
}

function renderMTMList(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container) return;

  if (!items || items.length === 0) {
    container.innerHTML = `<div class="empty-state" style="font-size:10px;padding:10px;">[NO_ACTIVE_TOPICS]</div>`;
    return;
  }

  container.innerHTML = items.map(item => {
    const heatClass = getHeatClass(item.heat_score);
    const isArchived = item.status === 'archived';
    const archivedClass = isArchived ? 'archived' : '';
    const keywords = (item.keywords || []);

    const d = new Date(item.last_active_timestamp);
    const time = `${(d.getMonth()+1).toString().padStart(2,'0')}/${d.getDate().toString().padStart(2,'0')} ${d.getHours()}:${d.getMinutes().toString().padStart(2,'0')}`;

    const keywordsHtml = keywords.map(kw =>
      `<span class="mtm-keyword-tag">${escHtml(kw)}</span>`
    ).join('');

    const actions = isArchived
      ? `<button class="btn btn-danger btn-small" onclick="mtmAction('delete','${item.id}')">DELETE</button>`
      : `
        <button class="btn btn-primary btn-small" onclick="mtmAction('promote','${item.id}')">^LTM</button>
        <button class="btn btn-danger btn-small" onclick="mtmAction('delete','${item.id}')">X</button>
      `;

    return `
      <div class="mtm-item ${archivedClass}">
        <div class="mtm-item-header">
          <div style="display:flex;align-items:center;gap:6px">
            <span class="mtm-heat-label ${heatClass}">HEAT:${item.heat_score}</span>
            <span class="mtm-access-count">×${item.access_count}</span>
            ${isArchived ? '<span class="mtm-access-count">[ARCHIVED]</span>' : ''}
          </div>
          <span style="font-size:9px;color:var(--text-muted);font-family:var(--font-mono)">${time}</span>
        </div>
        <div class="mtm-heat-bar">
          <div class="mtm-heat-bar-fill ${heatClass}" style="width:${item.heat_score}%"></div>
        </div>
        <div class="mtm-summary">${escHtml(item.summary)}</div>
        <div class="mtm-keywords">${keywordsHtml}</div>
        <div class="mtm-actions">${actions}</div>
      </div>
    `;
  }).join('');
}

async function mtmAction(action, id) {
  if (action === 'delete') await api('/memory/mtm/delete', 'POST', { id });
  else if (action === 'promote') await api('/memory/mtm/promote', 'POST', { id });
  loadMTM();
  loadLTM();
}

// ─── Style Memory Rendering ────────────────────────────────────────

function renderStyleList(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container) return;

  if (!items || items.length === 0) {
    container.innerHTML = '<div class="empty-state" style="font-size:10px;">[NO_PATTERNS]</div>';
    return;
  }

  container.innerHTML = items.map(item => {
    return `
      <div class="memory-item">
        <div class="memory-item-header">
          <span class="memory-score">W:${item.weight.toFixed(1)}</span>
        </div>
        <div class="memory-content" style="font-style:italic;color:var(--text-dim)">"${escHtml(item.text.substring(0, 120))}${item.text.length > 120 ? '...' : ''}"</div>
        <div class="memory-actions">
          <button class="btn btn-danger btn-small" onclick="styleAction('delete','${item.id}')">DELETE</button>
        </div>
      </div>
    `;
  }).join('');
}

async function memAction(action, id, extra) {
  if (action === 'delete') await api('/memory/delete', 'POST', { id });
  else if (action === 'promote') await api('/memory/promote', 'POST', { id });
  else if (action === 'demote') await api('/memory/demote', 'POST', { id });
  else if (action === 'block') await api('/memory/block', 'POST', { id, blocked: extra });
  loadSTM();
  loadLTM();
}

async function styleAction(action, id) {
  if (action === 'delete') await api('/memory/style/delete', 'POST', { id });
  loadStyleMemories();
}

async function addMemoryFromPanel(type) {
  const textarea = document.getElementById(`add${type.toUpperCase()}Input`);
  const text = textarea.value.trim();
  if (!text) return;
  await api('/memory/add', 'POST', { content: text, importance: 50, memory_type: type });
  textarea.value = '';
  if (type === 'stm') loadSTM(); else loadLTM();
}

async function addStyleFromPanel() {
  const textarea = document.getElementById('addSLMInput');
  const text = textarea.value.trim();
  if (!text) return;
  await api('/memory/style/add', 'POST', { text, weight: 1.0 });
  textarea.value = '';
  loadStyleMemories();
}

// ─── Config Panel ──────────────────────────────────────────────────
async function loadConfig() {
  const data = await api('/config');

  // General Hyper-parameters
  setSlider('sliderWaitTime', data.hyper.input_wait_time);
  setSlider('sliderSTMSize', data.hyper.max_stm_size);
  setSlider('sliderRelevancy', Math.round(data.hyper.topic_relevancy_threshold * 100));
  setSlider('sliderLTMThresh', data.hyper.ltm_importance_threshold);
  setSlider('sliderCtxWindow', data.hyper.topic_context_window);
  setSlider('sliderConvCtx', data.hyper.conversation_context_max);

  // MTM Hyper-parameters
  setSlider('sliderMTMMax', data.hyper.mtm_max_entries);
  setSlider('sliderMTMMerge', Math.round(data.hyper.mtm_merge_threshold * 100));
  setSlider('sliderMTMInitHeat', data.hyper.mtm_initial_heat);
  setSlider('sliderMTMHeatHit', data.hyper.mtm_heat_on_hit);
  setSlider('sliderMTMDecay', data.hyper.mtm_decay_amount);
  setSlider('sliderMTMPromHeat', data.hyper.mtm_promote_heat);
  setSlider('sliderMTMPromAccess', data.hyper.mtm_promote_access);
  setSlider('sliderMTMSumLen', data.hyper.mtm_summary_max_length);

  // Persona Hyper-parameters
  setSlider('sliderPersonaFreq', data.hyper.topic_persona_inject_freq);

  // Group Chat Hyper-parameters
  setSlider('sliderDebateRounds', data.hyper.group_debate_max_rounds);

  // Dreaming Hyper-parameters
  const dreamEnabled = data.hyper.dreaming_enabled !== false;
  const dreamCheck = document.getElementById('dreamingEnabled');
  if (dreamCheck) {
    dreamCheck.checked = dreamEnabled;
    document.getElementById('dreamingEnabledVal').textContent = dreamEnabled ? 'ON' : 'OFF';
  }
  setSlider('sliderDreamIdle', data.hyper.dreaming_idle_threshold || 60);

  // Model cards
  const modelLabels = {
    reply_model: 'MAIN_REPLY_CORE',
    output_judge_model: 'OUTPUT_JUDGE',
    memory_summarizer_model: 'MEM_SUMMARIZER',
    retrieval_gate_model: 'RETRIEVAL_GATE',
    vision_model: 'VISION_MODEL',
  };

  const container = document.getElementById('modelCards');
  container.innerHTML = Object.entries(modelLabels).map(([key, label]) => {
    const m = data.models[key] || {};
    const hasEndpoint = !!(m.api_endpoint && m.model_name);
    return `
      <div class="model-card" id="card-${key}">
        <div class="model-card-title">
          <span class="dot ${hasEndpoint ? 'active' : ''}"></span>
          ${label}
        </div>
        <div class="field-group">
          <label>MODEL_ID</label>
          <input type="text" id="${key}_name" value="${m.model_name || ''}" placeholder="NULL">
        </div>
        <div class="field-group">
          <label>ENDPOINT_URL</label>
          <input type="text" id="${key}_endpoint" value="${m.api_endpoint || ''}" placeholder="HTTP://...">
        </div>
        <div class="field-group">
          <label>ACCESS_KEY</label>
          <input type="password" id="${key}_key" value="${m.api_key || ''}" placeholder="***">
        </div>
        <div class="btn-row">
          <button class="btn btn-primary" onclick="saveModel('${key}')">SAVE</button>
          <button class="btn btn-ghost" onclick="testModel('${key}')">PING</button>
        </div>
      </div>
    `;
  }).join('');

  // Store current session
  if (data.last_opened_session_id) {
    state.currentSessionId = data.last_opened_session_id;
  }
}

function setSlider(id, value) {
  const el = document.getElementById(id);
  if (el) {
    el.value = value;
    const valEl = document.getElementById(id + 'Val');
    if (valEl) valEl.textContent = value;
  }
}

async function saveModel(key) {
  const name = document.getElementById(`${key}_name`).value;
  const endpoint = document.getElementById(`${key}_endpoint`).value;
  const apiKey = document.getElementById(`${key}_key`).value;
  await api('/config/model', 'POST', {
    model_key: key,
    model_name: name,
    api_endpoint: endpoint,
    api_key: apiKey,
  });
  flashStatus('CONFIG_SAVED', 'green', 1500);
  loadConfig();
}

async function testModel(key) {
  updateStatus(`PINGING ${key}...`);
  const result = await api('/config/model/test', 'POST', { model_key: key });
  if (result.success) {
    flashStatus(`✓ ${key} ONLINE`, 'green', 3000);
  } else {
    flashStatus(`✗ ${key} FAIL`, 'red', 3000);
  }
}

const PERCENT_PARAMS = ['topic_relevancy_threshold', 'mtm_merge_threshold'];

async function updateHyper(param, value) {
  const body = {};
  if (PERCENT_PARAMS.includes(param)) {
    body[param] = Number(value) / 100;
  } else {
    body[param] = Number(value);
  }
  await api('/config/hyper', 'POST', body);
}

async function resetHyper() {
  if (!confirm('Reset ALL hyper-parameters to factory defaults?')) return;
  await api('/config/hyper/reset', 'POST');
  flashStatus('DEFAULTS_RESTORED', 'green', 2000);
  loadConfig();
}

// ─── Dreaming ──────────────────────────────────────────────────────
async function triggerDreaming() {
  const res = await api('/dreaming/trigger', 'POST');
  if (res && res.ok) {
    flashStatus('💤 Dream triggered', 'yellow', 2000);
  } else {
    flashStatus(res?.message || 'Dream trigger failed', 'red', 2000);
  }
}

async function loadDreamingStatus() {
  try {
    const data = await api('/dreaming/status');
    const el = document.getElementById('dreamingStatus');
    if (el && data) {
      const parts = [];
      if (data.is_dreaming) parts.push('💤 DREAMING');
      else parts.push(`idle: ${data.idle_seconds}s / ${data.idle_threshold}s`);
      if (data.last_stats && data.last_stats.merges !== undefined) {
        parts.push(`last: ${data.last_stats.merges}m/${data.last_stats.contradictions}c/${data.last_stats.inferences}i`);
      }
      el.textContent = parts.join(' | ');
    }
  } catch(e) {}
}
// Poll dreaming status every 10 seconds
setInterval(loadDreamingStatus, 10000);

// ─── Debug HUD ─────────────────────────────────────────────────────
function toggleDebug() {
  state.debugOpen = !state.debugOpen;
  document.getElementById('debugPanel').classList.toggle('open', state.debugOpen);
  if (state.debugOpen) renderDebugContent();
}

function setDebugTab(tab) {
  state.debugTab = tab;
  document.querySelectorAll('.debug-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.tab === tab);
  });
  renderDebugContent();
}

function renderDebugContent() {
  const el = document.getElementById('debugContent');
  if (!el) return;

  if (state.debugTab === 'prompt') {
    api('/debug/prompt').then(data => {
      el.textContent = data.prompt || '(BUFFER_EMPTY)';
    });
  } else {
    const raw = state.debugRaw[state.debugTab];
    el.textContent = raw ? JSON.stringify(raw, null, 2) : '(NO_DATA_STREAM)';
  }
}

function updateDebugDot(model) {
  const dots = {
    reply_model: 0,
    output_judge_model: 1,
    memory_summarizer_model: 2,
    retrieval_gate_model: 3,
    vision_model: 4,
  };
  const idx = dots[model];
  if (idx !== undefined) {
    const dot = document.querySelectorAll('.debug-dot')[idx];
    if (dot) {
      dot.classList.remove('active');
      void dot.offsetWidth; 
      dot.classList.add('active');
    }
  }
}

setInterval(() => {
  if (state.debugOpen && state.debugTab === 'prompt') {
    renderDebugContent();
  }
}, 3000);

function escHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function escJs(text) {
  // Escape for safe use inside single-quoted JS string attributes
  return String(text).replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/"/g, '\\"').replace(/\n/g, '\\n').replace(/\r/g, '\\r');
}

// ─── Persona System ──────────────────────────────────────────────

function lockPersonaInput() {
  state.isPersonaReady = false;
  const input = document.getElementById('chatInput');
  if (input) {
    input.disabled = true;
    input.placeholder = '正在初始化人设... (Initializing Persona...)';
    input.classList.add('persona-locked');
  }
  const sendBtn = document.querySelector('.send-btn');
  if (sendBtn) sendBtn.disabled = true;
}

function unlockPersonaInput() {
  state.isPersonaReady = true;
  const input = document.getElementById('chatInput');
  if (input) {
    input.disabled = false;
    input.placeholder = 'Type a message... (Enter to send, Shift+Enter for newline)';
    input.classList.remove('persona-locked');
  }
  const sendBtn = document.querySelector('.send-btn');
  if (sendBtn) sendBtn.disabled = false;

  const statusEl = document.getElementById('personaStatus');
  if (statusEl) {
    statusEl.textContent = '✓ Persona ready';
    statusEl.className = 'persona-status ready';
    setTimeout(() => { statusEl.textContent = ''; statusEl.className = 'persona-status'; }, 3000);
  }
}

function triggerPersonaInit() {
  lockPersonaInput();
  wsSend({ action: 'init_persona' });
  // Safety timeout: unlock after 30s if no response
  setTimeout(() => {
    if (!state.isPersonaReady) {
      unlockPersonaInput();
      console.warn('Persona init timed out, unlocking input');
    }
  }, 30000);
}

async function loadPersona() {
  if (!state.currentSessionId) return;
  try {
    const data = await api(`/sessions/${state.currentSessionId}/persona`);
    const textarea = document.getElementById('personaTextarea');
    if (textarea) {
      textarea.value = data.persona_prompt || '';
    }
  } catch (e) {
    console.error('Failed to load persona:', e);
  }
}

async function saveAndInitPersona() {
  if (!state.currentSessionId) return;
  const textarea = document.getElementById('personaTextarea');
  const text = textarea ? textarea.value : '';

  const statusEl = document.getElementById('personaStatus');
  if (statusEl) {
    statusEl.textContent = 'Saving...';
    statusEl.className = 'persona-status saving';
  }

  try {
    await api(`/sessions/${state.currentSessionId}/persona`, 'POST', {
      persona_prompt: text,
    });
    flashStatus('PERSONA_SAVED', 'green', 1500);
    // Trigger silent init
    triggerPersonaInit();
  } catch (e) {
    console.error('Failed to save persona:', e);
    flashStatus('ERR_PERSONA_SAVE', 'red', 2000);
    if (statusEl) {
      statusEl.textContent = '✗ Save failed';
      statusEl.className = 'persona-status error';
    }
  }
}

// ─── Knowledge Graph Visualization (Pure Canvas – No External Deps) ─

const _graph = {
  canvas: null,
  ctx: null,
  nodes: [],        // {id, label, group, node_type, color, x, y, vx, vy, size, ...}
  edges: [],        // {from, to, label, ...}
  nodeMap: {},       // id → node ref
  // Camera / interaction state
  camera: { x: 0, y: 0, zoom: 1 },
  drag: null,        // {nodeId} | {pan: true, startX, startY, camStartX, camStartY}
  selectedNode: null,
  hoveredNode: null,
  // Physics
  physicsEnabled: false,
  physicsFrames: 0,
  physicsMax: 300,
  animId: null,
  // Tooltip
  tooltip: { visible: false, text: '', x: 0, y: 0 },
  dpr: window.devicePixelRatio || 1,

  TYPE_COLORS: {
    'Person':  { bg: '#6C5CE7', border: '#A29BFE' },
    'Animal':  { bg: '#00B894', border: '#55EFC4' },
    'Food':    { bg: '#E17055', border: '#FAB1A0' },
    'Place':   { bg: '#0984E3', border: '#74B9FF' },
    'Object':  { bg: '#FDCB6E', border: '#FFEAA7' },
    'Concept': { bg: '#E84393', border: '#FD79A8' },
    'Event':   { bg: '#00CEC9', border: '#81ECEC' },
    'Entity':  { bg: '#636E72', border: '#B2BEC3' },
  },
};

/* ── Coordinate transforms ─────────────────────────────────────── */
function _g2s(gx, gy) {
  // graph → screen
  const c = _graph.camera;
  const cx = _graph.canvas.width / (2 * _graph.dpr);
  const cy = _graph.canvas.height / (2 * _graph.dpr);
  return {
    x: (gx - c.x) * c.zoom + cx,
    y: (gy - c.y) * c.zoom + cy,
  };
}
function _s2g(sx, sy) {
  // screen → graph
  const c = _graph.camera;
  const cx = _graph.canvas.width / (2 * _graph.dpr);
  const cy = _graph.canvas.height / (2 * _graph.dpr);
  return {
    x: (sx - cx) / c.zoom + c.x,
    y: (sy - cy) / c.zoom + c.y,
  };
}
function _nodeAt(sx, sy) {
  const gp = _s2g(sx, sy);
  for (let i = _graph.nodes.length - 1; i >= 0; i--) {
    const n = _graph.nodes[i];
    const r = (n.size || 18) / _graph.camera.zoom + 4;
    const dx = gp.x - n.x, dy = gp.y - n.y;
    if (dx * dx + dy * dy <= r * r) return n;
  }
  return null;
}

/* ── Init canvas + event listeners ─────────────────────────────── */
function initGraphNetwork() {
  if (_graph.canvas) return;
  const container = document.getElementById('graphContainer');
  if (!container) return;

  const canvas = document.createElement('canvas');
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  canvas.style.cursor = 'grab';
  // insert before graphEmptyState
  const emptyState = document.getElementById('graphEmptyState');
  if (emptyState) container.insertBefore(canvas, emptyState);
  else container.appendChild(canvas);

  _graph.canvas = canvas;
  _graph.ctx = canvas.getContext('2d');

  _resizeCanvas();
  window.addEventListener('resize', _resizeCanvas);

  // ── Mouse events ──
  let lastClick = 0;
  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const node = _nodeAt(sx, sy);
    if (node) {
      _graph.drag = { nodeId: node.id, offX: 0, offY: 0 };
      _graph.selectedNode = node;
      // Show info
      const statsEl = document.getElementById('graphStats');
      if (statsEl) statsEl.textContent = `Selected: ${node.label} [${node.node_type || 'Entity'}]`;
      canvas.style.cursor = 'grabbing';
    } else {
      _graph.drag = { pan: true, startX: sx, startY: sy, camStartX: _graph.camera.x, camStartY: _graph.camera.y };
      _graph.selectedNode = null;
      canvas.style.cursor = 'grabbing';
    }
    _requestDraw();
  });
  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    if (_graph.drag) {
      if (_graph.drag.pan) {
        const dx = (sx - _graph.drag.startX) / _graph.camera.zoom;
        const dy = (sy - _graph.drag.startY) / _graph.camera.zoom;
        _graph.camera.x = _graph.drag.camStartX - dx;
        _graph.camera.y = _graph.drag.camStartY - dy;
      } else {
        const gp = _s2g(sx, sy);
        const node = _graph.nodeMap[_graph.drag.nodeId];
        if (node) { node.x = gp.x; node.y = gp.y; node.vx = 0; node.vy = 0; }
      }
      _requestDraw();
    } else {
      const node = _nodeAt(sx, sy);
      if (node !== _graph.hoveredNode) {
        _graph.hoveredNode = node;
        canvas.style.cursor = node ? 'pointer' : 'grab';
        if (node) {
          _graph.tooltip = { visible: true, text: `[${node.node_type || 'Entity'}] ${node.label}`, x: sx, y: sy };
        } else {
          _graph.tooltip.visible = false;
        }
        _requestDraw();
      }
    }
  });
  canvas.addEventListener('mouseup', () => {
    _graph.drag = null;
    _graph.canvas.style.cursor = _graph.hoveredNode ? 'pointer' : 'grab';
  });
  canvas.addEventListener('mouseleave', () => {
    _graph.drag = null;
    _graph.hoveredNode = null;
    _graph.tooltip.visible = false;
    _requestDraw();
  });
  canvas.addEventListener('dblclick', async (e) => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const node = _nodeAt(sx, sy);
    if (node) await expandGraphNode(node.label);
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const gBefore = _s2g(sx, sy);
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    _graph.camera.zoom = Math.max(0.1, Math.min(8, _graph.camera.zoom * factor));
    const gAfter = _s2g(sx, sy);
    _graph.camera.x += gBefore.x - gAfter.x;
    _graph.camera.y += gBefore.y - gAfter.y;
    _requestDraw();
  }, { passive: false });

  // ── Touch events ──
  let lastTouchDist = 0;
  canvas.addEventListener('touchstart', (e) => {
    if (e.touches.length === 1) {
      const t = e.touches[0];
      const rect = canvas.getBoundingClientRect();
      const sx = t.clientX - rect.left, sy = t.clientY - rect.top;
      const node = _nodeAt(sx, sy);
      if (node) {
        _graph.drag = { nodeId: node.id };
        _graph.selectedNode = node;
      } else {
        _graph.drag = { pan: true, startX: sx, startY: sy, camStartX: _graph.camera.x, camStartY: _graph.camera.y };
      }
    } else if (e.touches.length === 2) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      lastTouchDist = Math.sqrt(dx * dx + dy * dy);
    }
  }, { passive: true });
  canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    if (e.touches.length === 1 && _graph.drag) {
      const t = e.touches[0];
      const rect = canvas.getBoundingClientRect();
      const sx = t.clientX - rect.left, sy = t.clientY - rect.top;
      if (_graph.drag.pan) {
        const dx = (sx - _graph.drag.startX) / _graph.camera.zoom;
        const dy = (sy - _graph.drag.startY) / _graph.camera.zoom;
        _graph.camera.x = _graph.drag.camStartX - dx;
        _graph.camera.y = _graph.drag.camStartY - dy;
      } else {
        const gp = _s2g(sx, sy);
        const node = _graph.nodeMap[_graph.drag.nodeId];
        if (node) { node.x = gp.x; node.y = gp.y; }
      }
      _requestDraw();
    } else if (e.touches.length === 2) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (lastTouchDist > 0) {
        _graph.camera.zoom = Math.max(0.1, Math.min(8, _graph.camera.zoom * (dist / lastTouchDist)));
        _requestDraw();
      }
      lastTouchDist = dist;
    }
  }, { passive: false });
  canvas.addEventListener('touchend', () => { _graph.drag = null; lastTouchDist = 0; });
}

function _resizeCanvas() {
  const canvas = _graph.canvas;
  if (!canvas) return;
  const container = canvas.parentElement;
  const w = container.clientWidth, h = container.clientHeight;
  const dpr = _graph.dpr;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  _requestDraw();
}

// 在 app.js 中搜索 function _physicsStep() 并替换为以下内容：

function _physicsStep() {
  const nodes = _graph.nodes, edges = _graph.edges, map = _graph.nodeMap;
  // ★ 修改1: 增加斥力 (3000 -> 4500) 让节点散得更开
  const repulsion = 4500, springLen = 120, springK = 0.05, damping = 0.85;
  
  // ★ 修改2: 各向异性重力参数
  // X轴重力大(0.02) -> 限制宽度，形成竖条
  // Y轴重力极小(0.002) -> 允许高度延伸
  const gravityX = 0.02; 
  const gravityY = 0.002; 

  // Repulsion between all node pairs
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j];
      let dx = a.x - b.x, dy = a.y - b.y;
      // 避免除以0
      let distSq = dx * dx + dy * dy || 1; 
      let dist = Math.sqrt(distSq);
      
      const force = repulsion / distSq;
      const fx = (dx / dist) * force, fy = (dy / dist) * force;
      
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }
  }

  // Spring forces along edges
  for (const e of edges) {
    const a = map[e.from], b = map[e.to];
    if (!a || !b) continue;
    let dx = b.x - a.x, dy = b.y - a.y;
    let dist = Math.sqrt(dx * dx + dy * dy) || 1;
    // Spring 逻辑保持不变
    const force = (dist - springLen) * springK;
    const fx = (dx / dist) * force, fy = (dy / dist) * force;
    a.vx += fx; a.vy += fy;
    b.vx -= fx; b.vy -= fy;
  }

  // ★ 修改3: 应用各向异性重力 (Anisotropic Gravity)
  for (const n of nodes) {
    n.vx -= n.x * gravityX; // 强行拉向水平中心
    n.vy -= n.y * gravityY; // 弱行拉向垂直中心
  }

  // Integrate
  let totalV = 0;
  for (const n of nodes) {
    if (_graph.drag && !_graph.drag.pan && _graph.drag.nodeId === n.id) continue;
    n.vx *= damping; n.vy *= damping;
    n.x += n.vx; n.y += n.vy;
    totalV += Math.abs(n.vx) + Math.abs(n.vy);
  }

  return totalV;
}

function _runPhysics() {
  if (!_graph.physicsEnabled) return;
  const totalV = _physicsStep();
  _graph.physicsFrames++;
  _drawGraph();
  if (_graph.physicsFrames < _graph.physicsMax && totalV > 0.5) {
    _graph.animId = requestAnimationFrame(_runPhysics);
  } else {
    _graph.physicsEnabled = false;
  }
}

function _startPhysics(maxFrames = 300) {
  _graph.physicsEnabled = true;
  _graph.physicsFrames = 0;
  _graph.physicsMax = maxFrames;
  if (_graph.animId) cancelAnimationFrame(_graph.animId);
  _graph.animId = requestAnimationFrame(_runPhysics);
}

/* ── Drawing ───────────────────────────────────────────────────── */
let _drawPending = false;
function _requestDraw() {
  if (_drawPending) return;
  _drawPending = true;
  requestAnimationFrame(() => { _drawPending = false; _drawGraph(); });
}

function _drawGraph() {
  const ctx = _graph.ctx, canvas = _graph.canvas;
  if (!ctx || !canvas) return;
  const dpr = _graph.dpr;
  const W = canvas.width / dpr, H = canvas.height / dpr;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const nodes = _graph.nodes, edges = _graph.edges, map = _graph.nodeMap;
  if (!nodes.length) return;

  // Draw edges
  for (const e of edges) {
    const a = map[e.from], b = map[e.to];
    if (!a || !b) continue;
    const sa = _g2s(a.x, a.y), sb = _g2s(b.x, b.y);

    // Slight curve for visual clarity
    const mx = (sa.x + sb.x) / 2, my = (sa.y + sb.y) / 2;
    const nx = -(sb.y - sa.y) * 0.08, ny = (sb.x - sa.x) * 0.08;
    const cx = mx + nx, cy = my + ny;

    ctx.beginPath();
    ctx.moveTo(sa.x, sa.y);
    ctx.quadraticCurveTo(cx, cy, sb.x, sb.y);
    ctx.strokeStyle = 'rgba(0, 187, 255, 0.21)';
    ctx.lineWidth = Math.max(0.5, (e.width || 1) * _graph.camera.zoom * 0.7);
    ctx.stroke();

    // Arrow head
    const arrowLen = 8 * _graph.camera.zoom;
    const t = 0.92; // position along curve for arrow direction
    const px = (1-t)*(1-t)*sa.x + 2*(1-t)*t*cx + t*t*sb.x;
    const py = (1-t)*(1-t)*sa.y + 2*(1-t)*t*cy + t*t*sb.y;
    const angle = Math.atan2(sb.y - py, sb.x - px);
    ctx.beginPath();
    ctx.moveTo(sb.x, sb.y);
    ctx.lineTo(sb.x - arrowLen * Math.cos(angle - 0.35), sb.y - arrowLen * Math.sin(angle - 0.35));
    ctx.lineTo(sb.x - arrowLen * Math.cos(angle + 0.35), sb.y - arrowLen * Math.sin(angle + 0.35));
    ctx.closePath();
    ctx.fillStyle = 'rgba(114, 99, 99, 0.7)';
    ctx.fill();

    // Edge label
    if (e.label && _graph.camera.zoom > 0.4) {
      const lx = (1-0.5)*(1-0.5)*sa.x + 2*(1-0.5)*0.5*cx + 0.5*0.5*sb.x;
      const ly = (1-0.5)*(1-0.5)*sa.y + 2*(1-0.5)*0.5*cy + 0.5*0.5*sb.y;
      ctx.font = `${Math.max(8, 10 * _graph.camera.zoom)}px -apple-system, sans-serif`;
      ctx.fillStyle = '#1a1a1a42';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(e.label, lx, ly - 6 * _graph.camera.zoom);
    }
  }

  // Draw nodes
  for (const n of nodes) {
    const s = _g2s(n.x, n.y);
    const r = (n.size || 18) * _graph.camera.zoom * 0.6;
    const colors = n._colors || _graph.TYPE_COLORS['Entity'];

    // Shadow
    ctx.beginPath();
    ctx.arc(s.x, s.y, r + 2, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(0,0,0,0.25)';
    ctx.fill();

    // Fill
    ctx.beginPath();
    ctx.arc(s.x, s.y, r, 0, Math.PI * 2);
    ctx.fillStyle = colors.bg;
    ctx.fill();

    // Border
    ctx.lineWidth = (_graph.selectedNode === n) ? 3 : 1.5;
    ctx.strokeStyle = (_graph.selectedNode === n) ? '#ffffff' : colors.border;
    ctx.stroke();

    // Label
    if (_graph.camera.zoom > 0.3) {
      const fontSize = Math.max(8, 12 * _graph.camera.zoom);
      
      // 字体设为宋体 (SimSun / Songti SC / serif)
      // 保留 600 加粗，或者改为 normal 去掉加粗
      ctx.font = `600 ${fontSize}px "SimSun", "Songti SC", "STSong", serif`;
      
      // 颜色设为灰黑色
      // 原来是 #ffffff (白色)
      ctx.fillStyle = '#1a1a1a42';
      
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(n.label, s.x, s.y + r + fontSize * 0.9);
    }
  }

  // Tooltip
  if (_graph.tooltip.visible) {
    const t = _graph.tooltip;
    ctx.font = '11px -apple-system, monospace';
    const tw = ctx.measureText(t.text).width + 12;
    const tx = Math.min(t.x + 12, W - tw - 4), ty = t.y - 24;
    ctx.fillStyle = 'rgba(45,52,54,0.92)';
    _roundRect(ctx, tx, ty, tw, 22, 4);
    ctx.fill();
    ctx.fillStyle = '#dfe6e9';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(t.text, tx + 6, ty + 11);
  }
}

function _roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

// 在 app.js 中搜索 function _setGraphData(data) 并替换为以下内容：

function _setGraphData(data) {
  // Convert API response into internal format
  const nodes = (data.nodes || []).map((n, i) => {
    const nt = n.node_type || n.group || 'Entity';
    const colorKey = Object.keys(_graph.TYPE_COLORS).find(k => k.toLowerCase() === nt.toLowerCase()) || 'Entity';
    const colors = _graph.TYPE_COLORS[colorKey];
    
    // ★ 修改: 初始布局改为“瀑布流”
    // Y轴: 根据索引 i 从上往下排 (-H/2 到 +H/2)
    // X轴: 随机分布在较窄的区间内
    const spreadY = 60; // 垂直间距
    const startY = -((data.nodes.length * spreadY) / 2);
    
    return {
      id: n.id,
      label: n.label || n.id,
      node_type: nt,
      group: (n.group || nt).toLowerCase(),
      size: n.size || 18,
      // X: -100 到 100 之间随机
      x: (Math.random() - 0.5) * 200, 
      // Y: 线性分布 + 少量随机扰动
      y: startY + (i * spreadY) + (Math.random() - 0.5) * 50,
      vx: 0, vy: 0,
      _colors: colors,
    };
  });
  
  const nodeMap = {};
  nodes.forEach(n => nodeMap[n.id] = n);

  const edges = (data.edges || []).filter(e => nodeMap[e.from] && nodeMap[e.to]).map(e => ({
    from: e.from,
    to: e.to,
    label: e.label || '',
    width: e.width || 1,
  }));

  _graph.nodes = nodes;
  _graph.edges = edges;
  _graph.nodeMap = nodeMap;
  _graph.selectedNode = null;
  // 重置相机，适当缩小一点 zoom 以便看到更多节点
  _graph.camera = { x: 0, y: 0, zoom: 0.8 };
}

function renderGraph(data) {
  if (!data) return;
  initGraphNetwork();

  const emptyState = document.getElementById('graphEmptyState');
  if (!data.nodes || data.nodes.length === 0) {
    if (emptyState) emptyState.style.display = 'flex';
    _graph.nodes = []; _graph.edges = []; _graph.nodeMap = {};
    _requestDraw();
    return;
  }
  if (emptyState) emptyState.style.display = 'none';

  _setGraphData(data);
  _resizeCanvas();
  _startPhysics(300);
}

async function loadGraphDefault() {
  try {
    const data = await api('/graph/query?max_nodes=30');
    renderGraph(data);
    await refreshGraphStats();
  } catch (e) {
    console.error('Failed to load graph:', e);
  }
}

// 在 app.js 中搜索 function expandGraphNode(nodeLabel) 并替换为以下内容：

async function expandGraphNode(nodeLabel) {
  try {
    const data = await api(`/graph/query?center_node=${encodeURIComponent(nodeLabel)}&depth=1&max_nodes=40`);
    if (data && data.nodes) {
      // Merge new nodes into existing graph
      for (const n of data.nodes) {
        if (!_graph.nodeMap[n.id]) {
          const nt = n.node_type || n.group || 'Entity';
          const colorKey = Object.keys(_graph.TYPE_COLORS).find(k => k.toLowerCase() === nt.toLowerCase()) || 'Entity';
          
          // ★ 修改: 新节点生成位置算法
          let px = 0, py = 0;
          // 寻找与其相连的“父节点”
          let parentNode = null;
          for (const e of data.edges) {
            if (e.from === n.id && _graph.nodeMap[e.to]) parentNode = _graph.nodeMap[e.to];
            else if (e.to === n.id && _graph.nodeMap[e.from]) parentNode = _graph.nodeMap[e.from];
            if (parentNode) break;
          }

          if (parentNode) {
            // 如果找到父节点，生成在父节点【下方】
            // X: 只有微小偏移 (-30 ~ 30)
            // Y: 明显向下偏移 (+60 ~ +140)
            px = parentNode.x + (Math.random() - 0.5) * 60;
            py = parentNode.y + 60 + Math.random() * 80;
          } else {
            // 孤立节点 (罕见)，随机放
            px = (Math.random() - 0.5) * 100;
            py = (Math.random() - 0.5) * 100;
          }

          const node = {
            id: n.id, label: n.label || n.id, node_type: nt,
            group: (n.group || nt).toLowerCase(), size: n.size || 18,
            x: px, y: py, vx: 0, vy: 0,
            _colors: _graph.TYPE_COLORS[colorKey],
          };
          _graph.nodes.push(node);
          _graph.nodeMap[n.id] = node;
        }
      }
      for (const e of data.edges) {
        if (!_graph.nodeMap[e.from] || !_graph.nodeMap[e.to]) continue;
        const exists = _graph.edges.some(ex => ex.from === e.from && ex.to === e.to);
        if (!exists) {
          _graph.edges.push({ from: e.from, to: e.to, label: e.label || '', width: e.width || 1 });
        }
      }
      _startPhysics(200);
    }
  } catch (e) {
    console.error('Failed to expand node:', e);
  }
}

async function searchGraphNode() {
  const input = document.getElementById('graphSearchInput');
  const keyword = input?.value?.trim();
  if (!keyword) return;
  const resultsEl = document.getElementById('graphSearchResults');
  try {
    const data = await api(`/graph/search?keyword=${encodeURIComponent(keyword)}`);
    if (data.results && data.results.length > 0) {
      resultsEl.innerHTML = data.results.map(r =>
        `<div class="graph-search-item" onclick="focusGraphNode('${r.label.replace(/'/g, "\\'")}')">
          <span class="graph-search-label">${r.label}</span>
          <span class="graph-search-type">${r.node_type}</span>
          <span class="graph-search-degree">${r.degree}°</span>
        </div>`
      ).join('');
      resultsEl.style.display = 'block';
      setTimeout(() => { resultsEl.style.display = 'none'; }, 5000);
    } else {
      resultsEl.innerHTML = '<div class="graph-search-item" style="opacity:0.5">No results</div>';
      resultsEl.style.display = 'block';
      setTimeout(() => { resultsEl.style.display = 'none'; }, 2000);
    }
  } catch (e) {
    console.error('Graph search failed:', e);
  }
}

async function focusGraphNode(label) {
  document.getElementById('graphSearchResults').style.display = 'none';
  try {
    const data = await api(`/graph/query?center_node=${encodeURIComponent(label)}&depth=1&max_nodes=40`);
    renderGraph(data);
  } catch (e) {
    console.error('Focus node failed:', e);
  }
}

async function forceGraphExtract() {
  try {
    const data = await api('/graph/force_update', 'POST');
    if (data.triplets_added > 0) {
      loadGraphDefault();
      alert(`Extracted ${data.triplets_added} triplets!`);
    } else {
      alert(data.message || 'No triplets extracted from recent chat.');
    }
  } catch (e) {
    console.error('Force graph extract failed:', e);
    alert('Extraction failed. Check console.');
  }
}

async function clearGraph() {
  if (!confirm('Clear all knowledge graph data for this session?')) return;
  try {
    await api('/graph/clear', 'POST');
    renderGraph({ nodes: [], edges: [] });
    await refreshGraphStats();
  } catch (e) {
    console.error('Clear graph failed:', e);
  }
}

async function refreshGraphStats() {
  try {
    const stats = await api('/graph/stats');
    updateGraphStats(stats);
  } catch (e) { /* ignore */ }
}

function updateGraphStats(data) {
  const el = document.getElementById('graphStats');
  if (!el) return;
  const nodes = data.total_nodes ?? data.node_count ?? 0;
  const edges = data.total_edges ?? data.edge_count ?? 0;
  el.textContent = `Nodes: ${nodes} · Edges: ${edges}`;
}

// ─── Group Chat Functions ──────────────────────────────────────────

const AGENT_COLORS = {
  'A': { bg: '#6C5CE7', label: '#A29BFE', border: '#6C5CE7' },
  'B': { bg: '#00B894', label: '#55EFC4', border: '#00B894' },
  'main': { bg: '#636E72', label: '#B2BEC3', border: '#636E72' },
};

// ★ v2: Track selected sessions for group creation
let _groupPickerSelected = [];  // [{session_id, title}]

function renderGroupAISegment(data) {
  const { topic_id, agent_id, agent_name, agent_emoji, segment, is_debate, round, source_session_id } = data;
  state.aiSegments[segment.id] = { id: segment.id, text: segment.text };

  const container = document.getElementById('chatMessages');
  const el = document.createElement('div');
  const colors = AGENT_COLORS[agent_id] || AGENT_COLORS['main'];

  el.className = `message ai group-agent-${agent_id.toLowerCase()}`;
  el.id = `seg-${segment.id}`;
  el.style.borderLeft = `3px solid ${colors.border}`;

  // ★ v2: Use source session avatar if available
  const srcSid = source_session_id || '';
  const avatarFile = srcSid ? (state.avatarMap[srcSid] || 'aiori.png') : 'aiori.png';
  const avatarPath = `/static/avatars/${avatarFile}`;

  const { html: cleanedText, stickers } = processStickerTags(segment.text);

  let stickerHtml = '';
  if (stickers.length > 0) {
    stickerHtml = '<div class="sticker-container">';
    for (const name of stickers) {
      const filename = state.stickerMap[name] || (name + '.jpg');
      stickerHtml += `<img src="/static/stickers/${encodeURIComponent(filename)}" class="sticker-img" alt="${escHtml(name)}" title="${escHtml(name)}">`;
    }
    stickerHtml += '</div>';
  }

  const debateTag = is_debate ? `<span class="debate-round-tag">R${round || '?'}</span>` : '';

  el.innerHTML = `
    <div class="group-agent-avatar" style="background-image:url('${avatarPath}')"></div>
    <div class="group-agent-content">
      <div class="message-label" style="color:${colors.label}">
        ${escHtml(agent_name || 'Agent')} ${debateTag}
      </div>
      <div class="bubble" style="border-color:${colors.border}">${escHtml(cleanedText)}</div>
      ${stickerHtml}
      <div class="message-actions">
        <button class="msg-action-btn btn-quote-ai" data-seg-id="${segment.id}">[QUOTE]</button>
        <button class="msg-action-btn btn-save-style" data-seg-id="${segment.id}">[SAVE]</button>
      </div>
    </div>
  `;

  const quoteBtn = el.querySelector('.btn-quote-ai');
  const styleBtn = el.querySelector('.btn-save-style');
  quoteBtn.addEventListener('click', () => quoteAISegment(segment.id));
  styleBtn.addEventListener('click', () => saveAsStyle(segment.id));

  const empty = container.querySelector('.empty-state');
  if (empty) empty.remove();
  container.appendChild(el);
  scrollToBottom();
}

async function openGroupChatCreator() {
  _groupPickerSelected = [];
  document.getElementById('groupChatModal').style.display = 'flex';
  document.getElementById('groupChatTitle').value = '';
  document.getElementById('btnCreateGroup').disabled = true;
  const selectedPanel = document.getElementById('groupSelectedAgents');
  selectedPanel.style.display = 'none';

  // ★ Fetch non-group sessions
  try {
    const data = await api('/sessions/non_group');
    const sessions = data.sessions || [];
    const picker = document.getElementById('groupSessionPicker');

    if (!sessions || sessions.length === 0) {
      picker.innerHTML = '<div style="color:var(--text-muted);font-size:11px;padding:16px;text-align:center;">No available chats found.<br>Create some 1-on-1 chats first.</div>';
      return;
    }

    if (sessions.length < 2) {
      picker.innerHTML = '<div style="color:var(--text-muted);font-size:11px;padding:16px;text-align:center;">You need at least 2 existing chats to create a group.<br>Create some 1-on-1 chats first.</div>';
      return;
    }

    picker.innerHTML = sessions.map(s => {
      const avatarFile = state.avatarMap[s.id] || 'aiori.png';
      const avatarPath = `/static/avatars/${avatarFile}`;
      const d = new Date(s.last_active_at);
      const timeStr = `${(d.getMonth()+1).toString().padStart(2,'0')}/${d.getDate().toString().padStart(2,'0')}`;
      const hasPersona = s.persona_prompt && s.persona_prompt.trim().length > 0;
      const personaHint = hasPersona ? '<span class="picker-persona-dot" title="Has persona">●</span>' : '';

      return `
        <div class="picker-session-item" data-sid="${s.id}" onclick="toggleGroupAgent('${escJs(s.id)}', '${escJs(s.title)}')">
          <div class="picker-avatar" style="background-image:url('${avatarPath}')"></div>
          <div class="picker-info">
            <div class="picker-name">${escHtml(s.title)} ${personaHint}</div>
            <div class="picker-time">${timeStr}</div>
          </div>
          <div class="picker-check" id="picker-check-${s.id}"></div>
        </div>
      `;
    }).join('');
  } catch (e) {
    console.error('Failed to load sessions for group picker:', e);
    const picker = document.getElementById('groupSessionPicker');
    if (picker) picker.innerHTML = '<div style="color:var(--red);font-size:11px;padding:16px;text-align:center;">Failed to load sessions. Please try again.</div>';
  }
}

function toggleGroupAgent(sessionId, title) {
  const idx = _groupPickerSelected.findIndex(a => a.session_id === sessionId);
  if (idx >= 0) {
    _groupPickerSelected.splice(idx, 1);
  } else {
    if (_groupPickerSelected.length >= 2) {
      // Deselect the first one
      const old = _groupPickerSelected.shift();
      const oldCheck = document.getElementById(`picker-check-${old.session_id}`);
      if (oldCheck) oldCheck.textContent = '';
      const oldItem = oldCheck?.closest('.picker-session-item');
      if (oldItem) oldItem.classList.remove('selected');
    }
    _groupPickerSelected.push({ session_id: sessionId, title });
  }

  // Update UI
  document.querySelectorAll('.picker-session-item').forEach(item => {
    const sid = item.dataset.sid;
    const isSelected = _groupPickerSelected.some(a => a.session_id === sid);
    item.classList.toggle('selected', isSelected);
    const check = document.getElementById(`picker-check-${sid}`);
    if (check) {
      const agentIdx = _groupPickerSelected.findIndex(a => a.session_id === sid);
      check.textContent = agentIdx >= 0 ? (agentIdx === 0 ? 'A' : 'B') : '';
    }
  });

  // Update selected agents panel
  const selectedPanel = document.getElementById('groupSelectedAgents');
  const selectedList = document.getElementById('selectedAgentsList');
  if (_groupPickerSelected.length > 0) {
    selectedPanel.style.display = 'block';
    selectedList.innerHTML = _groupPickerSelected.map((a, i) => {
      const label = i === 0 ? 'A' : 'B';
      const color = i === 0 ? '#6C5CE7' : '#00B894';
      const avatarFile = state.avatarMap[a.session_id] || 'aiori.png';
      const avatarPath = `/static/avatars/${avatarFile}`;
      return `<div class="selected-agent-chip" style="border-left:3px solid ${color}">
        <div class="chip-avatar" style="background-image:url('${avatarPath}')"></div>
        <span class="chip-label">${label}</span>
        <span class="chip-name">${escHtml(a.title)}</span>
      </div>`;
    }).join('');
  } else {
    selectedPanel.style.display = 'none';
  }

  // Enable/disable create button
  document.getElementById('btnCreateGroup').disabled = _groupPickerSelected.length < 2;
}

function closeGroupChatCreator() {
  document.getElementById('groupChatModal').style.display = 'none';
  _groupPickerSelected = [];
}

async function confirmCreateGroupChat() {
  if (_groupPickerSelected.length < 2) return;

  const titleInput = document.getElementById('groupChatTitle').value.trim();
  const autoTitle = `${_groupPickerSelected[0].title} & ${_groupPickerSelected[1].title}`;
  const title = titleInput || autoTitle;

  const btn = document.getElementById('btnCreateGroup');
  btn.disabled = true;
  btn.textContent = 'Creating...';

  try {
    const data = await api('/sessions/create_group', 'POST', {
      title,
      agent_sessions: _groupPickerSelected.map((a, i) => ({
        session_id: a.session_id,
        id: i === 0 ? 'A' : 'B',
      })),
    });

    if (data.ok && data.session) {
      closeGroupChatCreator();
      await switchSession(data.session.id);
    } else {
      console.error('Group creation response:', data);
      flashStatus('ERR_CREATE_GROUP', 'red', 2000);
      btn.disabled = false;
      btn.textContent = 'Create Group Chat';
    }
  } catch (e) {
    console.error('Failed to create group session:', e);
    flashStatus('ERR_CREATE_GROUP', 'red', 2000);
    const btn2 = document.getElementById('btnCreateGroup');
    if (btn2) { btn2.disabled = false; btn2.textContent = 'Create Group Chat'; }
  }
}

function updateGroupChatUI(session) {
  const switcher = document.getElementById('agentTabSwitcher');
  if (session && session.is_group) {
    state.isGroupSession = true;
    try {
      state.groupConfig = JSON.parse(session.group_config || '{}');
    } catch (e) {
      state.groupConfig = {};
    }

    // Show agent tab switcher
    if (switcher) {
      switcher.style.display = 'flex';
      // ★ v2: Read agents from new format
      const agents = state.groupConfig.agents || [];
      const agentA = agents[0] || state.groupConfig.agent_a || {};
      const agentB = agents[1] || state.groupConfig.agent_b || {};
      const tabs = switcher.querySelectorAll('.agent-tab');
      tabs.forEach(tab => {
        const agentId = tab.dataset.agent;
        if (agentId === 'A') {
          tab.textContent = agentA.name || 'A';
        } else if (agentId === 'B') {
          tab.textContent = agentB.name || 'B';
        }
      });
    }
  } else {
    state.isGroupSession = false;
    state.groupConfig = null;
    if (switcher) switcher.style.display = 'none';
  }
}

function switchAgentTab(agentId) {
  state.activeAgentTab = agentId;
  const switcher = document.getElementById('agentTabSwitcher');
  if (switcher) {
    switcher.querySelectorAll('.agent-tab').forEach(tab => {
      tab.classList.toggle('active', tab.dataset.agent === agentId);
    });
  }
  loadSTM();
  loadLTM();
  loadMTM();
}

function renderHistoryGroupMessage(chatMsg) {
  let meta = {};
  try { meta = JSON.parse(chatMsg.meta_data || '{}'); } catch (e) {}

  if (chatMsg.agent_id && chatMsg.agent_id !== 'main' && chatMsg.role === 'ai') {
    const agentName = meta.agent_name || `Agent ${chatMsg.agent_id}`;
    const sourceSid = meta.source_session_id || '';

    renderGroupAISegment({
      topic_id: '',
      agent_id: chatMsg.agent_id,
      agent_name: agentName,
      agent_emoji: '',
      source_session_id: sourceSid,
      segment: { id: chatMsg.id, text: chatMsg.content, quotes: [] },
      is_debate: meta.is_debate || false,
      round: meta.round || 0,
    });
    return true;
  }
  return false;
}

// ─── Init ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  initInput();
  initTabs();
  
  // Load stickers first (needed for history replay)
  await loadStickers();

  // Load config to get last_opened_session_id
  await loadConfig();

  // Load sessions and current session history
  await loadSessions();

  if (state.currentSessionId) {
    await loadSessionHistory(state.currentSessionId);
  }

  // Load memory panels for the current session
  loadSTM();
  loadLTM();
  loadMTM();
  loadStyleMemories();

  // Open sidebar by default
  const sidebar = document.getElementById('sessionSidebar');
  sidebar.classList.add('open');

  // Connect WebSocket last
  connectWS();

  // ★ Trigger persona init on page load (after WS connects)
  setTimeout(() => {
    if (state.currentSessionId) {
      triggerPersonaInit();
    }
  }, 1000);
});

// ─── Avatar Management ───
// ★ 新增：设置头像函数
function setSessionAvatar(sessionId) {
  const current = state.avatarMap[sessionId] || '';
  const filename = prompt('请输入该对话的 AI 头像文件名 (需在 static/avatars/ 目录下):', current);

  if (filename !== null) { // 用户未点击取消
    if (filename.trim()) {
      state.avatarMap[sessionId] = filename.trim();
    } else {
      delete state.avatarMap[sessionId]; // 如果输入为空，则删除（恢复默认）
    }
    localStorage.setItem('session_avatars', JSON.stringify(state.avatarMap));

    // 如果改的是当前会话，立即刷新界面
    if (sessionId === state.currentSessionId) {
      loadSessionHistory(sessionId);
    }
    renderSessionList(); // 刷新列表以更新按钮状态（可选）
  }
}