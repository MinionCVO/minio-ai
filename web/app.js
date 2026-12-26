/* Minio AI Web — клиентская логика (JavaScript, без внешних библиотек). */
(() => {
  'use strict';

  /* ------------------------------ helpers ------------------------------ */
  const $ = (id) => document.getElementById(id);

  const SVG = {
    spark: '<svg viewBox="0 0 24 24"><path d="M12 3c.7 4.6 2.4 6.6 8 9-5.6 2.4-7.3 4.4-8 9-.7-4.6-2.4-6.6-8-9 5.6-2.4 7.3-4.4 8-9z"/></svg>',
    chat: '<svg viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-8 8H5l-2 2V12a8 8 0 0 1 8-8h2a8 8 0 0 1 8 8z"/></svg>',
    trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>',
    copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
    check: '<svg viewBox="0 0 24 24"><path d="M4 12l5 5L20 6"/></svg>',
    search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.2-4.2"/></svg>',
  };

  const els = {
    app: $('app'),
    sidebar: $('sidebar'),
    sidebarBackdrop: $('sidebarBackdrop'),
    menuBtn: $('menuBtn'),
    sidebarClose: $('sidebarClose'),
    brandHome: $('brandHome'),
    newChatBtn: $('newChatBtn'),
    chatList: $('chatList'),
    memoryBtn: $('memoryBtn'),
    memorySummary: $('memorySummary'),
    settingsBtn: $('settingsBtn'),
    themeBtn: $('themeBtn'),
    themeLabel: $('themeLabel'),
    profileAvatar: $('profileAvatar'),
    profileName: $('profileName'),
    profileModel: $('profileModel'),
    modelPill: $('modelPill'),
    modelName: $('modelName'),
    deviceBadge: $('deviceBadge'),
    statusDot: $('statusDot'),
    loraBadge: $('loraBadge'),
    archiveBadge: $('archiveBadge'),
    settingsBtnTop: $('settingsBtnTop'),
    themeBtnTop: $('themeBtnTop'),
    chatScroll: $('chatScroll'),
    welcome: $('welcome'),
    suggestions: $('suggestions'),
    messages: $('messages'),
    composer: $('composer'),
    attachPreview: $('attachPreview'),
    attachThumb: $('attachThumb'),
    attachName: $('attachName'),
    attachRemove: $('attachRemove'),
    attachBtn: $('attachBtn'),
    fileInput: $('fileInput'),
    input: $('input'),
    sendBtn: $('sendBtn'),
    modeChips: $('modeChips'),
    settingsModal: $('settingsModal'),
    settingsForm: $('settingsForm'),
    setTokens: $('setTokens'),
    setTemp: $('setTemp'),
    setTopk: $('setTopk'),
    setCtx: $('setCtx'),
    setSeed: $('setSeed'),
    infoModel: $('infoModel'),
    infoParams: $('infoParams'),
    infoDevice: $('infoDevice'),
    infoBlock: $('infoBlock'),
    infoArchive: $('infoArchive'),
    infoVersion: $('infoVersion'),
    updateCheckBtn: $('updateCheckBtn'),
    updateBar: $('updateBar'),
    updateText: $('updateText'),
    updateReloadBtn: $('updateReloadBtn'),
    updateCloseBtn: $('updateCloseBtn'),
    memoryModal: $('memoryModal'),
    memoryName: $('memoryName'),
    memoryFacts: $('memoryFacts'),
    clearMemoryBtn: $('clearMemoryBtn'),
    toast: $('toast'),
  };

  const state = {
    chats: [],
    activeId: null,
    messages: [],
    status: null,
    busy: false,
    typing: null,
    attached: null, // { name, dataUrl, data }
    mode: localStorage.getItem('minio.mode') || '',
    images: new Map(), // превью фото в памяти: key -> dataURL
  };

  /* ---------- фото в браузере: IndexedDB, а не папка проекта ---------- */
  const IMG_DB = 'minio_images';
  const IMG_STORE = 'photos';
  let imgDbPromise = null;

  function imgDb() {
    if (!('indexedDB' in window)) return Promise.reject(new Error('IndexedDB недоступен'));
    if (!imgDbPromise) {
      imgDbPromise = new Promise((resolve, reject) => {
        const req = indexedDB.open(IMG_DB, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IMG_STORE)) db.createObjectStore(IMG_STORE);
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error || new Error('IndexedDB error'));
      });
    }
    return imgDbPromise;
  }

  async function imgStore(key, dataUrl) {
    if (!key || !dataUrl) return;
    try {
      const db = await imgDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(IMG_STORE, 'readwrite');
        tx.objectStore(IMG_STORE).put(dataUrl, key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch (e) { /* останется в памяти до перезагрузки */ }
  }

  async function imgLoad(key) {
    try {
      const db = await imgDb();
      return await new Promise((resolve) => {
        const tx = db.transaction(IMG_STORE, 'readonly');
        const req = tx.objectStore(IMG_STORE).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      });
    } catch (e) { return null; }
  }

  async function imgForget(key) {
    if (!key) return;
    try {
      const db = await imgDb();
      await new Promise((resolve) => {
        const tx = db.transaction(IMG_STORE, 'readwrite');
        tx.objectStore(IMG_STORE).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      });
    } catch (e) { /* ignore */ }
  }

  async function hydrateImages() {
    for (const m of state.messages) {
      if (!m || m.role !== 'user' || !m.image_key || m.image) continue;
      let data = state.images.get(m.image_key);
      if (!data) {
        data = await imgLoad(m.image_key);
        if (data) state.images.set(m.image_key, data);
      }
      if (data) m.image = data;
    }
  }

  async function forgetChatImages(id) {
    let msgs = id === state.activeId ? state.messages.slice() : [];
    if (!msgs.length) {
      try {
        const data = await api('/api/chats/' + encodeURIComponent(id));
        msgs = (data.chat && data.chat.messages) || [];
      } catch (e) { msgs = []; }
    }
    for (const m of msgs) {
      if (m && m.image_key) {
        state.images.delete(m.image_key);
        await imgForget(m.image_key);
      }
    }
  }

  let toastTimer = null;
  let toastHideTimer = null;

  function toast(msg, isError) {
    els.toast.textContent = msg;
    els.toast.classList.toggle('error', !!isError);
    els.toast.hidden = false;
    requestAnimationFrame(() => els.toast.classList.add('show'));
    clearTimeout(toastTimer);
    clearTimeout(toastHideTimer);
    toastTimer = setTimeout(() => {
      els.toast.classList.remove('show');
      toastHideTimer = setTimeout(() => { els.toast.hidden = true; }, 230);
    }, isError ? 5000 : 3200);
  }

  async function api(path, opts = {}) {
    const init = {
      method: opts.method || 'GET',
      headers: { Accept: 'application/json', ...(opts.headers || {}) },
    };
    if (opts.body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = typeof opts.body === 'string' ? opts.body : JSON.stringify(opts.body);
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (e) {
      throw new Error('сервер Minio AI не отвечает — проверь, что запущен minio_web.bat / MinioWeb.exe');
    }
    const ct = res.headers.get('content-type') || '';
    let data = null;
    if (ct.includes('application/json')) {
      data = await res.json().catch(() => null);
    } else {
      data = await res.text().catch(() => '');
    }
    if (!res.ok) {
      const msg = (data && data.error) ? data.error : ('HTTP ' + res.status);
      throw new Error(msg);
    }
    return data;
  }

  function plural(n, one, few, many) {
    const a = Math.abs(n) % 100;
    const b = a % 10;
    if (a > 10 && a < 20) return many;
    if (b > 1 && b < 5) return few;
    if (b === 1) return one;
    return many;
  }

  function timeLabel(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    return hh + ':' + mm;
  }

  function chatTimeLabel(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    const now = new Date();
    const sameDay = d.toDateString() === now.toDateString();
    if (sameDay) return timeLabel(ts);
    const dd = String(d.getDate()).padStart(2, '0');
    const mo = String(d.getMonth() + 1).padStart(2, '0');
    return dd + '.' + mo;
  }

  /* ------------------------------ markdown ----------------------------- */
  function escapeHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function inlineMd(text) {
    const codes = [];
    let s = text.replace(/`([^`\n]+)`/g, (m, code) => {
      codes.push(code);
      return '\u0001C' + (codes.length - 1) + '\u0001';
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    s = s.replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    s = s.replace(/~~([^~\n]+)~~/g, '<s>$1</s>');
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (m, label, url) => {
      return '<a class="md-link" href="' + url + '" target="_blank" rel="noopener noreferrer">' + label + '</a>';
    });
    s = s.replace(/\u0001C(\d+)\u0001/g, (m, i) => '<code>' + codes[Number(i)] + '</code>');
    return s;
  }

  function renderMarkdown(src) {
    const blocks = [];
    let text = escapeHtml(String(src || '').replace(/\r\n/g, '\n'));
    // fenced code blocks
    text = text.replace(/```[^\n`]*\n?([\s\S]*?)```/g, (m, code) => {
      code = code.replace(/\n$/, '');
      blocks.push('<pre><code>' + code + '</code></pre>');
      return '\n\n\u0002B' + (blocks.length - 1) + '\u0002\n\n';
    });
    const lines = text.split('\n');
    const out = [];
    let para = [];
    let list = null; // 'ul' | 'ol'
    let quote = [];

    const flushPara = () => {
      if (para.length) {
        out.push('<p>' + para.map(inlineMd).join('<br>') + '</p>');
        para = [];
      }
    };
    const flushList = () => {
      if (list) {
        out.push('</' + list + '>');
        list = null;
      }
    };
    const flushQuote = () => {
      if (quote.length) {
        out.push('<blockquote>' + quote.map(inlineMd).join('<br>') + '</blockquote>');
        quote = [];
      }
    };
    const flushAll = () => { flushPara(); flushList(); flushQuote(); };

    for (const rawLine of lines) {
      const line = rawLine;
      const trimmed = line.trim();
      const blockMatch = trimmed.match(/^\u0002B(\d+)\u0002$/);
      if (blockMatch) {
        flushAll();
        out.push(blocks[Number(blockMatch[1])]);
        continue;
      }
      if (!trimmed) {
        flushAll();
        continue;
      }
      const h = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (h) {
        flushAll();
        const lvl = h[1].length;
        out.push('<h' + lvl + '>' + inlineMd(h[2]) + '</h' + lvl + '>');
        continue;
      }
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        flushAll();
        out.push('<hr>');
        continue;
      }
      const q = trimmed.match(/^&gt;\s?(.*)$/);
      if (q) {
        flushPara();
        flushList();
        quote.push(q[1]);
        continue;
      }
      const ul = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ul) {
        flushPara();
        flushQuote();
        if (list !== 'ul') {
          flushList();
          list = 'ul';
          out.push('<ul>');
        }
        out.push('<li>' + inlineMd(ul[1]) + '</li>');
        continue;
      }
      const ol = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (ol) {
        flushPara();
        flushQuote();
        if (list !== 'ol') {
          flushList();
          list = 'ol';
          out.push('<ol>');
        }
        out.push('<li>' + inlineMd(ol[1]) + '</li>');
        continue;
      }
      flushList();
      flushQuote();
      para.push(line);
    }
    flushAll();
    return out.join('');
  }

  /* ------------------------------ status UI ---------------------------- */
  function formatK(n) {
    n = Number(n) || 0;
    if (n >= 1000000) return (n / 1000000).toFixed(1).replace('.', ',') + 'M';
    if (n >= 1000) return Math.round(n / 1000) + 'K';
    return String(n);
  }

  function updateStatus(st) {
    if (!st) return;
    state.status = st;
    const params = Number(st.params) || 0;
    const mln = Math.round(params / 1e6);
    els.modelName.textContent = 'Minio ' + mln + 'M';
    const dev = String(st.device || 'cpu').toLowerCase();
    els.deviceBadge.textContent = dev.includes('cuda') ? 'GPU' : 'CPU';
    els.statusDot.classList.remove('offline');
    els.modelPill.title = 'Модель: ' + st.model + ' · ' + params.toLocaleString('ru-RU') + ' параметров · ' + (dev.includes('cuda') ? 'видеокарта' : 'процессор');

    const on = st.online_status || null;
    if (st.online && on) {
      if (!on.enabled) {
        els.loraBadge.textContent = 'LoRA выкл';
        els.loraBadge.classList.add('off');
        els.loraBadge.title = 'Онлайн-обучение выключено (/learn on — включить)';
      } else if (on.active) {
        els.loraBadge.textContent = 'LoRA вкл';
        els.loraBadge.classList.remove('off');
        els.loraBadge.title = 'Онлайн-обучение активно: примеров ' + (on.examples || 0) + ', шагов ' + (on.updates || 0);
      } else {
        els.loraBadge.textContent = 'LoRA';
        els.loraBadge.classList.remove('off');
        els.loraBadge.title = 'Онлайн-обучение включено, адаптер пока пустой';
      }
    } else {
      els.loraBadge.textContent = 'LoRA н/д';
      els.loraBadge.classList.add('off');
    }

    const mem = st.memory || {};
    const nm = st.user_name || mem.name || null;
    const facts = Array.isArray(mem.facts) ? mem.facts : [];
    const displayName = nm || 'Пользователь';
    els.profileName.textContent = displayName;
    els.profileAvatar.textContent = (displayName[0] || 'M').toUpperCase();
    els.profileModel.textContent = 'Minio ' + mln + 'M · ' + (dev.includes('cuda') ? 'GPU' : 'CPU') + (st.public ? ' · онлайн' : ' · локально');
    const ar = st.archive || {};
    const arTokens = Number(ar.tokens) || 0;
    const arMax = Number(ar.max_tokens) || 200000;
    if (els.archiveBadge) {
      els.archiveBadge.textContent = 'Архив ' + formatK(arTokens) + ' / 200K';
      els.archiveBadge.title = 'Долгая память: ≈' + arTokens.toLocaleString('ru-RU') + ' из ' + arMax.toLocaleString('ru-RU') +
        ' токенов, фрагментов: ' + (Number(ar.pairs) || 0) + '. Архив ищет нужные старые реплики и добавляет их в контекст.';
    }
    if (els.infoArchive) {
      els.infoArchive.textContent = '≈' + arTokens.toLocaleString('ru-RU') + ' / ' + arMax.toLocaleString('ru-RU') + ' токенов';
    }
    if (els.infoVersion) {
      els.infoVersion.textContent = (st.version ? 'v' + st.version : '—') + (st.public ? ' · публичная' : ' · локальная');
    }
    if (els.updateCheckBtn) els.updateCheckBtn.hidden = !!st.public;
    if (nm) {
      els.memorySummary.textContent = nm + ' · ' + facts.length + ' ' + plural(facts.length, 'факт', 'факта', 'фактов');
    } else if (facts.length) {
      els.memorySummary.textContent = facts.length + ' ' + plural(facts.length, 'факт', 'факта', 'фактов') + ' · имя не задано';
    } else {
      els.memorySummary.textContent = 'Пока пусто — расскажи о себе';
    }
    els.memoryBtn.title = nm ? ('Minio помнит: ' + nm) : 'Что Minio помнит о тебе';
  }

  async function refreshStatus() {
    try {
      const st = await api('/api/status');
      updateStatus(st);
      return st;
    } catch (e) {
      els.statusDot.classList.add('offline');
      return null;
    }
  }

  /* ------------------------------ chats UI ----------------------------- */
  function renderChatList() {
    els.chatList.innerHTML = '';
    if (!state.chats.length) {
      const empty = document.createElement('div');
      empty.className = 'chat-list-empty';
      empty.textContent = 'Чатов пока нет';
      els.chatList.appendChild(empty);
      return;
    }
    const sorted = state.chats.slice().sort((a, b) => (b.updated_ts || 0) - (a.updated_ts || 0));
    for (const c of sorted) {
      const item = document.createElement('div');
      item.className = 'chat-item' + (c.id === state.activeId ? ' active' : '');
      item.setAttribute('role', 'button');
      item.setAttribute('tabindex', '0');
      item.dataset.id = c.id;

      const icon = document.createElement('span');
      icon.className = 'chat-item-icon';
      icon.innerHTML = SVG.chat;

      const main = document.createElement('span');
      main.className = 'chat-item-main';
      const title = document.createElement('span');
      title.className = 'chat-item-title';
      title.textContent = c.title || 'Новый чат';
      const time = document.createElement('span');
      time.className = 'chat-item-time';
      time.textContent = chatTimeLabel(c.updated_ts || (c.updated ? Date.parse(c.updated) / 1000 : 0));
      main.appendChild(title);
      main.appendChild(time);

      const del = document.createElement('button');
      del.className = 'chat-item-del';
      del.type = 'button';
      del.title = 'Удалить чат';
      del.setAttribute('aria-label', 'Удалить чат');
      del.innerHTML = SVG.trash;
      del.addEventListener('click', (ev) => {
        ev.stopPropagation();
        deleteChat(c.id);
      });

      item.appendChild(icon);
      item.appendChild(main);
      item.appendChild(del);
      item.addEventListener('click', () => selectChat(c.id));
      item.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          selectChat(c.id);
        }
      });
      els.chatList.appendChild(item);
    }
  }

  function setActiveChatTitle() {
    const cur = state.chats.find((c) => c.id === state.activeId);
    document.title = cur && cur.title && cur.title !== 'Новый чат' ? (cur.title + ' — Minio AI') : 'Minio AI';
  }

  function applyServerState(data) {
    if (!data) return;
    if (data.status) updateStatus(data.status);
    if (Array.isArray(data.chats)) state.chats = data.chats;
    if (data.active !== undefined) state.activeId = data.active;
    if (data.chat) {
      state.activeId = data.chat.id;
      state.messages = Array.isArray(data.chat.messages) ? data.chat.messages : [];
    }
    renderChatList();
    setActiveChatTitle();
  }

  async function selectChat(id) {
    if (state.busy) return;
    closeMobileSidebar();
    if (id === state.activeId && state.messages.length) {
      focusInput();
      return;
    }
    try {
      const data = await api('/api/chats/' + encodeURIComponent(id) + '/select', { method: 'POST', body: {} });
      state.typing = null;
      applyServerState(data);
      await hydrateImages();
      renderMessages(true);
      focusInput();
    } catch (e) {
      toast('Не удалось открыть чат: ' + e.message, true);
    }
  }

  async function newChat() {
    if (state.busy) return;
    closeMobileSidebar();
    const cur = state.chats.find((c) => c.id === state.activeId);
    if (cur && (!cur.count || cur.count === 0)) {
      clearAttachment();
      els.input.value = '';
      autoGrow();
      updateSendState();
      focusInput();
      return;
    }
    try {
      const data = await api('/api/chats', { method: 'POST', body: {} });
      state.typing = null;
      applyServerState(data);
      await hydrateImages();
      renderMessages(false);
      els.chatScroll.scrollTop = 0;
      clearAttachment();
      els.input.value = '';
      autoGrow();
      updateSendState();
      focusInput();
    } catch (e) {
      toast('Не удалось создать чат: ' + e.message, true);
    }
  }

  async function deleteChat(id) {
    if (state.busy) return;
    try {
      await forgetChatImages(id);
      const data = await api('/api/chats/' + encodeURIComponent(id), { method: 'DELETE' });
      state.typing = null;
      applyServerState(data);
      await hydrateImages();
      renderMessages(true);
      toast('Чат удалён');
    } catch (e) {
      toast('Не удалось удалить чат: ' + e.message, true);
    }
  }

  /* ---------------------------- messages UI ---------------------------- */
  function scrollToBottom(smooth) {
    const el = els.chatScroll;
    requestAnimationFrame(() => {
      el.scrollTo({ top: el.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
    });
  }

  function assistantAvatar() {
    const av = document.createElement('div');
    av.className = 'avatar assistant-avatar';
    const img = document.createElement('img');
    img.src = '/static/avatar.svg';
    img.alt = 'Минио';
    img.width = 32;
    img.height = 32;
    av.appendChild(img);
    return av;
  }

  function messageNode(m, idx) {
    if (m.role === 'user') {
      const row = document.createElement('div');
      row.className = 'msg user';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = m.text || '';
      if (m.image) {
        const img = document.createElement('img');
        img.className = 'msg-image';
        img.src = m.image;
        img.alt = 'Прикреплённое фото';
        bubble.appendChild(document.createElement('br'));
        bubble.appendChild(img);
      } else if (m.kind === 'photo' && m.image_name) {
        const ph = document.createElement('span');
        ph.className = 'msg-image-missing';
        ph.textContent = '📷 ' + m.image_name + ' · превью хранится только в этом браузере';
        bubble.appendChild(document.createElement('br'));
        bubble.appendChild(ph);
      }
      row.appendChild(bubble);
      return row;
    }
    // assistant
    const row = document.createElement('div');
    row.className = 'msg assistant';
    row.appendChild(assistantAvatar());

    const body = document.createElement('div');
    body.className = 'body';

    const head = document.createElement('div');
    head.className = 'msg-head';
    const name = document.createElement('span');
    name.className = 'msg-name';
    name.textContent = 'Minio';
    head.appendChild(name);
    if (m.time) {
      const tm = document.createElement('span');
      tm.className = 'msg-time';
      tm.textContent = timeLabel(m.time);
      head.appendChild(tm);
    }
    body.appendChild(head);

    if (m.notice) {
      const nt = document.createElement('div');
      nt.className = 'notice';
      const ic = document.createElement('span');
      ic.innerHTML = SVG.search;
      ic.style.display = 'inline-flex';
      const tx = document.createElement('span');
      tx.textContent = m.notice;
      nt.appendChild(ic);
      nt.appendChild(tx);
      body.appendChild(nt);
    }

    const md = document.createElement('div');
    md.className = 'markdown';
    md.innerHTML = renderMarkdown(m.text || '');
    body.appendChild(md);

    if (!m.localError) {
      const acts = document.createElement('div');
      acts.className = 'msg-actions';
      const copy = document.createElement('button');
      copy.type = 'button';
      copy.className = 'msg-act';
      copy.dataset.copyIdx = String(idx);
      copy.innerHTML = SVG.copy + '<span>Копировать</span>';
      copy.addEventListener('click', () => copyMessage(idx, copy));
      acts.appendChild(copy);
      body.appendChild(acts);
    }

    row.appendChild(body);
    return row;
  }

  function typingNode(label) {
    const row = document.createElement('div');
    row.className = 'msg assistant';
    row.appendChild(assistantAvatar());
    const body = document.createElement('div');
    body.className = 'body';
    const head = document.createElement('div');
    head.className = 'msg-head';
    const name = document.createElement('span');
    name.className = 'msg-name';
    name.textContent = 'Minio';
    head.appendChild(name);
    body.appendChild(head);
    const typ = document.createElement('div');
    typ.className = 'typing';
    const dots = document.createElement('span');
    dots.className = 'typing-dots';
    dots.innerHTML = '<i></i><i></i><i></i>';
    const tx = document.createElement('span');
    tx.textContent = label || 'Печатаю…';
    typ.appendChild(dots);
    typ.appendChild(tx);
    body.appendChild(typ);
    row.appendChild(body);
    return row;
  }

  function renderMessages(scroll) {
    const hasChat = state.messages.length > 0 || !!state.typing;
    els.welcome.hidden = hasChat;
    els.messages.innerHTML = '';
    state.messages.forEach((m, i) => els.messages.appendChild(messageNode(m, i)));
    if (state.typing) els.messages.appendChild(typingNode(state.typing));
    if (hasChat && scroll !== false) scrollToBottom(scroll === true);
  }

  async function copyMessage(idx, btn) {
    const m = state.messages[idx];
    if (!m) return;
    const text = m.text || '';
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch (e) { /* fallback ниже */ }
    if (!ok) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (e) { ok = false; }
    }
    if (ok) {
      btn.innerHTML = SVG.check + '<span>Скопировано</span>';
      setTimeout(() => { btn.innerHTML = SVG.copy + '<span>Копировать</span>'; }, 1600);
    } else {
      toast('Не удалось скопировать', true);
    }
  }

  /* ----------------------------- composer ------------------------------ */
  function autoGrow() {
    const ta = els.input;
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 200) + 'px';
  }

  function updateSendState() {
    const hasText = els.input.value.trim().length > 0;
    els.sendBtn.disabled = state.busy || (!hasText && !state.attached);
    els.sendBtn.classList.toggle('busy', state.busy);
  }

  function focusInput() {
    try { els.input.focus({ preventScroll: true }); } catch (e) { els.input.focus(); }
  }

  function currentMessageForServer() {
    const raw = els.input.value.trim();
    if (!raw) return '';
    if (state.mode && !/^\s*(1|2)\s*[:;]/i.test(raw)) {
      return state.mode + raw;
    }
    return raw;
  }

  function setMode(mode) {
    state.mode = mode || '';
    localStorage.setItem('minio.mode', state.mode);
    renderModeChips();
  }

  function renderModeChips() {
    els.modeChips.querySelectorAll('.chip').forEach((ch) => {
      ch.classList.toggle('active', (ch.dataset.mode || '') === state.mode);
    });
  }

  function clearAttachment() {
    state.attached = null;
    els.attachPreview.hidden = true;
    els.attachThumb.removeAttribute('src');
    els.attachName.textContent = '';
    els.fileInput.value = '';
    updateSendState();
  }

  function attachFile(file) {
    if (!file) return;
    if (!file.type || !file.type.startsWith('image/')) {
      toast('Можно прикрепить только фото (jpg, png, webp, bmp, gif, tiff)', true);
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      toast('Фото больше 20 МБ — выбери файл поменьше', true);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || '');
      state.attached = {
        name: file.name || 'photo.jpg',
        dataUrl,
        data: dataUrl.includes(',') ? dataUrl.split(',', 2)[1] : dataUrl,
      };
      els.attachThumb.src = dataUrl;
      els.attachName.textContent = state.attached.name;
      els.attachPreview.hidden = false;
      updateSendState();
      focusInput();
    };
    reader.onerror = () => toast('Не удалось прочитать файл', true);
    reader.readAsDataURL(file);
  }

  async function send() {
    if (state.busy) return;
    const raw = els.input.value.trim();
    if (!raw && !state.attached) return;

    const chatId = state.activeId;

    if (state.attached) {
      const att = state.attached;
      state.attached = null;
      els.attachPreview.hidden = true;
      els.input.value = '';
      autoGrow();
      await sendPhoto(chatId, att, raw);
      return;
    }

    const message = currentMessageForServer();
    els.input.value = '';
    autoGrow();

    const kind = message.startsWith('/') ? 'command' : 'chat';
    state.messages.push({ role: 'user', text: message, kind, time: Math.floor(Date.now() / 1000) });
    state.busy = true;
    state.typing = kind === 'command' ? 'Выполняю…' : 'Думаю…';
    updateSendState();
    renderMessages(true);

    try {
      const data = await api('/api/chat', { method: 'POST', body: { chat_id: chatId, message } });
      state.busy = false;
      state.typing = null;
      applyServerState(data);
      await hydrateImages();
      renderMessages(true);
    } catch (e) {
      state.busy = false;
      state.typing = null;
      state.messages.push({
        role: 'assistant',
        kind: 'chat',
        text: '⚠️ Не получилось получить ответ: ' + e.message,
        time: Math.floor(Date.now() / 1000),
        localError: true,
      });
      renderMessages(true);
      toast('Ошибка: ' + e.message, true);
    }
    updateSendState();
    focusInput();
  }

  async function sendPhoto(chatId, att, question) {
    const userText = question || 'Опиши это фото';
    const imageKey = 'img_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 10);
    // Превью остаётся только в браузере (IndexedDB), сервер фото на диск не пишет.
    state.images.set(imageKey, att.dataUrl);
    await imgStore(imageKey, att.dataUrl);
    state.messages.push({
      role: 'user', text: userText, kind: 'photo',
      time: Math.floor(Date.now() / 1000), image: att.dataUrl,
      image_key: imageKey, image_name: att.name,
    });
    state.busy = true;
    state.typing = 'Смотрю фото…';
    updateSendState();
    renderMessages(true);

    try {
      const data = await api('/api/photo', {
        method: 'POST',
        body: { chat_id: chatId, filename: att.name, data: att.data, question, image_key: imageKey },
      });
      state.busy = false;
      state.typing = null;
      applyServerState(data);
      await hydrateImages();
      renderMessages(true);
    } catch (e) {
      state.busy = false;
      state.typing = null;
      state.messages.push({
        role: 'assistant',
        kind: 'photo',
        text: '⚠️ Не получилось посмотреть фото: ' + e.message,
        time: Math.floor(Date.now() / 1000),
        localError: true,
      });
      renderMessages(true);
      toast('Ошибка: ' + e.message, true);
    }
    updateSendState();
    focusInput();
  }

  /* ------------------------------ modals ------------------------------- */
  function openModal(el) {
    el.hidden = false;
    const first = el.querySelector('input, button.btn-primary, button');
    if (first) {
      setTimeout(() => { try { first.focus({ preventScroll: true }); } catch (e) {} }, 40);
    }
  }
  function closeModal(el) { el.hidden = true; }
  function closeAllModals() {
    closeModal(els.settingsModal);
    closeModal(els.memoryModal);
  }

  function openSettings() {
    const st = state.status;
    if (!st) { toast('Сервер ещё не ответил', true); return; }
    const s = st.settings || {};
    els.setTokens.value = s.tokens != null ? s.tokens : 200;
    els.setTemp.value = s.temperature != null ? s.temperature : 0.6;
    els.setTopk.value = s.top_k != null ? s.top_k : 20;
    els.setCtx.value = s.ctx != null ? s.ctx : 512;
    els.setCtx.max = st.block || 512;
    els.setSeed.value = s.seed != null ? s.seed : '';
    els.infoModel.textContent = st.model || '—';
    els.infoParams.textContent = (Number(st.params) || 0).toLocaleString('ru-RU');
    els.infoDevice.textContent = String(st.device || 'cpu').toLowerCase().includes('cuda') ? 'GPU (CUDA)' : 'CPU';
    els.infoBlock.textContent = (st.block || '—') + ' ток. · словарь ' + (st.vocab || '—');
    openModal(els.settingsModal);
  }

  async function saveSettings(ev) {
    ev.preventDefault();
    const body = {
      tokens: Number(els.setTokens.value),
      temperature: Number(String(els.setTemp.value).replace(',', '.')),
      top_k: Number(els.setTopk.value),
      ctx: Number(els.setCtx.value),
      seed: els.setSeed.value.trim() === '' ? null : Number(els.setSeed.value),
    };
    if (Object.values(body).some((v) => v !== null && !Number.isFinite(v))) {
      toast('Проверь числа в полях', true);
      return;
    }
    try {
      const data = await api('/api/settings', { method: 'POST', body });
      updateStatus(data.status);
      closeModal(els.settingsModal);
      toast('Параметры сохранены');
    } catch (e) {
      toast('Не удалось сохранить: ' + e.message, true);
    }
  }

  function renderMemoryModal() {
    const mem = (state.status && state.status.memory) || {};
    const name = state.status && (state.status.user_name || mem.name);
    els.memoryName.textContent = name || 'не задано';
    const facts = Array.isArray(mem.facts) ? mem.facts : [];
    els.memoryFacts.innerHTML = '';
    if (!facts.length) {
      const li = document.createElement('li');
      li.className = 'memory-empty';
      li.style.padding = '4px 0';
      li.style.background = 'transparent';
      li.style.border = '0';
      li.textContent = 'Пока ничего не запомнил. Скажи: «Меня зовут …», «Я люблю …», «Запомни, что …».';
      els.memoryFacts.appendChild(li);
      return;
    }
    for (const f of facts) {
      const li = document.createElement('li');
      li.textContent = typeof f === 'string' ? f : (f && f.text ? f.text : String(f));
      els.memoryFacts.appendChild(li);
    }
  }

  function openMemory() {
    if (!state.status) { refreshStatus().then(() => { renderMemoryModal(); openModal(els.memoryModal); }); return; }
    renderMemoryModal();
    openModal(els.memoryModal);
  }

  async function clearMemory() {
    if (!window.confirm('Очистить всю долгую память Minio (имя и факты)? Это действие нельзя отменить.')) return;
    try {
      const data = await api('/api/memory/clear', { method: 'POST', body: {} });
      updateStatus(data.status);
      renderMemoryModal();
      toast('Память очищена');
    } catch (e) {
      toast('Не удалось очистить память: ' + e.message, true);
    }
  }

  /* ------------------------------ theme/sidebar ------------------------ */
  function applyTheme(theme) {
    const t = theme === 'light' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    localStorage.setItem('minio.theme', t);
    els.themeLabel.textContent = t === 'dark' ? 'Светлая тема' : 'Тёмная тема';
  }

  function toggleTheme() {
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  }

  function isMobile() {
    return window.matchMedia('(max-width: 900px)').matches;
  }

  function closeMobileSidebar() {
    els.app.classList.remove('sidebar-mobile-open');
  }

  function toggleSidebar() {
    if (isMobile()) {
      els.app.classList.toggle('sidebar-mobile-open');
    } else {
      const collapsed = els.app.classList.toggle('sidebar-collapsed');
      localStorage.setItem('minio.sidebarCollapsed', collapsed ? '1' : '0');
    }
  }

  /* ------------------------------- events ------------------------------ */
  function bindEvents() {
    // sidebar
    els.menuBtn.addEventListener('click', toggleSidebar);
    els.sidebarClose.addEventListener('click', () => {
      els.app.classList.add('sidebar-collapsed');
      localStorage.setItem('minio.sidebarCollapsed', '1');
    });
    els.sidebarBackdrop.addEventListener('click', closeMobileSidebar);
    window.addEventListener('resize', () => { if (!isMobile()) closeMobileSidebar(); });
    els.brandHome.addEventListener('click', (ev) => { ev.preventDefault(); newChat(); });
    els.newChatBtn.addEventListener('click', newChat);

    // modals
    els.settingsBtn.addEventListener('click', openSettings);
    els.settingsBtnTop.addEventListener('click', openSettings);
    els.memoryBtn.addEventListener('click', openMemory);
    els.settingsForm.addEventListener('submit', saveSettings);
    els.clearMemoryBtn.addEventListener('click', clearMemory);
    document.querySelectorAll('[data-close]').forEach((b) => {
      b.addEventListener('click', () => {
        const el = $(b.dataset.close);
        if (el) closeModal(el);
      });
    });
    [els.settingsModal, els.memoryModal].forEach((m) => {
      m.addEventListener('mousedown', (ev) => { if (ev.target === m) closeModal(m); });
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape') {
        if (!els.settingsModal.hidden) closeModal(els.settingsModal);
        if (!els.memoryModal.hidden) closeModal(els.memoryModal);
        closeMobileSidebar();
      }
    });

    // theme
    els.themeBtn.addEventListener('click', toggleTheme);
    els.themeBtnTop.addEventListener('click', toggleTheme);

    // suggestions
    els.suggestions.addEventListener('click', (ev) => {
      const btn = ev.target.closest('.suggestion');
      if (!btn || state.busy) return;
      const prompt = btn.dataset.prompt || '';
      if (prompt.endsWith(' ')) {
        els.input.value = prompt;
        autoGrow();
        updateSendState();
        focusInput();
        return;
      }
      els.input.value = prompt;
      autoGrow();
      updateSendState();
      send();
    });

    // composer
    els.input.addEventListener('input', () => { autoGrow(); updateSendState(); });
    els.input.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        if (!els.sendBtn.disabled) send();
      }
    });
    els.sendBtn.addEventListener('click', send);

    // mode chips
    els.modeChips.addEventListener('click', (ev) => {
      const chip = ev.target.closest('.chip');
      if (!chip) return;
      setMode(chip.dataset.mode || '');
      focusInput();
    });

    // attach photo
    els.attachBtn.addEventListener('click', () => els.fileInput.click());
    els.fileInput.addEventListener('change', () => {
      const f = els.fileInput.files && els.fileInput.files[0];
      if (f) attachFile(f);
    });
    els.attachRemove.addEventListener('click', () => { clearAttachment(); focusInput(); });

    // drag&drop фото на композер
    ['dragover', 'dragenter'].forEach((evName) => {
      els.composer.addEventListener(evName, (ev) => {
        if (ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files')) {
          ev.preventDefault();
          els.composer.style.borderColor = 'var(--accent)';
        }
      });
    });
    ['dragleave', 'dragend'].forEach((evName) => {
      els.composer.addEventListener(evName, () => { els.composer.style.borderColor = ''; });
    });
    els.composer.addEventListener('drop', (ev) => {
      els.composer.style.borderColor = '';
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (files && files.length) {
        ev.preventDefault();
        attachFile(files[0]);
      }
    });

    // вставка фото из буфера
    els.input.addEventListener('paste', (ev) => {
      const items = (ev.clipboardData && ev.clipboardData.items) || [];
      for (const it of items) {
        if (it.type && it.type.startsWith('image/')) {
          const f = it.getAsFile();
          if (f) {
            ev.preventDefault();
            attachFile(f);
            break;
          }
        }
      }
    });

    if (els.updateCheckBtn) {
      els.updateCheckBtn.addEventListener('click', () => checkForUpdates(true));
    }
    if (els.updateCloseBtn) {
      els.updateCloseBtn.addEventListener('click', () => { els.updateBar.hidden = true; });
    }
    if (els.updateReloadBtn) {
      els.updateReloadBtn.addEventListener('click', () => { window.location.reload(); });
    }
  }

  /* ------------------------------ updates ------------------------------ */
  let updateBusy = false;
  async function checkForUpdates(manual) {
    if (updateBusy) return;
    updateBusy = true;
    if (els.updateCheckBtn) {
      els.updateCheckBtn.disabled = true;
      els.updateCheckBtn.textContent = 'Проверяю…';
    }
    try {
      const info = await api('/api/update/check');
      if (info.update_available) {
        const sha = info.latest_commit ? ' (' + info.latest_commit + ')' : '';
        const msg = info.latest_message ? ': ' + info.latest_message : '';
        els.updateText.textContent = 'Доступно обновление Minio AI' + sha + msg +
          '. Запусти MinioUpdate.bat — обновятся только файлы программы, а чаты, память, настройки и модель сохранятся.';
        els.updateBar.hidden = false;
      } else if (manual) {
        if (info.error) toast('Не удалось проверить обновление: ' + info.error, true);
        else toast('У тебя последняя версия Minio AI' + (info.version ? ' (v' + info.version + ')' : ''));
      }
    } catch (e) {
      if (manual) toast('Не удалось проверить обновление: ' + e.message, true);
    } finally {
      updateBusy = false;
      if (els.updateCheckBtn) {
        els.updateCheckBtn.disabled = false;
        els.updateCheckBtn.textContent = 'Проверить обновление';
      }
    }
  }

  /* -------------------------------- init ------------------------------- */
  async function init() {
    applyTheme(localStorage.getItem('minio.theme') || 'dark');
    const collapsed = localStorage.getItem('minio.sidebarCollapsed') === '1';
    if (collapsed && window.matchMedia('(min-width: 901px)').matches) {
      els.app.classList.add('sidebar-collapsed');
    }
    renderModeChips();
    bindEvents();
    updateSendState();
    autoGrow();

    try {
      const [st, chatsData] = await Promise.all([api('/api/status'), api('/api/chats')]);
      updateStatus(st);
      if (!st.public) setTimeout(() => checkForUpdates(false), 2500);
      state.chats = chatsData.chats || [];
      state.activeId = chatsData.active || null;
      if (!state.activeId) {
        const created = await api('/api/chats', { method: 'POST', body: {} });
        state.chats = created.chats || [];
        state.activeId = created.active || (created.chat && created.chat.id) || null;
        state.messages = created.chat && created.chat.messages ? created.chat.messages : [];
        renderChatList();
        setActiveChatTitle();
      } else if (state.chats.some((c) => c.id === state.activeId)) {
        const selected = await api('/api/chats/' + encodeURIComponent(state.activeId) + '/select', { method: 'POST', body: {} });
        applyServerState(selected);
      } else {
        renderChatList();
        setActiveChatTitle();
      }
      await hydrateImages();
      renderMessages(true);
      focusInput();
    } catch (e) {
      els.statusDot.classList.add('offline');
      els.deviceBadge.textContent = 'offline';
      toast('Не удалось подключиться к серверу Minio AI: ' + e.message, true);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
