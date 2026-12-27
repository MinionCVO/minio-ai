/* Minio AI 2.2 «Жёлтое солнце» — единый клиент для локального сервера (app)
 * и статического сайта GitHub Pages (site). Без внешних библиотек. */
(() => {
  'use strict';

  const IS_SITE = window.MINIO_BUILD === 'site';

  const $ = (id) => document.getElementById(id);

  const SVG = {
    chat: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-8 8H5l-2 2V12a8 8 0 0 1 8-8h2a8 8 0 0 1 8 8z"/></svg>',
    trash: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>',
    pencil: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4l11-11-4-4L4 16z"/><path d="M13.5 6.5l4 4"/></svg>',
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12l5 5L20 6"/></svg>',
    regen: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 11a8 8 0 0 0-14.9-3M4 4v4h4M4 13a8 8 0 0 0 14.9 3M20 20v-4h-4"/></svg>',
    send: '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
  };

  const els = {
    app: $('app'), sidebar: $('sidebar'), sidebarBackdrop: $('sidebarBackdrop'),
    menuBtn: $('menuBtn'), sidebarClose: $('sidebarClose'), brandHome: $('brandHome'),
    clearBtn: $('clearBtn'), chatList: $('chatList'),
    contextBtn: $('contextBtn'), contextCardTitle: $('contextCardTitle'), sidebarContext: $('sidebarContext'),
    settingsBtn: $('settingsBtn'), connectBtn: $('connectBtn'), themeBtn: $('themeBtn'), themeLabel: $('themeLabel'),
    profileName: $('profileName'), versionSide: $('versionSide'),
    modelBadge: $('modelBadge'), modelBadgeText: $('modelBadgeText'), contextChip: $('contextChip'),
    serverBtn: $('serverBtn'), settingsBtnTop: $('settingsBtnTop'),
    chatScroll: $('chatScroll'), welcome: $('welcome'), welcomeTitle: $('welcomeTitle'), welcomeSub: $('welcomeSub'),
    suggestions: $('suggestions'), welcomeNote: $('welcomeNote'),
    loadPanel: $('loadPanel'), loadLabel: $('loadLabel'), loadPct: $('loadPct'), progress: $('progress'),
    progressBar: $('progressBar'), loadNote: $('loadNote'), retryBtn: $('retryBtn'),
    messages: $('messages'), composer: $('composer'), input: $('input'), sendBtn: $('sendBtn'),
    composerChip: $('composerChip'), composerHint: $('composerHint'),
    settingsModal: $('settingsModal'), settingsSub: $('settingsSub'), infoModel: $('infoModel'),
    infoDevice: $('infoDevice'), infoContext: $('infoContext'), infoVersion: $('infoVersion'),
    contextCardHead: $('contextCardHead'), contextCounter: $('contextCounter'), contextBar: $('contextBar'),
    contextNote: $('contextNote'), contextStatsChat: $('contextStatsChat'), contextStatsFree: $('contextStatsFree'),
    connectionCard: $('connectionCard'), connectionStatus: $('connectionStatus'), serverUrl: $('serverUrl'),
    connectServerBtn: $('connectServerBtn'), disconnectServerBtn: $('disconnectServerBtn'),
    settingsForm: $('settingsForm'), setTemp: $('setTemp'), setTopP: $('setTopP'), setTokens: $('setTokens'),
    setSystem: $('setSystem'), checkUpdateBtn: $('checkUpdateBtn'), settingsSaveBtn: $('settingsSaveBtn'),
    updateBar: $('updateBar'), updateText: $('updateText'), updateReloadBtn: $('updateReloadBtn'), updateCloseBtn: $('updateCloseBtn'),
    imageBtn: $('imageBtn'), imageBtnTop: $('imageBtnTop'), imageModal: $('imageModal'), imageSub: $('imageSub'), imagePrompt: $('imagePrompt'),
    imageChips: $('imageChips'), imageModel: $('imageModel'), imageModelField: $('imageModelField'),
    imageSize: $('imageSize'), imageSizeField: $('imageSizeField'), imageSteps: $('imageSteps'), imageStepsField: $('imageStepsField'), imageSeed: $('imageSeed'),
    imageTokenBox: $('imageTokenBox'), imageToken: $('imageToken'), imageTokenSave: $('imageTokenSave'), imageTokenClear: $('imageTokenClear'),
    imageTokenState: $('imageTokenState'), imageTokenMsg: $('imageTokenMsg'),
    imageProgress: $('imageProgress'), imageStage: $('imageStage'), imagePercent: $('imagePercent'),
    imageBar: $('imageBar'), imageBarWrap: $('imageBarWrap'), imageNote: $('imageNote'), imageCancelBtn: $('imageCancelBtn'),
    imageError: $('imageError'), imageResult: $('imageResult'), imageOut: $('imageOut'), imageMeta: $('imageMeta'),
    imageDownload: $('imageDownload'), imageAgainBtn: $('imageAgainBtn'), imageGenBtn: $('imageGenBtn'),
    toast: $('toast'),
  };

  const DEFAULT_SYSTEM_PROMPT = 'Ты — Minio AI, дружелюбный и честный помощник. Отвечай на языке пользователя, понятно и по делу. Если не уверен в факте — честно скажи об этом, не выдумывай. Оформляй ответ аккуратно: markdown, списки, короткие абзацы и блоки кода, где уместно. Ты умеешь создавать картинки: если просят нарисовать, сгенерировать изображение или фото — не говори, что не умеешь; можно просто написать «нарисуй …» или нажать кнопку «Картинки».';
  const CLOUD_URL = 'https://text.pollinations.ai/openai';
  const CLOUD_MODEL = 'openai-fast';
  const CLOUD_MAX_CHARS = 16000;
  const KV = {
    theme: 'minio.theme', sidebar: 'minio.sidebarCollapsed', site: 'minio.site.v2',
    siteSettings: 'minio.site.settings', serverUrl: 'minio.server.url', serverSid: 'minio.server.session',
  };

  const state = {
    driver: IS_SITE ? 'cloud' : 'server', // 'server' | 'cloud'
    serverBase: '', serverSid: '',
    chats: [], activeId: null, messages: [],
    settings: { temperature: 0.7, top_p: 0.9, max_tokens: 1024, system_prompt: '' },
    status: null, ready: false,
    busy: false, controller: null, stream: null, stopTimer: null,
    pollTimer: null, retryBusy: false, deleting: null,
    contextTokens: 0, cloudChars: 0,
    expandedUsers: new Set(),
    imageJob: null, imageLast: null, imagePoll: null, imageStarting: false, imageStatus: null,
    imageCloudAbort: null, imageCloudStarting: false,
    localImageCache: {},
  };
  const expandedUsers = state.expandedUsers;

  /* ------------------------------ helpers ------------------------------ */
  function escapeHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function plural(n, one, few, many) {
    const a = Math.abs(n) % 100, b = a % 10;
    if (a > 10 && a < 20) return many;
    if (b > 1 && b < 5) return few;
    if (b === 1) return one;
    return many;
  }
  function fmtNum(n) { return Math.round(Number(n) || 0).toLocaleString('ru-RU'); }
  function formatK(n) {
    n = Number(n) || 0;
    if (n >= 1000000) return (n / 1000000).toFixed(1).replace('.', ',') + 'M';
    if (n >= 100000) return Math.floor(n / 10000) * 10 + 'K';
    if (n >= 1000) return Math.round(n / 1000) + 'K';
    return String(n);
  }
  function timeLabel(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    return String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
  }
  function tsOf(c) {
    if (!c) return 0;
    if (c.updated_ts) return Number(c.updated_ts) || 0;
    if (c.updated) { const t = Date.parse(c.updated); if (!Number.isNaN(t)) return t / 1000; }
    return 0;
  }
  function chatTimeLabel(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000), now = new Date();
    if (d.toDateString() === now.toDateString()) return timeLabel(ts);
    const dd = String(d.getDate()).padStart(2, '0'), mm = String(d.getMonth() + 1).padStart(2, '0');
    return d.getFullYear() === now.getFullYear() ? dd + '.' + mm : dd + '.' + mm + '.' + d.getFullYear();
  }
  function dayGroup(ts) {
    if (!ts) return 'Раньше';
    const d = new Date(ts * 1000), now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const day = 86400000;
    if (d.getTime() >= startToday) return 'Сегодня';
    if (d.getTime() >= startToday - day) return 'Вчера';
    if (d.getTime() >= startToday - 6 * day) return '7 дней';
    return 'Раньше';
  }
  function truncateTitle(text) {
    const t = String(text || '').replace(/\s+/g, ' ').trim();
    return t.length > 64 ? t.slice(0, 64) + '…' : (t || 'Новый чат');
  }
  function isMobile() { return window.matchMedia('(max-width: 1023px)').matches; }
  function nearBottom() {
    const el = els.chatScroll;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 160;
  }
  function scrollToBottom(smooth) {
    const el = els.chatScroll;
    requestAnimationFrame(() => {
      try { el.scrollTo({ top: el.scrollHeight, behavior: smooth ? 'smooth' : 'auto' }); }
      catch (e) { el.scrollTop = el.scrollHeight; }
    });
  }
  function focusInput() { try { els.input.focus({ preventScroll: true }); } catch (e) { try { els.input.focus(); } catch (e2) {} } }

  let toastTimer = null, toastHideTimer = null;
  function toast(msg, isError) {
    els.toast.textContent = msg;
    els.toast.classList.toggle('error', !!isError);
    els.toast.hidden = false;
    requestAnimationFrame(() => els.toast.classList.add('show'));
    clearTimeout(toastTimer); clearTimeout(toastHideTimer);
    toastTimer = setTimeout(() => {
      els.toast.classList.remove('show');
      toastHideTimer = setTimeout(() => { els.toast.hidden = true; }, 230);
    }, isError ? 5200 : 3400);
  }

  /* ------------------------------ markdown ----------------------------- */
  function inlineMd(text) {
    const codes = [];
    let s = text.replace(/`([^`\n]+)`/g, (m, code) => {
      codes.push(code);
      return '\u0001C' + (codes.length - 1) + '\u0001';
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    s = s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    s = s.replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
    s = s.replace(/~~([^~\n]+)~~/g, '<s>$1</s>');
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (m, label, url) =>
      '<a class="md-link" href="' + url + '" target="_blank" rel="noopener noreferrer">' + label + '</a>');
    s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,!?:;])/g, (m, pre, url) =>
      pre + '<a class="md-link" href="' + url + '" target="_blank" rel="noopener noreferrer">' + url + '</a>');
    s = s.replace(/\u0001C(\d+)\u0001/g, (m, i) => '<code>' + codes[Number(i)] + '</code>');
    return s;
  }

  function renderMarkdown(src) {
    const blocks = [];
    let text = escapeHtml(String(src || '').replace(/\r\n/g, '\n'));
    const fenceCount = (text.match(/```/g) || []).length;
    if (fenceCount % 2 === 1) text += '\n```';
    text = text.replace(/```([^\n`]*)\n?([\s\S]*?)```/g, (m, info, code) => {
      code = code.replace(/\n$/, '');
      const lang = String(info || '').trim().split(/\s+/)[0].slice(0, 24);
      blocks.push('<div class="code-block"><div class="code-head">' + escapeHtml(lang || 'код') +
        '</div><pre><code>' + code + '</code></pre></div>');
      return '\n\n\u0002B' + (blocks.length - 1) + '\u0002\n\n';
    });
    const lines = text.split('\n');
    const out = [];
    let para = [], list = null, quote = [];
    const flushPara = () => { if (para.length) { out.push('<p>' + para.map(inlineMd).join('<br>') + '</p>'); para = []; } };
    const flushList = () => { if (list) { out.push('</' + list + '>'); list = null; } };
    const flushQuote = () => { if (quote.length) { out.push('<blockquote>' + quote.map(inlineMd).join('<br>') + '</blockquote>'); quote = []; } };
    const flushAll = () => { flushPara(); flushList(); flushQuote(); };
    for (const rawLine of lines) {
      const line = rawLine, trimmed = line.trim();
      const bm = trimmed.match(/^\u0002B(\d+)\u0002$/);
      if (bm) { flushAll(); out.push(blocks[Number(bm[1])]); continue; }
      if (!trimmed) { flushAll(); continue; }
      const h = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (h) { flushAll(); const lvl = h[1].length; out.push('<h' + lvl + '>' + inlineMd(h[2]) + '</h' + lvl + '>'); continue; }
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) { flushAll(); out.push('<hr>'); continue; }
      const q = trimmed.match(/^&gt;\s?(.*)$/);
      if (q) { flushPara(); flushList(); quote.push(q[1]); continue; }
      const ul = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ul) {
        flushPara(); flushQuote();
        if (list !== 'ul') { flushList(); list = 'ul'; out.push('<ul>'); }
        out.push('<li>' + inlineMd(ul[1]) + '</li>'); continue;
      }
      const ol = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (ol) {
        flushPara(); flushQuote();
        if (list !== 'ol') { flushList(); list = 'ol'; out.push('<ol>'); }
        out.push('<li>' + inlineMd(ol[1]) + '</li>'); continue;
      }
      flushList(); flushQuote();
      para.push(line);
    }
    flushAll();
    return out.join('');
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) { await navigator.clipboard.writeText(text); return true; }
    } catch (e) { /* fallback */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      return ok;
    } catch (e) { return false; }
  }

  /* ------------------------------ theme / sidebar ---------------------- */
  function applyTheme(theme) {
    const t = theme === 'light' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem(KV.theme, t); } catch (e) {}
    els.themeLabel.textContent = t === 'dark' ? 'Светлая тема' : 'Тёмная тема';
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', t === 'dark' ? '#161513' : '#fbf8ef');
  }
  function toggleTheme() { applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'); }

  function openMobileSidebar() { els.app.classList.add('sidebar-open'); }
  function closeMobileSidebar() { els.app.classList.remove('sidebar-open'); }
  function toggleSidebar() {
    if (isMobile()) {
      els.app.classList.toggle('sidebar-open');
    } else {
      const collapsed = els.app.classList.toggle('sidebar-collapsed');
      try { localStorage.setItem(KV.sidebar, collapsed ? '1' : '0'); } catch (e) {}
    }
  }

  /* ------------------------------ storage ------------------------------ */
  function cloudDefault() { return { active: null, chats: {} }; }
  function cloudStoreMessage(m) {
    const o = { role: m.role, text: String(m.text == null ? '' : m.text), time: Number(m.time) || 0 };
    if (m.stopped) o.stopped = true;
    if (typeof m.image === 'string' && /^data:image\//.test(m.image) && m.image.length <= 3000000) {
      o.image = m.image;
      const im = m.imageMeta && typeof m.imageMeta === 'object' ? m.imageMeta : {};
      o.imageMeta = {
        prompt: String(im.prompt || '').slice(0, 800),
        width: Number(im.width) || 0, height: Number(im.height) || 0,
        seed: (im.seed == null || !Number.isFinite(Number(im.seed))) ? null : Number(im.seed),
        model: String(im.model || 'Minio Художник').slice(0, 80),
        model_id: String(im.model_id || '').slice(0, 24),
        steps: Number(im.steps) || 0,
        elapsed: Number(im.elapsed) || 0,
        source: im.source === 'cloud' ? 'cloud' : 'local',
      };
    }
    return o;
  }
  function loadCloudStore() {
    try {
      const raw = JSON.parse(localStorage.getItem(KV.site) || 'null');
      if (raw && typeof raw === 'object' && raw.chats && typeof raw.chats === 'object') {
        const chats = {};
        for (const [id, c] of Object.entries(raw.chats)) {
          if (!c || typeof c !== 'object') continue;
          chats[id] = {
            id, title: String(c.title || 'Новый чат'), created: c.created || '', updated: c.updated || '',
            updated_ts: Number(c.updated_ts) || 0,
            messages: Array.isArray(c.messages) ? c.messages.filter((m) => m && (m.role === 'user' || m.role === 'assistant')).map(cloudStoreMessage) : [],
          };
        }
        const active = raw.active && chats[raw.active] ? raw.active : null;
        return { active, chats };
      }
    } catch (e) { /* повреждённое хранилище — начинаем заново */ }
    return cloudDefault();
  }
  function saveCloudStore(data) {
    try { localStorage.setItem(KV.site, JSON.stringify(data)); return true; } catch (e) { return false; }
  }
  function loadCloudSettings() {
    const def = { temperature: 0.7, top_p: 0.9, max_tokens: 1024, system_prompt: '' };
    try {
      const raw = JSON.parse(localStorage.getItem(KV.siteSettings) || 'null');
      if (raw && typeof raw === 'object') {
        const num = (k, lo, hi, d) => { const v = Number(raw[k]); return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
        return {
          temperature: num('temperature', 0, 2, def.temperature), top_p: num('top_p', 0.1, 1, def.top_p),
          max_tokens: Math.round(num('max_tokens', 32, 2048, def.max_tokens)),
          system_prompt: String(raw.system_prompt || '').slice(0, 4000),
        };
      }
    } catch (e) { /* ignore */ }
    return def;
  }
  function saveCloudSettings(s) {
    try { localStorage.setItem(KV.siteSettings, JSON.stringify(s)); } catch (e) { /* ignore */ }
  }
  function cloudChatsList(store) {
    return Object.values(store.chats).map((c) => ({
      id: c.id, title: c.title || 'Новый чат', updated_ts: Number(c.updated_ts) || 0,
      updated: c.updated || '', count: (c.messages || []).length,
    })).sort((a, b) => (b.updated_ts || 0) - (a.updated_ts || 0));
  }
  function cloudStatus() {
    const ctx = 4096;
    return {
      ready: true, state: 'ready', model: 'Minio AI', quant: CLOUD_MODEL, context: ctx, native_context: 4096,
      max_output: 2048, default_max_tokens: 1024, device: 'Облако', backend: 'cloud',
      engine: 'pollinations', external: true, mode: 'cloud', version: '2.2.0', codename: 'Жёлтое солнце',
      public: true, demo: true, settings: state.settings, user_name: null, memory: {}, chats_count: state.chats.length,
      default_system_prompt: DEFAULT_SYSTEM_PROMPT, max_input_chars: 600000, rate_limit: 0, archive: null,
      cloud_max_chars: CLOUD_MAX_CHARS,
    };
  }

  /* ------------------------------ server API --------------------------- */
  function serverBase() { return state.driver === 'server' && state.serverBase ? state.serverBase : ''; }
  function serverHeaders(extra) {
    const h = Object.assign({}, extra || {});
    if (serverBase() && state.serverSid) h['X-Minio-Session'] = state.serverSid;
    return h;
  }
  function captureSession(res) {
    if (!IS_SITE || state.driver !== 'server') return;
    const sid = res.headers.get('X-Minio-Session');
    if (sid && /^[a-f0-9]{32}$/.test(sid) && sid !== state.serverSid) {
      state.serverSid = sid;
      try { localStorage.setItem(KV.serverSid, sid); } catch (e) {}
    }
  }
  async function serverFetch(path, opts = {}) {
    const init = { method: opts.method || 'GET', headers: serverHeaders(Object.assign({ Accept: 'application/json' }, opts.headers || {})) };
    if (opts.body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = typeof opts.body === 'string' ? opts.body : JSON.stringify(opts.body);
    }
    if (opts.signal) init.signal = opts.signal;
    let res;
    try {
      res = await fetch(serverBase() + path, init);
    } catch (e) {
      const err = new Error(IS_SITE
        ? 'Не удалось связаться с локальным сервером Minio. Проверь, что MinioWeb.exe запущен на компьютере, и адрес в настройках.'
        : 'Не удалось связаться с сервером Minio AI. Проверь, что он запущен (MinioWeb.exe или minio_web.bat).');
      err.network = true;
      throw err;
    }
    captureSession(res);
    return res;
  }
  async function serverApi(path, opts = {}) {
    const res = await serverFetch(path, opts);
    const ct = res.headers.get('content-type') || '';
    let data = null;
    if (ct.includes('application/json')) data = await res.json().catch(() => null);
    else data = await res.text().catch(() => '');
    if (!res.ok) {
      const msg = (data && data.error) ? data.error : (typeof data === 'string' && data ? data.slice(0, 200) : 'HTTP ' + res.status);
      const err = new Error(msg); err.status = res.status; throw err;
    }
    return data;
  }

  function normalizeServerBase(url) {
    let u = String(url || '').trim();
    if (!u) return '';
    if (!/^https?:\/\//i.test(u)) u = 'http://' + u;
    try {
      const parsed = new URL(u);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
      return parsed.origin + parsed.pathname.replace(/\/+$/, '');
    } catch (e) { return ''; }
  }

  /* ------------------------------ status UI ---------------------------- */
  function applyServerStatus(st) {
    if (!st) return;
    state.status = st;
    state.ready = !!st.ready;
    if (st.settings) state.settings = Object.assign({}, state.settings, st.settings);
    renderStatus();
    if (state.driver === 'server') {
      if (state.ready) stopPolling();
      else if (!state.pollTimer && st.state !== 'error') startPolling();
    }
    updateSendState();
  }
  function stopPolling() { if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; } }
  function startPolling() {
    stopPolling();
    state.pollTimer = setInterval(async () => {
      if (state.driver !== 'server') { stopPolling(); return; }
      try {
        const st = await serverApi('/api/status');
        if (state.driver !== 'server') return;
        applyServerStatus(st);
      } catch (e) { /* следующий тик попробует снова */ }
    }, 1000);
  }

  function renderStatus() {
    const st = state.status || {};
    const cloud = state.driver === 'cloud';
    const ready = cloud || state.ready;
    const s = state.settings || {};

    // badge
    els.modelBadge.classList.remove('ready', 'busy', 'error');
    if (cloud) {
      els.modelBadge.classList.add('ready');
      els.modelBadgeText.textContent = 'Minio AI · онлайн';
      els.modelBadge.title = 'Онлайн-версия Minio AI';
    } else if (ready) {
      els.modelBadge.classList.add('ready');
      els.modelBadgeText.textContent = (st.model || 'Minio') + ' · ' + formatK(st.context || 204800);
      els.modelBadge.title = 'Модель: ' + (st.model || '—') + (st.quant ? ' (' + st.quant + ')' : '') + ' · ' + (st.device || st.backend || '');
    } else if (st.state === 'error') {
      els.modelBadge.classList.add('error');
      els.modelBadgeText.textContent = 'Ошибка запуска';
    } else {
      els.modelBadge.classList.add('busy');
      els.modelBadgeText.textContent = 'Загрузка модели…';
    }

    // load panel
    const showLoad = !cloud && !ready;
    els.loadPanel.hidden = !showLoad;
    if (showLoad) {
      const isErr = st.state === 'error';
      const prog = String(st.progress || '');
      const m = prog.match(/(\d{1,3})\s*%/);
      els.loadPanel.classList.toggle('error', isErr);
      els.loadPanel.classList.toggle('done', false);
      els.loadLabel.textContent = isErr ? 'Не удалось запустить модель' : (prog || 'Запуск модели…');
      if (m && !isErr) {
        const pct = Math.max(0, Math.min(100, Number(m[1])));
        els.progress.classList.remove('indeterminate');
        els.progressBar.style.width = pct + '%';
        els.loadPct.textContent = pct + '%';
      } else {
        els.progress.classList.add('indeterminate');
        els.progressBar.style.width = '';
        els.loadPct.textContent = '';
      }
      els.loadNote.textContent = isErr
        ? (st.error || 'Модель не смогла запуститься.')
        : 'Первый запуск готовит движок и модель Minio (≈1,2 ГБ) в папку runtime/. Дальше всё запускается локально за несколько секунд.';
      els.retryBtn.hidden = !isErr;
      els.retryBtn.disabled = !!state.retryBusy;
      els.retryBtn.textContent = state.retryBusy ? 'Перезапускаю…' : 'Попробовать снова';
    }

    // welcome texts
    els.welcomeTitle.textContent = 'Чем помочь?';
    if (cloud) {
      els.welcomeSub.textContent = 'Minio AI готов помочь: вопросы, тексты, код, идеи и картинки. Спроси о чём угодно или попроси «нарисуй …».';
      els.welcomeNote.innerHTML = '';
      els.welcomeNote.hidden = true;
    } else if (ready) {
      els.welcomeSub.textContent = 'Нативное внимание 200K токенов: Minio держит в контексте весь длинный диалог и документы. Спроси о чём угодно.';
      els.welcomeNote.hidden = false;
      els.welcomeNote.innerHTML = 'Локальный сервер · <b>Minio</b> · окно <b>200K</b> токенов нативно, без RAG и векторного архива. Фото и файлы не сохраняются на диск.' +
        (st.public ? ' Публичный режим: у тебя отдельная сессия чатов и настроек.' : '');
    } else {
      els.welcomeSub.textContent = st.state === 'error' ? 'Модель не запустилась. Посмотри ошибку ниже и попробуй перезапустить.' : 'Загружаю модель с нативным вниманием 200K…';
      els.welcomeNote.hidden = false;
      els.welcomeNote.innerHTML = 'Первый запуск скачивает движок и модель Minio в папку <b>runtime/</b> (≈1,2 ГБ). Модель работает локально: интернет для ответов не нужен.';
    }

    // topbar / sidebar connection buttons
    if (IS_SITE) {
      els.serverBtn.hidden = false;
      els.serverBtn.textContent = cloud ? 'Подключить 200K' : '200K подключено';
      els.connectBtn.hidden = false;
    } else {
      els.serverBtn.hidden = true;
      els.connectBtn.hidden = true;
    }

    // profile / sidebar-foot
    els.profileName.textContent = cloud ? 'Гость' : (st.user_name || 'Minio AI');
    els.versionSide.textContent = 'v' + (st.version || '2.2.0') + (cloud ? '' : (ready ? ' · 200K' : ' · запуск'));
    els.contextCardTitle.textContent = cloud ? 'Контекст' : ('Контекст ' + formatK(st.context || 204800));
    els.sidebarContext.textContent = cloud
      ? ('Занято ' + fmtNum(state.cloudChars || 0) + ' симв.')
      : ('Нативное внимание ' + formatK(st.context || 204800) + ' · занято ' + formatK(state.contextTokens));

    // composer
    if (cloud) {
      els.composerChip.textContent = 'Minio AI · онлайн';
      els.composerChip.classList.add('off');
    } else if (ready) {
      els.composerChip.textContent = (st.model || 'Minio') + ' · ' + formatK(st.context || 204800) + ' нативно';
      els.composerChip.classList.remove('off');
    } else {
      els.composerChip.textContent = 'Модель загружается…';
      els.composerChip.classList.add('off');
    }
    els.composerHint.textContent = 'Enter — отправить, Shift+Enter — новая строка. Модель может ошибаться.';

    // input availability
    const canType = ready;
    els.input.disabled = !canType;
    els.input.placeholder = ready ? 'Напиши сообщение Minio AI…' : 'Модель загружается…';
    els.input.maxLength = cloud ? 600000 : Number(st.max_input_chars || 600000);

    // settings info grid
    els.infoModel.textContent = cloud ? 'Minio AI' : ((st.model || '—') + (st.quant ? ' · ' + st.quant : ''));
    els.infoDevice.textContent = cloud ? 'Облако' : (st.device || st.backend || '—');
    els.infoContext.textContent = cloud ? '—' : (formatK(st.context || 204800) + (st.native_context ? ' из ' + formatK(st.native_context) + ' нативно' : ' нативно'));
    els.infoVersion.textContent = 'v' + (st.version || '2.2.0') + ' · «' + (st.codename || 'Жёлтое солнце') + '»' + (cloud ? '' : (st.public ? ' · публичный' : ''));
    if (els.settingsSub) els.settingsSub.textContent = cloud ? 'Онлайн-версия Minio AI: ответы без установки.' : 'Нативное внимание 200K, локальная модель Minio.';

    updateImageEntry();
    renderContextMeter();
  }

  function imageCapable() {
    if (state.driver === 'cloud') return true;
    const info = state.status && state.status.image;
    return state.driver === 'server' && !!(info && info.available);
  }

  function updateImageEntry() {
    const cloud = state.driver === 'cloud';
    const info = state.status && state.status.image;
    const ok = cloud || (state.driver === 'server' && !!(info && info.available));
    for (const btn of [els.imageBtn, els.imageBtnTop]) {
      if (!btn) continue;
      btn.hidden = !ok;
      btn.title = ok
        ? (cloud ? 'Создать картинку по описанию' : ('Создать картинку по описанию · ' + (info.model || 'Minio Художник') + (info.busy ? ' · идёт генерация' : '')))
        : '';
    }
  }

  function computeCloudChars() {
    const sys = (state.settings.system_prompt || DEFAULT_SYSTEM_PROMPT);
    let n = sys.length;
    for (const m of state.messages) n += String(m.text || '').length;
    return n;
  }
  function setContextFromMessages() {
    if (state.driver === 'cloud') {
      state.cloudChars = computeCloudChars();
      state.contextTokens = Math.round(state.cloudChars / 4);
      return;
    }
    const ctx = Number((state.status && state.status.context) || 204800);
    let tokens = 0;
    for (let i = state.messages.length - 1; i >= 0; i--) {
      const m = state.messages[i];
      if (m.role === 'assistant' && m.usage) {
        const tot = Number(m.usage.total_tokens) || (Number(m.usage.prompt_tokens) || 0) + (Number(m.usage.completion_tokens) || 0);
        if (tot > 0) { tokens = tot; break; }
      }
    }
    if (!tokens) {
      let chars = 0;
      for (const m of state.messages) chars += String(m.text || '').length;
      tokens = chars ? Math.round(chars / 3.2) : 0;
    }
    state.contextTokens = Math.max(0, Math.min(ctx, tokens));
  }

  function renderContextMeter() {
    const cloud = state.driver === 'cloud';
    const st = state.status || {};
    if (cloud) {
      const limit = CLOUD_MAX_CHARS;
      const used = Math.min(limit, state.cloudChars || 0);
      const pct = Math.max(0, Math.min(100, (used / limit) * 100));
      els.contextChip.textContent = 'Контекст ' + fmtNum(state.cloudChars || 0) + ' симв.';
      els.contextChip.title = 'Занято ' + fmtNum(state.cloudChars || 0) + ' символов в текущем диалоге.';
      els.contextCardHead.textContent = 'Окно контекста';
      els.contextCounter.textContent = fmtNum(state.cloudChars || 0) + ' символов';
      els.contextBar.style.width = pct + '%';
      els.contextNote.textContent = 'Модель получает системный промпт и историю диалога; при длинной переписке самые старые сообщения отбрасываются автоматически.';
      const n = state.messages.length;
      els.contextStatsChat.textContent = n + ' ' + plural(n, 'сообщение', 'сообщения', 'сообщений');
      els.contextStatsFree.textContent = '—';
    } else {
      const limit = Number(st.context || 204800);
      const used = Math.min(limit, state.contextTokens || 0);
      const pct = limit ? Math.max(0, Math.min(100, (used / limit) * 100)) : 0;
      els.contextChip.textContent = 'Контекст ' + formatK(used) + ' / ' + formatK(limit);
      els.contextChip.title = 'Занято ' + fmtNum(used) + ' из ' + fmtNum(limit) + ' токенов нативного окна. Модель видит диалог целиком, без RAG.';
      els.contextCardHead.textContent = 'Нативное окно контекста';
      els.contextCounter.textContent = fmtNum(used) + ' / ' + fmtNum(limit) + ' токенов';
      els.contextBar.style.width = pct + '%';
      els.contextNote.textContent = 'Модель видит весь диалог целиком в пределах ' + fmtNum(limit) + ' токенов (нативное внимание Minio, до ' + fmtNum(st.native_context || 262144) + '). Без RAG и векторного поиска. Когда окно заполнится, самые старые сообщения будут обрезаны с предупреждением.';
      const n = state.messages.length;
      els.contextStatsChat.textContent = n + ' ' + plural(n, 'сообщение', 'сообщения', 'сообщений');
      els.contextStatsFree.textContent = fmtNum(Math.max(0, limit - used));
    }
    els.sidebarContext.textContent = cloud
      ? ('Занято ' + fmtNum(state.cloudChars || 0) + ' симв.')
      : ('Нативное внимание ' + formatK(st.context || 204800) + ' · занято ' + formatK(state.contextTokens || 0));
  }

  /* ------------------------------ settings payloads -------------------- */
  async function saveServerSettings(body) {
    const data = await serverApi('/api/settings', { method: 'POST', body });
    if (data && data.settings) state.settings = Object.assign({}, state.settings, data.settings);
    if (data && data.status) applyServerStatus(data.status);
    return data;
  }

  /* ------------------------------ chat list ---------------------------- */
  function currentChat() { return state.chats.find((c) => c.id === state.activeId) || null; }
  function setDocumentTitle() {
    const cur = currentChat();
    const t = cur && cur.title && cur.title !== 'Новый чат' ? cur.title + ' — Minio AI' : 'Minio AI — нативное внимание 200K';
    document.title = t;
  }
  /* ---- локальные картинки в истории серверных чатов (только память вкладки) ---- */
  function imageTurnKey(m) {
    if (!m) return '';
    if (m.role === 'assistant' && m.image) {
      const im = m.imageMeta || {};
      return 'a|' + (Number(m.time) || 0) + '|' + String(im.seed == null ? '' : im.seed) + '|' + String(im.prompt || '').slice(0, 80) + '|' + String(m.text || '').slice(0, 60);
    }
    return String(m.role || '') + '|' + (Number(m.time) || 0) + '|' + String(m.text || '').slice(0, 120);
  }
  function cacheLocalImageTurn(chatId, userMsg, asstMsg, replaceRemoved) {
    if (state.driver !== 'server') return;
    const cache = state.localImageCache || (state.localImageCache = {});
    const key = chatId || '~pending';
    let arr = cache[key] || (cache[key] = []);
    if (Array.isArray(replaceRemoved) && replaceRemoved.length) {
      const gone = new Set(replaceRemoved.filter((m) => m && m.role === 'assistant' && m.image).map(imageTurnKey));
      if (gone.size) {
        arr = arr.filter((m) => !gone.has(imageTurnKey(m)));
        cache[key] = arr;
      }
    }
    for (const m of [userMsg, asstMsg]) {
      if (!m) continue;
      const o = Object.assign({}, m);
      delete o.pending;
      arr.push(o);
    }
  }
  function mergeLocalImages(chatId, serverMsgs) {
    const base = Array.isArray(serverMsgs) ? serverMsgs.map((m) => Object.assign({}, m)) : [];
    if (!chatId) return base;
    const cache = state.localImageCache || (state.localImageCache = {});
    if (cache['~pending'] && cache['~pending'].length) {
      cache[chatId] = (cache[chatId] || []).concat(cache['~pending']);
      delete cache['~pending'];
    }
    const extra = cache[chatId] || [];
    if (!extra.length) return base;
    const seen = new Set(base.map(imageTurnKey));
    const items = base.map((m, idx) => ({ m, idx, t: Number(m.time) || 0 }));
    extra.forEach((m, i) => {
      const k = imageTurnKey(m);
      if (seen.has(k)) return;
      seen.add(k);
      items.push({ m: Object.assign({}, m), idx: base.length + i, t: Number(m.time) || 0 });
    });
    items.sort((a, b) => (a.t - b.t) || (a.idx - b.idx));
    return items.map((x) => x.m);
  }

  function applyServerState(data) {
    if (!data) return;
    if (Array.isArray(data.chats)) state.chats = data.chats;
    if (data.active !== undefined) state.activeId = data.active;
    if (data.chat) {
      state.activeId = data.chat.id || state.activeId;
      state.messages = mergeLocalImages(state.activeId, data.chat.messages);
    } else if (data.chat === null) {
      state.localImageCache = {};
      state.messages = [];
    }
    expandedUsers.clear();
  }

  function renderChatList() {
    els.chatList.innerHTML = '';
    if (!state.chats.length) {
      const empty = document.createElement('div');
      empty.className = 'sidebar-empty';
      empty.textContent = 'Пока нет чатов. Напиши первое сообщение — он появится здесь.';
      els.chatList.appendChild(empty);
      return;
    }
    const sorted = state.chats.slice().sort((a, b) => tsOf(b) - tsOf(a));
    let lastGroup = '';
    for (const c of sorted) {
      const ts = tsOf(c);
      const group = dayGroup(ts);
      if (group !== lastGroup) {
        lastGroup = group;
        const label = document.createElement('div');
        label.className = 'chat-group-label';
        label.textContent = group;
        els.chatList.appendChild(label);
      }
      const item = document.createElement('div');
      item.className = 'chat-item' + (c.id === state.activeId ? ' active' : '');
      item.dataset.id = c.id;

      if (state.renamingId === c.id) {
        const input = document.createElement('input');
        input.className = 'chat-rename';
        input.type = 'text';
        input.maxLength = 80;
        input.value = c.title || 'Новый чат';
        input.setAttribute('aria-label', 'Новое название чата');
        let done = false;
        const finish = (commit) => {
          if (done) return;
          done = true;
          const val = input.value;
          if (commit) commitRename(c.id, val); else { state.renamingId = null; renderChatList(); }
        };
        input.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter') { ev.preventDefault(); finish(true); }
          else if (ev.key === 'Escape') { ev.preventDefault(); finish(false); }
        });
        input.addEventListener('blur', () => finish(true));
        input.addEventListener('click', (ev) => ev.stopPropagation());
        item.appendChild(input);
        els.chatList.appendChild(item);
        setTimeout(() => { try { input.focus(); input.select(); } catch (e) {} }, 0);
        continue;
      }

      const open = document.createElement('button');
      open.type = 'button';
      open.className = 'chat-open';
      open.title = c.title || 'Новый чат';
      const icon = document.createElement('span');
      icon.innerHTML = SVG.chat;
      icon.style.display = 'inline-flex';
      const title = document.createElement('span');
      title.className = 'chat-title';
      title.textContent = c.title || 'Новый чат';
      open.appendChild(icon);
      open.appendChild(title);
      open.addEventListener('click', () => selectChat(c.id));

      const acts = document.createElement('div');
      acts.className = 'chat-acts';
      const ren = document.createElement('button');
      ren.type = 'button'; ren.className = 'chat-act chat-ren';
      ren.title = 'Переименовать чат'; ren.setAttribute('aria-label', 'Переименовать чат');
      ren.innerHTML = SVG.pencil;
      ren.addEventListener('click', (ev) => { ev.stopPropagation(); if (state.busy) { toast('Сначала дождись окончания ответа или останови генерацию', true); return; } state.renamingId = c.id; renderChatList(); });
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'chat-act chat-del';
      del.title = 'Удалить чат'; del.setAttribute('aria-label', 'Удалить чат');
      del.innerHTML = SVG.trash;
      del.addEventListener('click', (ev) => { ev.stopPropagation(); deleteChat(c.id); });
      acts.appendChild(ren); acts.appendChild(del);

      item.appendChild(open);
      item.appendChild(acts);
      els.chatList.appendChild(item);
    }
  }

  async function commitRename(id, value) {
    if (state.renamingBusy) return;
    const title = truncateTitle(value);
    const cur = state.chats.find((c) => c.id === id);
    const old = cur ? cur.title : '';
    state.renamingId = null;
    if (!cur || !title || title === old) { renderChatList(); return; }
    state.renamingBusy = true;
    try {
      if (state.driver === 'server') {
        const data = await serverApi('/api/chats/' + encodeURIComponent(id), { method: 'PATCH', body: { title } });
        if (Array.isArray(data && data.chats)) state.chats = data.chats;
        if (data && data.chat && data.chat.id === state.activeId) state.activeId = data.chat.id;
      } else {
        cur.title = title;
        cur.updated_ts = Date.now() / 1000;
        cur.updated = new Date().toISOString().slice(0, 19);
        saveCloudStore(state.cloudStore);
        state.chats = cloudChatsList(state.cloudStore);
      }
      toast('Чат переименован');
    } catch (e) {
      toast('Не удалось переименовать чат: ' + e.message, true);
    } finally {
      state.renamingBusy = false;
      renderChatList();
      setDocumentTitle();
    }
  }

  function cloudPickActive(store) {
    const list = cloudChatsList(store);
    if (store.active && store.chats[store.active]) return store.active;
    return list.length ? list[0].id : null;
  }

  async function selectChat(id) {
    if (state.busy) { toast('Сначала дождись окончания ответа или останови генерацию', true); return; }
    closeMobileSidebar();
    if (state.renamingId) { state.renamingId = null; }
    if (id === state.activeId) { renderChatList(); focusInput(); return; }
    try {
      if (state.driver === 'server') {
        const data = await serverApi('/api/chats/' + encodeURIComponent(id) + '/select', { method: 'POST', body: {} });
        applyServerState(data);
        if (data && data.status) applyServerStatus(data.status);
      } else {
        const store = state.cloudStore, c = store.chats[id];
        if (!c) { toast('Чат не найден', true); return; }
        store.active = id;
        saveCloudStore(store);
        state.activeId = id;
        state.messages = c.messages.map((m) => Object.assign({}, m));
        expandedUsers.clear();
      }
      renderAll(false);
      els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
      focusInput();
    } catch (e) {
      toast('Не удалось открыть чат: ' + e.message, true);
    }
  }

  function newChat() {
    if (state.busy) { toast('Сначала дождись окончания ответа или останови генерацию', true); return; }
    closeMobileSidebar();
    state.renamingId = null;
    if (!state.activeId && !state.messages.length) { focusInput(); return; }
    state.activeId = null;
    state.messages = [];
    if (state.localImageCache) delete state.localImageCache['~pending'];
    expandedUsers.clear();
    if (state.driver === 'cloud') {
      state.cloudStore.active = null;
      saveCloudStore(state.cloudStore);
    }
    els.input.value = '';
    autoGrow();
    renderAll(false);
    els.chatScroll.scrollTop = 0;
    focusInput();
  }

  async function deleteChat(id) {
    if (state.busy) { toast('Сначала дождись окончания ответа или останови генерацию', true); return; }
    const cur = state.chats.find((c) => c.id === id);
    const title = cur ? cur.title : 'этот чат';
    if (!window.confirm('Удалить чат «' + title + '»? Это действие нельзя отменить.')) return;
    try {
      if (state.driver === 'server') {
        const data = await serverApi('/api/chats/' + encodeURIComponent(id), { method: 'DELETE' });
        state.chats = Array.isArray(data.chats) ? data.chats : [];
        state.activeId = data.active || null;
        if (state.localImageCache) { delete state.localImageCache[id]; if (!data.active) delete state.localImageCache['~pending']; }
        state.messages = data.chat ? mergeLocalImages(state.activeId, data.chat.messages) : [];
        expandedUsers.clear();
        if (data.status) applyServerStatus(data.status);
      } else {
        const store = state.cloudStore;
        delete store.chats[id];
        if (store.active === id) store.active = null;
        saveCloudStore(store);
        state.chats = cloudChatsList(store);
        state.activeId = cloudPickActive(store);
        if (state.activeId) { store.active = state.activeId; saveCloudStore(store); state.messages = store.chats[state.activeId].messages.map((m) => Object.assign({}, m)); }
        else state.messages = [];
        expandedUsers.clear();
      }
      renderAll(false);
      if (state.messages.length) els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
      toast('Чат удалён');
    } catch (e) {
      toast('Не удалось удалить чат: ' + e.message, true);
    }
  }

  function renderAll(scroll) {
    if (state.renamingId && !state.chats.some((c) => c.id === state.renamingId)) state.renamingId = null;
    renderChatList();
    setDocumentTitle();
    setContextFromMessages();
    renderMessages(scroll);
    renderStatus();
    updateSendState();
  }

  /* ------------------------------ messages UI -------------------------- */
  function assistantAvatar() {
    const av = document.createElement('div');
    av.className = 'avatar assistant-avatar';
    const img = document.createElement('img');
    img.src = 'avatar.svg'; img.alt = 'Жёлтое солнце'; img.width = 34; img.height = 34;
    av.appendChild(img);
    return av;
  }

  function userNode(m, idx) {
    const row = document.createElement('div');
    row.className = 'msg user';
    const body = document.createElement('div');
    body.className = 'msg-body';
    const bubble = document.createElement('div');
    bubble.className = 'bubble' + (m.pending ? ' pending-user' : '');
    const full = String(m.text || '');
    const isLong = full.length > 560 || (full.match(/\n/g) || []).length > 10;
    if (isLong && !state.expandedUsers.has(idx)) {
      let cut = 500;
      const nl = full.indexOf('\n', 300);
      const sp = full.lastIndexOf(' ', 500);
      if (nl > 0 && nl < 520) cut = nl; else if (sp > 300) cut = sp;
      bubble.appendChild(document.createTextNode(full.slice(0, cut) + '…'));
      const more = document.createElement('button');
      more.type = 'button'; more.className = 'user-more';
      more.textContent = 'Показать полностью · ' + fmtNum(full.length) + ' симв.';
      more.addEventListener('click', () => {
        state.expandedUsers.add(idx);
        bubble.textContent = full;
      });
      bubble.appendChild(more);
    } else {
      bubble.textContent = full;
    }
    body.appendChild(bubble);
    row.appendChild(body);
    return row;
  }

  function assistantNode(m, idx, isLast) {
    const row = document.createElement('div');
    row.className = 'msg assistant';
    row.appendChild(assistantAvatar());
    const body = document.createElement('div');
    body.className = 'msg-body';

    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    const name = document.createElement('span'); name.textContent = 'Minio';
    meta.appendChild(name);
    if (m.time) { const tm = document.createElement('span'); tm.textContent = timeLabel(m.time); meta.appendChild(tm); }
    if (m.stopped) { const tag = document.createElement('span'); tag.className = 'meta-tag'; tag.textContent = 'остановлено'; meta.appendChild(tag); }
    if (m.usage && m.usage.completion_tokens) {
      const tag = document.createElement('span'); tag.className = 'meta-tag'; tag.textContent = fmtNum(m.usage.completion_tokens) + ' ток.';
      meta.appendChild(tag);
    }
    body.appendChild(meta);

    const bubble = document.createElement('div');
    bubble.className = 'bubble markdown' + (m.error ? ' error-text' : '');
    if (m.text) bubble.innerHTML = renderMarkdown(m.text);
    else if (m.error) bubble.textContent = m.text || 'Ошибка';
    body.appendChild(bubble);

    if (m.image) {
      const fig = document.createElement('div');
      fig.className = 'msg-image';
      const img = document.createElement('img');
      img.src = m.image;
      img.alt = (m.imageMeta && m.imageMeta.prompt) ? m.imageMeta.prompt : 'Картинка Minio';
      img.loading = 'lazy';
      fig.appendChild(img);
      const bar = document.createElement('div');
      bar.className = 'msg-image-bar';
      const im = m.imageMeta || {};
      const metaEl = document.createElement('div');
      metaEl.className = 'image-meta';
      const parts = [];
      if (im.width && im.height) parts.push(im.width + '×' + im.height);
      if (im.seed != null) parts.push('seed: ' + im.seed);
      parts.push(im.model || 'Minio Художник');
      if (im.source === 'cloud') parts.push('онлайн');
      metaEl.textContent = parts.join(' · ');
      const a = document.createElement('a');
      a.className = 'image-dl';
      const ext = imageDataExt(m.image);
      a.href = m.image;
      a.download = 'minio-image-' + (im.seed != null ? im.seed : 'image') + '.' + ext;
      a.textContent = 'Скачать ' + ext.toUpperCase();
      bar.appendChild(metaEl);
      bar.appendChild(a);
      fig.appendChild(bar);
      body.appendChild(fig);
    }

    if (m.note) { const note = document.createElement('div'); note.className = 'msg-note'; note.textContent = m.note; body.appendChild(note); }

    const acts = document.createElement('div');
    acts.className = 'msg-actions';
    if (m.text && !m.error) {
      const copy = document.createElement('button');
      copy.type = 'button'; copy.className = 'msg-act act-copy';
      copy.innerHTML = SVG.copy + '<span>Копировать</span>';
      copy.addEventListener('click', () => copyMessage(m, copy));
      acts.appendChild(copy);
    }
    if (isLast && !state.busy && !m.error) {
      const regen = document.createElement('button');
      regen.type = 'button'; regen.className = 'msg-act act-regen';
      regen.title = m.image ? 'Сгенерировать ещё вариант' : 'Сгенерировать ответ заново';
      regen.innerHTML = SVG.regen + '<span>' + (m.image ? 'Ещё вариант' : 'Перегенерировать') + '</span>';
      regen.addEventListener('click', regenerate);
      acts.appendChild(regen);
    }
    body.appendChild(acts);
    row.appendChild(body);
    return row;
  }

  function typingNode(label) {
    const row = document.createElement('div');
    row.className = 'msg assistant';
    row.appendChild(assistantAvatar());
    const body = document.createElement('div');
    body.className = 'msg-body';
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    const name = document.createElement('span'); name.textContent = 'Minio';
    meta.appendChild(name);
    body.appendChild(meta);
    const bubble = document.createElement('div');
    bubble.className = 'bubble pending';
    const dots = document.createElement('span'); dots.className = 'typing-dots';
    dots.innerHTML = '<i></i><i></i><i></i>';
    bubble.appendChild(dots);
    if (label) {
      const tx = document.createElement('span');
      tx.className = 'typing-text';
      tx.textContent = label; tx.style.marginLeft = '8px'; tx.style.fontSize = '13px'; tx.style.color = 'var(--muted)';
      bubble.appendChild(tx);
    }
    body.appendChild(bubble);
    row.appendChild(body);
    return row;
  }

  function renderMessages(scroll) {
    const hasChat = state.messages.length > 0 || state.busy;
    els.welcome.hidden = hasChat;
    els.messages.innerHTML = '';
    state.messages.forEach((m, i) => {
      if (m.role === 'user') els.messages.appendChild(userNode(m, i));
      else {
        const isLast = i === state.messages.length - 1 || !state.messages.slice(i + 1).some((x) => x.role === 'assistant');
        els.messages.appendChild(assistantNode(m, i, isLast && !state.busy));
      }
    });
    if (hasChat && scroll !== false) scrollToBottom(scroll === true);
  }

  async function copyMessage(m, btn) {
    const ok = await copyText(String(m.text || ''));
    if (ok) {
      const old = btn.innerHTML;
      btn.innerHTML = SVG.check + '<span>Скопировано</span>';
      setTimeout(() => { btn.innerHTML = old; }, 1600);
    } else {
      toast('Не удалось скопировать текст', true);
    }
  }

  /* ------------------------------ composer ----------------------------- */
  function autoGrow() {
    const ta = els.input;
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight || 24, 180) + 'px';
  }
  function isReady() { return state.driver === 'cloud' || !!state.ready; }
  function updateSendState() {
    if (state.busy) {
      els.sendBtn.disabled = false;
      els.sendBtn.classList.add('stop');
      els.sendBtn.title = 'Остановить генерацию';
      els.sendBtn.setAttribute('aria-label', 'Остановить генерацию');
      els.sendBtn.innerHTML = '<span class="stop-square"></span>';
      return;
    }
    els.sendBtn.classList.remove('stop');
    els.sendBtn.title = 'Отправить';
    els.sendBtn.setAttribute('aria-label', 'Отправить');
    els.sendBtn.innerHTML = SVG.send;
    const hasText = els.input.value.trim().length > 0;
    els.sendBtn.disabled = !isReady() || !hasText;
  }

  async function sendMessage() {
    if (state.busy) return;
    if (!isReady()) { toast('Модель ещё загружается — подожди немного', true); return; }
    const raw = els.input.value.trim();
    if (!raw) return;
    if (raw.length > Number(els.input.maxLength || 600000)) { toast('Слишком длинное сообщение', true); return; }

    const imgPrompt = detectImageIntent(raw);
    if (imgPrompt !== null && imageCapable()) {
      if (!imgPrompt) {
        toast('Опиши, что нарисовать', true);
        openImageModal();
        try { els.imagePrompt.focus(); } catch (e) {}
        return;
      }
      els.input.value = '';
      autoGrow();
      closeMobileSidebar();
      await sendImageMessage(raw, imgPrompt);
      return;
    }

    const snapshot = snapshotState();
    els.input.value = '';
    autoGrow();
    closeMobileSidebar();

    const now = Math.floor(Date.now() / 1000);
    state.messages.push({ role: 'user', text: raw, time: now, pending: true });
    if (state.driver === 'cloud') cloudEnsureChat(raw);
    state.busy = true;
    renderMessages(true);
    updateSendState();

    const body = { chat_id: state.activeId || null, message: raw };
    await runStream(body, { snapshot, isRegenerate: false });
  }

  async function regenerate() {
    if (state.busy || !isReady()) return;
    const lastUserIdx = (() => { for (let i = state.messages.length - 1; i >= 0; i--) if (state.messages[i].role === 'user') return i; return -1; })();
    if (lastUserIdx < 0) { toast('Нет вопроса для повторного ответа', true); return; }
    const lastUserText = String(state.messages[lastUserIdx].text || '');
    const imgPrompt = detectImageIntent(lastUserText);
    if (imgPrompt !== null && imgPrompt && imageCapable()) {
      const removed = state.messages.splice(lastUserIdx + 1);
      const prevImage = removed.find((x) => x && x.image && x.imageMeta) || null;
      state.messages[lastUserIdx].pending = true;
      state.busy = true;
      renderMessages(true);
      updateSendState();
      await runImageGeneration(imgPrompt, lastUserText, removed, prevImage ? prevImage.imageMeta : null);
      return;
    }
    if (state.driver === 'server' && !state.activeId) return;
    const snapshot = snapshotState();
    // Убираем хвост из ответов ассистента (и ошибок), оставляем вопрос пользователя.
    while (state.messages.length > lastUserIdx + 1) state.messages.pop();
    state.messages[lastUserIdx].pending = true;
    state.busy = true;
    renderMessages(true);
    updateSendState();
    const body = state.driver === 'server'
      ? { chat_id: state.activeId, regenerate: true }
      : { chat_id: state.activeId, regenerate: true, message: state.messages[lastUserIdx].text };
    await runStream(body, { snapshot, isRegenerate: true });
  }

  function snapshotState() {
    return {
      activeId: state.activeId,
      chats: state.chats.map((c) => Object.assign({}, c)),
      messages: state.messages.map((m) => Object.assign({}, m)),
      cloud: state.driver === 'cloud' ? JSON.parse(JSON.stringify(state.cloudStore)) : null,
    };
  }
  function restoreSnapshot(snap) {
    if (!snap) return;
    state.activeId = snap.activeId;
    state.chats = snap.chats;
    state.messages = snap.messages;
    if (snap.cloud) { state.cloudStore = snap.cloud; saveCloudStore(state.cloudStore); }
    expandedUsers.clear();
  }

  /* ------------------------------ streaming ---------------------------- */
  function nowIso() { return new Date().toISOString().slice(0, 19); }
  function nowSec() { return Math.floor(Date.now() / 1000); }
  function isAbort(e, st) { return !!(st && st.aborted) || (e && (e.name === 'AbortError' || e.code === 20)); }
  function cancelRaf(st) { if (st && st.raf) { cancelAnimationFrame(st.raf); st.raf = 0; } }
  function clearPending() { for (const m of state.messages) { if (m && m.pending) delete m.pending; } }

  function finishStreamUI() {
    state.busy = false; state.stream = null; state.controller = null;
    updateSendState();
    renderContextMeter();
  }

  function onDelta(st, piece) {
    if (!piece || state.stream !== st) return;
    if (st.phase === 'placeholder') {
      st.phase = 'streaming';
      if (st.bubble) {
        st.bubble.classList.remove('pending');
        st.bubble.classList.add('markdown', 'streaming');
        st.bubble.innerHTML = '';
      }
    }
    st.text += piece;
    if (st.bubble && !st.raf) {
      const stick = nearBottom();
      st.raf = requestAnimationFrame(() => {
        st.raf = 0;
        if (state.stream !== st || !st.bubble) return;
        st.bubble.innerHTML = renderMarkdown(st.text);
        if (stick) scrollToBottom(false);
      });
    }
  }

  function stopStreaming() {
    const st = state.stream;
    if (!st) return;
    st.aborted = true;
    if (st.kind === 'image' && st.driver === 'server' && state.driver === 'server') {
      serverApi('/api/image/cancel', { method: 'POST', body: {} }).catch(() => {});
    }
    if (st.kind === 'image' && st.driver === 'cloud' && state.imageCloudAbort) {
      try { state.imageCloudAbort.abort(); } catch (e) { /* ignore */ }
    }
    try { st.controller.abort(); } catch (e) { /* ignore */ }
  }

  async function runStream(body, ctx) {
    const ctrl = new AbortController();
    const st = {
      driver: state.driver, body, controller: ctrl, aborted: false, phase: 'placeholder', text: '',
      meta: null, raf: 0, row: null, bubble: null, ctx, trimmedNotified: false, chatId: state.activeId,
    };
    state.controller = ctrl;
    state.stream = st;
    const row = typingNode('Думаю…');
    els.messages.appendChild(row);
    st.row = row;
    st.bubble = row.querySelector('.bubble');
    scrollToBottom(true);
    try {
      if (state.driver === 'server') await runServerStream(st);
      else await runCloudStream(st);
    } catch (e) {
      if (state.stream !== st) return;
      if (isAbort(e, st)) { onAbort(st); return; }
      if (st.driver === 'server') { if (!st.meta) onServerBeforeMetaError(st, (e && e.message) || 'Ошибка'); else onServerMidErrorEvent(st, (e && e.message) || 'Ошибка'); }
      else onCloudError(st, (e && e.message) || 'Ошибка');
    }
  }

  /* ---- server stream ---- */
  function onServerMeta(st, ev) {
    st.meta = ev;
    if (ev.chat_id) { state.activeId = ev.chat_id; st.chatId = ev.chat_id; }
    clearPending();
    if (ev.trimmed > 0 && !st.trimmedNotified) {
      st.trimmedNotified = true;
      toast('В окно ' + formatK(ev.context || 204800) + ' не поместились старые сообщения (обрезано ' + fmtNum(ev.trimmed) + ') — модель видит только последние.', true);
    }
    if (ev.chat_id) {
      let c = state.chats.find((x) => x.id === ev.chat_id);
      if (!c) {
        c = { id: ev.chat_id, title: ev.title || 'Новый чат', updated_ts: Date.now() / 1000, count: state.messages.length };
        state.chats.unshift(c);
      } else if (ev.title) {
        c.title = ev.title;
      }
      c.updated_ts = Date.now() / 1000;
      state.chats.sort((a, b) => tsOf(b) - tsOf(a));
    }
    if (Number(ev.prompt_tokens) > 0) state.contextTokens = Number(ev.prompt_tokens);
    renderChatList();
    setDocumentTitle();
    renderContextMeter();
  }

  async function runServerStream(st) {
    let res;
    try {
      res = await fetch(serverBase() + '/api/chat/stream', {
        method: 'POST',
        headers: serverHeaders({ 'Content-Type': 'application/json', Accept: 'text/event-stream' }),
        body: JSON.stringify(st.body),
        signal: st.controller.signal,
      });
      captureSession(res);
    } catch (e) {
      if (isAbort(e, st)) { onAbort(st); return; }
      onServerBeforeMetaError(st, (e && e.message) || 'Нет связи с сервером');
      return;
    }
    if (!res.ok) {
      let msg = 'HTTP ' + res.status;
      try {
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('json')) { const d = await res.json(); if (d && d.error) msg = d.error; }
        else { const t = await res.text(); if (t) msg = t.slice(0, 300); }
      } catch (e) { /* ignore */ }
      onServerBeforeMetaError(st, msg);
      return;
    }
    if (!res.body) { onServerBeforeMetaError(st, 'Сервер не прислал поток ответа'); return; }
    let buf = '', metaSeen = false, doneEv = null, errEv = '', netErr = '';
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, i);
          buf = buf.slice(i + 2);
          for (const line of block.split('\n')) {
            if (!line.startsWith('data:')) continue;
            const raw = line.slice(5).trim();
            if (!raw) continue;
            let ev;
            try { ev = JSON.parse(raw); } catch (e) { continue; }
            if (ev.type === 'meta') { metaSeen = true; onServerMeta(st, ev); }
            else if (ev.type === 'delta') { onDelta(st, ev.text || ''); }
            else if (ev.type === 'error') { errEv = ev.message || 'Ошибка модели'; }
            else if (ev.type === 'done') { doneEv = ev; }
          }
        }
      }
    } catch (e) {
      if (isAbort(e, st)) { onAbort(st); return; }
      netErr = (e && e.message) || 'Соединение прервалось';
    }
    if (state.stream !== st) return;
    if (st.aborted) { onAbort(st); return; }
    if (doneEv) { onServerDone(st, doneEv); return; }
    if (errEv) { onServerMidErrorEvent(st, errEv); return; }
    if (!metaSeen) { onServerBeforeMetaError(st, netErr || 'Сервер закрыл соединение без ответа'); return; }
    onServerNetDrop(st, netErr || 'Соединение с сервером прервалось');
  }

  function onServerDone(st, ev) {
    cancelRaf(st);
    const u = ev.usage || {};
    const tot = Number(u.total_tokens) || (Number(u.prompt_tokens) || 0) + (Number(u.completion_tokens) || 0);
    if (Array.isArray(ev.chats)) state.chats = ev.chats;
    if (ev.chat_id) state.activeId = ev.chat_id;
    if (ev.chat && Array.isArray(ev.chat.messages)) {
      state.messages = mergeLocalImages(ev.chat_id || st.chatId || state.activeId, ev.chat.messages);
      expandedUsers.clear();
    }
    if (tot > 0) {
      const lim = Number(ev.context || (state.status && state.status.context) || 204800);
      state.contextTokens = Math.min(lim, tot);
    }
    if (ev.trimmed > 0 && !st.trimmedNotified) {
      st.trimmedNotified = true;
      toast('В окно ' + formatK(ev.context || 204800) + ' не поместились старые сообщения — модель видит только последние.', true);
    }
    finishStreamUI();
    renderAll(true);
    focusInput();
  }

  function onServerBeforeMetaError(st, msg) {
    cancelRaf(st);
    const snap = st.ctx && st.ctx.snapshot;
    restoreSnapshot(snap);
    finishStreamUI();
    renderAll(false);
    scrollToBottom(true);
    if (st.driver === 'server' && !(st.ctx && st.ctx.isRegenerate) && st.body && st.body.message && !els.input.value.trim()) {
      els.input.value = st.body.message;
      autoGrow();
      updateSendState();
    }
    toast('Ошибка: ' + msg, true);
    focusInput();
  }

  function onServerMidErrorEvent(st, msg) {
    cancelRaf(st);
    clearPending();
    const t = nowSec();
    if (st.text) {
      state.messages.push({ role: 'assistant', text: st.text, time: t, stopped: true, model: (st.meta && st.meta.model) || '', note: 'Ошибка модели: ' + msg });
    } else {
      state.messages.push({ role: 'assistant', text: 'Ошибка: ' + msg, error: true, time: t });
    }
    const c = state.chats.find((x) => x.id === (st.meta && st.meta.chat_id || state.activeId));
    if (c) { c.updated_ts = Date.now() / 1000; c.count = state.messages.length; }
    finishStreamUI();
    renderAll(true);
    toast('Ошибка: ' + msg, true);
    focusInput();
  }

  function onServerNetDrop(st, msg) {
    cancelRaf(st);
    clearPending();
    const t = nowSec();
    if (st.text) {
      state.messages.push({ role: 'assistant', text: st.text, time: t, stopped: true, model: (st.meta && st.meta.model) || '', note: 'Соединение прервалось — сохранена видимая часть ответа.' });
    } else {
      state.messages.push({ role: 'assistant', text: 'Ошибка: ' + msg, error: true, time: t });
    }
    const c = state.chats.find((x) => x.id === (st.meta && st.meta.chat_id || state.activeId));
    if (c) { c.updated_ts = Date.now() / 1000; c.count = state.messages.length; }
    const chatId = st.chatId || state.activeId;
    finishStreamUI();
    renderAll(true);
    toast('Ошибка: ' + msg, true);
    if (chatId) syncAfterStop(chatId, 700, 0);
  }

  function syncAfterStop(chatId, delay, attempt) {
    if (delay == null) delay = 700;
    if (attempt == null) attempt = 0;
    setTimeout(async () => {
      if (state.driver !== 'server' || !chatId) return;
      if (state.busy) { if (attempt < 6) syncAfterStop(chatId, 1200, attempt + 1); return; }
      try {
        const [one, list] = await Promise.all([
          serverApi('/api/chats/' + encodeURIComponent(chatId)),
          serverApi('/api/chats'),
        ]);
        if (state.driver !== 'server') return;
        if (Array.isArray(list && list.chats)) state.chats = list.chats;
        const serverMsgs = one && one.chat && Array.isArray(one.chat.messages) ? one.chat.messages : null;
        const hasReply = serverMsgs && serverMsgs.length && serverMsgs[serverMsgs.length - 1].role === 'assistant';
        if (hasReply) {
          if (state.activeId === chatId) {
            const localLast = state.messages[state.messages.length - 1];
            const srvLast = serverMsgs[serverMsgs.length - 1];
            if (!localLast || localLast.role !== 'assistant' || localLast.text !== srvLast.text || !localLast.stopped) {
              state.messages = mergeLocalImages(chatId, serverMsgs);
              expandedUsers.clear();
              if (state.renamingId !== chatId) renderAll(false);
            }
          }
          renderChatList();
          setDocumentTitle();
          renderContextMeter();
        } else {
          renderChatList();
          setDocumentTitle();
          if (attempt < 5) syncAfterStop(chatId, Math.min(3000, delay * 1.6), attempt + 1);
        }
      } catch (e) { /* тихо: следующий шаг или пользователь сам обновит */ }
    }, delay);
  }

  /* ---- cloud stream ---- */
  function cloudEnsureChat(firstText) {
    const store = state.cloudStore;
    let cid = state.activeId;
    if (!cid || !store.chats[cid]) {
      cid = 'c' + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
      store.chats[cid] = {
        id: cid, title: truncateTitle(firstText), created: nowIso(), updated: nowIso(),
        updated_ts: Date.now() / 1000, messages: [],
      };
      state.activeId = cid;
    }
    const c = store.chats[cid];
    if ((!c.title || c.title === 'Новый чат') && firstText) c.title = truncateTitle(firstText);
    c.updated_ts = Date.now() / 1000;
    c.updated = nowIso();
    store.active = cid;
    state.chats = cloudChatsList(store);
    return c;
  }

  function cloudCommit() {
    const store = state.cloudStore;
    const cid = state.activeId;
    if (!cid || !store.chats[cid]) return;
    const chat = store.chats[cid];
    clearPending();
    chat.messages = state.messages
      .filter((m) => !m.error && (m.role === 'user' || m.role === 'assistant') && (String(m.text || '') !== '' || !!m.image))
      .map(cloudStoreMessage);
    const firstUser = chat.messages.find((m) => m.role === 'user');
    if (firstUser && firstUser.text) chat.title = truncateTitle(firstUser.text);
    chat.updated_ts = Date.now() / 1000;
    chat.updated = nowIso();
    store.active = cid;
    if (!saveCloudStore(store)) {
      // Квота localStorage: убираем старые картинки, тексты чатов сохраняем.
      for (const msg of chat.messages) {
        if (!msg.image) continue;
        delete msg.image; delete msg.imageMeta;
        if (saveCloudStore(store)) break;
      }
    }
    state.chats = cloudChatsList(store);
  }

  function buildCloudPayload(st) {
    const sys = String(state.settings.system_prompt || '').trim() || DEFAULT_SYSTEM_PROMPT;
    const hist = state.messages
      .filter((m) => !m.error && (m.role === 'user' || m.role === 'assistant') && String(m.text || '') !== '')
      .map((m) => ({ role: m.role, content: String(m.text || '') }));
    if (!hist.length || hist[hist.length - 1].role !== 'user') throw new Error('Нет сообщения пользователя для отправки.');
    const last = hist[hist.length - 1];
    if (sys.length + last.content.length > CLOUD_MAX_CHARS) {
      throw new Error('Сообщение вместе с системным промптом не помещается в окно (' + fmtNum(sys.length + last.content.length) + ' из 16 000 символов). Сократи текст.');
    }
    let total = sys.length + last.content.length;
    const kept = [last];
    for (let i = hist.length - 2; i >= 0; i--) {
      const len = hist[i].content.length;
      if (total + len > CLOUD_MAX_CHARS) break;
      kept.unshift(hist[i]);
      total += len;
    }
    while (kept.length && kept[0].role !== 'user') kept.shift();
    const trimmed = hist.length - kept.length;
    const messages = [{ role: 'system', content: sys }].concat(kept);
    const clamp = (v, lo, hi, d) => { const n = Number(v); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; };
    const body = {
      model: CLOUD_MODEL,
      messages,
      stream: true,
      max_tokens: Math.round(clamp(state.settings.max_tokens, 32, 2048, 1024)),
      temperature: clamp(state.settings.temperature, 0, 2, 0.7),
      top_p: clamp(state.settings.top_p, 0.1, 1, 0.9),
    };
    return { body, trimmed, chars: total };
  }

  function friendlyCloudError(e) {
    const m = (e && e.message) || '';
    if (/Failed to fetch|NetworkError|Load failed|network/i.test(m)) {
      return 'Не удалось связаться с сервером (нет интернета или сервис недоступен). Попробуй ещё раз.';
    }
    return m || 'Ошибка соединения.';
  }
  function cloudHttpMessage(status) {
    if (status === 413) return 'Слишком длинный запрос (лимит ≈16 000 символов). Сократи сообщение.';
    if (status === 429) return 'Сервис перегружен или исчерпан лимит запросов. Подожди минуту и попробуй снова.';
    if (status === 401 || status === 403) return 'Запрос отклонён (HTTP ' + status + '). Попробуй позже.';
    if (status >= 500) return 'Сервис временно недоступен (HTTP ' + status + '). Попробуй позже.';
    return 'Ошибка HTTP ' + status + '. Попробуй ещё раз.';
  }

  async function runCloudStream(st) {
    let payload;
    try {
      payload = buildCloudPayload(st);
    } catch (e) {
      onCloudValidationError(st, e.message || 'Некорректный запрос');
      return;
    }
    if (payload.trimmed > 0 && !st.trimmedNotified) {
      st.trimmedNotified = true;
      toast('Самые старые сообщения не отправлены (лимит 16 000 символов).', true);
    }
    state.cloudChars = payload.chars;
    renderContextMeter();

    let res;
    try {
      res = await fetch(CLOUD_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify(payload.body),
        signal: st.controller.signal,
      });
    } catch (e) {
      if (isAbort(e, st)) { onAbort(st); return; }
      onCloudError(st, friendlyCloudError(e));
      return;
    }
    if (!res.ok) { onCloudError(st, cloudHttpMessage(res.status)); return; }

    const ct = (res.headers.get('content-type') || '').toLowerCase();
    if (!ct.includes('text/event-stream')) {
      let content = '';
      try {
        const raw = await res.text();
        try {
          const obj = JSON.parse(raw);
          const ch = (obj.choices || [])[0];
          content = (ch && ch.message && ch.message.content) || obj.text || '';
        } catch (e) { content = raw; }
      } catch (e) {
        if (isAbort(e, st)) { onAbort(st); return; }
        onCloudError(st, friendlyCloudError(e));
        return;
      }
      if (state.stream !== st) return;
      if (st.aborted) { onAbort(st); return; }
      if (content) onDelta(st, String(content));
      if (!st.text) { onCloudError(st, 'Сервис вернул пустой ответ. Попробуй ещё раз.'); return; }
      onCloudDone(st);
      return;
    }

    let buf = '', errText = '';
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).replace(/\r$/, '');
          buf = buf.slice(nl + 1);
          const t = line.trim();
          if (!t || !t.startsWith('data:')) continue;
          const p = t.slice(5).trim();
          if (!p || p === '[DONE]') continue;
          let obj;
          try { obj = JSON.parse(p); } catch (e) { continue; }
          if (obj && obj.error) { errText = (obj.error && obj.error.message) || String(obj.error); continue; }
          const ch = (obj.choices || [])[0];
          if (!ch) continue;
          const d = ch.delta || {};
          if (typeof d.content === 'string' && d.content) onDelta(st, d.content);
        }
      }
    } catch (e) {
      if (isAbort(e, st)) { onAbort(st); return; }
      onCloudError(st, friendlyCloudError(e));
      return;
    }
    if (state.stream !== st) return;
    if (st.aborted) { onAbort(st); return; }
    if (errText) { onCloudError(st, errText); return; }
    if (!st.text) { onCloudError(st, 'Сервис вернул пустой ответ. Попробуй ещё раз.'); return; }
    onCloudDone(st);
  }

  function onCloudValidationError(st, msg) {
    cancelRaf(st);
    restoreSnapshot(st.ctx && st.ctx.snapshot);
    finishStreamUI();
    renderAll(false);
    if (!(st.ctx && st.ctx.isRegenerate) && st.body && st.body.message && !els.input.value.trim()) {
      els.input.value = st.body.message;
      autoGrow();
      updateSendState();
    }
    toast(msg, true);
    focusInput();
  }

  function onCloudDone(st) {
    cancelRaf(st);
    clearPending();
    state.messages.push({ role: 'assistant', text: st.text, time: nowSec() });
    cloudCommit();
    state.contextTokens = Math.round((state.cloudChars || 0) / 4);
    finishStreamUI();
    renderAll(true);
    focusInput();
  }

  function onCloudError(st, msg) {
    cancelRaf(st);
    clearPending();
    const text = st.text ? (st.text + '\n\n**Ошибка:** ' + msg) : ('Ошибка: ' + msg);
    state.messages.push({ role: 'assistant', text, error: true, time: nowSec() });
    cloudCommit();
    finishStreamUI();
    renderAll(true);
    toast('Ошибка: ' + msg, true);
    focusInput();
  }

  function onAbort(st) {
    cancelRaf(st);
    if (state.stream !== st) return; // уже обработано
    clearPending();
    const t = nowSec();
    const text = st.text || '';
    if (st.driver === 'cloud') {
      if (text) state.messages.push({ role: 'assistant', text, time: t, stopped: true });
      cloudCommit();
      finishStreamUI();
      renderAll(true);
      toast(text ? 'Генерация остановлена — видимая часть сохранена' : 'Генерация остановлена');
      focusInput();
      return;
    }
    const cid = st.chatId || (st.meta && st.meta.chat_id) || state.activeId;
    if (text) {
      state.messages.push({ role: 'assistant', text, time: t, stopped: true, model: (st.meta && st.meta.model) || '', note: 'Генерация остановлена — видимая часть сохранена в чате.' });
    }
    const c = state.chats.find((x) => x.id === cid);
    if (c) { c.updated_ts = Date.now() / 1000; c.count = state.messages.length; }
    finishStreamUI();
    renderAll(true);
    toast(text ? 'Генерация остановлена — видимая часть сохранена' : 'Генерация остановлена');
    focusInput();
    if (cid) syncAfterStop(cid, 700, 0);
  }

  /* ------------------------------ settings modal ----------------------- */
  function openModal(el) {
    el.hidden = false;
    setTimeout(() => {
      const first = el.querySelector('input:not([disabled]), textarea:not([disabled]), button');
      if (first) { try { first.focus({ preventScroll: true }); } catch (e) {} }
    }, 40);
  }
  function closeModal(el) { el.hidden = true; }

  function fillSettingsForm() {
    const s = state.settings || {};
    const cloud = state.driver === 'cloud';
    const maxOut = cloud ? 2048 : Number((state.status && state.status.max_output) || 8192);
    els.setTemp.value = s.temperature != null ? Math.round(Number(s.temperature) * 100) / 100 : 0.7;
    els.setTopP.value = s.top_p != null ? Math.round(Number(s.top_p) * 100) / 100 : 0.9;
    els.setTokens.value = s.max_tokens != null ? Math.round(Number(s.max_tokens)) : 1024;
    els.setTokens.min = 32; els.setTokens.max = maxOut;
    els.setSystem.value = s.system_prompt || '';
    els.setSystem.placeholder = 'Например: Отвечай кратко и по делу, используй списки.';
    els.setTemp.disabled = cloud; els.setTopP.disabled = cloud;
    els.setTemp.title = cloud ? 'В онлайн-версии недоступно' : '';
    els.setTopP.title = cloud ? 'В онлайн-версии недоступно' : '';
    els.setTemp.closest('.field').style.opacity = cloud ? '0.6' : '';
    els.setTopP.closest('.field').style.opacity = cloud ? '0.6' : '';
    els.settingsSaveBtn.disabled = false;
  }

  function updateConnectionCard() {
    if (!IS_SITE) { els.connectionCard.hidden = true; return; }
    els.connectionCard.hidden = false;
    const connected = state.driver === 'server' && !!state.serverBase;
    els.connectionStatus.textContent = connected
      ? ('Подключено: ' + state.serverBase)
      : (state.lastConnectError ? 'Сервер не найден' : 'Не подключено');
    els.disconnectServerBtn.hidden = !connected;
    els.connectServerBtn.disabled = !!state.connectBusy;
    els.connectServerBtn.textContent = state.connectBusy ? 'Подключаюсь…' : (connected ? 'Переподключиться' : 'Подключиться');
    if (document.activeElement !== els.serverUrl) {
      let saved = '';
      try { saved = localStorage.getItem(KV.serverUrl) || ''; } catch (e) {}
      els.serverUrl.value = connected ? state.serverBase : (saved || 'http://127.0.0.1:8080');
    }
  }

  function openSettings() {
    fillSettingsForm();
    if (IS_SITE) {
      updateConnectionCard();
      let saved = '';
      try { saved = localStorage.getItem(KV.serverUrl) || ''; } catch (e) {}
      els.serverUrl.value = state.driver === 'server' && state.serverBase ? state.serverBase : (saved || 'http://127.0.0.1:8080');
    }
    renderContextMeter();
    openModal(els.settingsModal);
  }

  async function saveSettings(ev) {
    ev.preventDefault();
    const cloud = state.driver === 'cloud';
    const num = (v) => Number(String(v == null ? '' : v).trim().replace(',', '.'));
    const temp = num(els.setTemp.value), topP = num(els.setTopP.value), tokens = num(els.setTokens.value);
    const system = String(els.setSystem.value || '').trim().slice(0, 4000);
    const maxOut = cloud ? 2048 : Number((state.status && state.status.max_output) || 8192);
    if (!Number.isFinite(tokens) || tokens < 32 || tokens > maxOut) {
      toast('Макс. токенов ответа: число от 32 до ' + maxOut, true); return;
    }
    if (!cloud) {
      if (!Number.isFinite(temp) || temp < 0 || temp > 2) { toast('Температура должна быть от 0 до 2', true); return; }
      if (!Number.isFinite(topP) || topP < 0.1 || topP > 1) { toast('Top-p должен быть от 0.1 до 1', true); return; }
    }
    els.settingsSaveBtn.disabled = true;
    try {
      if (cloud) {
        const next = {
          temperature: Number.isFinite(Number(state.settings.temperature)) ? Number(state.settings.temperature) : 0.7,
          top_p: Number.isFinite(Number(state.settings.top_p)) ? Number(state.settings.top_p) : 0.9,
          max_tokens: Math.round(tokens), system_prompt: system,
        };
        state.settings = next;
        saveCloudSettings(next);
        state.status = cloudStatus();
        closeModal(els.settingsModal);
        toast('Настройки сохранены');
      } else {
        const body = {
          temperature: Math.round(temp * 1000) / 1000,
          top_p: Math.round(topP * 1000) / 1000,
          max_tokens: Math.round(tokens),
          system_prompt: system,
        };
        await saveServerSettings(body);
        closeModal(els.settingsModal);
        toast('Настройки сохранены');
      }
      setContextFromMessages();
      renderContextMeter();
      renderStatus();
      updateSendState();
    } catch (e) {
      toast('Не удалось сохранить настройки: ' + e.message, true);
    } finally {
      els.settingsSaveBtn.disabled = false;
    }
  }

  async function retryBackend() {
    if (state.retryBusy) return;
    state.retryBusy = true;
    renderStatus();
    try {
      const st = await serverApi('/api/backend/retry', { method: 'POST', body: {} });
      applyServerStatus(st);
      if (st && st.ready) { toast('Модель запущена'); focusInput(); }
      else if (!state.pollTimer) startPolling();
    } catch (e) {
      toast('Не удалось перезапустить модель: ' + e.message, true);
    } finally {
      state.retryBusy = false;
      renderStatus();
    }
  }

  /* ------------------------------ connection --------------------------- */
  async function tryConnect(base, sid, timeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => { try { ctrl.abort(); } catch (e) {} }, timeoutMs || 8000);
    try {
      const headers = { Accept: 'application/json' };
      if (sid) headers['X-Minio-Session'] = sid;
      const res = await fetch(base + '/api/status', { method: 'GET', headers, signal: ctrl.signal, cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = await res.json();
      if (!data || typeof data !== 'object' || !('ready' in data)) throw new Error('Это не сервер Minio AI');
      const hs = res.headers.get('X-Minio-Session');
      return { data, sid: (hs && /^[a-f0-9]{32}$/.test(hs)) ? hs : sid };
    } finally { clearTimeout(timer); }
  }

  async function loadServerSession(firstStatus) {
    stopPolling();
    state.localImageCache = {};
    state.ready = false;
    const st = firstStatus || await serverApi('/api/status');
    applyServerStatus(st);
    const chatsData = await serverApi('/api/chats');
    state.chats = Array.isArray(chatsData && chatsData.chats) ? chatsData.chats : [];
    const active = chatsData && chatsData.active && state.chats.some((c) => c.id === chatsData.active) ? chatsData.active : null;
    state.activeId = active;
    state.messages = [];
    if (active) {
      try {
        const sel = await serverApi('/api/chats/' + encodeURIComponent(active) + '/select', { method: 'POST', body: {} });
        applyServerState(sel);
        if (sel && sel.status) applyServerStatus(sel.status);
      } catch (e) { state.activeId = null; state.messages = []; }
    }
    expandedUsers.clear();
    renderAll(false);
    if (state.messages.length) els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    if (state.ready) focusInput();
  }

  async function connectServer(rawUrl, silent) {
    const base = normalizeServerBase(rawUrl);
    if (!base) {
      if (!silent) toast('Некорректный адрес сервера. Пример: http://127.0.0.1:8080', true);
      return false;
    }
    let savedSid = '';
    try { savedSid = localStorage.getItem(KV.serverSid) || ''; } catch (e) {}
    if (!/^[a-f0-9]{32}$/.test(savedSid)) savedSid = '';
    state.connectBusy = true;
    if (!silent) updateConnectionCard();
    try {
      const { data, sid } = await tryConnect(base, savedSid, 8000);
      state.serverBase = base;
      state.serverSid = sid || '';
      state.driver = 'server';
      state.lastConnectError = '';
      try {
        localStorage.setItem(KV.serverUrl, base);
        if (sid) localStorage.setItem(KV.serverSid, sid);
      } catch (e) {}
      await loadServerSession(data);
      if (!silent) {
        closeModal(els.settingsModal);
        toast('Подключено к локальному серверу Minio — нативное внимание 200K');
        focusInput();
      }
      return true;
    } catch (e) {
      state.lastConnectError = (e && e.name === 'AbortError') ? 'сервер не отвечает' : ((e && e.message) || 'нет связи');
      if (!silent) {
        let host = '';
        try { host = new URL(base).hostname; } catch (err) { /* ignore */ }
        const loopback = host === 'localhost' || host === '127.0.0.1' || host === '[::1]' || host === '::1' || host.endsWith('.localhost');
        if (IS_SITE && location.protocol === 'https:' && loopback) {
          toast('Не удалось подключиться к ' + base + '. Проверь, что MinioWeb.exe запущен, и разреши сайту доступ к локальной сети в браузере (значок слева от адреса → «Локальная сеть» → «Разрешить»). Можно также открыть ' + base + ' напрямую.', true);
        } else {
          toast('Не удалось подключиться к ' + base + '. Проверь, что MinioWeb.exe запущен на компьютере, и адрес верный.', true);
        }
      }
      return false;
    } finally {
      state.connectBusy = false;
      if (!silent && IS_SITE) updateConnectionCard();
    }
  }

  function initCloud() {
    if (els.imageModal) closeModal(els.imageModal);
    if (state.imageCloudAbort) { try { state.imageCloudAbort.abort(); } catch (e) {} }
    state.imageCloudAbort = null; state.imageCloudStarting = false;
    stopImagePoll();
    state.imageLast = null; state.imageJob = null; state.imageStatus = null; state.imageStarting = false;
    state.localImageCache = {};
    state.driver = 'cloud';
    state.serverBase = ''; state.serverSid = '';
    stopPolling();
    state.cloudStore = loadCloudStore();
    state.settings = loadCloudSettings();
    state.chats = cloudChatsList(state.cloudStore);
    const active = state.cloudStore.active && state.cloudStore.chats[state.cloudStore.active] ? state.cloudStore.active : null;
    state.activeId = active;
    state.messages = active ? state.cloudStore.chats[active].messages.map((m) => Object.assign({}, m)) : [];
    expandedUsers.clear();
    state.status = cloudStatus();
    state.ready = true;
    if (IS_SITE) updateConnectionCard();
    renderAll(false);
    if (state.messages.length) els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    focusInput();
  }

  function disconnectServer() {
    if (state.busy) { toast('Сначала дождись окончания ответа или останови генерацию', true); return; }
    try { localStorage.removeItem(KV.serverUrl); localStorage.removeItem(KV.serverSid); } catch (e) {}
    state.lastConnectError = '';
    closeModal(els.settingsModal);
    initCloud();
    toast('Отключено от локального сервера');
  }

  async function initServer() {
    state.driver = 'server';
    try {
      await loadServerSession();
    } catch (e) {
      state.ready = false;
      state.status = {
        state: 'error', ready: false, progress: '', error: (e && e.message) || 'Нет связи с сервером',
        version: '2.2.0', codename: 'Жёлтое солнце', settings: state.settings,
      };
      renderAll(false);
      toast('Не удалось связаться с сервером Minio AI: ' + ((e && e.message) || 'ошибка'), true);
    }
  }

  /* ------------------------------ image generator ---------------------- */
  const IMAGE_SUB_DEFAULT = 'Minio Художник · Z-Image Turbo, FLUX.2 Klein 4B, Anima, Illustrious XL v2.0 (SDXL) · только безопасные (SFW) изображения';
  const IMAGE_SUB_CLOUD = 'Minio Художник · Z-Image Turbo, FLUX.2 Klein 4B, Anima, Illustrious XL v2.0 (SDXL) · онлайн через открытые HF Spaces · только SFW';
  const IMAGE_STAGES = {
    loading: 'Запускаю генератор…', sampling: 'Рисую…', vae: 'Декодирую изображение…',
    cancelling: 'Останавливаю…', done: 'Готово', cancelled: 'Отменено', error: 'Ошибка генерации',
  };

  /* ---- SFW-фильтр (та же политика, что и на сервере) ---- */
  const SFW_RU = /(?:^|[^а-яёa-z])(секс[а-яё]*|порн[а-яё]*|эрот[а-яё]*|ню|обнаж[а-яё]*|раздет[а-яё]*|раздева[а-яё]*|интим[а-яё]*|орги[а-яё]*|минет[а-яё]*|член[а-яё]*|вагин[а-яё]*|пенис[а-яё]*|груд[ьия][а-яё]*|сиськ[а-яё]*|попк[аиуе]|ягодиц[а-яё]*|соск[а-яё]*|эрекц[а-яё]*|мастурб[а-яё]*|сперм[а-яё]*|пошл[а-яё]*|разврат[а-яё]*|стриптиз[а-яё]*|проститут[а-яё]*|трахат[а-яё]*|трахн[а-яё]*|пизд[а-яё]*|изнасил[а-яё]*|педофил[а-яё]*|лоли[а-яё]*|фетиш[а-яё]*|бдсм[а-яё]*|хентай[а-яё]*|гол(?:ая|ой|ые|ую|ый|ого|ым|ых)|обезглавл[а-яё]*|расчлен[а-яё]*|трупы?)(?![а-яёa-z])/iu;
  const SFW_EN = /(?:^|[^a-z])(nsfw|nudes?|naked|sex|sexual|sexy|porn[a-z]*|erotic[a-z]*|explicit|hentai|ecchi|lingerie|underwear|panties|bra|bikini|topless|nipples?|breasts?|boobs?|cleavage|genitals?|genitalia|penis|vagina|pussy|cock|dick|orgasm|fetish|bdsm|bondage|stripper|prostitut[a-z]*|rape|incest|loli|shota|seductive|sensual|thong|busty|milf|ahegao|rule34|gore|guro|dismember[a-z]*|snuff|r-?18|xxx)(?![a-z])/i;
  const SFW_AGE = /(?:^|[^0-9a-z])(?:18\+|18\s*plus)(?![0-9a-z])/i;

  function checkSfwJs(text) {
    const s = String(text || '').replace(/ё/g, 'е').replace(/Ё/g, 'Е');
    for (const rx of [SFW_RU, SFW_EN, SFW_AGE]) {
      const m = s.match(rx);
      if (m) {
        const word = String(m[1] || m[0]).replace(/^[^а-яёa-z0-9]+/i, '').trim();
        return {
          ok: false, word,
          error: 'Генератор Minio создаёт только безопасные (SFW) изображения: без эротики, обнажённости, сексуального и жестокого контента (сработало слово «' + word.slice(0, 40) + '»). Опиши другую, безопасную сцену.',
        };
      }
    }
    return { ok: true, word: '', error: '' };
  }

  /* ---- распознавание просьбы «нарисуй …» ---- */
  function extractImagePrompt(raw) {
    let s = String(raw || '').trim();
    s = s.replace(/^(?:(?:пожалуйста|слушай|эй|окей|ок|давай|ну|could you|can you|would you|will you|please)[,\s]+)+/i, '');
    s = s.replace(/^(?:(?:можешь|можете|ты можешь|вы можете)[,\s]+)/i, '');
    s = s.replace(/^(?:нарисуй(?:-ка)?|нарисуйте|нарисуешь|нарисуете|нарисовать|рисуй(?:-ка)?|рисуйте|изобрази(?:те)?|изобразишь|сгенерируй(?:те)?|сгенерируешь|создай(?:те)?|создашь|сделай(?:те)?|сделаешь|покажи(?:те)?|draw|paint|sketch|generate|create|make|show)(?![а-яёa-z])[\s,:-]*/i, '');
    s = s.replace(/^(?:(?:мне|нам|для меня|пожалуйста|me|us|for me|please)[,\s]+)+/i, '');
    const cont = /^(?:картинку|картинка|рисунок|изображение|фото|фотографию|арт|иллюстрацию|постер|открытку|обои|аватар|логотип)(?:\s+|[:—–-]\s*|$)/i;
    if (cont.test(s)) {
      const rest = s.replace(cont, '');
      if (!rest || !/^(?:с|со|про|на|в|во|из|от|для|под|без|о|об)(?![а-яёa-z])/i.test(rest)) s = rest;
    }
    s = s.replace(/^(?:(?:a|an|the)\s+)?(?:image|picture|photo|drawing|illustration|artwork|poster|wallpaper|portrait|landscape|art)\s+(?:of|showing|depicting)\s+/i, '');
    s = s.replace(/^(?:for me|please)[,\s]+/i, '');
    s = s.replace(/^[\s:,\-—–"«»']+|[\s.!?…"»']+$/g, '');
    if (/^(?:пожалуйста|please)$/i.test(s)) s = '';
    if (s.length > 1500) s = s.slice(0, 1500).trim();
    return s;
  }

  function detectImageIntent(text) {
    const raw = String(text || '').trim();
    if (!raw || raw.length > 2500) return null;
    const low = raw.toLowerCase().replace(/ё/g, 'е');
    if (/^(?:как|что|зачем|почему|где|кто|когда|сколько|можно ли|объясни|расскажи|научи|покажи как|подскажи)(?![а-яёa-z])/.test(low)) return null;
    if (/(?:^|\s)(?:не надо|не нужно|не рисуй|не рисуйте|не создавай|не генерируй)(?![а-яёa-z])/.test(low)) return null;
    const lead = '^(?:(?:пожалуйста|слушай|эй|окей|ок|давай|ну)[,\\s]+)*(?:(?:можешь|можете|ты можешь|вы можете|could you|can you|would you|will you)[,\\s]+)?';
    const strongRu = new RegExp(lead + '(?:нарисуй(?:-ка)?|нарисуйте|нарисуешь|нарисуете|нарисовать|рисуй(?:-ка)?|рисуйте|изобрази(?:те)?|изобразишь|сгенерируй(?:те)?|сгенерируешь)(?![а-яёa-z])', 'i');
    const makeRu = new RegExp(lead + '(?:создай(?:те)?|создашь|сделай(?:те)?|сделаешь|покажи(?:те)?)\\s+(?:(?:мне|нам|пожалуйста)[,\\s]+)*(?:картинку|рисунок|изображение|фото|фотографию|арт|иллюстрацию|постер|открытку|обои|аватар|логотип|пейзаж|портрет)(?![а-яёa-z])', 'i');
    const strongEn = new RegExp(lead + '(?:draw|paint|sketch)(?![a-z])', 'i');
    const makeEn = new RegExp(lead + '(?:generate|create|make|show)\\s+(?:(?:me|us|please)[,\\s]+)*(?:(?:an?|the)\\s+)?(?:image|picture|photo|drawing|illustration|artwork|poster|wallpaper|portrait|landscape|art)(?![a-z])', 'i');
    const matched = strongRu.test(raw) || makeRu.test(raw) || strongEn.test(raw) || makeEn.test(raw);
    if (!matched) return null;
    return extractImagePrompt(raw);
  }

  /* ---- онлайн-генерация (облачный режим): открытые Hugging Face Spaces ---- */
  const IMAGE_MODEL_ORDER = ['zimage', 'klein', 'anima', 'illustrious'];
  const CLOUD_IMAGE_MAX_PROMPT = 1500;
  const CLOUD_IMAGE_TIMEOUT_MS = 4 * 60 * 1000;
  const HF_TOKEN_KV = 'minio.hf.token.v1';
  const CLOUD_IMAGE_QUOTA_MSG = 'Бесплатный лимит GPU-запросов Hugging Face на этом адресе исчерпан (без токена — 2 мин GPU в сутки). Попробуй позже, вставь свой бесплатный токен HF в окне «Картинки» → «Токен Hugging Face» (с ним квота 5 мин в сутки на аккаунт) или запусти локальную версию Minio AI — она рисует выбранной моделью на твоём компьютере.';
  const CLOUD_IMAGE_QUOTA_TOKEN_MSG = 'Бесплатный лимит GPU-запросов Hugging Face по твоему токену исчерпан (5 мин GPU в сутки для бесплатного аккаунта; квота обновится через 24 ч после первого запроса). Попробуй позже, замени токен в окне «Картинки» → «Токен Hugging Face» или запусти локальную версию Minio AI — она рисует выбранной моделью на твоём компьютере.';
  const CLOUD_NEG_ANIMA = 'nsfw, nude, naked, explicit, sexual, erotic, lingerie, underwear, cleavage, nipples, genitals, blood, gore, violence, text, watermark, logo, low quality, worst quality, blurry, deformed, extra limbs, bad anatomy';
  const CLOUD_NEG_SDXL = 'worst quality, bad quality, lowres, bad anatomy, nsfw, nude, naked, explicit, sexual, erotic, lingerie, underwear, cleavage, blood, gore, violence, watermark, logo, signature, blurry, deformed, extra limbs';
  const CLOUD_IMAGE_MODELS = {
    zimage: {
      id: 'zimage', name: 'Z-Image Turbo', full: 'Minio Художник · Z-Image Turbo',
      desc: 'Z-Image Turbo · универсальная, быстрая',
      host: 'https://mrfakename-z-image-turbo.hf.space', api: 'generate_image', steps: 9,
      sizes: [
        { size: 768, label: '768×768 · онлайн (~5–10 с)' },
        { size: 1024, label: '1024×1024 · онлайн (~7–15 с)' },
      ],
      build(prompt, size, seed) { return [prompt + ', safe for work, wholesome, no nudity', size, size, 9, seed, false]; },
    },
    klein: {
      id: 'klein', name: 'FLUX.2 Klein 4B', full: 'Minio Художник · FLUX.2 Klein 4B',
      desc: 'FLUX.2 Klein 4B · фотореализм и текст',
      host: 'https://black-forest-labs-flux-2-klein-4b.hf.space', api: 'infer', steps: 4,
      sizes: [
        { size: 768, label: '768×768 · онлайн (~6–15 с)' },
        { size: 1024, label: '1024×1024 · онлайн (~8–20 с)' },
      ],
      build(prompt, size, seed) {
        return [prompt + ', safe for work, wholesome, no nudity', [], 'Distilled (4 steps)', seed, false, size, size, 4, 1.0, false];
      },
    },
    anima: {
      id: 'anima', name: 'Anima', full: 'Minio Художник · Anima',
      desc: 'Anima · аниме-стиль',
      host: 'https://mrfakename-anima-v1.hf.space', api: 'generate', steps: 30,
      sizes: [
        { size: 768, label: '768×768 · онлайн (~8–15 с)' },
        { size: 1024, label: '1024×1024 · онлайн (~12–25 с)' },
      ],
      build(prompt, size, seed) { return [prompt, CLOUD_NEG_ANIMA, size, size, 30, 6.0, 0.0, seed, true]; },
    },
    illustrious: {
      id: 'illustrious', name: 'Illustrious XL v2.0 (SDXL)', full: 'Minio Художник · Illustrious XL v2.0 (SDXL)',
      desc: 'Illustrious XL v2.0 (SDXL) · аниме / SDXL',
      host: 'https://xeldia-illustrious-xl.hf.space', api: 'generate', steps: 28,
      sizes: [
        { size: 1024, label: '1024×1024 · онлайн (~20–40 с)' },
      ],
      build(prompt, size, seed) {
        return ['masterpiece, best quality, safe, ' + prompt, CLOUD_NEG_SDXL, '1024x1024 ( 1:1 )', seed, 28, 5.5, false, [], '', 1.0, null, 0.6, '', 'v2.0', 'euler_a'];
      },
    },
  };

  function cloudImageModel(id) {
    return CLOUD_IMAGE_MODELS[String(id || '').toLowerCase()] || CLOUD_IMAGE_MODELS.zimage;
  }
  function cloudImagePickSize(model, want) {
    const n = Number(want) || 0;
    return model.sizes.some((s) => s.size === n) ? n : model.sizes[0].size;
  }
  function abortError() { const e = new Error('aborted'); e.name = 'AbortError'; return e; }
  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result || ''));
      fr.onerror = () => reject(new Error('Не удалось прочитать картинку'));
      fr.readAsDataURL(blob);
    });
  }
  function imageDataExt(dataUrl) {
    const m = /^data:image\/(png|jpe?g|webp|gif)/i.exec(String(dataUrl || ''));
    if (!m) return 'png';
    const t = m[1].toLowerCase();
    return t === 'jpeg' ? 'jpg' : t;
  }
  /* Выбор модели по словам запроса («нарисуй аниме…» → Anima и т. п.). */
  function pickImageModelByText(text) {
    const s = String(text || '').toLowerCase().replace(/ё/g, 'е');
    if (/(?:illustrious|илюстриус|иллистриус|илюстриос|sdxl|sd-xl|sd xl)/.test(s)) return 'illustrious';
    if (/(?:\banima\b|\banime\b|\bmanga\b|\bchibi\b|\bwaifu\b|аниме|анима\b|анимеш|манга|чиби|вайфу|тян\b|сенпай)/.test(s)) return 'anima';
    if (/(?:\bklein\b|\bflux\b|флюкс|флакс|клайн|клейн|кляйн)/.test(s)) return 'klein';
    if (/(?:\bz-image\b|\bzimage\b|\bz image\b|\bz turbo\b|зимедж|зи-имедж|зет турбо)/.test(s)) return 'zimage';
    return 'zimage';
  }

  /* Токен Hugging Face (необязательно): даёт личную бесплатную квоту 5 мин GPU/сутки вместо общих 2 мин на адрес. */
  function hfToken() {
    try { return String(localStorage.getItem(HF_TOKEN_KV) || '').trim(); } catch (e) { return ''; }
  }
  function setHfToken(tok) {
    try { if (tok) localStorage.setItem(HF_TOKEN_KV, tok); else localStorage.removeItem(HF_TOKEN_KV); } catch (e) { /* ignore */ }
  }
  function maskToken(tok) {
    const t = String(tok || '');
    return t.length > 12 ? (t.slice(0, 6) + '…' + t.slice(-4)) : 'hf_…';
  }
  function cloudSpaceQuotaError() {
    const e = new Error(hfToken() ? CLOUD_IMAGE_QUOTA_TOKEN_MSG : CLOUD_IMAGE_QUOTA_MSG);
    e.code = 'quota';
    return e;
  }
  function cloudSpaceErrorText(raw) {
    const s = String(raw == null ? '' : raw).trim();
    if (!s || s === 'null') return '';
    try {
      const o = JSON.parse(s);
      if (typeof o === 'string') return o.slice(0, 300);
      if (Array.isArray(o)) return o.filter((x) => typeof x === 'string' && x.trim()).join(' ').slice(0, 300);
      return String((o && (o.error || o.message || o.detail)) || '').slice(0, 300);
    } catch (e) {
      return s.replace(/^"+|"+$/g, '').slice(0, 300);
    }
  }
  function cloudSpaceEventError(model, raw) {
    const s = String(raw == null ? '' : raw);
    if (/ZeroGPU|exceeded your ZeroGPU|quota/i.test(s)) return cloudSpaceQuotaError();
    const msg = cloudSpaceErrorText(raw);
    if (/ZeroGPU|exceeded your ZeroGPU|quota|too many requests/i.test(msg)) return cloudSpaceQuotaError();
    if (/content filter|moderation|safety|blocked/i.test(msg)) {
      return new Error('Сервис модели ' + model.name + ' отклонил запрос фильтром безопасности. Опиши другую, безопасную (SFW) сцену.');
    }
    if (!msg) {
      return new Error('Сервис модели ' + model.name + ' вернул ошибку без подробностей — чаще всего это исчерпанный бесплатный лимит GPU-запросов Hugging Face. Попробуй позже, выбери другую модель или запусти локальную версию Minio AI.');
    }
    return new Error('Сервис модели ' + model.name + ' вернул ошибку: ' + msg + '. Попробуй ещё раз, выбери другую модель или запусти локальную версию Minio AI.');
  }
  function cloudSpaceHttpError(model, status, raw) {
    if (/ZeroGPU|exceeded your ZeroGPU|quota/i.test(String(raw || ''))) return cloudSpaceQuotaError();
    if (status === 401 || status === 403) {
      return new Error(hfToken()
        ? 'Hugging Face отклонил токен (HTTP ' + status + '). Проверь токен в окне «Картинки» → «Токен Hugging Face»: нужен действующий токен с доступом Read (или Fine-grained с правом на чтение).'
        : 'Сервис модели ' + model.name + ' запретил доступ (HTTP ' + status + '). Попробуй ещё раз или выбери другую модель.');
    }
    if (status === 429) return new Error('Сервис модели ' + model.name + ' перегружен (HTTP 429). Попробуй ещё раз через минуту или выбери другую модель.');
    if (status === 404 || status === 410) return new Error('Сервис модели ' + model.name + ' больше недоступен (HTTP ' + status + '). Выбери другую модель или запусти локальную версию Minio AI.');
    if (status >= 500) return new Error('Сервис модели ' + model.name + ' временно недоступен (HTTP ' + status + '). Попробуй позже или выбери другую модель.');
    return new Error('Сервис модели ' + model.name + ' не принял запрос (HTTP ' + status + '). Попробуй ещё раз или выбери другую модель.');
  }
  /* Ищем ссылку на файл в ответе Gradio (объект с url/path на любой глубине). */
  function findGradioFileUrl(data) {
    const seen = new Set();
    let fallback = '';
    const stack = [data];
    while (stack.length) {
      const x = stack.pop();
      if (!x || typeof x !== 'object' || seen.has(x)) continue;
      seen.add(x);
      if (Array.isArray(x)) {
        for (let i = x.length - 1; i >= 0; i--) stack.push(x[i]);
        continue;
      }
      if (typeof x.url === 'string' && /^https?:\/\//i.test(x.url)) return x.url;
      if (!fallback && typeof x.path === 'string' && /\.(?:png|jpe?g|webp|gif)(?:$|\?)/i.test(x.path)) fallback = x.path;
      for (const k of Object.keys(x)) {
        const v = x[k];
        if (v && typeof v === 'object') stack.push(v);
      }
    }
    return fallback;
  }
  async function fetchWithTimeout(url, init, ms) {
    const outer = init && init.signal;
    if (outer && outer.aborted) throw abortError();
    const ctrl = new AbortController();
    let timedOut = false;
    const onAbort = () => { try { ctrl.abort(); } catch (e) { /* ignore */ } };
    if (outer) outer.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => { timedOut = true; try { ctrl.abort(); } catch (e) { /* ignore */ } }, ms || 60000);
    try {
      return await fetch(url, Object.assign({}, init || {}, { signal: ctrl.signal }));
    } catch (e) {
      if (outer && outer.aborted) throw abortError();
      if (timedOut) { const te = new Error('timeout'); te.timeout = true; throw te; }
      throw e;
    } finally {
      clearTimeout(timer);
      if (outer) outer.removeEventListener('abort', onAbort);
    }
  }

  /* Вызов Gradio API Hugging Face Space: POST → event_id → GET SSE → event: complete (JSON-массив). */
  async function cloudGradioRun(model, prompt, size, seed, signal) {
    if (signal && signal.aborted) throw abortError();
    const ctrl = new AbortController();
    let timedOut = false;
    const onAbort = () => { try { ctrl.abort(); } catch (e) { /* ignore */ } };
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => { timedOut = true; try { ctrl.abort(); } catch (e) { /* ignore */ } }, CLOUD_IMAGE_TIMEOUT_MS);
    const netErr = () => new Error('Не удалось связаться с сервисом модели ' + model.name + ' на Hugging Face. Проверь интернет и попробуй ещё раз.');
    const timeoutErr = () => new Error('Сервис модели ' + model.name + ' не ответил за ' + Math.round(CLOUD_IMAGE_TIMEOUT_MS / 1000) + ' с. Попробуй ещё раз, выбери другую модель или запусти локальную версию Minio AI.');
    const abortOrTimeout = (e) => {
      if (signal && signal.aborted) return abortError();
      if (timedOut) return timeoutErr();
      if (e && e.name === 'AbortError') return abortError();
      return null;
    };
    try {
      const callUrl = model.host + '/gradio_api/call/' + model.api;
      const token = hfToken();
      const authHeaders = token ? { Authorization: 'Bearer ' + token } : {};
      let res;
      try {
        res = await fetch(callUrl, {
          method: 'POST',
          headers: Object.assign({ 'Content-Type': 'application/json' }, authHeaders),
          body: JSON.stringify({ data: model.build(prompt, size, seed) }),
          signal: ctrl.signal, cache: 'no-store',
        });
      } catch (e) {
        const ae = abortOrTimeout(e); if (ae) throw ae;
        throw netErr();
      }
      if (!res.ok) {
        let raw = ''; try { raw = await res.text(); } catch (e) { /* ignore */ }
        const ae = abortOrTimeout(null); if (ae) throw ae;
        throw cloudSpaceHttpError(model, res.status, raw);
      }
      let ev = null;
      try { ev = await res.json(); } catch (e) {
        const ae = abortOrTimeout(e); if (ae) throw ae;
        throw new Error('Сервис модели ' + model.name + ' вернул неожиданный ответ. Попробуй ещё раз.');
      }
      const eid = ev && ev.event_id;
      if (!eid) {
        const rawErr = JSON.stringify(ev || {});
        if (/ZeroGPU|quota/i.test(rawErr)) throw cloudSpaceQuotaError();
        const msg = ev && (ev.error || ev.detail || ev.message);
        throw new Error('Сервис модели ' + model.name + ' не принял запрос' + (msg ? ': ' + String(msg).slice(0, 240) : '.') + ' Попробуй ещё раз или выбери другую модель.');
      }
      let sres;
      try {
        sres = await fetch(callUrl + '/' + encodeURIComponent(eid), {
          method: 'GET', headers: Object.assign({ Accept: 'text/event-stream' }, authHeaders), signal: ctrl.signal, cache: 'no-store',
        });
      } catch (e) {
        const ae = abortOrTimeout(e); if (ae) throw ae;
        throw netErr();
      }
      if (!sres.ok) {
        let raw = ''; try { raw = await sres.text(); } catch (e) { /* ignore */ }
        const ae = abortOrTimeout(null); if (ae) throw ae;
        throw cloudSpaceHttpError(model, sres.status, raw);
      }
      let buf = '';
      let result = null;
      let errRaw = null;
      const applyBlock = (block) => {
        let name = '';
        const datas = [];
        for (const line of String(block || '').split(/\r?\n/)) {
          if (!line || line.startsWith(':')) continue;
          if (line.startsWith('event:')) name = line.slice(6).trim();
          else if (line.startsWith('data:')) datas.push(line.slice(5).replace(/^ /, ''));
        }
        if (!name && !datas.length) return;
        const dataStr = datas.join('\n');
        if (name === 'error') { errRaw = dataStr; return; }
        if (name === 'complete') {
          try {
            const parsed = JSON.parse(dataStr);
            if (Array.isArray(parsed)) {
              const flat = JSON.stringify(parsed);
              if (/ZeroGPU|exceeded your ZeroGPU/i.test(flat)) errRaw = flat.slice(0, 400);
              else if (/ERROR:\s/.test(flat)) errRaw = flat.slice(0, 400);
              else { result = parsed; errRaw = null; }
            } else errRaw = dataStr;
          } catch (e) { errRaw = dataStr; }
        }
      };
      try {
        if (sres.body && typeof sres.body.getReader === 'function') {
          const reader = sres.body.getReader();
          const dec = new TextDecoder('utf-8');
          for (;;) {
            const step = await reader.read();
            if (step.done) break;
            buf += dec.decode(step.value, { stream: true });
            for (;;) {
              const m = /\r?\n\r?\n/.exec(buf);
              if (!m) break;
              applyBlock(buf.slice(0, m.index));
              buf = buf.slice(m.index + m[0].length);
              if (result !== null || errRaw !== null) break;
            }
            if (result !== null || errRaw !== null) { try { reader.cancel(); } catch (e) { /* ignore */ } break; }
          }
          buf += dec.decode();
          if (result === null && errRaw === null && buf.trim()) applyBlock(buf);
        } else {
          const text = await sres.text();
          for (const block of text.split(/\r?\n\r?\n/)) {
            if (result !== null || errRaw !== null) break;
            applyBlock(block);
          }
        }
      } catch (e) {
        const ae = abortOrTimeout(e); if (ae) throw ae;
        throw new Error('Связь с сервисом модели ' + model.name + ' прервалась. Попробуй ещё раз.');
      }
      if (signal && signal.aborted) throw abortError();
      if (errRaw !== null) throw cloudSpaceEventError(model, errRaw);
      if (!result) throw new Error('Сервис модели ' + model.name + ' не вернул результат. Попробуй ещё раз или выбери другую модель.');
      return result;
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', onAbort);
    }
  }

  async function cloudGenerateImage(prompt, opts) {
    opts = opts || {};
    const model = cloudImageModel(opts.model);
    if (opts.signal && opts.signal.aborted) throw abortError();
    const seed = (opts.seed != null && Number.isFinite(Number(opts.seed)) && Number(opts.seed) >= 0)
      ? Math.floor(Number(opts.seed))
      : Math.floor(Math.random() * 2147483000);
    const size = cloudImagePickSize(model, opts.size);
    const text = String(prompt || '').trim();
    const t0 = Date.now();
    if (opts.onProgress) { try { opts.onProgress('Рисую: ' + model.name + ' на Hugging Face…'); } catch (e) { /* ignore */ } }
    const data = await cloudGradioRun(model, text, size, seed, opts.signal);
    if (opts.signal && opts.signal.aborted) throw abortError();
    const url = findGradioFileUrl(data);
    if (!url) throw new Error('Сервис модели ' + model.name + ' не вернул ссылку на картинку. Попробуй ещё раз.');
    const fileUrl = /^https?:\/\//i.test(url) ? url : (model.host + '/gradio_api/file=' + (url.charAt(0) === '/' ? url : '/' + url));
    let fres;
    try {
      fres = await fetchWithTimeout(fileUrl, { method: 'GET', cache: 'no-store', signal: opts.signal }, 60000);
    } catch (e) {
      if (e && e.name === 'AbortError') throw abortError();
      if (e && e.timeout) throw new Error('Сервис модели ' + model.name + ' не отдал готовую картинку за 60 с. Попробуй ещё раз.');
      throw new Error('Не удалось скачать готовую картинку с сервиса модели ' + model.name + '. Проверь интернет и попробуй ещё раз.');
    }
    if (!fres.ok) throw new Error('Не удалось скачать готовую картинку с сервиса модели ' + model.name + ' (HTTP ' + fres.status + '). Попробуй ещё раз.');
    const ct = (fres.headers.get('content-type') || '').toLowerCase().split(';')[0].trim();
    let mime = ct;
    if (!/^image\//.test(mime)) {
      const extM = /\.(png|jpe?g|webp|gif)(?:$|\?)/i.exec(url) || /\.(png|jpe?g|webp|gif)(?:$|\?)/i.exec(fres.url || '');
      if (extM) mime = 'image/' + extM[1].toLowerCase().replace(/^jpg$/, 'jpeg');
      else mime = 'image/png';
    }
    let typed;
    try {
      const ab = await fres.arrayBuffer();
      if (!ab || ab.byteLength < 64) throw new Error('empty');
      typed = new Blob([ab], { type: mime });
    } catch (e) {
      if (e && e.name === 'AbortError') throw abortError();
      throw new Error('Сервис модели ' + model.name + ' вернул пустую или повреждённую картинку. Попробуй ещё раз.');
    }
    if (opts.signal && opts.signal.aborted) throw abortError();
    const image = await blobToDataUrl(typed);
    if (!/^data:image\//.test(image)) throw new Error('Сервис модели ' + model.name + ' вернул повреждённое изображение.');
    let iw = size, ih = size;
    if (typeof createImageBitmap === 'function') {
      try {
        const bmp = await createImageBitmap(typed);
        iw = Number(bmp.width) || size; ih = Number(bmp.height) || size;
        if (bmp.close) bmp.close();
      } catch (e) {
        throw new Error('Сервис модели ' + model.name + ' вернул повреждённое изображение (не удалось его открыть). Попробуй ещё раз.');
      }
    }
    return {
      image,
      meta: {
        prompt: text, width: iw, height: ih, seed, steps: model.steps,
        model: model.full, model_id: model.id, source: 'cloud',
        elapsed: Math.max(0, Math.round((Date.now() - t0) / 100) / 10),
      },
    };
  }

  /* ---- локальная генерация (MinioWeb) ---- */
  function sleepMs(ms, signal) {
    return new Promise((resolve, reject) => {
      const onAbort = () => { cleanup(); reject(abortError()); };
      const cleanup = () => { clearTimeout(t); if (signal) signal.removeEventListener('abort', onAbort); };
      const t = setTimeout(() => { cleanup(); resolve(); }, ms);
      if (signal) {
        if (signal.aborted) { cleanup(); reject(abortError()); return; }
        signal.addEventListener('abort', onAbort, { once: true });
      }
    });
  }
  async function localGenerateImageJob(prompt, opts) {
    opts = opts || {};
    const signal = opts.signal;
    const body = {
      prompt,
      size: Number(opts.size) === 1024 ? 1024 : 768,
      model: String(opts.model || ''),
      seed: (opts.seed != null && Number.isFinite(Number(opts.seed))) ? Math.floor(Number(opts.seed)) : -1,
    };
    if (opts.steps != null && Number.isFinite(Number(opts.steps))) body.steps = Math.round(Number(opts.steps));
    const start = await serverApi('/api/image/generate', { method: 'POST', body, signal });
    const jobId = start && start.job_id;
    if (!jobId) throw new Error('Генератор не вернул номер задачи');
    state.imageJob = jobId;
    state.imageLast = null;
    const t0 = Date.now();
    while (true) {
      await sleepMs(700, signal);
      if (signal && signal.aborted) throw abortError();
      let st;
      try { st = await serverApi('/api/image/status'); } catch (e) {
        if (signal && signal.aborted) throw abortError();
        throw e;
      }
      if (st && st.busy) {
        state.imageStatus = st;
        if (opts.onProgress) opts.onProgress(st);
        if (Date.now() - t0 > 15 * 60 * 1000) throw new Error('Генерация заняла слишком много времени');
        continue;
      }
      if (st && st.result && st.result.job_id === jobId) {
        state.imageStatus = st; state.imageJob = null; state.imageLast = st.result;
        return st.result;
      }
      if (st && st.stage === 'cancelled') { state.imageJob = null; throw abortError(); }
      if (st && st.error && !st.busy) {
        state.imageJob = null;
        throw new Error(st.error);
      }
      if (Date.now() - t0 > 15 * 60 * 1000) throw new Error('Генерация заняла слишком много времени');
    }
  }

  /* ---- картинка из чата («нарисуй …») ---- */
  function setTypingLabel(row, label) {
    if (!row) return;
    const bubble = row.querySelector('.bubble');
    if (!bubble) return;
    let tx = bubble.querySelector('.typing-text');
    if (!tx) {
      tx = document.createElement('span');
      tx.className = 'typing-text';
      tx.style.marginLeft = '8px'; tx.style.fontSize = '13px'; tx.style.color = 'var(--muted)';
      bubble.appendChild(tx);
    }
    tx.textContent = label || 'Рисую картинку…';
  }

  function finishImageTurn(cloud) {
    state.stream = null; state.controller = null;
    state.busy = false;
    if (cloud) cloudCommit();
    else {
      const c = state.chats.find((x) => x.id === state.activeId);
      if (c) { c.updated_ts = Date.now() / 1000; c.count = state.messages.length; }
    }
    renderAll(true);
    updateSendState();
    focusInput();
  }

  function restoreImageTail(keep) {
    if (!Array.isArray(keep) || !keep.length) return false;
    for (const m of keep) state.messages.push(Object.assign({}, m));
    return true;
  }

  async function runImageGeneration(prompt, raw, keepOnError, prevMeta) {
    const cloud = state.driver === 'cloud';
    const sfw = checkSfwJs(prompt);
    if (!sfw.ok) {
      clearPending();
      if (!restoreImageTail(keepOnError)) state.messages.push({ role: 'assistant', text: sfw.error, error: true, time: nowSec() });
      finishImageTurn(cloud);
      toast('Запрос отклонён: только безопасные (SFW) картинки', true);
      return;
    }
    const ctrl = new AbortController();
    const row = typingNode('Рисую картинку…');
    row.querySelector('.bubble').classList.add('has-typing-label');
    els.messages.appendChild(row);
    const st = { kind: 'image', driver: state.driver, controller: ctrl, aborted: false, row, text: '', chatId: state.activeId };
    state.controller = ctrl;
    state.stream = st;
    scrollToBottom(true);
    try {
      const pm = prevMeta && typeof prevMeta === 'object' ? prevMeta : null;
      const wantSize = pm && Number(pm.width) === 1024
        ? 1024
        : ((/(?:1024|высок\w*\s+качеств|качествен|hd|больш\w+\s+размер)/i.test(String(raw || ''))) ? 1024 : 768);
      let modelId = '';
      if (pm && pm.model_id) modelId = cloud ? (CLOUD_IMAGE_MODELS[pm.model_id] ? pm.model_id : '') : localPickModel(pm.model_id);
      if (!modelId) modelId = pickImageModelByText(String(raw || '') + ' ' + String(prompt || ''));
      let res;
      if (cloud) {
        const cm = cloudImageModel(modelId);
        const size = cloudImagePickSize(cm, wantSize);
        setTypingLabel(row, 'Рисую: ' + cm.name + '…');
        res = await cloudGenerateImage(prompt, {
          model: cm.id, size, seed: -1, signal: ctrl.signal,
          onProgress: (label) => setTypingLabel(row, label),
        });
      } else {
        const lid = localPickModel(modelId);
        const lm = localModelInfo(lid);
        const lsizes = lm && Array.isArray(lm.sizes) ? lm.sizes : [];
        const size = lsizes.length && !lsizes.some((s) => Number(s.size) === wantSize)
          ? Number(lsizes[lsizes.length - 1].size) : wantSize;
        let steps;
        if (pm && pm.model_id === lid && Number(pm.steps) > 0) steps = Number(pm.steps);
        setTypingLabel(row, 'Рисую: ' + ((lm && lm.name) || 'Minio Художник') + '…');
        res = await localGenerateImageJob(prompt, {
          model: lid, size, steps, seed: -1, signal: ctrl.signal,
          onProgress: (s) => setTypingLabel(row, (s && s.stage === 'sampling' && s.progress) ? s.progress : (IMAGE_STAGES[s && s.stage] || 'Рисую картинку…')),
        });
      }
      if (state.stream !== st) return;
      clearPending();
      const userMsg = state.messages.length && state.messages[state.messages.length - 1].role === 'user'
        ? state.messages[state.messages.length - 1] : null;
      const asstMsg = {
        role: 'assistant',
        text: 'Картинка готова: «' + prompt + '»',
        time: nowSec(),
        image: res.image,
        imageMeta: Object.assign({ prompt, model: 'Minio Художник', source: cloud ? 'cloud' : 'local' }, res.meta || {}),
      };
      state.messages.push(asstMsg);
      if (!cloud) cacheLocalImageTurn(state.activeId, userMsg, asstMsg, keepOnError);
      finishImageTurn(cloud);
    } catch (e) {
      if (state.stream !== st) return;
      clearPending();
      if (isAbort(e, st)) {
        if (!restoreImageTail(keepOnError)) state.messages.push({ role: 'assistant', text: 'Генерация картинки остановлена.', time: nowSec(), stopped: true });
        finishImageTurn(cloud);
      } else {
        const msg = (e && e.message) || 'Не удалось создать картинку';
        if (restoreImageTail(keepOnError)) {
          finishImageTurn(cloud);
          toast('Новый вариант не получился: ' + String(msg).replace(/\.+$/, '') + '. Прежняя картинка сохранена.', true);
        } else {
          state.messages.push({ role: 'assistant', text: msg, error: true, time: nowSec() });
          toast('Ошибка: ' + msg, true);
          finishImageTurn(cloud);
        }
      }
    }
  }

  async function sendImageMessage(raw, prompt) {
    state.messages.push({ role: 'user', text: raw, time: nowSec(), pending: true });
    if (state.driver === 'cloud') cloudEnsureChat(raw);
    state.busy = true;
    renderMessages(true);
    updateSendState();
    await runImageGeneration(prompt, raw);
  }

  /* ---- окно генератора картинок ---- */
  function imageSubDefault() { return state.driver === 'cloud' ? IMAGE_SUB_CLOUD : IMAGE_SUB_DEFAULT; }

  /* Список локальных моделей из статуса сервера (полный /api/image/status или краткий из /api/status). */
  function localModelList() {
    for (const st of [state.imageStatus, state.status && state.status.image]) {
      if (st && Array.isArray(st.models) && st.models.length) return st.models;
    }
    return [];
  }
  function localModelInfo(id) {
    if (!id) return null;
    return localModelList().find((m) => m && m.id === id) || null;
  }
  function localPickModel(id) {
    const list = localModelList();
    const avail = list.filter((m) => m && m.available);
    if (id && (!avail.length || avail.some((m) => m.id === id))) return id;
    if (avail.length) return avail[0].id;
    return id || 'zimage';
  }
  function localDefaultModel() {
    const list = localModelList();
    const def = list.find((m) => m && m.default && m.available) || list.find((m) => m && m.available);
    return def ? def.id : 'zimage';
  }
  function defaultCloudModel(entries) {
    const ids = (entries || []).map((m) => m.id);
    return ids.indexOf('zimage') >= 0 ? 'zimage' : (ids[0] || 'zimage');
  }
  function selectedImageModel() {
    const id = els.imageModel ? els.imageModel.value : '';
    if (state.driver === 'cloud') return cloudImageModel(id);
    return localModelInfo(id) || null;
  }

  /* Перестраивает список моделей: онлайн — каталог HF Spaces, локально — модели из статуса сервера. */
  function fillImageModelSelect(cloud) {
    if (!els.imageModel) return;
    const list = cloud ? IMAGE_MODEL_ORDER.map((id) => CLOUD_IMAGE_MODELS[id]) : localModelList();
    const entries = list.length ? list : [{ id: 'zimage', name: 'Z-Image Turbo', desc: 'Z-Image Turbo', available: true }];
    const cur = els.imageModel.value;
    const sig = (cloud ? 'cloud:' : 'local:') + entries.map((m) => m.id + ':' + (m.available === false ? '0' : '1') + ':' + (cloud ? m.desc : (m.desc || m.name || ''))).join('|');
    const validCur = cur && entries.some((m) => m.id === cur && (cloud || m.available !== false));
    if (els.imageModel.dataset.sig === sig && els.imageModel.options.length === entries.length) {
      if (!validCur) {
        els.imageModel.value = cloud ? defaultCloudModel(entries) : localDefaultModel();
        syncImageModelFields(true);
      } else {
        syncImageModelFields(false);
      }
      return;
    }
    els.imageModel.dataset.sig = sig;
    els.imageModel.innerHTML = '';
    for (const m of entries) {
      const o = document.createElement('option');
      o.value = m.id;
      if (cloud) o.textContent = m.desc || m.name;
      else o.textContent = m.available === false ? ((m.name || m.id) + ' · не установлена') : (m.desc || m.name || m.id);
      if (!cloud && m.available === false) o.disabled = true;
      els.imageModel.appendChild(o);
    }
    const want = validCur ? cur : (cloud ? defaultCloudModel(entries) : localDefaultModel());
    const changed = els.imageModel.value !== want;
    els.imageModel.value = want;
    syncImageModelFields(changed);
  }

  /* Размеры/шаги под выбранную модель и режим (онлайн/локально). */
  function syncImageModelFields(resetSteps) {
    if (!els.imageModel) return;
    const cloud = state.driver === 'cloud';
    const model = selectedImageModel();
    if (!model) return;
    const sizes = Array.isArray(model.sizes) ? model.sizes : [];
    if (els.imageSize) {
      const sig = sizes.map((s) => s.size + ':' + (s.label || '')).join('|');
      if (els.imageSize.dataset.sig !== sig) {
        els.imageSize.dataset.sig = sig;
        const prev = Number(els.imageSize.value) || 0;
        els.imageSize.innerHTML = '';
        for (const s of sizes) {
          const o = document.createElement('option');
          o.value = String(s.size);
          o.textContent = s.label || (s.size + '×' + s.size);
          els.imageSize.appendChild(o);
        }
        if (sizes.length && !sizes.some((s) => Number(s.size) === prev)) {
          els.imageSize.value = String(sizes.some((s) => Number(s.size) === 768) ? 768 : sizes[0].size);
        }
      }
    }
    if (els.imageSizeField) els.imageSizeField.hidden = !sizes.length;
    if (els.imagePrompt) els.imagePrompt.maxLength = 1500;
    if (cloud) {
      if (els.imageStepsField) els.imageStepsField.hidden = true;
      return;
    }
    if (els.imageStepsField) els.imageStepsField.hidden = false;
    const lo = Number(model.steps_min) || 6;
    const hi = Number(model.steps_max) || 14;
    let def = Number(model.steps) || 8;
    const so = sizes.find((s) => Number(s.size) === Number(els.imageSize && els.imageSize.value));
    if (so && Number(so.steps) > 0) def = Number(so.steps);
    if (els.imageSteps) {
      els.imageSteps.min = String(lo);
      els.imageSteps.max = String(hi);
      const cur = Number(els.imageSteps.value);
      if (resetSteps || !Number.isFinite(cur) || cur < lo || cur > hi) els.imageSteps.value = String(def);
    }
    const stepsLabel = els.imageStepsField && els.imageStepsField.querySelector('span');
    if (stepsLabel) stepsLabel.innerHTML = 'Шаги <small>(' + lo + '–' + hi + ', по умолчанию ' + def + ')</small>';
  }

  function setImageTokenMsg(text, isError) {
    if (!els.imageTokenMsg) return;
    els.imageTokenMsg.textContent = text || '';
    els.imageTokenMsg.hidden = !text;
    els.imageTokenMsg.classList.toggle('is-error', !!isError);
  }
  function syncImageTokenUi() {
    const tok = hfToken();
    if (els.imageTokenState) {
      els.imageTokenState.textContent = tok
        ? ('задан ' + maskToken(tok) + ' · квота по аккаунту HF (5 мин GPU/сутки бесплатно)')
        : 'не задан · общая квота 2 мин GPU/сутки на адрес';
    }
    if (els.imageToken) els.imageToken.placeholder = tok ? ('сохранён: ' + maskToken(tok) + ' (вставь новый, чтобы заменить)') : 'hf_…';
    if (els.imageTokenClear) els.imageTokenClear.hidden = !tok;
  }
  async function saveImageToken() {
    const raw = String((els.imageToken && els.imageToken.value) || '').trim();
    setImageTokenMsg('', false);
    if (!raw) {
      setImageTokenMsg('Вставь токен Hugging Face (он начинается с hf_…).', true);
      try { els.imageToken.focus(); } catch (e) {}
      return;
    }
    if (!/^hf_[A-Za-z0-9_-]{6,}$/.test(raw)) {
      setImageTokenMsg('Это не похоже на токен Hugging Face: токен начинается с hf_ и состоит из букв, цифр, «_» и «-».', true);
      try { els.imageToken.focus(); } catch (e) {}
      return;
    }
    const btn = els.imageTokenSave;
    if (btn) { btn.disabled = true; btn.textContent = 'Проверяю…'; }
    let who = null;
    let netFail = false;
    try {
      const r = await fetchWithTimeout('https://huggingface.co/api/whoami-v2', {
        method: 'GET', headers: { Authorization: 'Bearer ' + raw }, cache: 'no-store',
      }, 15000);
      if (r.ok) {
        try { who = await r.json(); } catch (e) { who = {}; }
      } else if (r.status === 401 || r.status === 403) {
        setImageTokenMsg('Hugging Face не принял этот токен (HTTP ' + r.status + '). Проверь, что токен скопирован целиком и у него доступ Read (или Fine-grained с правом на чтение).', true);
        return;
      } else {
        netFail = true;
      }
    } catch (e) {
      netFail = true;
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'Сохранить'; }
    }
    setHfToken(raw);
    if (els.imageToken) els.imageToken.value = '';
    syncImageTokenUi();
    if (who && !netFail) {
      const name = String(who.name || (who.user && who.user.name) || '').slice(0, 60);
      setImageTokenMsg('Токен принят' + (name ? ' (' + name + ')' : '') + '. Запросы к Hugging Face теперь идут от твоего аккаунта: бесплатная квота — 5 мин GPU в сутки, она обновляется через 24 ч после первого запроса.', false);
    } else {
      setImageTokenMsg('Токен сохранён в этом браузере, но проверить его сейчас не удалось (нет связи с huggingface.co). Он будет использован при следующей генерации.', true);
    }
  }
  function clearImageToken() {
    setHfToken('');
    if (els.imageToken) els.imageToken.value = '';
    syncImageTokenUi();
    setImageTokenMsg('Токен удалён из этого браузера.', false);
  }

  function configureImageModal() {
    const cloud = state.driver === 'cloud';
    if (els.imageSub) els.imageSub.textContent = imageSubDefault();
    if (els.imageTokenBox) {
      els.imageTokenBox.hidden = !cloud;
      if (!cloud) els.imageTokenBox.open = false;
    }
    syncImageTokenUi();
    fillImageModelSelect(cloud);
  }

  function stopImagePoll() { if (state.imagePoll) { clearTimeout(state.imagePoll); state.imagePoll = null; } }
  function imageShowError(msg) {
    if (!els.imageError) return;
    els.imageError.textContent = msg || '';
    els.imageError.hidden = !msg;
  }
  function applyImageStatus(st) {
    if (!st || !els.imageModal) return;
    state.imageStatus = st;
    if (state.driver === 'server') fillImageModelSelect(false);
    const busy = !!st.busy;
    els.imageGenBtn.disabled = busy || state.imageStarting;
    els.imageGenBtn.textContent = busy ? 'Идёт генерация…' : 'Создать картинку';
    if (busy) {
      els.imageProgress.hidden = false;
      els.imageStage.textContent = (st.stage === 'sampling' && st.progress) ? st.progress : (IMAGE_STAGES[st.stage] || 'Рисую…');
      const pct = Math.max(0, Math.min(100, Number(st.percent) || 0));
      els.imagePercent.textContent = pct + '%';
      els.imageBarWrap.classList.remove('indeterminate');
      els.imageBar.style.width = pct + '%';
      const cancelling = st.stage === 'cancelling';
      els.imageCancelBtn.disabled = cancelling;
      els.imageCancelBtn.hidden = cancelling;
      els.imageNote.textContent = 'Идёт генерация. Чат продолжает работать, но может отвечать медленнее: модель и генератор картинок делят ресурсы компьютера.';
    } else {
      els.imageProgress.hidden = true;
    }
  }

  function imageShowResult(res, note) {
    if (!res || !res.image || !els.imageResult) return;
    state.imageLast = res;
    const m = res.meta || {};
    els.imageOut.src = res.image;
    const parts = [(m.width || '—') + '×' + (m.height || '—')];
    if (m.steps != null) parts.push('шагов: ' + m.steps);
    parts.push('seed: ' + (m.seed != null ? m.seed : '—'));
    if (m.elapsed) parts.push(m.elapsed + ' с');
    parts.push(m.model || 'Minio Художник');
    parts.push(m.source === 'cloud' ? 'онлайн' : 'локально');
    if (note) parts.push(note);
    els.imageMeta.textContent = parts.join(' · ');
    const ext = imageDataExt(res.image);
    els.imageDownload.href = res.image;
    els.imageDownload.download = 'minio-image-' + (m.seed != null ? m.seed : 'image') + '.' + ext;
    els.imageDownload.textContent = 'Скачать ' + ext.toUpperCase();
    els.imageResult.hidden = false;
    try { els.imageResult.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); } catch (e) {}
  }

  function scheduleImagePoll() {
    stopImagePoll();
    state.imagePoll = setTimeout(async () => {
      state.imagePoll = null;
      let st = null;
      try { st = await refreshImageStatus(false); } catch (e) { st = null; }
      if (st && st.busy) { scheduleImagePoll(); return; }
      // Если статус временно не получен, а генерация на сервере могла идти — ещё одна попытка.
      if (!st && state.imageJob) scheduleImagePoll();
    }, 900);
  }

  async function refreshImageStatus(showErrors) {
    if (state.driver !== 'server') return null;
    let st;
    try { st = await serverApi('/api/image/status'); }
    catch (e) {
      if (showErrors) imageShowError('Не удалось получить статус генератора: ' + e.message);
      return null;
    }
    if (state.driver !== 'server') return null;
    applyImageStatus(st);
    if (st.busy) {
      if (!state.imageJob && st.job_id) state.imageJob = st.job_id;
      imageShowError('');
      if (els.imageSub) els.imageSub.textContent = IMAGE_SUB_DEFAULT;
      return st;
    }
    const res = st.result;
    const wantId = state.imageJob;
    if (res && res.image && (!wantId || res.job_id === wantId)) {
      if (!state.imageLast || state.imageLast.job_id !== res.job_id) imageShowResult(res);
      if (wantId === res.job_id) state.imageJob = null;
      imageShowError('');
      if (els.imageSub) els.imageSub.textContent = IMAGE_SUB_DEFAULT;
    } else if (wantId && st.job_id === null) {
      state.imageJob = null;
      if (st.stage === 'cancelled') {
        imageShowError('');
        toast('Генерация отменена');
        if (els.imageResult) els.imageResult.hidden = !state.imageLast;
      } else if (st.error) {
        imageShowError(st.error);
        if (els.imageResult) els.imageResult.hidden = !state.imageLast;
      }
      if (els.imageSub) els.imageSub.textContent = IMAGE_SUB_DEFAULT;
    } else if (state.imageLast) {
      imageShowResult(state.imageLast);
    }
    if (els.imageProgress) els.imageProgress.hidden = true;
    updateImageEntry();
    return st;
  }

  function openImageModal() {
    if (!imageCapable()) {
      toast('Генератор картинок доступен в локальной версии Minio AI — запусти MinioWeb.exe на этом компьютере', true);
      return;
    }
    const cloud = state.driver === 'cloud';
    imageShowError('');
    configureImageModal();
    if (cloud) {
      if (els.imageResult) {
        if (state.imageLast) imageShowResult(state.imageLast, 'сохранено в этой вкладке');
        else els.imageResult.hidden = true;
      }
      if (els.imageProgress) els.imageProgress.hidden = true;
      els.imageGenBtn.disabled = !!state.imageCloudStarting;
      els.imageGenBtn.textContent = state.imageCloudStarting ? 'Идёт генерация…' : 'Создать картинку';
    } else {
      if (state.imageLast && !(state.imageStatus && state.imageStatus.busy)) imageShowResult(state.imageLast, 'сохранено в этой вкладке');
      else if (els.imageResult) els.imageResult.hidden = true;
    }
    openModal(els.imageModal);
    setTimeout(() => { try { els.imagePrompt.focus({ preventScroll: true }); } catch (e) {} }, 80);
    if (!cloud) refreshImageStatus(false).then((st) => { if (st && st.busy) scheduleImagePoll(); });
  }

  async function startCloudImageGenerate() {
    if (state.imageCloudStarting) return;
    const prompt = String(els.imagePrompt.value || '').trim();
    if (prompt.length < 3) {
      imageShowError('Опиши, что нарисовать (минимум 3 символа).');
      toast('Опиши, что нарисовать', true);
      try { els.imagePrompt.focus(); } catch (e) {}
      return;
    }
    if (prompt.length > CLOUD_IMAGE_MAX_PROMPT) {
      imageShowError('Опиши картинку короче: максимум ' + CLOUD_IMAGE_MAX_PROMPT + ' символов.');
      try { els.imagePrompt.focus(); } catch (e) {}
      return;
    }
    const sfw = checkSfwJs(prompt);
    if (!sfw.ok) {
      imageShowError(sfw.error);
      toast('Запрос отклонён SFW-фильтром', true);
      return;
    }
    const cm = cloudImageModel(els.imageModel && els.imageModel.value);
    const size = cloudImagePickSize(cm, els.imageSize && els.imageSize.value);
    if (els.imageSize) els.imageSize.value = String(size);
    let seed = Number(els.imageSeed.value);
    if (!Number.isFinite(seed) || seed < 0) seed = -1; else seed = Math.floor(seed);
    const ctrl = new AbortController();
    state.imageCloudAbort = ctrl;
    state.imageCloudStarting = true;
    imageShowError('');
    els.imageGenBtn.disabled = true;
    els.imageGenBtn.textContent = 'Рисую…';
    if (els.imageResult) els.imageResult.hidden = true;
    els.imageProgress.hidden = false;
    els.imageBarWrap.classList.add('indeterminate');
    els.imageBar.style.width = '';
    els.imageStage.textContent = 'Рисую: ' + cm.name + '…';
    els.imagePercent.textContent = '';
    els.imageCancelBtn.hidden = false;
    els.imageCancelBtn.disabled = false;
    els.imageNote.textContent = 'Модель ' + cm.name + ' (открытый Hugging Face Space): обычно 5–30 секунд. Без токена HF — общая квота 2 мин GPU в сутки на адрес, с бесплатным токеном HF — 5 мин в сутки на аккаунт.';
    try {
      const res = await cloudGenerateImage(prompt, { model: cm.id, size, seed, signal: ctrl.signal });
      state.imageCloudStarting = false;
      state.imageCloudAbort = null;
      els.imageProgress.hidden = true;
      els.imageGenBtn.disabled = false;
      els.imageGenBtn.textContent = 'Создать картинку';
      if (state.driver !== 'cloud') return;
      imageShowError('');
      imageShowResult(res, '');
    } catch (e) {
      state.imageCloudStarting = false;
      state.imageCloudAbort = null;
      els.imageProgress.hidden = true;
      els.imageGenBtn.disabled = false;
      els.imageGenBtn.textContent = 'Создать картинку';
      if (state.driver !== 'cloud') return;
      if (e && e.name === 'AbortError') {
        imageShowError('');
        toast('Генерация остановлена');
        if (els.imageResult) els.imageResult.hidden = !state.imageLast;
      } else {
        const msg = (e && e.message) || 'Не удалось создать картинку';
        imageShowError(msg);
        if (e && e.code === 'quota' && els.imageTokenBox) {
          els.imageTokenBox.open = true;
          syncImageTokenUi();
          setImageTokenMsg(hfToken()
            ? 'Квота по сохранённому токену исчерпана. Можно вставить другой токен HF или подождать обновления квоты (через 24 ч после первого запроса).'
            : 'Без токена квота общая на адрес (2 мин GPU в сутки) и уже израсходована. Вставь бесплатный токен Hugging Face (доступ Read) — с ним квота 5 мин в сутки на твой аккаунт.', true);
        }
        if (els.imageResult) els.imageResult.hidden = !state.imageLast;
      }
    }
  }

  async function startImageGenerate() {
    if (state.driver === 'cloud') { await startCloudImageGenerate(); return; }
    if (state.imageStarting) return;
    const prompt = String(els.imagePrompt.value || '').trim();
    if (prompt.length < 3) {
      imageShowError('Опиши, что нарисовать (минимум 3 символа).');
      toast('Опиши, что нарисовать', true);
      try { els.imagePrompt.focus(); } catch (e) {}
      return;
    }
    const sfw = checkSfwJs(prompt);
    if (!sfw.ok) {
      imageShowError(sfw.error);
      toast('Запрос отклонён SFW-фильтром', true);
      return;
    }
    if (state.imageStatus && state.imageStatus.busy) { toast('Уже идёт генерация — дождись окончания', true); return; }
    const modelId = localPickModel(els.imageModel && els.imageModel.value);
    const lm = localModelInfo(modelId);
    const sizeRaw = Number(els.imageSize && els.imageSize.value);
    const size = sizeRaw === 768 ? 768 : 1024;
    const lo = (lm && Number(lm.steps_min)) || 6;
    const hi = (lm && Number(lm.steps_max)) || 14;
    let steps = Number(els.imageSteps && els.imageSteps.value);
    if (!Number.isFinite(steps)) steps = (lm && Number(lm.steps)) || 8;
    steps = Math.round(Math.min(hi, Math.max(lo, steps)));
    if (els.imageSteps) els.imageSteps.value = steps;
    let seed = Number(els.imageSeed.value);
    if (!Number.isFinite(seed) || seed < 0) seed = -1; else seed = Math.floor(seed);

    state.imageStarting = true;
    imageShowError('');
    els.imageGenBtn.disabled = true;
    els.imageGenBtn.textContent = 'Запускаю…';
    if (els.imageResult) els.imageResult.hidden = true;
    try {
      const data = await serverApi('/api/image/generate', { method: 'POST', body: { prompt, model: modelId, size, steps, seed } });
      state.imageJob = data.job_id || null;
      state.imageLast = null;
      state.imageStarting = false;
      applyImageStatus(data.status || { busy: true, stage: 'loading', percent: 2, sizes: [] });
      if (els.imageProgress) els.imageProgress.hidden = false;
      scheduleImagePoll();
    } catch (e) {
      state.imageStarting = false;
      els.imageGenBtn.disabled = false;
      els.imageGenBtn.textContent = 'Создать картинку';
      imageShowError(e.message || 'Не удалось запустить генерацию');
      if (els.imageResult) els.imageResult.hidden = !state.imageLast;
      toast('Ошибка: ' + (e.message || 'не удалось запустить генерацию'), true);
    }
  }

  async function cancelImageGenerate() {
    if (state.driver === 'cloud') {
      if (state.imageCloudAbort) { try { state.imageCloudAbort.abort(); } catch (e) {} }
      return;
    }
    if (!state.imageStatus || !state.imageStatus.busy) return;
    els.imageCancelBtn.disabled = true;
    try {
      const data = await serverApi('/api/image/cancel', { method: 'POST', body: {} });
      if (data && data.status) applyImageStatus(data.status);
    } catch (e) {
      els.imageCancelBtn.disabled = false;
      toast('Не удалось остановить генерацию: ' + e.message, true);
    }
  }

  function imageAgain() {
    const m = state.imageLast && state.imageLast.meta;
    if (!m) return;
    els.imagePrompt.value = m.prompt || '';
    const cloud = state.driver === 'cloud';
    if (els.imageModel && m.model_id) {
      const mid = String(m.model_id);
      const exists = Array.from(els.imageModel.options).some((o) => o.value === mid && !o.disabled);
      if (exists && (cloud || localModelInfo(mid))) els.imageModel.value = mid;
    }
    syncImageModelFields(false);
    const w = Number(m.width) === 768 ? 768 : (Number(m.width) === 1024 ? 1024 : 0);
    if (w && els.imageSize && Array.from(els.imageSize.options).some((o) => Number(o.value) === w)) {
      els.imageSize.value = String(w);
      if (!cloud) syncImageModelFields(false);
    }
    if (!cloud && els.imageSteps && m.steps) {
      const lo = Number(els.imageSteps.min) || 6;
      const hi = Number(els.imageSteps.max) || 14;
      els.imageSteps.value = String(Math.min(hi, Math.max(lo, Number(m.steps))));
    }
    els.imageSeed.value = '-1';
    if (cloud) startCloudImageGenerate();
    else startImageGenerate();
  }

  /* ------------------------------ updates ------------------------------ */
  let updateBusy = false;
  let swReg = null, swWaiting = null, swRefreshing = false, updateKind = 'server';

  function showUpdateBar(text, kind) {
    updateKind = kind || 'server';
    els.updateText.textContent = text;
    els.updateReloadBtn.textContent = updateKind === 'sw' ? 'Обновить' : 'Обновить страницу';
    els.updateBar.hidden = false;
  }

  async function checkUpdates(manual) {
    if (state.driver !== 'server') {
      if (manual) toast('В онлайн-версии обновление применяется автоматически. Для локальной версии 200K запусти MinioUpdate.bat.');
      return;
    }
    if (updateBusy) return;
    updateBusy = true;
    if (els.checkUpdateBtn) { els.checkUpdateBtn.disabled = true; els.checkUpdateBtn.textContent = 'Проверяю…'; }
    try {
      const info = await serverApi('/api/update/check');
      if (info && info.update_available) {
        const sha = info.latest_commit ? ' (' + info.latest_commit + ')' : '';
        const msg = info.latest_message ? ': ' + info.latest_message : '';
        showUpdateBar('Доступно обновление Minio AI' + sha + msg + '. Запусти MinioUpdate.bat — он обновит файлы и сохранит чаты, память, настройки и модели. Затем обнови страницу.', 'server');
      } else if (info && info.error) {
        if (manual) toast('Не удалось проверить обновления: ' + info.error, true);
      } else if (manual) {
        toast('У тебя уже последняя версия Minio AI' + (info && info.version ? ' (v' + info.version + ')' : ''));
      }
    } catch (e) {
      if (manual) toast('Не удалось проверить обновления: ' + e.message, true);
    } finally {
      updateBusy = false;
      if (els.checkUpdateBtn) { els.checkUpdateBtn.disabled = false; els.checkUpdateBtn.textContent = 'Проверить обновление'; }
    }
  }

  function registerSW() {
    if (!('serviceWorker' in navigator)) return;
    if (!/^https?:$/.test(location.protocol)) return;
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (swRefreshing) { swRefreshing = false; window.location.reload(); }
    });
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('sw.js').then((reg) => {
        swReg = reg;
        if (reg.waiting) { swWaiting = reg.waiting; showUpdateBar('Доступно обновление сайта Minio AI. Нажми «Обновить», чтобы загрузить новую версию.', 'sw'); }
        reg.addEventListener('updatefound', () => {
          const nw = reg.installing;
          if (!nw) return;
          nw.addEventListener('statechange', () => {
            if (nw.state === 'installed' && navigator.serviceWorker.controller) {
              swWaiting = nw;
              showUpdateBar('Доступно обновление сайта Minio AI. Нажми «Обновить», чтобы загрузить новую версию.', 'sw');
            }
          });
        });
      }).catch(() => { /* SW не критичен */ });
    });
  }

  function onUpdateReload() {
    if (updateKind === 'sw' && swWaiting) {
      swRefreshing = true;
      try { swWaiting.postMessage({ type: 'SKIP_WAITING' }); } catch (e) {}
      setTimeout(() => { if (swRefreshing) window.location.reload(); }, 1600);
      return;
    }
    window.location.reload();
  }

  /* ------------------------------ events ------------------------------- */
  function bindEvents() {
    els.menuBtn.addEventListener('click', toggleSidebar);
    els.sidebarClose.addEventListener('click', () => {
      if (isMobile()) { closeMobileSidebar(); return; }
      els.app.classList.add('sidebar-collapsed');
      try { localStorage.setItem(KV.sidebar, '1'); } catch (e) {}
    });
    els.sidebarBackdrop.addEventListener('click', closeMobileSidebar);
    window.addEventListener('resize', () => { if (!isMobile()) closeMobileSidebar(); });

    els.brandHome.addEventListener('click', (ev) => { ev.preventDefault(); newChat(); });
    els.clearBtn.addEventListener('click', newChat);

    els.settingsBtn.addEventListener('click', openSettings);
    els.settingsBtnTop.addEventListener('click', openSettings);
    els.contextBtn.addEventListener('click', openSettings);
    els.contextChip.addEventListener('click', openSettings);
    els.serverBtn.addEventListener('click', () => {
      openSettings();
      if (IS_SITE) setTimeout(() => { try { els.serverUrl.focus(); els.serverUrl.select(); } catch (e) {} }, 80);
    });
    els.connectBtn.addEventListener('click', () => {
      openSettings();
      setTimeout(() => { try { els.serverUrl.focus(); els.serverUrl.select(); } catch (e) {} }, 80);
    });
    els.themeBtn.addEventListener('click', toggleTheme);

    document.querySelectorAll('[data-close]').forEach((b) => {
      b.addEventListener('click', () => { const el = $(b.dataset.close); if (el) closeModal(el); });
    });
    els.settingsModal.addEventListener('mousedown', (ev) => { if (ev.target === els.settingsModal) closeModal(els.settingsModal); });

    els.settingsForm.addEventListener('submit', saveSettings);
    els.checkUpdateBtn.addEventListener('click', () => checkUpdates(true));
    els.connectServerBtn.addEventListener('click', () => { connectServer(els.serverUrl.value, false); });
    els.disconnectServerBtn.addEventListener('click', disconnectServer);
    els.serverUrl.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); connectServer(els.serverUrl.value, false); } });
    els.retryBtn.addEventListener('click', retryBackend);

    if (els.imageBtn) els.imageBtn.addEventListener('click', () => { closeMobileSidebar(); openImageModal(); });
    if (els.imageBtnTop) els.imageBtnTop.addEventListener('click', () => { openImageModal(); });
    if (els.imageGenBtn) els.imageGenBtn.addEventListener('click', startImageGenerate);
    if (els.imageCancelBtn) els.imageCancelBtn.addEventListener('click', cancelImageGenerate);
    if (els.imageAgainBtn) els.imageAgainBtn.addEventListener('click', imageAgain);
    if (els.imageTokenSave) els.imageTokenSave.addEventListener('click', () => { saveImageToken(); });
    if (els.imageTokenClear) els.imageTokenClear.addEventListener('click', clearImageToken);
    if (els.imageToken) {
      els.imageToken.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter') { ev.preventDefault(); saveImageToken(); }
      });
      els.imageToken.addEventListener('input', () => {
        if (els.imageTokenMsg && els.imageTokenMsg.classList.contains('is-error')) setImageTokenMsg('', false);
      });
    }
    if (els.imageModel) els.imageModel.addEventListener('change', () => { imageShowError(''); syncImageModelFields(true); });
    if (els.imageSize) els.imageSize.addEventListener('change', () => { imageShowError(''); syncImageModelFields(true); });
    if (els.imageChips) els.imageChips.addEventListener('click', (ev) => {
      const b = ev.target.closest('.image-chip');
      if (!b) return;
      els.imagePrompt.value = b.dataset.imgPrompt || '';
      imageShowError('');
      try { els.imagePrompt.focus(); } catch (e) {}
    });
    if (els.imagePrompt) els.imagePrompt.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); startImageGenerate(); }
    });
    if (els.imageModal) els.imageModal.addEventListener('mousedown', (ev) => { if (ev.target === els.imageModal) closeModal(els.imageModal); });

    els.updateCloseBtn.addEventListener('click', () => { els.updateBar.hidden = true; });
    els.updateReloadBtn.addEventListener('click', onUpdateReload);

    document.addEventListener('keydown', (ev) => {
      if (ev.key !== 'Escape') return;
      if (els.imageModal && !els.imageModal.hidden) { closeModal(els.imageModal); return; }
      if (!els.settingsModal.hidden) { closeModal(els.settingsModal); return; }
      if (els.app.classList.contains('sidebar-open')) closeMobileSidebar();
    });

    els.suggestions.addEventListener('click', (ev) => {
      const btn = ev.target.closest('.suggestion');
      if (!btn || state.busy || !isReady()) return;
      const prompt = btn.dataset.prompt || '';
      if (!prompt) return;
      els.input.value = prompt;
      autoGrow();
      updateSendState();
      sendMessage();
    });

    els.input.addEventListener('input', () => { autoGrow(); updateSendState(); });
    els.input.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
        if (state.busy) return; // пока идёт ответ, Enter = перенос строки для следующего сообщения
        ev.preventDefault();
        if (els.input.value.trim()) sendMessage();
      }
    });
    els.composer.addEventListener('submit', (ev) => {
      ev.preventDefault();
      if (state.busy) stopStreaming();
      else sendMessage();
    });
  }

  /* ------------------------------ init --------------------------------- */
  async function init() {
    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem(KV.theme) || 'dark'; } catch (e) {}
    applyTheme(savedTheme);
    try {
      if (localStorage.getItem(KV.sidebar) === '1' && !isMobile()) els.app.classList.add('sidebar-collapsed');
    } catch (e) {}

    bindEvents();
    autoGrow();
    updateSendState();

    if (IS_SITE) {
      registerSW();
      let saved = '';
      try { saved = localStorage.getItem(KV.serverUrl) || ''; } catch (e) {}
      let started = false;
      if (saved) started = await connectServer(saved, true);
      if (!started) initCloud();
    } else {
      await initServer();
      if (state.status && !state.status.public && state.ready) setTimeout(() => checkUpdates(false), 3000);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
