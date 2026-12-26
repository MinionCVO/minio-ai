/* Minio AI Web — статическая версия для GitHub Pages.
 * Модель Minio 88M (ONNX int8) работает прямо в браузере через onnxruntime-web (WASM).
 */
import * as ort from './vendor/ort/ort.wasm.bundle.min.mjs';

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.logLevel = 'error';

const MODEL_URL = './model/model_int8.onnx';
const VOCAB_URL = './vocab.json';
const LAYERS = 12;
const HEADS = 12;
const HEAD_DIM = 64;
const MAX_NEW_TOKENS = 110;
const MAX_CTX = 448;
const TRIM_TO = 280;
const GEN_TEMP = 0.6;
const GEN_TOPK = 20;
const MAX_INPUT_CHARS = 500;

const LS = {
  messages: 'minio.site.messages.v1',
  history: 'minio.site.history.v1',
  theme: 'minio.site.theme',
};

const STAR_SVG = '<svg viewBox="0 0 32 32" width="17" height="17" aria-hidden="true"><path d="M16 2.5c1.3 6.9 5.6 11.2 12.5 12.5C21.6 16.3 17.3 20.6 16 27.5 14.7 20.6 10.4 16.3 3.5 15 10.4 13.7 14.7 9.4 16 2.5Z" fill="currentColor"/></svg>';
const USER_SVG = '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6"/></svg>';
const ARROW_SVG = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
const STOP_SVG = '<span class="stop-square" aria-hidden="true"></span>';

const $ = (id) => document.getElementById(id);
const els = {
  welcome: $('welcome'),
  messages: $('messages'),
  chatScroll: $('chatScroll'),
  composer: $('composer'),
  input: $('input'),
  sendBtn: $('sendBtn'),
  clearBtn: $('clearBtn'),
  themeBtn: $('themeBtn'),
  badge: $('modelBadge'),
  badgeText: $('modelBadgeText'),
  loadPanel: $('loadPanel'),
  loadLabel: $('loadLabel'),
  loadPct: $('loadPct'),
  loadNote: $('loadNote'),
  progress: document.querySelector('.progress'),
  progressBar: $('progressBar'),
  retryBtn: $('retryBtn'),
  suggestions: $('suggestions'),
  toast: $('toast'),
};

const state = {
  messages: [],
  history: [],
  ready: false,
  busy: false,
  stopRequested: false,
  tok: null,
  engine: null,
  cacheValid: false,
  cacheLen: 0,
};

/* ----------------------------- tokenizer ----------------------------- */
const SPLIT_RE = / ?[A-Za-zА-Яа-яЁё]+| ?\d+| ?[^\sA-Za-zА-Яа-яЁё\d]|\s+/g;

class BPETokenizer {
  constructor(obj) {
    this.chars = obj.chars || [];
    this.merges = obj.merges || [];
    this.itos = [];
    this.stoi = new Map();
    for (const c of this.chars) this._add(c);
    for (const m of this.merges) this._add(m[0] + m[1]);
    this.ranks = new Map();
    for (let i = 0; i < this.merges.length; i++) {
      this.ranks.set(this.merges[i][0] + '\u0000' + this.merges[i][1], i);
    }
    this.cache = new Map();
    this.nlId = this.stoi.has('\n') ? this.stoi.get('\n') : 0;
  }
  _add(tok) {
    if (!this.stoi.has(tok)) {
      this.stoi.set(tok, this.itos.length);
      this.itos.push(tok);
    }
  }
  _encodePiece(piece) {
    const cached = this.cache.get(piece);
    if (cached) return cached;
    let tokens = Array.from(piece);
    while (tokens.length >= 2) {
      let bestI = -1;
      let bestR = Infinity;
      for (let i = 0; i < tokens.length - 1; i++) {
        const r = this.ranks.get(tokens[i] + '\u0000' + tokens[i + 1]);
        if (r !== undefined && r < bestR) { bestR = r; bestI = i; }
      }
      if (bestI < 0) break;
      tokens.splice(bestI, 2, tokens[bestI] + tokens[bestI + 1]);
    }
    const ids = [];
    for (const t of tokens) {
      const id = this.stoi.get(t);
      if (id !== undefined) {
        ids.push(id);
      } else {
        for (const ch of t) {
          const j = this.stoi.get(ch);
          if (j !== undefined) ids.push(j);
        }
      }
    }
    if (this.cache.size < 100000) this.cache.set(piece, ids);
    return ids;
  }
  encode(text) {
    const pieces = text.match(SPLIT_RE) || [];
    const ids = [];
    for (const p of pieces) {
      const enc = this._encodePiece(p);
      for (const id of enc) ids.push(id);
    }
    return ids;
  }
  decode(ids) {
    let out = '';
    for (const id of ids) out += (this.itos[id] !== undefined ? this.itos[id] : '\ufffd');
    return out;
  }
}

/* ----------------------------- ONNX engine ---------------------------- */
function makePastTensor() {
  return new ort.Tensor('float32', new Float32Array(0), [LAYERS, 1, HEADS, 0, HEAD_DIM]);
}

class MinioEngine {
  constructor(session) {
    this.session = session;
    this.pastK = makePastTensor();
    this.pastV = makePastTensor();
    this.pos = 0;
    this.logits = null;
  }
  reset() {
    this.pastK = makePastTensor();
    this.pastV = makePastTensor();
    this.pos = 0;
    this.logits = null;
  }
  async feed(tokenId) {
    if (this.pos >= 512) throw new Error('Контекст переполнен (512 токенов)');
    const feeds = {
      input_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(tokenId)]), [1, 1]),
      pos_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(this.pos)]), [1]),
      past_k: this.pastK,
      past_v: this.pastV,
    };
    const out = await this.session.run(feeds);
    this.logits = out.logits.data;
    this.pastK = out.present_k;
    this.pastV = out.present_v;
    this.pos += 1;
  }
}

function sampleNext(logits, temperature, topK) {
  const n = logits.length;
  const vals = new Float32Array(n);
  for (let i = 0; i < n; i++) vals[i] = logits[i];
  const k = Math.max(1, Math.min(topK || n, n));
  const order = new Uint16Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => vals[b] - vals[a]);
  const cutoff = vals[order[k - 1]];
  const invT = 1 / Math.max(temperature, 1e-4);
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    if (vals[i] >= cutoff) {
      vals[i] = vals[i] * invT;
      if (vals[i] > max) max = vals[i];
    } else {
      vals[i] = -Infinity;
    }
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    if (vals[i] > -Infinity) {
      const p = Math.exp(vals[i] - max);
      vals[i] = p;
      sum += p;
    }
  }
  let r = Math.random() * sum;
  for (let i = 0; i < n; i++) {
    r -= vals[i];
    if (r <= 0) return i;
  }
  return order[0];
}

/* ----------------------------- storage ------------------------------- */
function loadState() {
  try {
    const msgs = JSON.parse(localStorage.getItem(LS.messages) || '[]');
    if (Array.isArray(msgs)) {
      state.messages = msgs.filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.text === 'string' && !m.pending);
    }
  } catch (e) { state.messages = []; }
  try {
    const hist = JSON.parse(localStorage.getItem(LS.history) || '[]');
    if (Array.isArray(hist) && hist.every((x) => Number.isInteger(x) && x >= 0 && x < 4096)) {
      state.history = hist.length > MAX_CTX ? hist.slice(-MAX_CTX) : hist;
    }
  } catch (e) { state.history = []; }
}

function persist() {
  try {
    localStorage.setItem(LS.messages, JSON.stringify(state.messages.slice(-80).map((m) => ({ role: m.role, text: m.text, time: m.time }))));
    localStorage.setItem(LS.history, JSON.stringify(state.history.slice(-512)));
  } catch (e) { /* хранилище переполнено или недоступно — не критично */ }
}

/* ----------------------------- UI helpers ----------------------------- */
let toastTimer = null;
function showToast(msg, isError) {
  els.toast.textContent = msg;
  els.toast.classList.toggle('error', !!isError);
  els.toast.hidden = false;
  requestAnimationFrame(() => els.toast.classList.add('show'));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.classList.remove('show');
    setTimeout(() => { els.toast.hidden = true; }, 220);
  }, isError ? 4800 : 2600);
}

function setBadge(kind, text) {
  els.badge.classList.remove('ready', 'error', 'busy');
  if (kind) els.badge.classList.add(kind);
  els.badgeText.textContent = text;
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === 'light' ? 'light' : 'dark';
  try { localStorage.setItem(LS.theme, document.documentElement.dataset.theme); } catch (e) {}
  els.themeBtn.title = document.documentElement.dataset.theme === 'light' ? 'Тёмная тема' : 'Светлая тема';
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function formatText(s) {
  let html = escapeHtml(s);
  html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  return html;
}
function formatTime(ts) {
  try {
    return new Date(ts || Date.now()).toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
  } catch (e) { return ''; }
}

function autoGrow() {
  els.input.style.height = 'auto';
  els.input.style.height = Math.min(els.input.scrollHeight || 24, 180) + 'px';
}

function updateSendState() {
  const hasText = els.input.value.trim().length > 0;
  els.input.disabled = !state.ready;
  if (state.busy) {
    els.sendBtn.disabled = false;
    els.sendBtn.classList.add('stop');
    els.sendBtn.title = 'Остановить генерацию';
    els.sendBtn.innerHTML = STOP_SVG;
  } else {
    els.sendBtn.disabled = !state.ready || !hasText;
    els.sendBtn.classList.remove('stop');
    els.sendBtn.title = 'Отправить';
    els.sendBtn.innerHTML = ARROW_SVG;
  }
}

function focusInput() {
  if (state.ready && window.matchMedia('(min-width: 641px)').matches) {
    try { els.input.focus({ preventScroll: true }); } catch (e) {}
  }
}

function scrollBottom(smooth) {
  const el = els.chatScroll;
  if (smooth) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  else el.scrollTop = el.scrollHeight;
}

/* ----------------------------- message UI ----------------------------- */
function messageNode(m, idx) {
  const row = document.createElement('div');
  row.className = 'msg ' + m.role;
  row.dataset.index = String(idx);

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.innerHTML = m.role === 'assistant' ? STAR_SVG : USER_SVG;

  const body = document.createElement('div');
  body.className = 'msg-body';

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  const name = document.createElement('span');
  name.textContent = m.role === 'assistant' ? 'Минио' : 'Ты';
  const time = document.createElement('span');
  time.textContent = formatTime(m.time);
  meta.append(name, time);

  const bubble = document.createElement('div');
  bubble.className = 'bubble' + (m.pending ? ' pending' : '');
  const textEl = document.createElement('span');
  textEl.className = 'msg-text';
  if (m.pending) {
    if (m.text) {
      textEl.textContent = m.text;
    } else {
      const dots = document.createElement('span');
      dots.className = 'typing-dots';
      dots.innerHTML = '<i></i><i></i><i></i>';
      textEl.appendChild(dots);
    }
  } else {
    textEl.innerHTML = formatText(m.text);
  }
  bubble.appendChild(textEl);
  body.append(meta, bubble);

  if (m.role === 'assistant' && !m.pending && m.text) {
    const actions = document.createElement('div');
    actions.className = 'msg-actions';
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'copy-btn';
    copy.dataset.copy = String(idx);
    copy.textContent = 'Копировать';
    actions.appendChild(copy);
    body.appendChild(actions);
  }

  row.append(avatar, body);
  return row;
}

function renderMessages() {
  const frag = document.createDocumentFragment();
  state.messages.forEach((m, i) => frag.appendChild(messageNode(m, i)));
  els.messages.replaceChildren(frag);
  els.welcome.hidden = state.messages.length > 0;
  updateSendState();
}

function updateLiveBubble(index, msg) {
  const row = els.messages.querySelector('.msg[data-index="' + index + '"]');
  if (!row) return;
  const textEl = row.querySelector('.msg-text');
  if (!textEl) return;
  textEl.textContent = msg.text;
  scrollBottom(false);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (e2) { return false; }
  }
}

/* ----------------------------- loading ------------------------------- */
function updateDownloadUI(received, total) {
  const mb = (received / 1048576).toFixed(1);
  if (total > 0) {
    const pct = Math.max(0, Math.min(100, (received / total) * 100));
    els.loadLabel.textContent = 'Скачиваю модель 88M: ' + mb + ' из ' + (total / 1048576).toFixed(1) + ' МБ';
    els.loadPct.textContent = Math.round(pct) + '%';
    els.progressBar.style.width = pct.toFixed(1) + '%';
    els.progress.classList.remove('indeterminate');
  } else {
    els.loadLabel.textContent = 'Скачиваю модель 88M: ' + mb + ' МБ';
    els.loadPct.textContent = '';
    els.progress.classList.add('indeterminate');
  }
}

async function fetchModelWithProgress(url, onProgress) {
  const resp = await fetch(url, { cache: 'force-cache' });
  if (!resp.ok) throw new Error('Не удалось скачать модель (HTTP ' + resp.status + ')');
  const total = Number(resp.headers.get('content-length')) || 0;
  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    onProgress(buf.byteLength, total || buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  let lastUpdate = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const now = performance.now();
    if (now - lastUpdate > 80 || (total && received >= total)) {
      lastUpdate = now;
      onProgress(received, total);
    }
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.byteLength; }
  onProgress(received, total || received);
  return out.buffer;
}

async function boot() {
  state.ready = false;
  state.cacheValid = false;
  els.loadPanel.classList.remove('done', 'error');
  els.retryBtn.hidden = true;
  els.progressBar.style.width = '0%';
  els.progress.classList.add('indeterminate');
  els.loadLabel.textContent = 'Загрузка модели…';
  els.loadPct.textContent = '';
  els.loadNote.textContent = 'Первый запуск скачивает ~97 МБ (модель 88M в int8). Дальше браузер берёт её из кеша.';
  setBadge('busy', 'Загрузка…');
  updateSendState();

  try {
    if (!('WebAssembly' in window)) throw new Error('Браузер не поддерживает WebAssembly');
    const vocabPromise = fetch(VOCAB_URL).then((r) => {
      if (!r.ok) throw new Error('Не удалось загрузить словарь (HTTP ' + r.status + ')');
      return r.json();
    });
    const modelPromise = fetchModelWithProgress(MODEL_URL, updateDownloadUI);
    const [vocabObj, modelBuf] = await Promise.all([vocabPromise, modelPromise]);

    els.progress.classList.remove('indeterminate');
    els.progressBar.style.width = '100%';
    els.loadLabel.textContent = 'Запускаю модель в браузере…';
    els.loadPct.textContent = '100%';

    // Даём браузеру перерисовать прогресс перед компиляцией WASM.
    await new Promise((r) => setTimeout(r, 30));
    const session = await ort.InferenceSession.create(modelBuf, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.tok = new BPETokenizer(vocabObj);
    state.engine = new MinioEngine(session);
    state.ready = true;
    state.cacheValid = false;

    els.loadPanel.classList.add('done');
    setBadge('ready', 'Minio 88M · готов');
    renderMessages();
    updateSendState();
    focusInput();
  } catch (err) {
    console.error('[Minio AI]', err);
    state.ready = false;
    setBadge('error', 'Ошибка загрузки');
    els.loadPanel.classList.add('error');
    els.progress.classList.remove('indeterminate');
    els.progressBar.style.width = '0%';
    els.loadLabel.textContent = 'Не удалось загрузить модель';
    els.loadPct.textContent = '';
    els.loadNote.textContent = (err && err.message ? err.message : String(err)) + '. Проверь интернет и нажми «Попробовать снова».';
    els.retryBtn.hidden = false;
    updateSendState();
  }
}

/* ----------------------------- generation ----------------------------- */
async function prepareCacheAndFeed(promptIds) {
  const engine = state.engine;
  let budget = MAX_CTX - promptIds.length - 1;
  if (budget <= 0) {
    budget = 0;
    promptIds = promptIds.slice(-(MAX_CTX - 1));
  }
  let hist = state.history;
  const tooLong = hist.length + promptIds.length > MAX_CTX;
  const needsRebuild = !state.cacheValid || state.cacheLen !== state.history.length || tooLong;
  if (needsRebuild) {
    if (hist.length > budget) hist = budget > 0 ? hist.slice(-Math.min(budget, TRIM_TO)) : [];
    else if (tooLong && hist.length > budget) hist = hist.slice(-budget);
    // если истории слишком много — оставляем последние TRIM_TO токенов
    if (hist.length > TRIM_TO && tooLong) hist = hist.slice(-Math.min(TRIM_TO, budget));
    state.history = hist;
    engine.reset();
    for (const id of hist) await engine.feed(id);
    state.cacheValid = true;
    state.cacheLen = hist.length;
  }
  for (const id of promptIds) {
    await engine.feed(id);
    state.history.push(id);
  }
  state.cacheLen = state.history.length;
}

async function sendMessage(rawText) {
  if (!state.ready || state.busy) return;
  let text = (rawText || '').trim();
  if (!text) return;
  if (text.length > MAX_INPUT_CHARS) text = text.slice(0, MAX_INPUT_CHARS);
  if (!state.tok || !state.engine) return;

  state.busy = true;
  state.stopRequested = false;
  const now = Date.now();
  const userMsg = { role: 'user', text, time: now };
  const asstMsg = { role: 'assistant', text: '', time: now, pending: true };
  state.messages.push(userMsg, asstMsg);
  const asstIndex = state.messages.length - 1;

  els.input.value = '';
  autoGrow();
  renderMessages();
  updateSendState();
  scrollBottom(true);

  try {
    const tok = state.tok;
    const engine = state.engine;
    const nlId = tok.nlId;
    const promptIds = tok.encode('> ' + text + '\n<');
    await prepareCacheAndFeed(promptIds);
    if (state.stopRequested) throw new Error('__stopped__');

    let replyText = '';
    const maxNew = Math.min(MAX_NEW_TOKENS, Math.max(0, 512 - state.history.length - 1));
    for (let i = 0; i < maxNew; i++) {
      if (state.stopRequested) break;
      const next = sampleNext(engine.logits, GEN_TEMP, GEN_TOPK);
      if (next === nlId) break;
      const piece = tok.itos[next] !== undefined ? tok.itos[next] : '\ufffd';
      replyText += piece;
      asstMsg.text = replyText;
      updateLiveBubble(asstIndex, asstMsg);
      await engine.feed(next);
      state.history.push(next);
      state.cacheLen = state.history.length;
      await new Promise((r) => setTimeout(r, 0));
    }

    // Завершаем реплику переводом строки в истории (как в chat.py).
    if (engine.pos < 512) {
      await engine.feed(nlId);
      state.history.push(nlId);
      state.cacheLen = state.history.length;
    }
    let finalText = replyText.trim();
    if (!finalText) {
      finalText = state.stopRequested
        ? 'Генерация остановлена.'
        : 'Я не знаю, что ответить. Спроси что-нибудь попроще.';
    }
    asstMsg.text = finalText;
    asstMsg.time = Date.now();
    delete asstMsg.pending;
  } catch (err) {
    console.error('[Minio AI] generation error', err);
    state.cacheValid = false;
    asstMsg.time = Date.now();
    delete asstMsg.pending;
    if (err && err.message === '__stopped__') {
      asstMsg.text = 'Генерация остановлена.';
    } else {
      asstMsg.text = 'Ошибка: ' + (err && err.message ? err.message : String(err)) + '. Попробуй ещё раз.';
      showToast('Не получилось сгенерировать ответ', true);
    }
  } finally {
    state.busy = false;
    state.stopRequested = false;
    persist();
    renderMessages();
    scrollBottom(false);
    updateSendState();
    focusInput();
  }
}

/* ----------------------------- events -------------------------------- */
function bindEvents() {
  els.composer.addEventListener('submit', (e) => {
    e.preventDefault();
    if (state.busy) {
      state.stopRequested = true;
      return;
    }
    const text = els.input.value.trim();
    if (!text) return;
    sendMessage(text);
  });

  els.input.addEventListener('input', () => {
    autoGrow();
    updateSendState();
  });

  els.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (state.busy) {
        state.stopRequested = true;
        return;
      }
      const text = els.input.value.trim();
      if (text) sendMessage(text);
    }
  });

  els.sendBtn.addEventListener('click', () => {
    if (state.busy) {
      state.stopRequested = true;
      // submit не нужен: остановка обрабатывается здесь
      els.sendBtn.blur();
    }
  });

  els.suggestions.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-prompt]');
    if (!btn) return;
    if (!state.ready) { showToast('Модель ещё загружается…'); return; }
    if (state.busy) { showToast('Минио ещё отвечает…'); return; }
    sendMessage(btn.dataset.prompt);
  });

  els.messages.addEventListener('click', async (e) => {
    const btn = e.target.closest('.copy-btn');
    if (!btn) return;
    const idx = Number(btn.dataset.copy);
    const msg = state.messages[idx];
    if (!msg) return;
    const ok = await copyText(msg.text);
    showToast(ok ? 'Ответ скопирован' : 'Не удалось скопировать', !ok);
  });

  els.clearBtn.addEventListener('click', () => {
    if (state.busy) { showToast('Сначала останови генерацию'); return; }
    state.messages = [];
    state.history = [];
    state.cacheValid = false;
    state.cacheLen = 0;
    if (state.engine) state.engine.reset();
    persist();
    renderMessages();
    els.chatScroll.scrollTop = 0;
    focusInput();
    showToast('Новый чат начат');
  });

  els.themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    applyTheme(cur === 'light' ? 'dark' : 'light');
  });

  els.retryBtn.addEventListener('click', () => {
    if (!state.ready) boot();
  });
}

function init() {
  applyTheme(localStorage.getItem(LS.theme) || 'dark');
  loadState();
  bindEvents();
  renderMessages();
  autoGrow();
  updateSendState();
  if (!state.messages.length) els.welcome.hidden = false;
  boot();
}

init();
