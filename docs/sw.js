/* Minio AI — service worker публичного сайта (GitHub Pages).
 * Обновляет оболочку приложения (HTML/CSS/JS) без потери localStorage:
 * чаты, настройки и тема остаются в браузере.
 * Тяжёлая браузерная модель 88M (ONNX) больше не используется: сайт 2.2 —
 * это лёгкий интерфейс в духе DeepSeek/ChatGPT, который работает с
 * облачной моделью или с локальным сервером Minio (нативные 200K).
 */
const VERSION = '2.2.0';
const CACHE_REV = '8';
const APP_CACHE = 'minio-site-' + VERSION + '-r' + CACHE_REV;
const CORE = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './avatar.svg',
  './favicon.svg',
  './manifest.webmanifest',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/maskable-512.png',
];

self.addEventListener('install', (event) => {
  // Новый SW сразу становится активным, чтобы не ждать закрытия вкладок.
  self.skipWaiting();
  event.waitUntil((async () => {
    const cache = await caches.open(APP_CACHE);
    await cache.addAll(CORE.map((url) => new Request(url, { cache: 'reload' })));
  })());
});

self.addEventListener('activate', (event) => {
  let hadStale = false;
  const ready = (async () => {
    const keys = await caches.keys();
    const stale = keys.filter((key) => key.startsWith('minio-site-') && key !== APP_CACHE);
    hadStale = stale.length > 0;
    await Promise.all(stale.map((key) => caches.delete(key)));
    if (self.registration.navigationPreload) {
      try { await self.registration.navigationPreload.disable(); } catch (e) { /* ignore */ }
    }
    await self.clients.claim();
  })();
  event.waitUntil(ready);
  // Если у пользователя была старая оболочка (старый кеш) — один раз
  // перезагружаем открытые вкладки, чтобы они получили свежие HTML/JS/CSS.
  // navigate не блокирует activate (иначе возможен deadlock).
  ready.then(async () => {
    if (!hadStale) return;
    try {
      const wins = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
      for (const client of wins) {
        try { client.navigate(client.url).catch(() => {}); } catch (e) { /* ignore */ }
      }
    } catch (e) { /* ignore */ }
  }).catch(() => {});
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') self.skipWaiting();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.headers.has('range')) return;

  // Страницы: сначала сеть (свежий index.html), при офлайне — кеш.
  if (req.mode === 'navigate') {
    event.respondWith((async () => {
      try {
        const fresh = await fetch(req, { cache: 'no-store' });
        if (fresh && fresh.ok) {
          const cache = await caches.open(APP_CACHE);
          cache.put('./index.html', fresh.clone()).catch(() => {});
        }
        return fresh;
      } catch (e) {
        const cache = await caches.open(APP_CACHE);
        return (await cache.match('./index.html')) || (await cache.match('./')) || Response.error();
      }
    })());
    return;
  }

  // Оболочка приложения: stale-while-revalidate.
  // Важно: event.waitUntil нельзя вызывать после await — только respondWith.
  event.respondWith((async () => {
    const cached = await caches.match(req, { ignoreSearch: req.destination === 'script' || req.destination === 'style' });
    const network = fetch(req).then((resp) => {
      if (resp && resp.ok) {
        const copy = resp.clone();
        caches.open(APP_CACHE).then((c) => c.put(req, copy)).catch(() => {});
      }
      return resp;
    }).catch(() => null);
    if (cached) {
      network.catch(() => {});
      return cached;
    }
    const fresh = await network;
    return fresh || Response.error();
  })());
});
