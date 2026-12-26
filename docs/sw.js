/* Minio AI — service worker публичного сайта (GitHub Pages).
 * Обновляет оболочку приложения (HTML/CSS/JS) без потери localStorage:
 * чаты, архив, настройки и тема остаются в браузере.
 * Тяжёлые файлы (модель, onnxruntime, словарь) кладутся в отдельный
 * постоянный кеш и переживают обновления версий.
 */
const VERSION = '2.1.0';
const CACHE_REV = '2';
const APP_CACHE = 'minio-site-' + VERSION + '-r' + CACHE_REV;
const RUNTIME_CACHE = 'minio-site-runtime';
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
  event.waitUntil((async () => {
    const cache = await caches.open(APP_CACHE);
    await cache.addAll(CORE.map((url) => new Request(url, { cache: 'reload' })));
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys
      .filter((key) => key.startsWith('minio-site-') && key !== APP_CACHE && key !== RUNTIME_CACHE)
      .map((key) => caches.delete(key)));
    if (self.registration.navigationPreload) {
      try { await self.registration.navigationPreload.disable(); } catch (e) { /* ignore */ }
    }
    await self.clients.claim();
  })());
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') self.skipWaiting();
});

function isHeavyAsset(url) {
  const p = url.pathname;
  return p.includes('/model/') || p.includes('/vendor/') || p.endsWith('/vocab.json') || p.endsWith('.onnx') || p.endsWith('.wasm');
}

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

  // Модель, ORT/WASM и словарь: cache-first в постоянном runtime-кеше.
  if (isHeavyAsset(url)) {
    event.respondWith((async () => {
      const cached = await caches.match(req);
      if (cached) return cached;
      const resp = await fetch(req);
      if (resp && resp.ok) {
        const cache = await caches.open(RUNTIME_CACHE);
        cache.put(req, resp.clone()).catch(() => {});
      }
      return resp;
    })());
    return;
  }

  // Оболочка приложения: stale-while-revalidate.
  // Важно: event.waitUntil нельзя вызывать после await — только respondWith.
  event.respondWith((async () => {
    const cached = await caches.match(req);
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
