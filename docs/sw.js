/* Minio AI вЂ” service worker РїСѓР±Р»РёС‡РЅРѕРіРѕ СЃР°Р№С‚Р° (GitHub Pages).
 * РћР±РЅРѕРІР»СЏРµС‚ РѕР±РѕР»РѕС‡РєСѓ РїСЂРёР»РѕР¶РµРЅРёСЏ (HTML/CSS/JS) Р±РµР· РїРѕС‚РµСЂРё localStorage:
 * С‡Р°С‚С‹, РЅР°СЃС‚СЂРѕР№РєРё Рё С‚РµРјР° РѕСЃС‚Р°СЋС‚СЃСЏ РІ Р±СЂР°СѓР·РµСЂРµ.
 * РўСЏР¶С‘Р»Р°СЏ Р±СЂР°СѓР·РµСЂРЅР°СЏ РјРѕРґРµР»СЊ 88M (ONNX) Р±РѕР»СЊС€Рµ РЅРµ РёСЃРїРѕР»СЊР·СѓРµС‚СЃСЏ: СЃР°Р№С‚ 2.2 вЂ”
 * СЌС‚Рѕ Р»С‘РіРєРёР№ РёРЅС‚РµСЂС„РµР№СЃ РІ РґСѓС…Рµ DeepSeek/ChatGPT, РєРѕС‚РѕСЂС‹Р№ СЂР°Р±РѕС‚Р°РµС‚ СЃ
 * РѕР±Р»Р°С‡РЅРѕР№ РјРѕРґРµР»СЊСЋ РёР»Рё СЃ Р»РѕРєР°Р»СЊРЅС‹Рј СЃРµСЂРІРµСЂРѕРј Minio (РЅР°С‚РёРІРЅС‹Рµ 200K).
 */
const VERSION = '2.2.0';
const CACHE_REV = '11';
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
  // РќРѕРІС‹Р№ SW СЃСЂР°Р·Сѓ СЃС‚Р°РЅРѕРІРёС‚СЃСЏ Р°РєС‚РёРІРЅС‹Рј, С‡С‚РѕР±С‹ РЅРµ Р¶РґР°С‚СЊ Р·Р°РєСЂС‹С‚РёСЏ РІРєР»Р°РґРѕРє.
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
  // Р•СЃР»Рё Сѓ РїРѕР»СЊР·РѕРІР°С‚РµР»СЏ Р±С‹Р»Р° СЃС‚Р°СЂР°СЏ РѕР±РѕР»РѕС‡РєР° (СЃС‚Р°СЂС‹Р№ РєРµС€) вЂ” РѕРґРёРЅ СЂР°Р·
  // РїРµСЂРµР·Р°РіСЂСѓР¶Р°РµРј РѕС‚РєСЂС‹С‚С‹Рµ РІРєР»Р°РґРєРё, С‡С‚РѕР±С‹ РѕРЅРё РїРѕР»СѓС‡РёР»Рё СЃРІРµР¶РёРµ HTML/JS/CSS.
  // navigate РЅРµ Р±Р»РѕРєРёСЂСѓРµС‚ activate (РёРЅР°С‡Рµ РІРѕР·РјРѕР¶РµРЅ deadlock).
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

  // РЎС‚СЂР°РЅРёС†С‹: СЃРЅР°С‡Р°Р»Р° СЃРµС‚СЊ (СЃРІРµР¶РёР№ index.html), РїСЂРё РѕС„Р»Р°Р№РЅРµ вЂ” РєРµС€.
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

  // РћР±РѕР»РѕС‡РєР° РїСЂРёР»РѕР¶РµРЅРёСЏ: stale-while-revalidate.
  // Р’Р°Р¶РЅРѕ: event.waitUntil РЅРµР»СЊР·СЏ РІС‹Р·С‹РІР°С‚СЊ РїРѕСЃР»Рµ await вЂ” С‚РѕР»СЊРєРѕ respondWith.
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
