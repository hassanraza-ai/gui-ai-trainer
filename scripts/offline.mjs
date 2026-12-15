import { createHash } from 'node:crypto';
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const root = 'dist';
const index = join(root, 'index.html');
const policy = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' https://scripts.clarity.ms/0.8.82-beta/clarity.js; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' http: https:; worker-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'self'";
const html = await readFile(index, 'utf8');
await writeFile(index, html.replace('<head>', `<head>
    <meta http-equiv="Content-Security-Policy" content="${policy}" />
    <meta name="referrer" content="no-referrer" />`));
const paths = (await readdir(root, { recursive: true, withFileTypes: true }))
  .filter(entry => entry.isFile() && entry.name !== 'sw.js')
  .map(entry => join(entry.parentPath, entry.name).slice(root.length + 1))
  .sort();

const lazy = paths.filter(path => /\.(onnx|wasm)$/.test(path) || /ort-wasm-.*\.mjs$/.test(path) || /^backbones\/(minilm|tinystories)-v1-tokenizer\.json$/.test(path));
const eager = paths.filter(path => !lazy.includes(path));
const digest = createHash('sha256');
for (const path of paths) {
  digest.update(path);
  digest.update(await readFile(join(root, path)));
}

const worker = `'use strict';
const SCOPE = self.registration.scope;
const CACHE_PREFIX = 'forge-shell:' + new URL(SCOPE).pathname + ':';
const RUNTIME_CACHE = 'forge-runtime:' + new URL(SCOPE).pathname;
const CACHE = CACHE_PREFIX + '${digest.digest('hex').slice(0, 16)}';
const LAZY = new Set(${JSON.stringify(lazy)}.map(path => new URL(path, SCOPE).href));
const SHELL = new Set(${JSON.stringify(['./', ...eager])}.map(path => new URL(path, SCOPE).href));

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll([...SHELL])));
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.filter(name => name.startsWith(CACHE_PREFIX) && name !== CACHE).map(name => caches.delete(name)));
    const runtime = await caches.open(RUNTIME_CACHE);
    await Promise.all((await runtime.keys()).filter(request => !LAZY.has(request.url)).map(request => runtime.delete(request)));
    await self.clients.claim();
  })());
});

function isolate(response) {
  if (!response.ok || response.type === 'opaque') return response;
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET' || !request.url.startsWith(SCOPE)) return;
  const url = new URL(request.url);
  if (['oauth2/', 'api/team/'].some(path => url.pathname.startsWith(new URL(path, SCOPE).pathname))) return;
  // Serve the consent-only frame as an asset instead of booting the entire studio inside it.
  const navigation = request.mode === 'navigate' && url.href !== new URL('analytics.html', SCOPE).href;
  const onDemand = LAZY.has(url.href);
  if (!navigation && !onDemand && !SHELL.has(url.href)) return;
  event.respondWith((async () => {
    const cache = await caches.open(onDemand ? RUNTIME_CACHE : CACHE);
    if (navigation) {
      const shell = await cache.match(new URL('./', SCOPE), { ignoreVary: true });
      return isolate(shell ?? await fetch(request));
    }
    const asset = await cache.match(request, { ignoreVary: true });
    if (asset) return isolate(asset);
    const response = await fetch(request);
    if (onDemand && response.ok) {
      try { await cache.put(request, response.clone()); }
      catch { /* Storage quota does not prevent online use. */ }
    }
    return isolate(response);
  })());
});
`;

await writeFile(join(root, 'sw.js'), worker);
