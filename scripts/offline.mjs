import { createHash } from 'node:crypto';
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const root = 'dist';
const paths = (await readdir(root, { recursive: true, withFileTypes: true }))
  .filter(entry => entry.isFile() && entry.name !== 'sw.js')
  .map(entry => join(entry.parentPath, entry.name).slice(root.length + 1))
  .sort();

const digest = createHash('sha256');
for (const path of paths) {
  digest.update(path);
  digest.update(await readFile(join(root, path)));
}

const worker = `'use strict';
const CACHE = 'forge-shell-${digest.digest('hex').slice(0, 16)}';
const SCOPE = self.registration.scope;
const SHELL = new Set(${JSON.stringify(['./', ...paths])}.map(path => new URL(path, SCOPE).href));

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll([...SHELL])));
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.filter(name => name.startsWith('forge-shell-') && name !== CACHE).map(name => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET' || !request.url.startsWith(SCOPE)) return;
  const url = new URL(request.url);
  const navigation = request.mode === 'navigate';
  if (!navigation && !SHELL.has(url.href)) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    if (navigation) {
      const shell = await cache.match(new URL('./', SCOPE));
      if (shell) return shell;
      return fetch(request);
    }
    const asset = await cache.match(request);
    return asset || fetch(request);
  })());
});
`;

await writeFile(join(root, 'sw.js'), worker);
