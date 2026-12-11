import { createHash } from 'node:crypto';
import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import tinyStories from '../src/lora-browser/model-manifest.json' with { type: 'json' };
import manifest from '../src/text/minilm-manifest.json' with { type: 'json' };

const hash = bytes => createHash('sha256').update(bytes).digest('hex');

for (const file of [manifest.model, manifest.tokenizer, tinyStories.model, tinyStories.tokenizer]) {
  const destination = new URL(`../public/backbones/${file.name}`, import.meta.url);
  const present = await readFile(destination).catch(error => {
    if (error.code !== 'ENOENT') throw error;
  });
  if (present?.byteLength === file.bytes && hash(present) === file.sha256) continue;
  process.stdout.write(`Downloading ${file.name}…\n`);
  const response = await fetch(file.url, { signal: AbortSignal.timeout(300_000) });
  if (!response.ok) throw new Error(`Could not download ${file.name} (HTTP ${response.status}).`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.byteLength !== file.bytes || hash(bytes) !== file.sha256) throw new Error(`${file.name} failed its integrity check.`);
  const temporary = new URL(`${destination.href}.${process.pid}.tmp`);
  try {
    await writeFile(temporary, bytes);
    await rename(temporary, destination);
  } finally { await rm(temporary, { force: true }); }
}
