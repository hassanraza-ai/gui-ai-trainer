import { readFile, readdir, stat } from 'node:fs/promises';
import { basename, dirname, extname, join } from 'node:path';
import { projectAssets, readBundle } from '../../src/data/bundle';
import { datasetHealth, encodedImage, parseJsonLinesTable, parseTable, splitDataset, storeTable } from '../../src/data/dataset';
import { digest } from '../../src/data/db';
import { parseProject } from '../../src/data/schema';
import { makeLabel, uid, type Project } from '../../src/domain';

const assetLimit = 18 * 1024 ** 2;
export const backupLimit = 220 * 1024 ** 2;

export async function readLimited(path: string, limit: number) {
  const info = await stat(path);
  if (!info.isFile() || info.size > limit) throw new Error(`Unsupported file or file too large: ${path}`);
  const bytes = await readFile(path);
  if (bytes.byteLength > limit) throw new Error(`File too large: ${path}`);
  return bytes;
}

export async function loadProject(path: string) {
  if (extname(path).toLowerCase() === '.forja') return readBundle(await readLimited(path, backupLimit + 4 * 1024 ** 2));
  const project = parseProject(JSON.parse((await readLimited(path, 20 * 1024 ** 2)).toString('utf8')));
  return { project, checkpoints: [], entries: undefined };
}

export async function verifiedAssets(path: string, loaded: Awaited<ReturnType<typeof loadProject>>) {
  const assets = new Map<string, Blob>();
  let size = 0;
  for (const [hash, mime] of projectAssets(loaded.project)) {
    const filename = `assets/${hash}`;
    const bytes = loaded.entries ? loaded.entries[filename] : await readLimited(join(dirname(path), filename), assetLimit);
    if (!bytes || bytes.byteLength > assetLimit) throw new Error(`Missing or oversized asset: ${hash}`);
    const asset = new Blob([new Uint8Array(bytes)], { type: mime });
    if (await digest(asset) !== hash) throw new Error(`Asset hash does not match: ${hash}`);
    size += asset.size;
    if (size > backupLimit) throw new Error('Dataset exceeds the project backup budget.');
    assets.set(hash, asset);
  }
  return assets;
}

export async function addDataset(project: Project, path: string) {
  if (project.samples.length || project.runs.length || project.tests.length) throw new Error('Use a blank project manifest when supplying a new dataset.');
  const assets = new Map<string, Blob>();
  let size = 0;
  async function store(blob: Blob, hash?: string) {
    const key = hash ?? await digest(blob);
    size += blob.size;
    if (size > backupLimit) throw new Error('Dataset exceeds the project backup budget.');
    assets.set(key, blob);
    return key;
  }
  if (project.task === 'image-classification') {
    const folders = (await readdir(path, { withFileTypes: true })).filter(item => item.isDirectory() && !item.name.startsWith('.')).sort((a, b) => a.name.localeCompare(b.name, 'en'));
    const known = new Map(project.labels.map(label => [label.name, label]));
    const labels: Project['labels'] = [];
    const samples: Project['samples'] = [];
    for (const folder of folders) {
      const location = join(path, folder.name);
      const files = (await readdir(location, { withFileTypes: true })).filter(item => item.isFile() && /\.(png|jpe?g)$/i.test(item.name)).sort((a, b) => a.name.localeCompare(b.name, 'en'));
      if (!files.length) continue;
      const label = known.get(folder.name) ?? makeLabel(folder.name, labels.length);
      labels.push(label);
      for (const file of files) {
        const bytes = await readLimited(join(location, file.name), assetLimit);
        const blob = await encodedImage(new Blob([new Uint8Array(bytes)]));
        if (!['image/png', 'image/jpeg'].includes(blob.type)) throw new Error(`Expected a PNG or JPEG: ${file.name}`);
        const hash = await digest(blob);
        if (assets.has(hash)) {
          if (samples.find(sample => sample.hash === hash)?.labels[0] !== label.id) throw new Error(`Identical images have competing labels: ${file.name}`);
          continue;
        }
        if (samples.length >= 5000) throw new Error('Train with at most 5,000 images.');
        await store(blob, hash);
        samples.push({ id: uid(), hash, labels: [label.id], mime: blob.type, bytes: blob.size, name: file.name, split: 'train', addedAt: new Date().toISOString() });
      }
    }
    project = { ...project, labels, samples };
  } else {
    const bytes = await readLimited(path, assetLimit);
    let data: ReturnType<typeof parseTable>;
    if (/\.parquet$/i.test(path)) {
      const { readParquet } = await import('../../src/data/parquet');
      data = await readParquet(new Blob([new Uint8Array(bytes)]));
    } else {
      const text = bytes.toString('utf8');
      data = /\.jsonl$/i.test(path) ? parseJsonLinesTable(text) : parseTable(text);
    }
    const columns = data.columns.map(column => project.columns.find(previous => previous.name === column.name) ?? column);
    if (!columns.some(column => column.name === project.target)) throw new Error('Set the target column in the project or pass --target.');
    const rows = await storeTable(project, columns, data.rows, project.target, basename(path), undefined, store);
    if (rows.missing) console.error(`Skipped ${rows.missing} row(s) with missing or invalid targets.`);
    project = { ...project, columns, labels: rows.labels, samples: rows.samples };
  }
  project = parseProject({ ...project, splitLocked: false, samples: splitDataset(project, 0.7, 0.15) });
  if (datasetHealth(project).exactLeaks) throw new Error('Duplicate examples cross dataset splits.');
  return { project, assets };
}
