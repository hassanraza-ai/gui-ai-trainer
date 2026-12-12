import { unzipSync } from 'fflate';
import Papa from 'papaparse';
import { isDetection, isRegression, isSegmentation, isPose, makeLabel, uid, type Augment, type Column, type DatasetSnapshot, type Project, type Sample, type Split } from '../domain';
import { digest, getAsset, putAsset } from './db';

const fileLimit = 18 * 1024 ** 2;
const archiveLimit = 240 * 1024 ** 2;
const imageExtension = /\.(jpe?g|png|webp|gif|bmp)$/i;
const date = () => new Date().toISOString();
export const splitOptions: Split[] = ['train', 'val', 'test'];

export function seeded(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function shuffle<T>(entries: T[], random: () => number) {
  const copy = entries.slice();
  for (let index = copy.length - 1; index > 0; index--) {
    const next = Math.floor(random() * (index + 1));
    [copy[index], copy[next]] = [copy[next], copy[index]];
  }
  return copy;
}

export function splitDataset(project: Project, train: number, val: number, method: 'stratified' | 'random' | 'grouped' | 'temporal' = 'stratified') {
  const ratio = Math.min(1, Math.max(0, train));
  const validation = Math.min(1 - ratio, Math.max(0, val));
  const counts = new Map<string, Sample[]>();
  const random = seeded(project.config.seed);
  for (const sample of project.samples) {
    if (sample.excluded || (project.splitLocked && sample.split === 'test') || (isDetection(project.task) && sample.boxes === undefined) || (isSegmentation(project.task) && sample.regions === undefined) || (isPose(project.task) && !sample.keypoints?.length)) continue;
    const key = method === 'stratified' ? (sample.labels[0] ?? '') : method === 'grouped' ? (sample.group ?? sample.id) : '';
    const members = counts.get(key) ?? [];
    members.push(sample);
    counts.set(key, members);
  }
  const assign = new Map<string, Split>();
  const hasTest = !project.splitLocked && ratio + validation < 0.9999;
  const slices = (length: number) => {
    const training = Math.max(1, Math.min(length - Number(hasTest && length >= 2) - Number(validation > 0 && length >= 3), Math.round(length * ratio)));
    const holdout = length - training;
    const valid = validation > 0 && holdout > Number(hasTest) ? Math.max(1, Math.min(holdout - Number(hasTest), Math.round(length * validation))) : 0;
    return [training, project.splitLocked && validation > 0 ? length : training + valid];
  };
  if (method === 'grouped') {
    const groups = shuffle([...counts.values()], random);
    const [trainEnd, valEnd] = slices(groups.reduce((sum, group) => sum + group.length, 0));
    let start = 0;
    for (const group of groups) {
      const split = start < trainEnd ? 'train' : start < valEnd ? 'val' : hasTest ? 'test' : validation > 0 ? 'val' : 'train';
      for (const sample of group) assign.set(sample.id, split);
      start += group.length;
    }
  } else {
    for (const group of counts.values()) {
      const sorted = method === 'temporal' ? group.slice().sort((a, b) => a.addedAt.localeCompare(b.addedAt)) : shuffle(group, random);
      const [trainEnd, valEnd] = slices(group.length);
      sorted.forEach((sample, index) => assign.set(sample.id, index < trainEnd ? 'train' : index < valEnd ? 'val' : hasTest ? 'test' : 'train'));
    }
  }
  return project.samples.map(item => ({ ...item, split: assign.get(item.id) ?? item.split }));
}

function imageMime(bytes: Uint8Array) {
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return 'image/jpeg';
  if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return 'image/png';
  const prefix = String.fromCharCode(...bytes.slice(0, 12));
  if (prefix.startsWith('RIFF') && prefix.endsWith('WEBP')) return 'image/webp';
  if (prefix.startsWith('GIF87a') || prefix.startsWith('GIF89a')) return 'image/gif';
  if (prefix.startsWith('BM')) return 'image/bmp';
  throw new Error('Choose a valid JPEG, PNG, WebP, GIF or BMP image.');
}

type CanvasCtx = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
function makeCanvas(width: number, height: number) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(width, height);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}
function context(canvas: HTMLCanvasElement | OffscreenCanvas): CanvasCtx {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('This browser could not start an image decoder.');
  return ctx as CanvasCtx;
}

export async function encodedImage(blob: Blob) {
  if (!blob.size || blob.size > fileLimit) throw new Error('Image files must be between 1 byte and 18 MB.');
  const mime = imageMime(new Uint8Array(await blob.slice(0, 12).arrayBuffer()));
  return blob.slice(0, blob.size, mime);
}

export async function inspectImage(input: Blob) {
  const blob = await encodedImage(input);
  const bitmap = await createImageBitmap(blob).catch(() => { throw new Error('This image could not be decoded.'); });
  try {
    if (bitmap.width * bitmap.height > 36_000_000) throw new Error('Resize this image to less than 36 megapixels.');
    const ctx = context(makeCanvas(9, 8));
    ctx.drawImage(bitmap, 0, 0, 9, 8);
    const pixels = ctx.getImageData(0, 0, 9, 8).data;
    function luminance(offset: number) {
      return pixels[offset] * 0.299 + pixels[offset + 1] * 0.587 + pixels[offset + 2] * 0.114;
    }
    let fingerprint = '';
    for (let row = 0; row < 8; row++) {
      let compact = 0;
      for (let col = 0; col < 8; col++) {
        const offset = (row * 9 + col) * 4;
        compact = compact * 2 + Number(luminance(offset) < luminance(offset + 4));
      }
      fingerprint += compact.toString(16).padStart(2, '0');
    }
    return { blob, fingerprint, width: bitmap.width, height: bitmap.height };
  } finally {
    bitmap.close();
  }
}

export async function imageCanvas(blob: Blob, size: number, aug?: Augment, random = Math.random) {
  const bitmap = await createImageBitmap(await encodedImage(blob));
  try {
    const canvas = makeCanvas(size, size);
    const ctx = context(canvas);
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, size, size);
    ctx.translate(size / 2, size / 2);
    if (aug?.flip && random() < 0.5) ctx.scale(-1, 1);
    if (aug?.rotate) ctx.rotate((random() * 2 - 1) * aug.rotate * Math.PI / 180);
    const brightness = aug?.jitter ? 1 + (random() * 2 - 1) * aug.jitter : 1;
    const gray = Boolean(aug?.grayscale && random() < 0.5);
    if (aug?.blur) ctx.filter = `blur(${(random() * aug.blur).toFixed(2)}px)`;
    const zoom = 1 + (aug?.crop ?? 0) * random();
    const side = Math.min(bitmap.width, bitmap.height) / zoom;
    ctx.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2, side, side, -size / 2, -size / 2, size, size);
    if (brightness !== 1 || gray) {
      const data = ctx.getImageData(0, 0, size, size);
      for (let index = 0; index < data.data.length; index += 4) {
        if (gray) {
          const value = data.data[index] * 0.299 + data.data[index + 1] * 0.587 + data.data[index + 2] * 0.114;
          data.data.fill(value, index, index + 3);
        }
        for (let channel = 0; channel < 3; channel++) data.data[index + channel] *= brightness;
      }
      ctx.putImageData(data, 0, 0);
    }
    return canvas;
  } finally {
    bitmap.close();
  }
}

export async function imageVector(blob: Blob, size: number, aug?: Augment, random?: () => number) {
  const canvas = await imageCanvas(blob, size, aug, random);
  const pixels = context(canvas).getImageData(0, 0, size, size).data;
  const rgb = new Float32Array(size * size * 3);
  for (let index = 0; index < size * size; index++) {
    rgb[index * 3] = pixels[index * 4] / 255;
    rgb[index * 3 + 1] = pixels[index * 4 + 1] / 255;
    rgb[index * 3 + 2] = pixels[index * 4 + 2] / 255;
  }
  return rgb;
}

export function canvasBlob(canvas: HTMLCanvasElement | OffscreenCanvas): Promise<Blob> {
  if ('convertToBlob' in canvas) return canvas.convertToBlob({ type: 'image/png' });
  return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not capture this image.')), 'image/png'));
}

export interface InputImage { name: string; path?: string; blob: Blob; labels?: string[] }

export async function expandImages(files: File[]) {
  if (files.length > 5000) throw new Error('Import at most 5,000 files at a time.');
  const images: InputImage[] = [];
  for (const file of files) {
    if (!/\.zip$/i.test(file.name)) {
      images.push({ name: file.name, path: file.webkitRelativePath || undefined, blob: file });
      continue;
    }
    if (file.size > archiveLimit) throw new Error('Import ZIP files under 240 MB.');
    let total = 0;
    let count = 0;
    const entries = unzipSync(new Uint8Array(await file.arrayBuffer()), { filter: entry => {
      if (!imageExtension.test(entry.name) || entry.name.startsWith('__MACOSX/') || entry.name.split('/').some(part => part.startsWith('.'))) return false;
      total += entry.originalSize;
      count++;
      if (total > archiveLimit || entry.originalSize > fileLimit || count > 5000) throw new Error('This archive exceeds the image import limit.');
      return true;
    } });
    for (const [path, bytes] of Object.entries(entries)) {
      images.push({ name: path.split('/').at(-1) ?? path, path, blob: new Blob([new Uint8Array(bytes)]) });
    }
    if (!count) throw new Error('There are no supported images in this ZIP file.');
  }
  if (images.length > 5000) throw new Error('Import at most 5,000 images at a time.');
  return images;
}

export async function droppedFiles(transfer: DataTransfer) {
  const fallback = Array.from(transfer.files).map(file => ({ name: file.name, blob: file }));
  const entries = Array.from(transfer.items).flatMap(item => item.webkitGetAsEntry() ?? []);
  if (!entries.some(item => item.isDirectory)) return expandImages(fallback.map(item => item.blob));
  const results: InputImage[] = [];
  async function walk(entry: FileSystemEntry) {
    if (entry.isFile) {
      if (results.length >= 5000) throw new Error('Import at most 5,000 files at a time.');
      const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
      if (!file.name.startsWith('.')) results.push({ name: file.name, path: entry.fullPath, blob: file });
    }
    if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      while (true) {
        const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) if (!child.name.startsWith('.')) await walk(child);
      }
    }
  }
  for (const entry of entries) await walk(entry);
  return results;
}

export async function importImages(project: Project, entries: InputImage[], defaultLabel: string, progress?: (done: number) => void) {
  const labels = [...project.labels];
  const hashes = new Set(project.samples.map(sample => sample.hash));
  const items: Sample[] = [];
  const errors: string[] = [];
  let duplicates = 0;
  for (const [index, entry] of entries.entries()) {
    try {
      const inspected = await inspectImage(entry.blob);
      const hash = await digest(inspected.blob);
      if (hashes.has(hash)) {
        duplicates++;
      } else {
        await putAsset(inspected.blob, hash);
        const folder = entry.path?.split('/').filter(Boolean).at(-2);
        const names = entry.labels ?? (defaultLabel ? [defaultLabel] : folder ? [folder] : []);
        const ids = names.map(name => {
          const existing = labels.find(label => label.name.toLocaleLowerCase() === name.toLocaleLowerCase());
          if (existing) return existing.id;
          const created = makeLabel(name.slice(0, 70), labels.length);
          labels.push(created);
          return created.id;
        });
        items.push({
          id: uid(), hash, name: entry.name, mime: inspected.blob.type, bytes: inspected.blob.size,
          width: inspected.width, height: inspected.height, fingerprint: inspected.fingerprint, split: 'train',
          labels: project.task === 'image-multilabel' ? [...new Set(ids)] : ids.slice(0, 1), addedAt: date(), group: folder,
        });
        hashes.add(hash);
      }
    } catch (error) {
      errors.push(`${entry.name}: ${error instanceof Error ? error.message : String(error)}`);
    }
    progress?.(index + 1);
  }
  return { items, labels, errors, duplicates };
}

export function numberValue(value: string | undefined) {
  const trimmed = value?.trim();
  if (!trimmed) return undefined;
  const asNumber = Number(trimmed);
  return Number.isFinite(asNumber) ? asNumber : undefined;
}

export function parseTable(text: string): { columns: Column[]; rows: string[][] } {
  const parsed = Papa.parse<string[]>(text.replace(/^\uFEFF/, ''), { skipEmptyLines: 'greedy', delimitersToGuess: [',', '\t', ';'] });
  const header = parsed.data[0]?.map(name => name.trim());
  const parseError = parsed.errors[0] && `CSV could not be read near row ${(parsed.errors[0].row ?? 0) + 1}.`;
  return tableFromRows(header, parsed.data.slice(1), parseError);
}

export function tableFromRows(header: string[] | undefined, rows: string[][], parseError?: string): { columns: Column[]; rows: string[][] } {
  if (!header || header.length < 2 || header.length > 49 || header.some(name => !name || name.length > 100)) throw new Error('The first row needs 2–49 named columns, including the target.');
  if (new Set(header).size !== header.length) throw new Error('Column names must be unique.');
  if (parseError) throw new Error(parseError);
  if (!rows.length || rows.length > 10_000) throw new Error('Import between 1 and 10,000 rows.');
  if (rows.some(row => row.length !== header.length)) throw new Error('Every row must have the same number of cells as the header.');
  const columns: Column[] = header.map((name, index) => {
    const values = rows.map(row => row[index]).filter(value => value.trim());
    return { name, kind: values.length && values.every(value => numberValue(value) !== undefined) ? 'number' : 'category' };
  });
  return { columns, rows };
}

export function parseJsonLinesTable(text: string, existingColumns?: string[]) {
  let header = existingColumns?.length ? existingColumns : undefined;
  const rows: string[][] = [];
  for (const [index, line] of text.replace(/^\uFEFF/, '').split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    if (rows.length >= 10_000) throw new Error('Import between 1 and 10,000 rows.');
    let record: unknown;
    try { record = JSON.parse(line); }
    catch { throw new Error(`Invalid JSON on line ${index + 1}.`); }
    if (record === null || typeof record !== 'object' || Array.isArray(record)) throw new Error(`Line ${index + 1} must be a JSON object.`);
    const cells = new Map<string, string>();
    for (const [key, value] of Object.entries(record)) {
      const name = key.trim();
      if (cells.has(name)) throw new Error(`Duplicate column “${name}” on line ${index + 1}.`);
      if (value !== null && typeof value !== 'string' && typeof value !== 'boolean' &&
          !(typeof value === 'number' && Number.isFinite(value))) {
        throw new Error(`Column “${name}” on line ${index + 1} must contain a string, number, boolean, or null.`);
      }
      cells.set(name, value === null ? '' : String(value));
    }
    const columns = header ??= [...cells.keys()];
    if ([...cells.keys()].some(name => !columns.includes(name))) throw new Error(`Unexpected column on line ${index + 1}. The first row or the existing project defines the columns.`);
    rows.push(columns.map(name => cells.get(name) ?? ''));
  }
  return tableFromRows(header, rows);
}

export async function storeTable(project: Project, columns: Column[], rows: string[][], target: string, group: string, progress?: (done: number) => void, store = putAsset) {
  const targetIndex = columns.findIndex(column => column.name === target);
  if (targetIndex < 0) throw new Error('Choose the target column first.');
  const labels = [...project.labels];
  const samples: Sample[] = [];
  const hashes = new Set(project.samples.map(sample => sample.hash));
  let duplicates = 0;
  let missing = 0;
  for (const [index, row] of rows.entries()) {
    const value = row[targetIndex]?.trim();
    if (!value || (isRegression(project.task) && numberValue(value) === undefined)) {
      missing++;
    } else {
      const blob = new Blob([JSON.stringify(row)], { type: 'application/json' });
      const hash = await digest(blob);
      if (hashes.has(hash)) {
        duplicates++;
      } else {
        let label = labels.find(item => item.name === value);
        if (!isRegression(project.task) && !label) {
          label = makeLabel(value, labels.length);
          labels.push(label);
        }
        await store(blob, hash);
        hashes.add(hash);
        samples.push({ id: uid(), hash, name: `Row ${index + 2}`, labels: label ? [label.id] : [],
          mime: blob.type, bytes: blob.size, split: 'train', addedAt: date(), group });
      }
    }
    progress?.(index + 1);
  }
  return { samples, labels, duplicates, missing };
}

export async function readRow(hash: string): Promise<string[]> {
  const row = JSON.parse(await (await getAsset(hash)).text());
  if (!Array.isArray(row) || !row.every(value => typeof value === 'string')) throw new Error('A tabular row is invalid.');
  return row;
}

function datasetDefinition(project: Project) {
  return { task: project.task, target: project.target, labels: project.labels.map(label => [label.id, label.name]), columns: project.columns };
}

function sampleAnnotations(item: Sample) {
  return [
    ...(item.regions ? [item.regions.map(({ labelId, points }) => [labelId, points.map(({ x, y }) => [x, y])])] : []),
    ...(item.keypoints ? [item.keypoints.map(({ labelId, x, y }) => [labelId, x, y])] : []),
    ...(item.boxes ? [item.boxes.map(({ labelId, x, y, width, height }) => [labelId, x, y, width, height])] : []),
  ];
}

export function datasetHash(project: Project) {
  return digest(JSON.stringify({
    ...datasetDefinition(project),
    samples: project.samples.map(item => [item.hash, item.split, [...item.labels].sort(), Boolean(item.excluded), ...sampleAnnotations(item)]),
  }));
}

export async function snapshotDataset(project: Project, hash: string): Promise<Omit<DatasetSnapshot, 'version'>> {
  const definitionHash = await digest(JSON.stringify(datasetDefinition(project)));
  const samples: DatasetSnapshot['samples'] = [];
  for (let offset = 0; offset < project.samples.length; offset += 100) {
    const batch = await Promise.all(project.samples.slice(offset, offset + 100).map(async item => ({
      id: item.id,
      hash: item.hash,
      annotationHash: await digest(JSON.stringify([[...item.labels].sort(), ...sampleAnnotations(item)])),
      split: item.split,
      excluded: Boolean(item.excluded),
    })));
    samples.push(...batch);
  }
  return { hash, definitionHash, createdAt: date(), samples };
}

export function compareDatasetSnapshots(baseline: DatasetSnapshot, current: DatasetSnapshot) {
  const before = new Map(baseline.samples.map(sample => [sample.id, sample]));
  const labels = {
    added: 'Added', removed: 'Removed', sourceChanged: 'Source changed', relabeled: 'Annotations changed',
    splitChanged: 'Split changed', exclusionChanged: 'Exclusion changed',
  };
  const counts = { added: 0, removed: 0, sourceChanged: 0, relabeled: 0, splitChanged: 0, exclusionChanged: 0 };
  const examples: Array<{ id: string; hash: string; changes: string[] }> = [];
  let changedExamples = 0;
  function record(sample: DatasetSnapshot['samples'][number], changes: Array<keyof typeof counts>) {
    if (!changes.length) return;
    for (const change of changes) counts[change]++;
    changedExamples++;
    if (examples.length < 100) examples.push({ id: sample.id, hash: sample.hash, changes: changes.map(change => labels[change]) });
  }
  for (const sample of current.samples) {
    const previous = before.get(sample.id);
    if (!previous) { record(sample, ['added']); continue; }
    before.delete(sample.id);
    const changes: Array<keyof typeof counts> = [];
    if (sample.hash !== previous.hash) changes.push('sourceChanged');
    if (sample.annotationHash !== previous.annotationHash) changes.push('relabeled');
    if (sample.split !== previous.split) changes.push('splitChanged');
    if (sample.excluded !== previous.excluded) changes.push('exclusionChanged');
    record(sample, changes);
  }
  for (const sample of before.values()) record(sample, ['removed']);
  return { counts, labels, examples, changedExamples, definitionChanged: baseline.definitionHash !== current.definitionHash };
}

export function datasetHealth(project: Project) {
  const active = project.samples.filter(sample => !sample.excluded);
  const counts = project.labels.map(label => active.filter(sample => sample.labels.includes(label.id)).length);
  const labeled = active.filter(sample => isDetection(project.task) ? sample.boxes !== undefined : isSegmentation(project.task) ? sample.regions !== undefined : isPose(project.task) ? Boolean(sample.keypoints?.length) : isRegression(project.task) || sample.labels.length);
  const split = { train: 0, val: 0, test: 0 };
  const hashes = new Map<string, Split>();
  const exactLeaks = new Set<string>();
  for (const sample of labeled) {
    split[sample.split]++;
    const existing = hashes.get(sample.hash);
    if (existing && existing !== sample.split) exactLeaks.add(sample.hash);
    hashes.set(sample.hash, sample.split);
  }
  const unusual = active.filter(item => item.width && item.height && (Math.max(item.width / item.height, item.height / item.width) > 3 || Math.min(item.width, item.height) < 24));
  return {
    counts, labeled, split, unusual, exactLeaks: exactLeaks.size, unlabeled: active.length - labeled.length,
    imbalanced: counts.length > 1 && Math.max(...counts) > Math.min(...counts) * 3,
  };
}

export function similarImages(samples: Sample[], limit = 20) {
  const bands = new Map<string, Sample[]>();
  const dedup = new Set<string>();
  const pairs: [Sample, Sample][] = [];
  const relevant = samples.filter(item => !item.excluded && /^[a-f0-9]{16}$/.test(item.fingerprint ?? ''));
  const labelKeys = new Map(relevant.map(item => [item.id, [...item.labels].sort().join()]));
  for (const sample of relevant) {
    const bits = sample.fingerprint!;
    for (let offset = 0; offset < 16; offset += 4) {
      const key = `${offset}:${bits.slice(offset, offset + 4)}`;
      const candidates = bands.get(key) ?? [];
      for (const item of candidates.slice(-200)) {
        if (item.id === sample.id || item.hash === sample.hash || dedup.has(`${item.id}:${sample.id}`)) continue;
        if (item.split === sample.split && labelKeys.get(item.id) === labelKeys.get(sample.id)) continue;
        let distance = 0;
        for (let index = 0; index < 16 && distance <= 2; index++) {
          let diff = Number.parseInt(bits[index], 16) ^ Number.parseInt(item.fingerprint![index], 16);
          while (diff) { distance++; diff &= diff - 1; }
        }
        if (distance <= 2) {
          pairs.push([item, sample]);
          dedup.add(`${item.id}:${sample.id}`);
          if (pairs.length >= limit) return pairs;
        }
      }
      candidates.push(sample);
      bands.set(key, candidates);
    }
  }
  return pairs;
}
