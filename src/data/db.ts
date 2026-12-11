import Dexie, { type Table } from 'dexie';
import type { Epoch, Preprocess, Project } from '../domain';

import type { BridgeJobRecord } from '../bridge/types';

export interface StoredAsset { hash: string; mime: string; bytes?: ArrayBuffer; blob?: Blob }
export interface Checkpoint {
  runId: string;
  epoch: number;
  topology: unknown;
  specs: unknown[];
  weights: ArrayBuffer;
  trainingConfig?: unknown;
  progress?: { metrics: Epoch[]; preprocess: Preprocess; bestEpoch: number; backend: string };
}
interface Preference { key: string; value: string }

class WorkspaceDatabase extends Dexie {
  projects!: Table<Project, string>;
  assets!: Table<StoredAsset, string>;
  checkpoints!: Table<Checkpoint, [string, number]>;
  preferences!: Table<Preference, string>;
  bridgeJobs!: Table<BridgeJobRecord, string>;

  constructor() {
    super('forge-workspace');
    this.version(1).stores({
      projects: 'id, updatedAt', assets: 'hash', checkpoints: '[runId+epoch], runId', preferences: 'key',
    });
    this.version(2).stores({ bridgeJobs: 'id, projectId' });
  }
}
export const db = new WorkspaceDatabase();

async function assetDirectory() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('forge-assets', { create: true });
}

export async function digest(data: Blob | ArrayBuffer | string) {
  const bytes = typeof data === 'string' ? new TextEncoder().encode(data)
    : data instanceof Blob ? await data.arrayBuffer() : data;
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('');
}

export async function putAsset(blob: Blob, hash?: string) {
  const key = hash ?? await digest(blob);
  if (await db.assets.get(key)) return key;
  const record: StoredAsset = { hash: key, mime: blob.type };
  if (blob.size >= 64 * 1024) {
    try {
      const folder = await assetDirectory();
      const file = await folder.getFileHandle(key, { create: true });
      const writer = await file.createWritable();
      try {
        await writer.write(blob);
        await writer.close();
      } catch (error) {
        await writer.abort().catch(() => undefined);
        throw error;
      }
    } catch {
      record.bytes = await blob.arrayBuffer();
    }
  } else {
    record.bytes = await blob.arrayBuffer();
  }
  await db.assets.put(record);
  return key;
}

export async function getAsset(hash: string) {
  if (!/^[a-f0-9]{64}$/.test(hash)) throw new Error('Invalid local asset key.');
  const info = await db.assets.get(hash);
  if (!info) throw new Error('A file is missing from this project. Import the original or restore a backup.');
  if (info.bytes) return new Blob([info.bytes], { type: info.mime });
  if (info.blob) return info.blob;
  const folder = await assetDirectory();
  const file = await (await folder.getFileHandle(hash)).getFile();
  return file.slice(0, file.size, info.mime);
}

export async function forgetProject(project: Project) {
  const other = (await db.projects.toArray()).filter(item => item.id !== project.id);
  const retained = new Set(other.flatMap(item => [
    ...item.samples.map(sample => sample.hash), ...item.tests.flatMap(test => test.hash ? [test.hash] : []),
  ]));
  const hashes = new Set([...project.samples.map(sample => sample.hash), ...project.tests.flatMap(test => test.hash ? [test.hash] : [])]);
  await db.transaction('rw', db.projects, db.checkpoints, db.assets, db.bridgeJobs, async () => {
    for (const run of project.runs) await db.checkpoints.where('runId').equals(run.id).delete();
    for (const hash of hashes) {
      if (!retained.has(hash)) await db.assets.delete(hash);
    }
    await db.bridgeJobs.where('projectId').equals(project.id).delete();
    await db.projects.delete(project.id);
  });
  try {
    const folder = await assetDirectory();
    for (const hash of hashes) {
      if (!retained.has(hash)) await folder.removeEntry(hash).catch(() => undefined);
    }
  } catch {
    // The fallback has already been removed in the transaction.
  }
}

export async function clearWorkspaceData() {
  await db.transaction('rw', db.projects, db.checkpoints, db.assets, db.preferences, db.bridgeJobs, async () => {
    await db.projects.clear();
    await db.checkpoints.clear();
    await db.assets.clear();
    await db.preferences.clear();
    await db.bridgeJobs.clear();
  });
  if (navigator.storage?.getDirectory) {
    const root = await navigator.storage.getDirectory().catch(() => undefined);
    if (root) {
      await root.removeEntry('forge-assets', { recursive: true }).catch(error => {
        if ((error as DOMException).name !== 'NotFoundError') throw error;
      });
    }
  }
}
