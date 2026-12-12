import { strToU8, Zip, ZipPassThrough } from 'fflate';
import { APP_VERSION, formatBytes } from '../domain';
import { exportBundle } from './bundle';
import { db } from './db';
import { safeFilename } from './download';

const archiveLimit = 300 * 1024 ** 2;

export async function exportWorkspace(progress: (status: string) => void, signal: AbortSignal) {
  const [projects, preferences, jobs] = await db.transaction('r', db.projects, db.preferences, db.bridgeJobs, () => Promise.all([
    db.projects.toArray(), db.preferences.toArray(), db.bridgeJobs.toArray(),
  ]));
  const entries = projects.map((project, index) => ({
    id: project.id, name: project.name, file: `projects/${index + 1}-${safeFilename(project.name)}.forja`,
  }));
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let size = 0;
  let archiveError: Error | undefined;
  const archive = new Zip((error, chunk) => {
    if (error) { archiveError = error; return; }
    size += chunk.byteLength;
    if (size <= archiveLimit) chunks.push(chunk as Uint8Array<ArrayBuffer>);
  });
  const availableSpace = () => {
    if (archiveError) throw archiveError;
    if (size >= archiveLimit) throw new Error(`This workspace exceeds ${formatBytes(archiveLimit)}. Download its projects individually from Ship.`);
    return archiveLimit - size;
  };
  function add(name: string, data: Uint8Array) {
    signal.throwIfAborted();
    if (data.byteLength > availableSpace()) throw new Error(`This workspace exceeds ${formatBytes(archiveLimit)}. Download its projects individually from Ship.`);
    const entry = new ZipPassThrough(name);
    archive.add(entry);
    entry.push(data, true);
    availableSpace();
  }

  try {
    add('workspace.json', strToU8(JSON.stringify({ version: 1, forgeVersion: APP_VERSION, projects: entries }, null, 2)));
    add('settings.json', strToU8(JSON.stringify({ theme: document.documentElement.dataset.theme, preferences, bridgeJobs: jobs }, null, 2)));
    add('README.txt', strToU8('Open individual .forja files from the projects folder with Import project in Forge. Settings and job records are available in settings.json.\n'));
    for (const [index, project] of projects.entries()) {
      signal.throwIfAborted();
      const heading = `Project ${index + 1} of ${projects.length}`;
      progress(heading);
      const data = await exportBundle(project, message => {
        signal.throwIfAborted();
        progress(`${heading} · ${message}`);
      }, Math.min(220 * 1024 ** 2, availableSpace()));
      add(entries[index].file, data);
    }
    archive.end();
    availableSpace();
    return new Blob(chunks, { type: 'application/zip' });
  } finally { archive.terminate(); }
}
