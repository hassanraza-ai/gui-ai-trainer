import clipFeatures from '../extensions/clip-features.mjs?raw';
import runCsv from '../extensions/run-csv.mjs?raw';
import jsonRows from '../extensions/json-rows.mjs?raw';
import { createProject, type ExtensionVersion, type Project } from '../domain';
import { db } from './db';
import { hasExecutableCapability, manifestLimit, parseExtension, type Extension } from './extension-manifest';
export type { Extension } from './extension-manifest';
import { extensionRevocations, verifyExtensionRelease } from './extension-signatures';
import { makePresetModel } from './templates';

const prefix = 'extension:';
const trustKey = import.meta.env.VITE_FORGE_EXTENSION_JWK;
const revocationPath = import.meta.env.VITE_FORGE_EXTENSION_REVOCATIONS;
function revocationUrl() {
  return new URL(revocationPath, new URL(import.meta.env.BASE_URL, location.origin)).href;
}

async function signedExtension(input: unknown) {
  if (!trustKey) throw new Error('This Forge build has no configured extension publisher key.');
  const trust = JSON.parse(trustKey);
  const revoked = revocationPath ? await extensionRevocations(trust, revocationUrl()) : [];
  const extension = await verifyExtensionRelease(input, trust, revoked);
  if (hasExecutableCapability(extension) && !revocationPath) throw new Error('This Forge build requires publisher revocations for executable extensions.');
  return extension;
}

function signed(input: unknown): boolean {
  return Boolean(input && typeof input === 'object' && 'payload' in input && 'signature' in input);
}

const executableCatalog = [{
  apiVersion: 1,
  id: 'forge.json-rows',
  version: '1.0.0',
  name: 'JSON rows importer',
  description: 'Import arrays of JSON records with scalar fields into tabular projects.',
  author: 'Forge',
  templates: [],
  importer: { name: 'JSON rows', extensions: ['.json'], permission: 'register:importer', module: jsonRows },
}, {
  apiVersion: 1,
  id: 'forge.run-csv',
  version: '1.0.0',
  name: 'Training history exporter',
  description: 'Download the selected checkpoint’s per-epoch metrics as a CSV.',
  author: 'Forge',
  templates: [],
  exporter: { name: 'Training history CSV', suffix: '.csv', permission: 'register:exporter', module: runCsv },
}, {
  apiVersion: 1,
  id: 'forge.clip-features',
  version: '1.0.0',
  name: 'Clip extreme table features',
  description: 'Limit encoded numeric inputs to the interval from −3 to 3.',
  author: 'Forge',
  templates: [],
  node: { name: 'Clip extreme values', permission: 'register:node', module: clipFeatures },
}];

const catalog = [
  { id: 'forge.classroom', name: 'Classroom training', description: 'Small, CPU-friendly image and table presets for slower laptops.', templates: [
    { name: 'Small image classifier', task: 'image-classification', profile: 'tiny' },
    { name: 'Classroom CSV classifier', task: 'tabular-classification', profile: 'compact' },
  ] },
  { id: 'forge.transfer', name: 'Image transfer learning', description: 'ImageNet backbones with editable classification heads.', templates: [
    { name: 'Compact MobileNet classifier', task: 'image-classification', profile: 'mobilenet-v3-small' },
    { name: 'EfficientNet multi-label classifier', task: 'image-multilabel', profile: 'efficientnet-lite0' },
  ] },
] as const;

export const curatedExtensions = [...catalog.map(item => ({
  apiVersion: 1 as const, id: item.id, version: '1.0.0', name: item.name, description: item.description, author: 'Forge',
})), ...executableCatalog.map(({ apiVersion, id, version, name, description, author }) => ({
  apiVersion, id, version, name, description, author,
}))];

function curatedManifest(id: string) {
  const executable = executableCatalog.find(item => item.id === id);
  if (executable) return parseExtension(executable, true);
  const choice = catalog.find(item => item.id === id);
  const metadata = curatedExtensions.find(item => item.id === id);
  if (!choice || !metadata) throw new Error('This extension is missing from the catalog.');
  const templates = choice.templates.map(item => {
    const project = createProject(item.name, item.task);
    return { version: 1, name: project.name, task: project.task, model: makePresetModel(project.task, item.profile),
      labels: [], config: { ...project.config, backend: id === 'forge.classroom' ? 'cpu' : 'auto' }, augment: project.augment, graph: project.graph };
  });
  return parseExtension({ ...metadata, templates });
}

export async function registry() {
  const result: Extension[] = [];
  let revocations: Promise<string[]> | undefined;
  for (const item of await db.preferences.where('key').startsWith(prefix).toArray()) {
    try {
      const data: unknown = JSON.parse(item.value);
      if (executableCatalog.some(entry => data === entry.id && item.key === prefix + entry.id)) result.push(curatedManifest(String(data)));
      else if (!signed(data)) result.push(parseExtension(data));
      else if (trustKey) {
        const trust = JSON.parse(trustKey);
        revocations ??= revocationPath ? extensionRevocations(trust, revocationUrl()) : Promise.resolve([]);
        const extension = await verifyExtensionRelease(data, trust, await revocations);
        if (!hasExecutableCapability(extension) || revocationPath) result.push(extension);
      }
    } catch { /* An invalid, expired or withdrawn manifest is unavailable. */ }
  }
  return result.sort((a, b) => a.name.localeCompare(b.name));
}

async function readExtension(input: File | string): Promise<{ extension: Extension; envelope?: unknown }> {
  if (typeof input === 'string') return { extension: curatedManifest(input) };
  if (input.size > 96 * 1024) throw new Error('Choose an extension package below 96 KB.');
  let data: unknown;
  try { data = JSON.parse(await input.text()); }
  catch { throw new Error('The extension manifest is not valid JSON.'); }
  if (signed(data)) {
    const extension = await signedExtension(data);
    if (curatedExtensions.some(item => item.id === extension.id)) throw new Error('Use the catalog to install this curated extension.');
    return { extension, envelope: data };
  }
  if (input.size > manifestLimit) throw new Error('Choose an unsigned manifest below 64 KB.');
  const extension = parseExtension(data);
  if (curatedExtensions.some(item => item.id === extension.id)) throw new Error('Use the catalog to install this curated extension.');
  return { extension };
}

export async function previewExtension(input: File | string) {
  return (await readExtension(input)).extension;
}

export async function installExtension(input: File | string) {
  const { extension, envelope } = await readExtension(input);
  const key = prefix + extension.id;
  const installed = await db.preferences.get(key);
  if (installed) {
    const previous: unknown = JSON.parse(installed.value);
    if (!envelope || !signed(previous)) throw new Error('An extension with this ID is already installed.');
    const release = await verifyExtensionRelease(previous, JSON.parse(trustKey), [], false);
    const before = release.version.split('.').map(Number);
    const after = extension.version.split('.').map(Number);
    const difference = after.findIndex((part, index) => part !== before[index]);
    if (difference < 0 || after[difference] < before[difference]) throw new Error('Choose a newer signed version for this extension.');
  }
  return db.transaction('rw', db.preferences, async () => {
    const latest = await db.preferences.get(key);
    if (installed?.value !== latest?.value) throw new Error('This extension changed in another tab. Try installing it again.');
    await db.preferences.put({ key, value: JSON.stringify(executableCatalog.some(item => item.id === extension.id) ? extension.id : envelope ?? extension) });
  });
}

export function uninstallExtension(id: string) {
  return db.preferences.delete(prefix + id);
}

function useExtensionTemplate(template: Extension['templates'][number]): Project {
  const { name, task, model, config, augment, graph, labels } = template;
  return { ...createProject(name, task), model, config, augment, graph, labels };
}


export async function projectFromInstalledExtension(id: string, name: string) {
  const entry = await db.preferences.get(prefix + id);
  if (!entry) throw new Error('This extension is no longer installed.');
  const raw: unknown = JSON.parse(entry.value);
  const extension = signed(raw) ? await signedExtension(raw) : parseExtension(raw);
  const template = extension.templates.find(item => item.name === name);
  if (!template) throw new Error('This template is no longer available.');
  return useExtensionTemplate(template);
}

export async function installedImporters() {
  return (await registry()).flatMap(extension => extension.importer ? [{
    id: extension.id, name: extension.importer.name, extensions: extension.importer.extensions,
  }] : []);
}

async function installedExecutable(id: string) {
  const entry = await db.preferences.get(prefix + id);
  if (!entry) throw new Error('This extension is no longer installed.');
  const raw: unknown = JSON.parse(entry.value);
  return raw === id && executableCatalog.some(item => item.id === id) ? curatedManifest(id) : signedExtension(raw);
}

export async function importWithExtension(id: string, file: File) {
  const { extensionInputLimit, runExtension } = await import('../extensions/runner');
  if (!file.size || file.size > extensionInputLimit) throw new Error('Choose a text file up to 1 MB.');
  const { importer } = await installedExecutable(id);
  if (!importer || !importer.extensions.some(ext => file.name.toLowerCase().endsWith(ext))) throw new Error('Choose a supported file for this importer.');
  return runExtension(importer.module, await file.text(), 'importCsv');
}

export async function installedExporters() {
  return (await registry()).flatMap(extension => extension.exporter ? [{ id: extension.id, name: extension.exporter.name }] : []);
}

export async function exportWithExtension(id: string, project: Project, run: Project['runs'][number]) {
  const [{ runExtension }, { reproducibility }, { exporter }] = await Promise.all([
    import('../extensions/runner'), import('./bundle'), installedExecutable(id),
  ]);
  if (!exporter) throw new Error('This extension does not register an exporter.');
  const metadata = JSON.stringify(reproducibility(project, run));
  return { output: await runExtension(exporter.module, metadata, 'exportReport'), suffix: exporter.suffix, name: exporter.name };
}

export async function installedTableNodes() {
  return (await registry()).flatMap(extension => extension.node ? [{
    id: extension.id, version: extension.version, name: extension.node.name,
  }] : []);
}

export async function tableNodeSource(reference: ExtensionVersion) {
  const extension = await installedExecutable(reference.id);
  if (extension.id !== reference.id || extension.version !== reference.version || !extension.node) {
    throw new Error(`Install ${reference.id} version ${reference.version} to use this table transform.`);
  }
  return extension.node.module;
}
