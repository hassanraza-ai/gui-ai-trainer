import { createProject, type Project } from '../domain';
import { db } from './db';
import { manifestLimit, parseExtension, type Extension } from './extension-manifest';
export type { Extension } from './extension-manifest';
import { extensionRevocations, verifyExtensionRelease } from './extension-signatures';
import { makePresetModel } from './templates';

const prefix = 'extension:';
const trustKey = import.meta.env.VITE_FORGE_EXTENSION_JWK;
const revocationPath = import.meta.env.VITE_FORGE_EXTENSION_REVOCATIONS;

async function signedExtension(input: unknown) {
  if (!trustKey) throw new Error('This Forge build has no configured extension publisher key.');
  const trust = JSON.parse(trustKey);
  const revoked = revocationPath ? await extensionRevocations(trust, revocationPath) : [];
  return verifyExtensionRelease(input, trust, revoked);
}

function signed(input: unknown): boolean {
  return Boolean(input && typeof input === 'object' && 'payload' in input && 'signature' in input);
}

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

export const curatedExtensions = catalog.map(item => ({
  apiVersion: 1 as const, id: item.id, version: '1.0.0', name: item.name, description: item.description, author: 'Forge',
}));

function curatedManifest(id: string) {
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
      if (!signed(data)) result.push(parseExtension(data));
      else if (trustKey) {
        const trust = JSON.parse(trustKey);
        revocations ??= revocationPath ? extensionRevocations(trust, revocationPath) : Promise.resolve([]);
        result.push(await verifyExtensionRelease(data, trust, await revocations));
      }
    } catch { /* An invalid, expired or withdrawn manifest is unavailable. */ }
  }
  return result.sort((a, b) => a.name.localeCompare(b.name));
}

export async function installExtension(input: File | string) {
  let extension: Extension;
  let envelope: unknown;
  if (typeof input === 'string') extension = curatedManifest(input);
  else {
    if (input.size > 96 * 1024) throw new Error('Choose an extension package below 96 KB.');
    try {
      const data: unknown = JSON.parse(await input.text());
      if (signed(data)) {
        extension = await signedExtension(data);
        envelope = data;
      } else {
        if (input.size > manifestLimit) throw new Error('Choose an unsigned manifest below 64 KB.');
        extension = parseExtension(data);
      }
    }
    catch (error) { throw new Error(error instanceof SyntaxError ? 'The extension manifest is not valid JSON.' : (error as Error).message); }
    if (curatedExtensions.some(item => item.id === extension.id)) throw new Error('Use the catalog to install this curated extension.');
  }
  const key = prefix + extension.id;
  const installed = await db.preferences.get(key);
  if (installed) {
    const previous: unknown = JSON.parse(installed.value);
    if (!envelope || !signed(previous)) throw new Error('An extension with this ID is already installed.');
    const release = await verifyExtensionRelease(previous, JSON.parse(trustKey));
    const before = release.version.split('.').map(Number);
    const after = extension.version.split('.').map(Number);
    const difference = after.findIndex((part, index) => part !== before[index]);
    if (difference < 0 || after[difference] < before[difference]) throw new Error('Choose a newer signed version for this extension.');
  }
  return db.transaction('rw', db.preferences, async () => {
    const latest = await db.preferences.get(key);
    if (installed?.value !== latest?.value) throw new Error('This extension changed in another tab. Try installing it again.');
    await db.preferences.put({ key, value: JSON.stringify(envelope ?? extension) });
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
