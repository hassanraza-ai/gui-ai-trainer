import { createProject, type Project } from '../domain';
import { db } from './db';
import { manifestLimit, parseExtension, type Extension } from './extension-manifest';
export type { Extension } from './extension-manifest';
import { makePresetModel } from './templates';

const prefix = 'extension:';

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
  for (const item of await db.preferences.where('key').startsWith(prefix).toArray()) {
    try { result.push(parseExtension(JSON.parse(item.value))); } catch { /* Ignore an invalid old record. */ }
  }
  return result.sort((a, b) => a.name.localeCompare(b.name));
}

export async function installExtension(input: File | string) {
  let extension: Extension;
  if (typeof input === 'string') extension = curatedManifest(input);
  else {
    if (input.size > manifestLimit) throw new Error('Choose a manifest below 64 KB.');
    try { extension = parseExtension(JSON.parse(await input.text())); }
    catch (error) { throw new Error(error instanceof SyntaxError ? 'The extension manifest is not valid JSON.' : (error as Error).message); }
    if (curatedExtensions.some(item => item.id === extension.id)) throw new Error('Use the catalog to install this curated extension.');
  }
  const key = prefix + extension.id;
  return db.transaction('rw', db.preferences, async () => {
    if (await db.preferences.get(key)) throw new Error('An extension with this ID is already installed.');
    await db.preferences.put({ key, value: JSON.stringify(extension) });
  });
}

export function uninstallExtension(id: string) {
  return db.preferences.delete(prefix + id);
}

export function useExtensionTemplate(template: Extension['templates'][number]): Project {
  const { name, task, model, config, augment, graph, labels } = template;
  return { ...createProject(name, task), model, config, augment, graph, labels };
}
