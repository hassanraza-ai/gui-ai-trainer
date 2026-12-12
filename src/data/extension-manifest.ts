import { z } from 'zod';
import { APP_VERSION } from '../domain';
import { parseRecipe } from './schema';

export const manifestLimit = 64 * 1024;
const manifest = z.strictObject({
  apiVersion: z.literal(1),
  forge: z.string().regex(/^>=\d{1,4}\.\d{1,4}(?:\.\d{1,4})? <\d{1,4}\.\d{1,4}(?:\.\d{1,4})?$/).optional(),
  id: z.string().min(3).max(80).regex(/^[a-z0-9]+(?:[.-][a-z0-9]+)+$/),
  version: z.string().regex(/^\d{1,4}\.\d{1,4}\.\d{1,4}$/),
  name: z.string().trim().min(1).max(80),
  description: z.string().trim().min(1).max(500),
  author: z.string().trim().min(1).max(80),
  templates: z.array(z.unknown()).max(8),
  importer: z.strictObject({
    name: z.string().trim().min(1).max(80),
    extensions: z.array(z.string().regex(/^\.[a-z0-9]{1,12}$/)).min(1).max(8),
    permission: z.literal('register:importer'),
    module: z.string().min(1).max(32 * 1024),
  }).optional(),
  exporter: z.strictObject({
    name: z.string().trim().min(1).max(80),
    suffix: z.enum(['.csv', '.json', '.md', '.txt']),
    permission: z.literal('register:exporter'),
    module: z.string().min(1).max(32 * 1024),
  }).optional(),
  node: z.strictObject({
    name: z.string().trim().min(1).max(80),
    permission: z.literal('register:node'),
    module: z.string().min(1).max(32 * 1024),
  }).optional(),
});
export type Extension = ReturnType<typeof parseExtension>;

export function hasExecutableCapability(extension: Pick<z.infer<typeof manifest>, 'importer' | 'exporter' | 'node'>) {
  return Boolean(extension.importer || extension.exporter || extension.node);
}

function releaseNumber(version: string) {
  const [major, minor, patch = 0] = version.split('.').map(Number);
  return (major * 10_000 + minor) * 10_000 + patch;
}

export function parseExtension(payload: unknown, allowCode = false, checkCompatibility = true) {
  const parsed = manifest.safeParse(payload);
  if (!parsed.success) throw new Error(`Invalid extension manifest at ${parsed.error.issues[0]?.path.join('.') || 'root'}.`);
  if (checkCompatibility && parsed.data.forge) {
    const [minimum, maximum] = parsed.data.forge.split(' ');
    const runtime = releaseNumber(APP_VERSION);
    if (runtime < releaseNumber(minimum.slice(2)) || runtime >= releaseNumber(maximum.slice(1))) {
      throw new Error(`This extension requires Forge ${parsed.data.forge}.`);
    }
  }
  const executable = hasExecutableCapability(parsed.data);
  if (executable && !allowCode) throw new Error('Executable extensions need a trusted signed release.');
  if (!parsed.data.templates.length && !executable) throw new Error('This extension has no templates or executable capabilities.');
  const templates = parsed.data.templates.map(recipe => {
    const { name, task, model, config, augment, graph, labels } = parseRecipe(recipe);
    if (graph.tableTransform || graph.tableExtension) throw new Error('Extension templates need declarative preprocessing. Share custom code in a project backup.');
    return { version: 1 as const, name, task, model, config, augment, graph, labels };
  });
  if (new Set(templates.map(template => template.name.toLowerCase())).size !== templates.length) throw new Error('Template names must be unique within the extension.');
  return { ...parsed.data, templates };
}

