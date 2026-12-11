import { z } from 'zod';
import { parseRecipe } from './schema';

export const manifestLimit = 64 * 1024;
const manifest = z.strictObject({
  apiVersion: z.literal(1),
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
});
export type Extension = ReturnType<typeof parseExtension>;

export function parseExtension(payload: unknown, allowCode = false) {
  const parsed = manifest.safeParse(payload);
  if (!parsed.success) throw new Error(`Invalid extension manifest at ${parsed.error.issues[0]?.path.join('.') || 'root'}.`);
  if ((parsed.data.importer || parsed.data.exporter) && !allowCode) throw new Error('Executable extensions need a trusted signed release.');
  if (!parsed.data.templates.length && !parsed.data.importer && !parsed.data.exporter) throw new Error('This extension has no templates, importers, or exporters.');
  const templates = parsed.data.templates.map(recipe => {
    const { name, task, model, config, augment, graph, labels } = parseRecipe(recipe);
    if (graph.tableTransform) throw new Error('Extension templates need declarative preprocessing. Share custom code in a project backup.');
    return { version: 1 as const, name, task, model, config, augment, graph, labels };
  });
  if (new Set(templates.map(template => template.name.toLowerCase())).size !== templates.length) throw new Error('Template names must be unique within the extension.');
  return { ...parsed.data, templates };
}

