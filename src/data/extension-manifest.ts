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
  templates: z.array(z.unknown()).min(1).max(8),
});
export type Extension = ReturnType<typeof parseExtension>;

export function parseExtension(payload: unknown) {
  const parsed = manifest.safeParse(payload);
  if (!parsed.success) throw new Error(`Invalid extension manifest at ${parsed.error.issues[0]?.path.join('.') || 'root'}.`);
  const templates = parsed.data.templates.map(recipe => {
    const { name, task, model, config, augment, graph, labels } = parseRecipe(recipe);
    return { version: 1 as const, name, task, model, config, augment, graph, labels };
  });
  if (new Set(templates.map(template => template.name.toLowerCase())).size !== templates.length) throw new Error('Template names must be unique within the extension.');
  return { ...parsed.data, templates };
}

