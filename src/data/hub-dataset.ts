import { z } from 'zod';

const origin = 'https://datasets-server.huggingface.co';
const repo = /^[a-zA-Z0-9][\w.-]{0,95}\/[a-zA-Z0-9][\w.-]{0,95}$/;
const name = z.string().trim().min(1).max(100);
const source = z.object({ dataset: z.string().trim().regex(repo), config: name, split: name });
const feature = z.object({ name, type: z.object({ _type: z.string(), names: z.array(z.string()).max(10000).optional() }) });
const page = z.object({ features: z.array(feature).max(512), rows: z.array(z.object({ row: z.record(z.string(), z.unknown()) })).max(100) });

async function viewer(path: string, params: Record<string, string>, token: string, signal: AbortSignal) {
  const url = new URL(path, origin);
  url.search = new URLSearchParams(params).toString();
  const response = await fetch(url, {
    headers: token.trim() ? { Authorization: `Bearer ${token.trim()}` } : {},
    credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
    signal: AbortSignal.any([signal, AbortSignal.timeout(20_000)]),
  });
  if (!response.ok) throw new Error(`The dataset viewer returned ${response.status}. Check the dataset, subset, split, and access permissions.`);
  const reader = response.body?.getReader();
  if (!reader) throw new Error('The dataset viewer returned no data.');
  const decoder = new TextDecoder();
  let content = '';
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > 4 * 1024 ** 2) {
        await reader.cancel();
        throw new Error('The dataset viewer response exceeded 4 MB. Choose a smaller row slice.');
      }
      content += decoder.decode(value, { stream: true });
    }
    return JSON.parse(content + decoder.decode()) as unknown;
  } finally { reader.releaseLock(); }
}

export async function hubSplits(dataset: string, token: string, signal: AbortSignal) {
  const value = source.shape.dataset.parse(dataset);
  const result = z.object({ splits: z.array(source).max(500) }).parse(await viewer('/splits', { dataset: value }, token, signal));
  return result.splits.filter(item => item.dataset.toLowerCase() === value.toLowerCase());
}

export async function hubRows(selected: z.infer<typeof source>, token: string, offset: number, length: number, signal: AbortSignal) {
  const inputs = source.parse(selected);
  const first = z.int().min(0).max(100_000_000).parse(offset);
  const count = z.int().min(1).max(100).parse(length);
  const listing = page.parse(await viewer('/rows', { ...inputs, offset: String(first), length: String(count) }, token, signal));
  const fields = listing.features.filter(item => ['Value', 'ClassLabel'].includes(item.type._type));
  const columns = fields.map(item => item.name);
  if (new Set(columns).size !== columns.length) throw new Error('The dataset returned duplicate column names.');
  if (!columns.length || !listing.rows.length) throw new Error('The selection has no readable text or numeric rows.');
  const rows = listing.rows.map(({ row }) => fields.map(({ name: field, type }) => {
    const value = row[field];
    if (typeof value === 'number' && type.names?.[value] !== undefined) return type.names[value];
    if (typeof value === 'string') return value.slice(0, 8000);
    return typeof value === 'number' || typeof value === 'boolean' ? String(value) : '';
  }));
  return { columns, rows };
}
