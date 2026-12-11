import Papa from 'papaparse';
import { digest, putAsset } from '../data/db';
import { errorMessage, makeLabel, uid, type Project, type Sample } from '../domain';
import { cleanText } from './format';

export type TextExample = { text: string; label?: string; name?: string; group?: string };

export async function textFile(file: File, defaultLabel: string): Promise<TextExample[]> {
  if (file.size > 14 * 1024 ** 2) throw new Error(`“${file.name}” exceeds the 14 MB import limit.`);
  const source = (await file.text()).replace(/^\uFEFF/, '');
  let rows: unknown[];
  if (/\.txt$/i.test(file.name)) return [{ text: source, label: defaultLabel || file.webkitRelativePath.split('/').at(-2), name: file.name }];
  if (/\.jsonl$/i.test(file.name)) {
    rows = source.split(/\r?\n/).filter(line => line.trim()).map((line, index) => {
      try { return JSON.parse(line) as unknown; }
      catch { throw new Error(`Invalid JSONL example ${index + 1} in “${file.name}”.`); }
    });
  } else if (/\.(csv|tsv)$/i.test(file.name)) {
    const parsed = Papa.parse<{ text?: string; label?: string }>(source, { header: true, skipEmptyLines: 'greedy', delimitersToGuess: [',', '\t', ';'] });
    if (parsed.errors.length || !parsed.meta.fields?.includes('text') || !parsed.meta.fields.includes('label')) throw new Error('Use a CSV or TSV with text and label columns.');
    rows = parsed.data;
  } else throw new Error(`Unsupported text file “${file.name}”. Choose TXT, CSV, TSV or JSONL.`);
  return rows.map((row, index) => {
    if (!row || typeof row !== 'object' || !('text' in row) || typeof row.text !== 'string' || !('label' in row) || typeof row.label !== 'string') {
      throw new Error(`Example ${index + 1} needs text and label strings.`);
    }
    return { text: row.text, label: row.label, group: file.name };
  });
}

export async function storeText(project: Project, examples: TextExample[], progress?: (index: number) => void) {
  if (examples.length + project.samples.length > 10_000) throw new Error('A text project can hold up to 10,000 examples.');
  const labels = [...project.labels];
  const hashes = new Set(project.samples.map(sample => sample.hash));
  const items: Sample[] = [];
  const errors: string[] = [];
  let duplicates = 0;
  for (const [index, input] of examples.entries()) {
    const name = input.name ?? `Text ${index + 1}`;
    try {
      const text = cleanText(input.text);
      const label = input.label?.trim();
      if (label && label.length > 180) throw new Error('The label exceeds 180 characters.');
      const blob = new Blob([text], { type: 'text/plain' });
      const hash = await digest(blob);
      if (hashes.has(hash)) duplicates++;
      else {
        let match = labels.find(item => item.name.toLowerCase() === label?.toLowerCase());
        if (!match && label) {
          if (labels.length >= 128) throw new Error('A text classifier can use up to 128 classes.');
          match = makeLabel(label, labels.length);
          labels.push(match);
        }
        await putAsset(blob, hash);
        hashes.add(hash);
        items.push({ id: uid(), hash, name: (input.name ?? text.replace(/\s+/g, ' ').slice(0, 78)).slice(0, 1000), mime: blob.type, bytes: blob.size,
          labels: match ? [match.id] : [], split: 'train', addedAt: new Date().toISOString(), group: input.group?.slice(0, 1000) });
      }
    } catch (error) { errors.push(`${name}: ${errorMessage(error)}`); }
    progress?.(index + 1);
  }
  return { labels, items, duplicates, errors };
}
