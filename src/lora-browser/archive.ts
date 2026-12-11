import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { hiddenSize, modelName, modelRevision, validRank, vocabularySize, type Adapter } from './protocol';

const sizeLimit = 2 * 1024 ** 2;

export function saveAdapter({ rank, a, b }: Adapter) {
  const manifest = { format: 'forge-browser-lora', version: 1, model: modelName, revision: modelRevision, target: 'lm_head', rank };
  return new Uint8Array(zipSync({
    'adapter.json': strToU8(JSON.stringify(manifest, null, 2)),
    'a.f32': new Uint8Array(a.buffer, a.byteOffset, a.byteLength),
    'b.f32': new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
  }));
}

export async function loadAdapter(file: File): Promise<Adapter> {
  if (file.size > sizeLimit) throw new Error('Choose a Browser LoRA adapter below 2 MB.');
  let expanded = 0;
  const entries = unzipSync(new Uint8Array(await file.arrayBuffer()), { filter: entry => {
    if (!['adapter.json', 'a.f32', 'b.f32'].includes(entry.name)) return false;
    expanded += entry.originalSize;
    if (expanded > sizeLimit) throw new Error('The adapter exceeds the import budget.');
    return true;
  } });
  if (!entries['adapter.json']?.length || entries['adapter.json'].length > 1024) throw new Error('The adapter manifest is missing or invalid.');
  const manifest = JSON.parse(strFromU8(entries['adapter.json']));
  if (manifest?.format !== 'forge-browser-lora' || manifest.version !== 1 || manifest.model !== modelName ||
    manifest.revision !== modelRevision || manifest.target !== 'lm_head' || !validRank(manifest.rank)) {
    throw new Error('Choose an adapter trained for the pinned TinyStories model.');
  }
  const rank = manifest.rank as number;
  function matrix(name: string, size: number) {
    const data = entries[name];
    if (data?.length !== size * 4) throw new Error('The adapter has incomplete weights.');
    const values = new Float32Array(new Uint8Array(data).buffer);
    if (!values.every(Number.isFinite)) throw new Error('The adapter contains invalid weights.');
    return values;
  }
  return { rank, a: matrix('a.f32', hiddenSize * rank), b: matrix('b.f32', rank * vocabularySize) };
}
