import { openSandbox } from './browser-engine';
import { executeExtension } from './execute';

export async function transformFeatures(source: string, matrix: Float32Array[], stopped = () => false) {
  const transformed: Float32Array<ArrayBuffer>[] = [];
  const engine = await openSandbox();
  for (let start = 0; start < matrix.length; start += 32) {
    if (stopped()) throw new Error('Training stopped during custom table preprocessing.');
    const batch = matrix.slice(start, start + 32).map(row => Array.from(row));
    const output: unknown = JSON.parse(executeExtension(engine, source, JSON.stringify(batch), 'transformFeatures'));
    if (!Array.isArray(output) || output.length !== batch.length) {
      throw new Error('The custom transform must return one vector per input row.');
    }
    for (const [index, values] of output.entries()) {
      if (!Array.isArray(values) || values.length !== batch[index].length ||
        !values.every(value => typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1e6)) {
        throw new Error('The custom transform must preserve feature width and return finite numbers from −1,000,000 to 1,000,000.');
      }
      transformed.push(Float32Array.from(values));
    }
    if (start + 32 < matrix.length) await new Promise<void>(resolve => setTimeout(resolve, 0));
  }
  return transformed;
}
