import type { Checkpoint } from '../data/db';
import { outputSize, type Run } from '../domain';
import { elements, inspectModel, runInput } from '../ml/spec';
import { buildModel, saveModel, setBackend, tf } from '../ml/tensorflow';
import type { ExternalWeight } from './results';

export async function importWeights(run: Run, specs: ExternalWeight[], weights: ArrayBuffer): Promise<Checkpoint> {
  const shape = runInput(run);
  const count = outputSize(run.task, run.labels);
  const kind = run.preprocess?.kind;
  const grid = kind === 'detection' || kind === 'segmentation' ? kind : undefined;
  const info = inspectModel(run.model, shape, count, 1, grid);
  if (info.error) throw new Error(info.error);
  await setBackend('cpu');
  const model = buildModel(run.model, shape, count, run.task, run.config);
  const tensors: tf.Tensor[] = [];
  try {
    const values = new Map<string, { start: number; end: number; shape: number[] }>();
    let offset = 0;
    for (const spec of specs) {
      if (values.has(spec.name)) throw new Error('The result contains duplicate weight names.');
      const end = offset + elements(spec.shape) * 4;
      values.set(spec.name, { start: offset, end, shape: spec.shape });
      offset = end;
    }
    if (offset !== weights.byteLength || values.size !== model.weights.length) throw new Error('The weights do not match the recorded architecture.');
    for (const weight of model.weights) {
      const entry = values.get(weight.originalName);
      if (!entry || String(weight.shape) !== String(entry.shape)) throw new Error(`The shape of ${weight.originalName} does not match the recorded architecture.`);
      const data = new Float32Array(weights, entry.start, elements(entry.shape));
      if (data.some(value => !Number.isFinite(value))) throw new Error('The imported weights contain invalid numeric values.');
      tensors.push(tf.tensor(data, entry.shape));
    }
    model.setWeights(tensors);
    return await saveModel(model, run.id, run.checkpoint!);
  } finally {
    tf.dispose(tensors);
    model.optimizer.dispose();
    model.dispose();
  }
}
