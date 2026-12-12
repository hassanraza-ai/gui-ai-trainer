import type { Checkpoint } from '../data/db';
import type { Run } from '../domain';
import { argmax } from './metrics';
import { tableTransformCode, tableVector } from './preprocess';
import type { BoundaryReport } from './protocol';
import { loadModel, setBackend, tf } from './tensorflow';

const steps = 32;
const batchSize = 128;

export async function decisionBoundary(run: Run, checkpoint: Checkpoint, x: string, y: string): Promise<BoundaryReport> {
  const preprocess = run.preprocess;
  if (run.task !== 'tabular-classification' || preprocess?.kind !== 'table' || x === y) {
    throw new Error('Choose two numeric features from a tabular classifier.');
  }
  const xFeature = preprocess.features.find(feature => feature.name === x);
  const yFeature = preprocess.features.find(feature => feature.name === y);
  if (xFeature?.kind !== 'number' || yFeature?.kind !== 'number') throw new Error('Choose two numeric features.');
  const extent = (feature: typeof xFeature): [number, number] => [feature.mean - 2 * feature.scale, feature.mean + 2 * feature.scale];
  const rangeX = extent(xFeature);
  const rangeY = extent(yFeature);
  const value = (range: [number, number], index: number) => String(range[0] + (range[1] - range[0]) * (index + 0.5) / steps);

  const code = await tableTransformCode(preprocess);
  await setBackend(run.config.backend);
  const model = await loadModel(checkpoint);
  const cells: number[] = [];
  try {
    for (let start = 0; start < steps ** 2; start += batchSize) {
      let matrix = Array.from({ length: Math.min(batchSize, steps ** 2 - start) }, (_, offset) => {
        const index = start + offset;
        return tableVector(preprocess, { [x]: value(rangeX, index % steps), [y]: value(rangeY, steps - 1 - Math.floor(index / steps)) });
      });
      if (code) {
        const { transformFeatures } = await import('../extensions/table-transform');
        matrix = await transformFeatures(code, matrix);
      }
      const result = tf.tidy(() => model.predict(tf.tensor2d(
        matrix.flatMap(row => Array.from(row)), [matrix.length, preprocess.inputSize],
      )) as tf.Tensor2D);
      try { cells.push(...(await result.array()).map(argmax)); }
      finally { result.dispose(); }
    }
    return { x, y, rangeX, rangeY, steps, cells };
  } finally { model.dispose(); }
}
