import { datasetHash, seeded, shuffle } from '../data/dataset';
import type { Checkpoint } from '../data/db';
import { isRegression, type Project, type Run } from '../domain';
import { prepare } from './preprocess';
import type { LossLandscapeReport } from './protocol';
import { loadModel, setBackend, tf } from './tensorflow';

const steps = 9;
const radius = 0.25;
const limit = 40_000;
const dot = (left: Float32Array, right: Float32Array) => left.reduce((sum, value, index) => sum + value * right[index], 0);

function weightDirections(weights: Float32Array, seed: number) {
  const random = seeded(seed);
  const first = Float32Array.from(weights, () => random() * 2 - 1);
  const second = Float32Array.from(weights, () => random() * 2 - 1);
  const magnitude = Math.sqrt(dot(weights, weights));
  const squared = dot(first, first);
  const projection = dot(first, second) / (squared || 1);
  const independent = second.map((value, index) => value - projection * first[index]);
  const scaleX = magnitude / (Math.sqrt(squared) || 1);
  const scaleY = magnitude / (Math.sqrt(dot(independent, independent)) || 1);
  return [first.map(value => value * scaleX), independent.map(value => value * scaleY)] as const;
}

export async function lossLandscape(project: Project, run: Run, checkpoint: Checkpoint): Promise<LossLandscapeReport> {
  if (run.preprocess?.kind !== 'table') throw new Error('Choose a tabular checkpoint.');
  if (await datasetHash(project) !== run.datasetHash) throw new Error('Use the original dataset and splits from this run to plot validation loss.');
  const { samples, shape } = await prepare({ ...project, model: run.model, config: run.config }, undefined, () => {}, () => false,
    run.preprocess, {}, 'val');
  const validation = shuffle(samples.val, seeded(run.config.seed)).slice(0, 24);
  if (!validation.length) throw new Error('Add validation rows and train a checkpoint to plot its loss landscape.');

  await setBackend('cpu');
  const model = await loadModel(checkpoint);
  try {
    if (model.countParams() > limit) throw new Error('This analysis supports tabular models with up to 40,000 parameters.');
    const kernel = model.trainableWeights.find(weight => weight.shape.length === 2 && weight.shape.reduce<number>((size, dim) => size * Number(dim), 1) > 1);
    if (!kernel) throw new Error('The checkpoint has no two-dimensional kernel to vary.');
    const weights = Float32Array.from(await kernel.read().data());
    const [first, second] = weightDirections(weights, run.config.seed);
    const kernelShape = kernel.shape.map(Number);
    const xs = tf.tensor2d(validation.flatMap(row => Array.from(row.x!)), [validation.length, shape[0]]);
    const ys = tf.tensor2d(validation.flatMap(row => row.y), [validation.length, validation[0].y.length]);
    const values: number[] = [];
    try {
      for (let row = 0; row < steps; row++) {
        const y = radius * (1 - 2 * row / (steps - 1));
        for (let column = 0; column < steps; column++) {
          const x = radius * (2 * column / (steps - 1) - 1);
          const varied = weights.map((value, index) => value + x * first[index] + y * second[index]);
          const loss = tf.tidy(() => {
            kernel.write(tf.tensor(varied, kernelShape));
            const predicted = model.predict(xs) as tf.Tensor2D;
            if (isRegression(run.task)) {
              const error = predicted.sub(ys);
              return (run.config.loss === 'mae' ? error.abs() : error.square()).mean().dataSync()[0];
            }
            return ys.mul(predicted.clipByValue(0.0000001, 1).log()).sum(1).mean().neg().dataSync()[0];
          });
          if (!Number.isFinite(loss)) throw new Error('A perturbed checkpoint produced invalid validation loss.');
          values.push(loss);
        }
      }
    } finally { xs.dispose(); ys.dispose(); }
    return { steps, radius, values, samples: validation.length, kernel: kernel.originalName };
  } finally { model.dispose(); }
}
