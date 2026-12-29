import { datasetHealth, numberValue, readRow, seeded, shuffle } from '../data/dataset';
import type { Checkpoint } from '../data/db';
import type { Project, Run } from '../domain';
import { perturb } from './stress';
import { argmax } from './metrics';
import { rowValues, tableTransformCode, tableVector } from './preprocess';
import { loadModel, setBackend, tf } from './tensorflow';

export async function featureImportance(project: Project, run: Run, checkpoint: Checkpoint, progress: (message: string) => void, noise?: number) {
  const preprocess = run.preprocess;
  if (preprocess?.kind !== 'table') throw new Error('This checkpoint does not use tabular inputs.');
  const validation = datasetHealth(project).labeled.filter(sample => sample.split === 'val');
  if (validation.length < 2) throw new Error('Add at least two validation rows to measure feature importance.');
  const random = seeded(run.config.seed);
  const chosen = shuffle(validation, random).slice(0, noise === undefined ? 250 : Math.min(64, Math.max(2, Math.floor(32768 / preprocess.inputSize))));
  const rows: ReturnType<typeof rowValues>[] = [];
  for (const sample of chosen) rows.push(rowValues(project, await readRow(sample.hash)));

  const target = preprocess.target;
  const expected = chosen.map((sample, index) => {
    if (target) {
      const value = numberValue(rows[index][project.target]);
      if (value === undefined) throw new Error('A validation row has an invalid regression target.');
      return value;
    }
    return run.labels.findIndex(label => sample.labels.includes(label.id));
  });
  const code = await tableTransformCode(preprocess);
  await setBackend(run.config.backend);
  const model = await loadModel(checkpoint);
  const measure = async (matrix: typeof rows) => {
    let vectors = matrix.map(row => tableVector(preprocess, row));
    if (code) {
      const { transformFeatures } = await import('../extensions/table-transform');
      vectors = await transformFeatures(code, vectors);
    }
    const result = tf.tidy(() => model.predict(tf.tensor2d(
      vectors.flatMap(vector => Array.from(vector)), [matrix.length, preprocess.inputSize],
    )) as tf.Tensor2D);
    try {
      const values = await result.array();
      return values.reduce((sum, row, index) => sum + (target
        ? Math.abs(row[0] * target.scale + target.mean - expected[index])
        : Number(argmax(row) === expected[index])), 0) / values.length;
    } finally { result.dispose(); }
  };

  try {
    const baseline = await measure(rows);
    if (noise !== undefined) {
      if (!preprocess.features.some(feature => feature.kind === 'number')) throw new Error('Select a checkpoint with numeric input columns.');
      progress('Testing perturbed validation rows…');
      const score = await measure(rows.map(row => perturb(row, preprocess.features, noise, random)));
      if (!Number.isFinite(score) || !Number.isFinite(baseline)) throw new Error('The model produced non-finite predictions.');
      return { baseline, samples: rows.length, features: [], stress: { score, amount: noise, seed: run.config.seed } };
    }
    const features: Array<{ name: string; change: number }> = [];
    for (const [index, feature] of preprocess.features.entries()) {
      progress(`Shuffling validation columns · ${index + 1}/${preprocess.features.length}`);
      let total = 0;
      for (let repeat = 0; repeat < 3; repeat++) {
        const permuted = shuffle(rows.map(row => row[feature.name]), random);
        const score = await measure(rows.map((row, offset) => ({ ...row, [feature.name]: permuted[offset] })));
        total += target ? score - baseline : baseline - score;
      }
      features.push({ name: feature.name, change: total / 3 });
    }
    return { baseline, samples: chosen.length, features: features.sort((left, right) => right.change - left.change) };
  } finally { model.dispose(); }
}
