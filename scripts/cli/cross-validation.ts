import { datasetHash, datasetHealth, seeded, shuffle } from '../../src/data/dataset';
import { APP_VERSION, isRegression, type Project, type Sample } from '../../src/domain';
import { fitValidationFold } from './train';

export async function crossValidate(project: Project, assets: Map<string, Blob>, folds: number) {
  if (!project.task.startsWith('tabular-')) throw new Error('Cross-validation supports tabular classification and regression.');
  if (!Number.isInteger(folds) || folds < 2 || folds > 10) throw new Error('Choose between 2 and 10 folds.');
  const regression = isRegression(project.task);
  const reserved = new Set(project.samples.filter(sample => sample.split === 'test').map(sample => sample.hash));
  const examples = datasetHealth(project).labeled.filter(sample => !reserved.has(sample.hash));
  const classes = new Map<string, Set<string>>();
  const values = new Map<string, string>();
  for (const sample of examples) {
    const label = regression ? '' : sample.labels[0];
    if (values.has(sample.hash) && values.get(sample.hash) !== label) throw new Error('Identical rows have conflicting labels. Resolve them in Data.');
    values.set(sample.hash, label);
    const hashes = classes.get(label) ?? new Set<string>();
    hashes.add(sample.hash);
    classes.set(label, hashes);
  }
  if (values.size < Math.max(3, folds)) throw new Error(`Cross-validation needs at least ${Math.max(3, folds)} distinct rows outside the test split.`);
  if (!regression && project.labels.some(label => (classes.get(label.id)?.size ?? 0) < folds)) {
    throw new Error(`Cross-validation needs at least ${folds} distinct rows per class outside the test split.`);
  }
  const random = seeded(project.config.seed);
  const memberships = new Map<string, number>();
  let index = 0;
  for (const hashes of classes.values()) {
    for (const hash of shuffle([...hashes], random)) memberships.set(hash, index++ % folds);
  }

  const config = { ...project.config, patience: 0, timeBudget: 0, backend: 'cpu' } as const;
  const results = [];
  for (let fold = 0; fold < folds; fold++) {
    const samples: Sample[] = examples.map(sample => ({ ...sample, split: memberships.get(sample.hash) === fold ? 'val' : 'train' }));
    const validationRows = samples.filter(sample => sample.split === 'val').length;
    console.log(`Fold ${fold + 1}/${folds}`);
    const metric = await fitValidationFold({ ...project, config, samples, runs: [], tests: [], datasetSnapshots: undefined }, assets);
    if (metric.valScore === null || metric.valLoss === null) throw new Error(`Fold ${fold + 1} returned no validation measurements.`);
    results.push({ fold: fold + 1, trainingRows: samples.length - validationRows, validationRows, score: metric.valScore });
  }
  const mean = results.reduce((total, fold) => total + fold.score, 0) / folds;
  const standardDeviation = Math.sqrt(results.reduce((total, fold) => total + (fold.score - mean) ** 2, 0) / (folds - 1));
  return {
    forgeVersion: APP_VERSION, task: project.task, settings: config, datasetHash: await datasetHash(project), metric: regression ? 'MAE' : 'accuracy',
    folds: results, mean, standardDeviation, heldOutRows: project.samples.filter(sample => sample.split === 'test' && !sample.excluded).length,
  };
}
