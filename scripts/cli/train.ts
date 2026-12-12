import { exportBundle } from '../../src/data/bundle';
import { datasetHash, datasetHealth } from '../../src/data/dataset';
import type { Checkpoint } from '../../src/data/db';
import { isRegression, outputSize, uid, type Preprocess, type Project, type Run } from '../../src/domain';
import { epochOrder, fitTable, labelVector, rowValues, tableVector, type Example } from '../../src/ml/preprocess';
import { learningRate } from '../../src/ml/schedule';
import { elements, inputShape, memoryLimit, projectModelInfo, tableTransformSettings, usesAugmentation } from '../../src/ml/spec';
import { buildModel, saveModel, setBackend, tf, updateLearningRate } from '../../src/ml/tensorflow';
import { backupLimit } from './data';
import { imageReader } from './images';

export const supportedTasks = ['image-classification', 'tabular-classification', 'tabular-regression'] as const;

async function fit(project: Project, assets: Map<string, Blob>, saveCheckpoints: boolean) {
  if (tableTransformSettings(project)) throw new Error('Train projects with a custom table transform in the browser.');
  const image = project.task === 'image-classification';
  if (project.model.backbone || (image && usesAugmentation(project.graph) && Object.values(project.augment).some(Boolean))) {
    throw new Error('Train pretrained or augmented image projects in the editor or with Compute Bridge.');
  }
  const health = datasetHealth(project);
  if (health.split.train < 2) throw new Error('Add at least two training examples.');
  if (health.exactLeaks) throw new Error('Identical examples cross splits. Resolve the dataset leak before training.');
  const training = health.labeled.filter(sample => sample.split === 'train');
  if (!isRegression(project.task) && (project.labels.length < 2 || project.labels.some(label => !training.some(sample => sample.labels.includes(label.id))))) {
    throw new Error('Training needs examples for every class and at least two classes.');
  }
  const samples = health.labeled.filter(sample => sample.split !== 'test');
  if (image && samples.length > 5000) throw new Error('Train with at most 5,000 images.');
  const rows = new Map<string, string[]>();
  const asset = async (hash: string) => {
    const blob = assets.get(hash);
    if (!blob) throw new Error(`Missing asset: ${hash}`);
    return blob;
  };
  if (!image) {
    for (const sample of samples) {
      const row = JSON.parse(await (await asset(sample.hash)).text());
      if (!Array.isArray(row) || row.length !== project.columns.length || !row.every(cell => typeof cell === 'string')) {
        throw new Error(`Invalid table row: ${sample.name}`);
      }
      rows.set(sample.id, row);
    }
  }
  const preprocess: Preprocess = image ? { kind: 'image', size: project.model.imageSize } : fitTable(project, training.map(sample => rows.get(sample.id)!));
  const shape = inputShape(project, preprocess);
  const outputs = outputSize(project.task, project.labels);
  const info = projectModelInfo(project, preprocess);
  if (info.error) throw new Error(info.error);
  if (info.memory + 12 * elements(shape) * samples.length > memoryLimit) throw new Error('Reduce image size or example count to fit the CLI memory budget.');
  const decodeImage = image ? await imageReader() : undefined;
  const prepared: Example[] = [];
  for (const sample of samples) {
    const row = rows.get(sample.id);
    const x = preprocess.kind === 'table' ? tableVector(preprocess, rowValues(project, row!))
      : await decodeImage!(await asset(sample.hash), preprocess.size);
    prepared.push({ sample, x, y: labelVector(project, sample, row, preprocess) });
  }
  const trainSet = prepared.filter(example => example.sample.split === 'train');
  const valSet = prepared.filter(example => example.sample.split === 'val');
  const { config } = project;
  const now = new Date().toISOString();
  const run: Run = {
    id: uid(), name: `CLI run ${project.runs.length + 1}`, notes: '', status: 'completed', createdAt: now,
    config, model: project.model, task: project.task, labels: project.labels, augment: project.augment,
    datasetHash: await datasetHash(project), preprocess, metrics: [], backend: 'cpu',
  };

  function tensors(examples: Example[]) {
    const data = new Float32Array(elements(shape) * examples.length);
    examples.forEach((example, index) => data.set(example.x!, index * elements(shape)));
    return [tf.tensor(data, [examples.length, ...shape]), tf.tensor2d(examples.flatMap(example => example.y), [examples.length, outputs])] as const;
  }

  await setBackend('cpu');
  const model = buildModel(project.model, shape, outputs, project.task, config);
  const validation = valSet.length ? tensors(valSet) : undefined;
  const started = performance.now();
  let bestLoss = Infinity;
  let bestEpoch = 0;
  let best: Checkpoint | undefined;
  let last: Checkpoint | undefined;
  try {
    for (let epoch = 1; epoch <= config.epochs; epoch++) {
      const start = performance.now();
      const rate = learningRate(run, epoch);
      updateLearningRate(model, rate);
      const examples = epochOrder(trainSet, config.seed + epoch, config.shuffle, config.balance);
      const [x, y] = tensors(examples);
      try {
        const { history } = await model.fit(x, y, {
          epochs: 1, batchSize: config.batchSize, shuffle: false, verbose: 0,
          validationData: validation ? [validation[0], validation[1]] : undefined,
        });
        const loss = Number(history.loss[0]);
        const valLoss = validation ? Number(history.val_loss[0]) : null;
        if (![loss, valLoss ?? loss].every(Number.isFinite)) throw new Error('Training diverged. Try a lower learning rate.');
        const metric = isRegression(project.task) ? 'mae' : 'categoricalAccuracy';
        const scale = preprocess.kind === 'table' ? preprocess.target?.scale ?? 1 : 1;
        const score = Number(history[metric]?.[0]) * scale;
        const valScore = Number(history[`val_${metric}`]?.[0]) * scale;
        const seconds = (performance.now() - start) / 1000;
        run.metrics.push({
          epoch, loss, valLoss, score: Number.isFinite(score) ? score : null, valScore: Number.isFinite(valScore) ? valScore : null,
          seconds, learningRate: rate, samplesPerSecond: examples.length / Math.max(0.001, seconds),
        });
        if (saveCheckpoints) last = await saveModel(model, run.id, epoch);
        if ((valLoss ?? loss) < bestLoss - 0.00001) {
          bestEpoch = epoch;
          best = last;
          bestLoss = valLoss ?? loss;
        }
        console.log(`Epoch ${epoch}/${config.epochs} · loss ${loss.toFixed(4)}${valLoss === null ? '' : ` · validation ${valLoss.toFixed(4)}`}`);
        if (config.patience && validation && epoch - bestEpoch >= config.patience) break;
        if (config.timeBudget && performance.now() - started >= config.timeBudget * 60_000) break;
      } finally {
        x.dispose();
        y.dispose();
      }
    }
  } finally {
    validation?.forEach(tensor => tensor.dispose());
    model.optimizer?.dispose();
    model.dispose();
  }
  return { run, best, last, asset };
}

export async function fitValidationFold(project: Project, assets: Map<string, Blob>) {
  const { run } = await fit(project, assets, false);
  return run.metrics.at(-1)!;
}

export async function train(project: Project, assets: Map<string, Blob>, checkpoints: Checkpoint[]) {
  const { run, best, last, asset } = await fit(project, assets, true);
  if (!last || !best) throw new Error('Training produced no checkpoint.');
  run.checkpoint = last.epoch;
  run.bestEpoch = best.epoch;
  const result = { ...project, updatedAt: new Date().toISOString(), runs: [run, ...project.runs] };
  const saved = [...checkpoints, best, ...(last.epoch === best.epoch ? [] : [last])];
  return exportBundle(result, undefined, backupLimit, {
    getAsset: asset,
    checkpoints: async runId => saved.filter(checkpoint => checkpoint.runId === runId),
  });
}
