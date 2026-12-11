import { strFromU8, unzipSync } from 'fflate';
import { z } from 'zod';
import { db, digest, type Checkpoint } from '../data/db';
import { datasetHash, datasetHealth } from '../data/dataset';
import { isRegression, outputSize, type Project, type Run } from '../domain';
import { askWorker, newModelWorker } from '../ml/session';
import { detectionTargets } from '../detection/encoding';
import { maskPixels, rasterize } from '../segmentation/masks';
import { poseTargets } from '../pose/points';
import type { WorkerResponse } from '../ml/protocol';

const finite = z.number().finite();
const hash = z.string().regex(/^[a-f0-9]{64}$/);
const id = z.string().min(1).max(128).regex(/^[\w-]+$/);
const epoch = z.number().int().min(1).max(200);
const unit = finite.min(0).max(1);
const box = z.object({ x: unit, y: unit, width: unit.positive(), height: unit.positive(), label: z.int().min(0).max(127), score: unit });
const format = z.object({
  version: z.literal(1), jobId: id, datasetHash: hash, device: z.enum(['cpu', 'cuda']),
  epoch, evaluatedOn: z.enum(['train', 'val']), weightsHash: hash,
  weights: z.array(z.object({
    name: z.string().max(180).regex(/^(layer_[\w]+|prediction)\/[a-z_]+$/),
    shape: z.array(z.number().int().min(1).max(2_000_000)).min(1).max(4),
  })).min(1).max(200),
  metrics: z.array(z.object({
    epoch, loss: finite, score: finite.nullable(), valLoss: finite.nullable(), valScore: finite.nullable(),
    seconds: finite.nonnegative(), learningRate: finite.positive(), samplesPerSecond: finite.nonnegative(),
  })).min(1).max(200),
  predictions: z.array(z.object({
    sampleId: id, actual: z.array(finite).max(128).optional(), values: z.array(finite).max(128).optional(),
    objects: z.array(box).max(70).optional(), mask: z.array(z.int().min(0).max(16)).length(maskPixels).optional(),
  })).min(1).max(3000),
});
const limit = 128 * 1024 ** 2;

function assemble(run: Run, specs: ExternalWeight[], weights: ArrayBuffer) {
  return new Promise<Checkpoint>((resolve, reject) => {
    const worker = newModelWorker();
    const timeout = setTimeout(() => fail(new Error('Building the imported checkpoint timed out.')), 60_000);
    function close() {
      clearTimeout(timeout);
      worker.terminate();
    }
    function fail(error: Error) { close(); reject(error); }
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      if (event.data.type === 'checkpoint') { close(); resolve(event.data.checkpoint); }
      else if (event.data.type === 'error') fail(new Error(event.data.message));
    };
    worker.onerror = event => fail(new Error(event.message || 'The checkpoint worker failed to load.'));
    askWorker(worker, { type: 'import-weights', run, specs, weights });
  });
}

export type ExternalWeight = z.infer<typeof format>['weights'][number];

export async function importResult(file: Blob, project: Project) {
  if (file.size > limit) throw new Error('The training result exceeds the 128 MB import limit.');
  let size = 0;
  const entries = unzipSync(new Uint8Array(await file.arrayBuffer()), { filter: item => {
    if (item.name !== 'result.json' && item.name !== 'weights.bin') return false;
    size += item.originalSize;
    if (size > limit || (item.name === 'result.json' && item.originalSize > 16 * 1024 ** 2)) throw new Error('The result archive expands beyond the import limit.');
    return true;
  } });
  if (!entries['result.json'] || !entries['weights.bin']) throw new Error('Select a Forge Compute Bridge .forge-result file.');
  const parsed = format.safeParse(JSON.parse(strFromU8(entries['result.json'])));
  if (!parsed.success) throw new Error('The training result has invalid metadata. Download a fresh result from the notebook.');
  const result = parsed.data;
  const job = await db.bridgeJobs.get(result.jobId);
  if (!job || job.projectId !== project.id) throw new Error('Open the original project in the browser that exported this job.');
  if (result.datasetHash !== job.run.datasetHash || result.datasetHash !== await datasetHash(project)) {
    throw new Error('The dataset or its splits changed after export. Restore the original data or create a new Compute Bridge job.');
  }
  if (result.metrics.some((point, index) => point.epoch !== index + 1) ||
      !result.metrics.some(point => point.epoch === result.epoch) || result.metrics.length > job.run.config.epochs) {
    throw new Error('The result contains an inconsistent training history.');
  }
  const eligible = new Map(datasetHealth(project).labeled.filter(sample => sample.split === result.evaluatedOn).map(sample => [sample.id, sample]));
  const { labels, task, preprocess } = job.run;
  const width = outputSize(task, labels);
  if (new Set(result.predictions.map(sample => sample.sampleId)).size !== result.predictions.length) {
    throw new Error('The training result contains duplicate predictions.');
  }
  const predictions = result.predictions.map(item => {
    const sample = eligible.get(item.sampleId);
    if (!sample) throw new Error('The result contains a prediction outside the recorded dataset split.');
    const record = { sampleId: sample.id, name: sample.name, group: sample.group };
    if (preprocess.kind === 'detection') {
      if (!item.objects || item.objects.some(box => box.label >= labels.length || box.x + box.width > 1.000001 || box.y + box.height > 1.000001)) {
        throw new Error('The result contains invalid detection boxes.');
      }
      return { ...record, actual: [], values: [], objects: item.objects, truth: detectionTargets(sample.boxes ?? [], labels) };
    }
    if (preprocess.kind === 'segmentation') {
      if (!item.mask || item.mask.some(label => label > labels.length)) throw new Error('The result contains an invalid segmentation mask.');
      return { ...record, actual: [], values: [], mask: item.mask, actualMask: rasterize(sample.regions ?? [], labels) };
    }
    const { actual, values } = item;
    if (actual?.length !== width || values?.length !== width) throw new Error('The result contains invalid prediction dimensions.');
    if (!isRegression(task)) {
      const expected = preprocess.kind === 'pose' ? poseTargets(sample.keypoints ?? [], labels) : labels.map(label => Number(sample.labels.includes(label.id)));
      if (values.some(value => value < 0 || value > 1) || actual.some((value, index) => Math.abs(value - expected[index]) > 1e-6)) {
        throw new Error('The result contains invalid predictions or targets.');
      }
    }
    return { ...record, actual, values };
  });
  const weights = new Uint8Array(entries['weights.bin']).buffer;
  const total = result.weights.reduce((sum, item) => sum + 4 * item.shape.reduce((count, dim) => count * dim, 1), 0);
  if (total !== weights.byteLength || await digest(weights) !== result.weightsHash) throw new Error('The returned training weights failed their integrity check.');
  const backend = `pytorch-${result.device}`;
  const run: Run = {
    ...job.run, status: 'completed', backend, checkpoint: result.epoch, bestEpoch: result.epoch,
    metrics: result.metrics, predictions, evaluatedOn: result.evaluatedOn,
  };
  const checkpoint = await assemble(run, result.weights, weights);
  await db.checkpoints.put(checkpoint);
  return run;
}
