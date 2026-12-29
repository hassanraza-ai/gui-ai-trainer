import { learningRate } from './schedule';
import { readClip } from '../audio/clips';
import { logMel } from '../audio/spectrum.mjs';
import { db } from '../data/db';
import { imageVector, seeded } from '../data/dataset';
import { errorMessage, isDetection, isSegmentation, isPose, isText, outputSize, type Augment, type Epoch, type Prediction, type Preprocess, type Run } from '../domain';
import { exampleVector, epochOrder, prepare, tableTransformCode, tableVector, type Example } from './preprocess';
import { buildModel, compile, layers, loadModel, restoreTrainingModel, saveModel, setBackend, tf, updateLearningRate } from './tensorflow';
import { backboneNames } from './backbones';
import type { Extractor } from './backbone-runtime';
import type { TextEncoderSession } from '../text/minilm';
import { elements, mobileTrainingError } from './spec';
import type { WorkerRequest, WorkerResponse } from './protocol';
import { gradCam } from './grad-cam';
import type { DetectorExtractor } from '../detection/spatial';
import { decodeDetections, detectionTargets } from '../detection/encoding';
import { sparseMask } from '../segmentation/masks';

const scope = self as DedicatedWorkerGlobalScope;
const graphicsFailure = /webgl|gpu|glsl|context lost|framebuffer|texture size|render target|not enough space for an image/i;
let baseUrl: string;
let stopped = false;
let paused = false;
let pauseResolve: (() => void) | undefined;
let training = false;
type Encoders = { image?: Extractor; text?: TextEncoderSession; detector?: DetectorExtractor };
let cachedModel: { key: string; model: layers.LayersModel; encoders: Encoders } | undefined;
let predictionQueue = Promise.resolve();

function send(message: WorkerResponse) {
  scope.postMessage(message);
}

const yieldToWorker = () => new Promise<void>(resolve => setTimeout(resolve, 0));
async function runControl() {
  await yieldToWorker();
  while (paused && !stopped) await new Promise<void>(resolve => { pauseResolve = resolve; });
}
function releasePause() {
  pauseResolve?.();
  pauseResolve = undefined;
}

async function tensors(items: Example[], preprocess: Preprocess, shape: number[], aug?: Augment, random?: () => number) {
  const size = elements(shape);
  const x = new Float32Array(size * items.length);
  for (const [index, item] of items.entries()) x.set(await exampleVector(item, preprocess, aug, random), index * size);
  return tf.tidy(() => ({
    xs: tf.tensor(x, [items.length, ...shape]),
    ys: tf.tensor2d(items.map(item => item.y)),
  }));
}

async function batchMetrics(
  model: layers.LayersModel, items: Example[], preprocess: Preprocess, shape: number[], size: number,
  operation: 'train' | 'val', aug?: Augment, random?: () => number, progress?: (done: number) => void,
) {
  let loss = 0;
  let score = 0;
  let complete = 0;
  for (let offset = 0; offset < items.length; offset += size) {
    await runControl();
    if (stopped) break;
    const batch = items.slice(offset, offset + size);
    const { xs, ys } = await tensors(batch, preprocess, shape, aug, random);
    try {
      let results: number[];
      if (operation === 'train') {
        const trained = await model.trainOnBatch(xs, ys);
        results = Array.isArray(trained) ? trained : [trained];
      } else {
        const evaluation = model.evaluate(xs, ys, { batchSize: size });
        const metrics = Array.isArray(evaluation) ? evaluation : [evaluation];
        try { results = await Promise.all(metrics.map(async metric => (await metric.data())[0])); }
        finally { tf.dispose(metrics); }
      }
      if (!Number.isFinite(results[0])) throw new Error('Training loss diverged. Try a lower learning rate, smaller inputs or a simpler model.');
      loss += results[0] * batch.length;
      score += (results[1] ?? 0) * batch.length;
      complete += batch.length;
      progress?.(complete);
    } finally { tf.dispose([xs, ys]); }
  }
  return complete ? { loss: loss / complete, score: score / complete, complete } : undefined;
}

function unscale(values: number[], preprocess: Preprocess) {
  const target = preprocess.kind === 'table' ? preprocess.target : undefined;
  return target ? values.map(value => value * target.scale + target.mean) : values;
}

async function predictions(model: layers.LayersModel, items: Example[], preprocess: Preprocess, shape: number[], batchSize: number, run: Run) {
  const results: Prediction[] = [];
  for (let index = 0; index < items.length; index += batchSize) {
    const batch = items.slice(index, index + batchSize);
    const { xs, ys } = await tensors(batch, preprocess, shape);
    let result: tf.Tensor | tf.Tensor[] | undefined;
    try {
      result = model.predict(xs);
      if (Array.isArray(result)) throw new Error('This model has more than one output.');
      const output = await result.array() as number[][];
      batch.forEach(({ sample, y, mask }, offset) => {
        const record = { sampleId: sample.id, name: sample.name, group: sample.group };
        if (preprocess.kind === 'detection') {
          results.push({ ...record, actual: [], values: [],
            objects: decodeDetections(output[offset], run.labels.length), truth: detectionTargets(sample.boxes ?? [], run.labels) });
        } else if (preprocess.kind === 'segmentation') {
          results.push({ ...record, actual: [], values: [], mask: sparseMask(output[offset], run.labels.length + 1), actualMask: mask });
        } else results.push({ ...record, actual: unscale(y, preprocess), values: unscale(output[offset], preprocess) });
      });
    } finally { tf.dispose([xs, ys, ...(result ? Array.isArray(result) ? result : [result] : [])]); }
  }
  return results;
}

async function encodersFor(run: Run): Promise<Encoders> {
  if (isDetection(run.task) || isSegmentation(run.task) || isPose(run.task)) {
    send({ type: 'progress', message: 'Loading spatial MobileNet features…' });
    const { createDetectorExtractor } = await import('../detection/spatial');
    return { detector: await createDetectorExtractor(baseUrl, isSegmentation(run.task) || isPose(run.task)) };
  }
  if (isText(run.task)) {
    send({ type: 'progress', message: 'Loading frozen MiniLM weights…' });
    const { createTextEncoder } = await import('../text/minilm');
    return { text: await createTextEncoder(baseUrl) };
  }
  const id = run.model.backbone;
  if (!id) return {};
  send({ type: 'progress', message: `Loading ${backboneNames[id]} pretrained weights…` });
  const { createExtractor } = await import('./backbone-runtime');
  return { image: await createExtractor(id, baseUrl) };
}

async function releaseEncoders(encoders: Encoders | undefined) {
  await (encoders?.image?.release() ?? encoders?.text?.release() ?? encoders?.detector?.release());
}

type TrainRequest = Extract<WorkerRequest, { type: 'train' }>;

async function train({ project, run, resume: checkpoint, initialWeights, mobile }: TrainRequest, useCpu = false) {
  const backend = await setBackend(useCpu ? 'cpu' : run.config.backend);
  send({ type: 'state', status: 'running', message: `Preparing on TensorFlow.js ${backend === 'cpu' ? 'CPU' : 'WebGL'}`, backend });
  const aug = run.augment;
  let model: layers.LayersModel | undefined;
  try {
    const encoders = await encodersFor(run);
    const prepared = await prepare(project, aug, message => send({ type: 'progress', message }), () => stopped, checkpoint?.progress?.preprocess ?? run.preprocess, encoders)
      .finally(() => releaseEncoders(encoders));
    const { preprocess, shape, samples, useAugment } = prepared;
    if (mobile) {
      const problem = mobileTrainingError(project, preprocess);
      if (problem) throw new Error(problem);
    }
    if (checkpoint) model = await restoreTrainingModel(checkpoint, run);
    else if (initialWeights) {
      model = await loadModel(initialWeights);
      compile(model, run.task, run.config, run.labels.length);
    } else model = buildModel(run.model, shape, outputSize(run.task, run.labels), run.task, run.config);
    const config = run.config;
    const detection = preprocess.kind === 'detection';
    const segmentation = preprocess.kind === 'segmentation';
    const customLoss = detection || segmentation || preprocess.kind === 'pose';
    let history = checkpoint?.progress?.metrics ?? run.metrics;
    let bestEpoch = checkpoint?.progress?.bestEpoch ?? run.bestEpoch ?? 0;
    let bestLoss = history.find(metric => metric.epoch === bestEpoch)?.valLoss ?? history.find(metric => metric.epoch === bestEpoch)?.loss ?? Infinity;
    let reason = 'Training complete.';
    const started = performance.now();
    const scored = samples.val.length ? samples.val : samples.train;
    const evaluatedOn = samples.val.length ? 'val' : 'train';
    send({ type: 'state', status: paused ? 'paused' : 'running', message: paused ? 'Training paused.' : `${samples.train.length} training examples ready`, backend, preprocess });
    for (let epoch = (checkpoint?.epoch ?? 0) + 1; epoch <= config.epochs; epoch++) {
      const start = performance.now();
      const rate = learningRate(run, epoch);
      updateLearningRate(model, rate);
      const order = epochOrder(samples.train, config.seed + epoch, config.shuffle, config.balance);
      const fitted = await batchMetrics(model, order, preprocess, shape, config.batchSize, 'train', useAugment ? aug : undefined, seeded(config.seed + epoch * 13),
        complete => send({ type: 'progress', message: `Epoch ${epoch} of ${config.epochs} · ${complete}/${order.length} examples`, fraction: Math.min(1, (epoch - 1 + complete / order.length) / config.epochs) }));
      if (stopped || !fitted) break;
      const validation = samples.val.length ? await batchMetrics(model, samples.val, preprocess, shape, config.batchSize, 'val') : undefined;
      if (stopped) break;
      const seconds = (performance.now() - start) / 1000;
      const scale = preprocess.kind === 'table' ? preprocess.target?.scale ?? 1 : 1;
      const metric: Epoch = {
        epoch, loss: fitted.loss, valLoss: validation?.loss ?? null,
        score: customLoss ? null : fitted.score * scale, valScore: !customLoss && validation ? validation.score * scale : null,
        seconds, learningRate: rate, samplesPerSecond: fitted.complete / Math.max(0.001, seconds),
      };
      history = [...history, metric];
      const loss = metric.valLoss ?? metric.loss;
      if (loss < bestLoss - 0.00001) { bestEpoch = epoch; bestLoss = loss; }
      const saved = await saveModel(model, run.id, epoch, customLoss);
      saved.progress = { metrics: history, preprocess, bestEpoch, backend };
      const keep = new Set([epoch, bestEpoch, ...history.toSorted((a, b) => (a.valLoss ?? a.loss) - (b.valLoss ?? b.loss)).slice(0, 3).map(item => item.epoch)]);
      await db.transaction('rw', db.checkpoints, async () => {
        await db.checkpoints.put(saved);
        await db.checkpoints.where('runId').equals(run.id).and(item => !keep.has(item.epoch)).delete();
      });
      const memory = tf.memory();
      send({ type: 'epoch', tensors: { bytes: memory.numBytes, count: memory.numTensors, estimated: Boolean(memory.unreliable) }, metric, bestEpoch, predictions: await predictions(model, scored.slice(0, 9), preprocess, shape, config.batchSize, run) });
      if (config.patience > 0 && epoch - bestEpoch >= config.patience && samples.val.length) { reason = 'Stopped early because validation loss leveled off.'; break; }
      if (config.timeBudget && performance.now() - started >= config.timeBudget * 60_000) { reason = 'Training finished at the end of its time budget.'; break; }
    }
    let computed: Prediction[] = [];
    if (bestEpoch) {
      if (bestEpoch !== history.at(-1)?.epoch || stopped) {
        const best = await db.checkpoints.get([run.id, bestEpoch]);
        if (best) {
          model.optimizer?.dispose();
          model.dispose();
          model = undefined;
          model = await loadModel(best);
        }
      }
      computed = await predictions(model, scored.slice(0, customLoss ? 250 : 3000), preprocess, shape, config.batchSize, run);
    }
    send({ type: 'finish', status: stopped ? 'stopped' : 'completed', message: stopped ? 'Training stopped.' : reason, predictions: computed, evaluatedOn });
  } catch (error) {
    if (backend !== 'webgl' || useCpu || stopped || !graphicsFailure.test(errorMessage(error))) throw error;
    model?.optimizer?.dispose();
    model?.dispose();
    model = undefined;
    const latest = (await db.checkpoints.where('runId').equals(run.id).sortBy('epoch')).at(-1) ?? checkpoint;
    send({ type: 'state', status: paused ? 'paused' : 'running', message: 'WebGL failed. Continuing on CPU.', backend: 'cpu' });
    if (latest?.progress) send({ type: 'restore', epoch: latest.epoch, metrics: latest.progress.metrics, bestEpoch: latest.progress.bestEpoch, preprocess: latest.progress.preprocess });
    await train({ type: 'train', project, run, resume: latest, initialWeights, mobile }, true);
  } finally {
    model?.optimizer?.dispose();
    model?.dispose();
  }
}

async function score(request: Extract<WorkerRequest, { type: 'score' }>) {
  await setBackend(request.run.config.backend);
  const encoders = await encodersFor(request.run);
  const prepared = await prepare(request.project, undefined, message => send({ type: 'progress', message }), () => false, request.run.preprocess, encoders, 'test')
    .finally(() => releaseEncoders(encoders));
  if (!prepared.samples.test.length) throw new Error('This dataset has no held-out test examples.');
  const model = await loadModel(request.checkpoint);
  try {
    const result = await predictions(model, prepared.samples.test.slice(0, ['detection', 'segmentation', 'pose'].includes(prepared.preprocess.kind) ? 250 : 3000), prepared.preprocess, prepared.shape, request.run.config.batchSize, request.run);
    send({ type: 'score', predictions: result });
  } finally { model.dispose(); }
}

async function predict(request: Extract<WorkerRequest, { type: 'predict' }>) {
  const { id, run, input, checkpoint, explainClass } = request;
  const start = performance.now();
  const preprocess = run.preprocess;
  if (!preprocess) throw new Error('This checkpoint is missing its preprocessing manifest.');
  const key = `${run.id}:${checkpoint.epoch}`;
  if (cachedModel?.key !== key) {
    cachedModel?.model.dispose();
    await releaseEncoders(cachedModel?.encoders);
    cachedModel = undefined;
    await setBackend(run.config.backend);
    const model = await loadModel(checkpoint);
    try {
      cachedModel = { key, model, encoders: await encodersFor(run) };
    } catch (error) {
      model.dispose();
      throw error;
    }
  }
  const { model, encoders } = cachedModel;
  let values: Float32Array;
  if (preprocess.kind === 'detection' || preprocess.kind === 'segmentation' || preprocess.kind === 'pose') {
    if (!(input instanceof Blob) || !encoders.detector) throw new Error('Choose an image first.');
    values = await encoders.detector.encode(input);
  } else if (preprocess.kind === 'text') {
    if (!(input instanceof Blob) || !encoders.text) throw new Error('Enter text to classify.');
    values = await encoders.text.encode(await input.text());
  } else if (preprocess.kind === 'audio') {
    if (!(input instanceof Blob)) throw new Error('Choose an audio clip first.');
    values = logMel(await readClip(input));
  } else if (preprocess.kind === 'image') {
    if (!(input instanceof Blob)) throw new Error('Choose an image first.');
    const pixels = await imageVector(input, preprocess.size);
    values = encoders.image ? await encoders.image.encode(pixels) : pixels;
  } else {
    if (input instanceof Blob) throw new Error('Enter the table features first.');
    values = tableVector(preprocess, input);
    const code = await tableTransformCode(preprocess);
    if (code) {
      const { transformFeatures } = await import('../extensions/table-transform');
      [values] = await transformFeatures(code, [values]);
    }
  }
  const shape = model.inputs[0].shape.slice(1) as number[];
  const tensor = tf.tensor(values, [1, ...shape]);
  let result: tf.Tensor | undefined;
  let heat: tf.Tensor2D | undefined;
  try {
    result = model.predict(tensor) as tf.Tensor;
    if (explainClass !== undefined) {
      if (preprocess.kind !== 'image' || encoders.image) throw new Error('Grad-CAM requires a local image model with a convolutional layer.');
      heat = gradCam(model, tensor, explainClass);
    }
    const heatmap = heat && { width: heat.shape[1], height: heat.shape[0], values: Float32Array.from(await heat.data()) };
    const output = Array.from(await result.data());
    const detection = preprocess.kind === 'detection';
    const segmentation = preprocess.kind === 'segmentation';
    send({ type: 'prediction', id, values: detection || segmentation ? [] : unscale(output, preprocess),
      mask: segmentation ? sparseMask(output, run.labels.length + 1) : undefined,
      objects: detection ? decodeDetections(output, run.labels.length) : undefined,
      milliseconds: performance.now() - start, backend: encoders.image || encoders.text || encoders.detector ? `${tf.getBackend()} + WASM` : tf.getBackend(), heatmap });
  } finally { tf.dispose([tensor, result, heat]); }
}

scope.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  switch (request.type) {
    case 'configure':
      baseUrl = request.baseUrl;
      break;
    case 'import-weights':
      void import('../bridge/import-weights').then(({ importWeights }) => importWeights(request.run, request.specs, request.weights))
        .then(checkpoint => send({ type: 'checkpoint', checkpoint }))
        .catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'train':
      if (training) return;
      stopped = false;
      paused = false;
      training = true;
      void train(request).catch(error => {
        if (stopped) send({ type: 'finish', status: 'stopped', message: 'Training stopped.', predictions: [] });
        else send({ type: 'error', message: errorMessage(error) });
      }).finally(() => { training = false; });
      break;
    case 'pause':
      if (!training || paused || stopped) return;
      paused = true;
      send({ type: 'state', status: 'paused', message: 'Training paused.' });
      break;
    case 'resume':
      if (!training || !paused || stopped) return;
      paused = false;
      releasePause();
      send({ type: 'state', status: 'running', message: 'Training resumed.' });
      break;
    case 'stop':
      stopped = true;
      releasePause();
      break;
    case 'parity':
      void import('./check-portable').then(({ checkPortable }) => checkPortable(request.run, request.checkpoint))
        .then(report => send({ type: 'parity', report }))
        .catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'importance':
      void import('./importance').then(({ featureImportance }) => featureImportance(
        request.project, request.run, request.checkpoint, message => send({ type: 'progress', message }), request.noise,
      )).then(report => send({ type: 'importance', report }))
        .catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'boundary':
      void import('./boundary').then(({ decisionBoundary }) => decisionBoundary(
        request.run, request.checkpoint, request.x, request.y,
      )).then(report => send({ type: 'boundary', report }))
        .catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'landscape':
      void import('./loss-landscape').then(({ lossLandscape }) => lossLandscape(
        request.project, request.run, request.checkpoint,
      )).then(report => send({ type: 'landscape', report }))
        .catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'score':
      void score(request).catch(error => send({ type: 'error', message: errorMessage(error) }));
      break;
    case 'predict':
      predictionQueue = predictionQueue.then(() => predict(request)).catch(error => send({ type: 'error', id: request.id, message: errorMessage(error) }));
  }
});
