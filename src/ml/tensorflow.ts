import * as tf from '@tensorflow/tfjs';
import * as layers from '@tensorflow/tfjs-layers';
import type { Checkpoint } from '../data/db';
import { isDetection, isRegression, isSegmentation, isPose, type Run, type Layer, type ModelSpec, type Task, type TrainConfig } from '../domain';
import { headActivation } from './spec';
import { detectionChannels } from '../detection/encoding';
import { detectionLoss } from '../detection/loss';
import { maskPixels } from '../segmentation/masks';

export { tf, layers };

export async function setBackend(request: TrainConfig['backend']) {
  if (request !== 'cpu') {
    try {
      if (typeof OffscreenCanvas === 'undefined') throw new Error('OffscreenCanvas is unavailable.');
      if (await tf.setBackend('webgl')) {
        const probe = tf.scalar(1);
        try { await probe.data(); } finally { probe.dispose(); }
        return 'webgl';
      }
    } catch {
      // The portable CPU backend is available when graphics are disabled or a context fails.
    }
  }
  if (!await tf.setBackend('cpu')) throw new Error('Could not initialize TensorFlow.js.');
  return 'cpu';
}

function createLayer(layer: Layer, seed: number) {
  const name = `layer_${layer.id.replace(/[^a-z0-9]/gi, '_')}`;
  switch (layer.type) {
    case 'dense':
      return layers.layers.dense({ name, units: layer.units, activation: layer.activation, kernelInitializer: layers.initializers.glorotUniform({ seed }) });
    case 'conv':
      return layers.layers.conv2d({ name, filters: layer.filters, kernelSize: layer.kernel, strides: layer.stride, padding: 'same', activation: layer.activation, kernelInitializer: layers.initializers.glorotUniform({ seed }) });
    case 'depthwise':
      return layers.layers.depthwiseConv2d({ name, depthMultiplier: layer.filters, kernelSize: layer.kernel, strides: layer.stride, padding: 'same', activation: layer.activation, depthwiseInitializer: layers.initializers.glorotUniform({ seed }) });
    case 'maxpool':
      return layers.layers.maxPooling2d({ name, poolSize: layer.size, strides: layer.size });
    case 'avgpool':
      return layers.layers.averagePooling2d({ name, poolSize: layer.size, strides: layer.size });
    case 'gap':
      return layers.layers.globalAveragePooling2d({ name });
    case 'flatten':
      return layers.layers.flatten({ name });
    case 'batchnorm':
      return layers.layers.batchNormalization({ name, axis: -1 });
    case 'dropout':
      return layers.layers.dropout({ name, rate: layer.rate, seed });
    case 'activation':
      return layers.layers.activation({ name, activation: layer.activation });
    case 'reshape':
      return layers.layers.reshape({ name, targetShape: layer.shape });
  }
}

export function trainLoss(task: Task, config: TrainConfig) {
  if (isRegression(task)) return config.loss === 'mae' ? 'meanAbsoluteError' : 'meanSquaredError';
  return task === 'image-multilabel' ? 'binaryCrossentropy' : 'categoricalCrossentropy';
}

function optimizer(config: TrainConfig) {
  if (config.optimizer === 'sgd') return tf.train.sgd(config.learningRate);
  if (config.optimizer === 'rmsprop') return tf.train.rmsprop(config.learningRate);
  return tf.train.adam(config.learningRate);
}

export function compile(model: layers.LayersModel, task: Task, config: TrainConfig, classes = 0) {
  if (isPose(task)) {
    model.compile({ optimizer: optimizer(config), loss: (target, predicted) => tf.tidy(() => {
      const known = target.greaterEqual(0).toFloat();
      return predicted.sub(target).square().mul(known).sum().div(known.sum().maximum(1));
    }) });
    return;
  }
  if (isSegmentation(task)) {
    model.compile({ optimizer: optimizer(config), loss: (target, logits) => tf.tidy(() => {
      const truth = target.reshape([-1, maskPixels, classes + 1]);
      const output = logits.reshape([-1, maskPixels, classes + 1]);
      const weights = tf.onesLike(truth.slice([0, 0, 0], [-1, -1, 1])).sub(truth.slice([0, 0, 0], [-1, -1, 1]).mul(0.65));
      const perPixel = tf.logSoftmax(output, -1).mul(truth).sum(-1, true).neg();
      return perPixel.mul(weights).sum().div(weights.sum().maximum(1));
    }) });
    return;
  }
  if (isDetection(task)) {
    model.compile({ optimizer: optimizer(config), loss: detectionLoss(classes) });
    return;
  }
  model.compile({
    optimizer: optimizer(config),
    loss: trainLoss(task, config),
    metrics: [isRegression(task) ? 'mae' : task === 'image-multilabel' ? 'binaryAccuracy' : 'categoricalAccuracy'],
  });
}

export function buildModel(spec: ModelSpec, shape: number[], outputs: number, task: Task, config: TrainConfig) {
  const input = layers.input({ name: 'input', shape });
  let value = input;
  spec.layers.filter(layer => !layer.disabled).forEach((layer, index) => { value = createLayer(layer, config.seed + index + 1).apply(value) as layers.SymbolicTensor; });
  const detection = isDetection(task);
  const segmentation = isSegmentation(task);
  const logits = layers.layers.dense({
    name: 'prediction', units: detection ? detectionChannels(outputs) : segmentation ? outputs + 1 : outputs, activation: headActivation({ task }),
    kernelInitializer: layers.initializers.glorotUniform({ seed: config.seed + 213 }),
  }).apply(value) as layers.SymbolicTensor;
  const prediction = detection || segmentation ? layers.layers.flatten({ name: 'spatial_grid' }).apply(logits) as layers.SymbolicTensor : logits;
  const model = layers.model({ inputs: input, outputs: prediction });
  compile(model, task, config, outputs);
  return model;
}

export function loadModel(checkpoint: Checkpoint, restoreOptimizer = false) {
  return layers.loadLayersModel(tf.io.fromMemory({
    modelTopology: checkpoint.topology as object, weightSpecs: checkpoint.specs as tf.io.WeightsManifestEntry[],
    weightData: checkpoint.weights, trainingConfig: restoreOptimizer ? checkpoint.trainingConfig as tf.io.TrainingConfig : undefined,
  }), { strict: false });
}

export async function restoreTrainingModel(checkpoint: Checkpoint, run: Run) {
  if (!isDetection(run.task) && !isSegmentation(run.task) && !isPose(run.task)) return loadModel(checkpoint, true);
  const model = await loadModel(checkpoint);
  compile(model, run.task, run.config, run.labels.length);
  const specs = checkpoint.specs as tf.io.WeightsManifestEntry[];
  const decoded = tf.io.decodeWeights(checkpoint.weights, specs);
  try {
    const weights = specs.filter(spec => spec.group === 'optimizer').map(spec => ({ name: spec.name, tensor: decoded[spec.name] }));
    if (weights.length) await model.optimizer.setWeights(weights);
    return model;
  } catch (error) {
    model.optimizer.dispose();
    model.dispose();
    throw error;
  } finally { tf.dispose(Object.values(decoded)); }
}

export async function saveModel(model: layers.LayersModel, runId: string, epoch: number, customLoss = false): Promise<Checkpoint> {
  let result: Checkpoint | undefined;
  await model.save(tf.io.withSaveHandler(async artifacts => {
    const { modelTopology, weightSpecs, weightData, trainingConfig } = artifacts;
    if (!modelTopology || !weightSpecs || !weightData) throw new Error('TensorFlow.js did not return complete checkpoint data.');
    let weights = Array.isArray(weightData) ? tf.io.concatenateArrayBuffers(weightData) : weightData;
    if (customLoss && model.optimizer) {
      // LayersModel can't serialize a custom loss. Save the optimizer tensors alongside the head.
      const named = await model.optimizer.getWeights();
      try {
        const optimizerWeights = await tf.io.encodeWeights(named, 'optimizer');
        weights = tf.io.concatenateArrayBuffers([weights, optimizerWeights.data]);
        weightSpecs.push(...optimizerWeights.specs);
      } finally { named.find(item => item.name === 'iter')?.tensor.dispose(); }
    }
    result = { runId, epoch, topology: modelTopology, specs: weightSpecs, weights, trainingConfig };
    return { modelArtifactsInfo: tf.io.getModelArtifactsInfoForJSON(artifacts) };
  }), { includeOptimizer: !customLoss });
  if (!result) throw new Error('Unable to save the training checkpoint.');
  return result;
}

export function updateLearningRate(model: layers.LayersModel, rate: number) {
  const optimizer = model.optimizer as tf.Optimizer & { setLearningRate?: (value: number) => void; learningRate?: number };
  if (optimizer.setLearningRate) optimizer.setLearningRate(rate);
  else optimizer.learningRate = rate;
}
