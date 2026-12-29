import { isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, outputSize, type Graph, type GraphNode, type Layer, type ModelSpec, type Preprocess, type Project, type Run } from '../domain';

import { bands, frames } from '../audio/spectrum.mjs';
import { backbones } from './backbones';
import { textFeatures } from '../text/format';
import { detectionChannels, detectionShape, detectorGrid } from '../detection/encoding';
import { maskFeatures, maskGrid } from '../segmentation/masks';

export const layerNames: Record<Layer['type'], string> = {
  conv: 'Conv2D', depthwise: 'Depthwise Conv2D', maxpool: 'Max Pool', avgpool: 'Average Pool', gap: 'Global Average Pool',
  flatten: 'Flatten', dense: 'Dense', dropout: 'Dropout', batchnorm: 'Batch Normalization', activation: 'Activation', reshape: 'Reshape',
};

export const elements = (shape: number[]) => shape.reduce((size, side) => size * side, 1);
const integer = (value: number, min: number, max: number) => Number.isInteger(value) && value >= min && value <= max;

function applyLayer(shape: number[], layer: Layer): { shape: number[]; params: number; operations: number } {
  const params = 0;
  const channels = shape.at(-1)!;
  switch (layer.type) {
    case 'conv':
    case 'depthwise': {
      if (shape.length !== 3) throw new Error('Convolution requires a height × width × channels input.');
      if (!integer(layer.filters, 1, layer.type === 'depthwise' ? 8 : 256) || !integer(layer.kernel, 1, 9) || !integer(layer.stride, 1, 4)) throw new Error('Check filter, kernel and stride limits.');
      const output = layer.type === 'depthwise' ? channels * layer.filters : layer.filters;
      const next = [Math.ceil(shape[0] / layer.stride), Math.ceil(shape[1] / layer.stride), output];
      const count = (layer.kernel ** 2 * (layer.type === 'conv' ? channels : 1) + 1) * output;
      return { shape: next, params: count, operations: 2 * (count - output) * next[0] * next[1] };
    }
    case 'maxpool':
    case 'avgpool': {
      if (shape.length !== 3 || !integer(layer.size, 2, 8) || Math.min(shape[0], shape[1]) < layer.size) throw new Error('Pooling needs a spatial input at least as large as its window.');
      const next = [Math.floor(shape[0] / layer.size), Math.floor(shape[1] / layer.size), channels];
      return { shape: next, params, operations: layer.size ** 2 * elements(next) };
    }
    case 'gap':
      if (shape.length !== 3) throw new Error('Global average pooling needs a spatial input.');
      return { shape: [channels], params, operations: elements(shape) };
    case 'flatten':
      return { shape: [elements(shape)], params, operations: 0 };
    case 'dense':
      if (shape.length !== 1) throw new Error('Place Flatten or Global Average Pool before this Dense layer.');
      if (!integer(layer.units, 1, 1024)) throw new Error('Dense layers need between 1 and 1024 units.');
      return { shape: [layer.units], params: (channels + 1) * layer.units, operations: 2 * channels * layer.units };
    case 'batchnorm':
      if (shape.length !== 1 && shape.length !== 3) throw new Error('Batch normalization needs a vector or image tensor.');
      return { shape, params: channels * 4, operations: 4 * elements(shape) };
    case 'reshape':
      if (layer.shape.length < 1 || layer.shape.length > 3 || !layer.shape.every(side => integer(side, 1, 65_536)) || elements(layer.shape) !== elements(shape)) throw new Error('Reshape must preserve the number of values.');
      return { shape: layer.shape, params, operations: 0 };
    case 'dropout':
      if (!Number.isFinite(layer.rate) || layer.rate < 0 || layer.rate >= 1) throw new Error('Dropout must be between 0 and 0.95.');
      return { shape, params, operations: 0 };
    case 'activation':
      return { shape, params, operations: elements(shape) };
  }
}

export function inputShape(project: Pick<Project, 'task' | 'model' | 'columns' | 'target'>, preprocess?: Preprocess) {
  if (isSegmentation(project.task) || isPose(project.task)) return [maskGrid, maskGrid, maskFeatures];
  if (isDetection(project.task)) return detectionShape.slice();
  if (isText(project.task)) return [textFeatures];
  if (isAudio(project.task)) return [bands, frames, 1];
  if (isImage(project.task)) {
    const backbone = preprocess?.kind === 'image' ? preprocess.backbone : project.model.backbone;
    if (backbone) return [backbones[backbone].features];
    const size = preprocess?.kind === 'image' ? preprocess.size : project.model.imageSize;
    return [size, size, 3];
  }
  if (preprocess?.kind === 'table') return [preprocess.inputSize];
  return [Math.max(1, project.columns.filter(column => column.name !== project.target).length)];
}

export function runInput(run: Run) {
  if (run.preprocess?.kind === 'segmentation' || run.preprocess?.kind === 'pose') return [maskGrid, maskGrid, maskFeatures];
  if (run.preprocess?.kind === 'detection') return detectionShape.slice();
  if (run.preprocess?.kind === 'text') return [textFeatures];
  if (run.preprocess?.kind === 'audio') return [bands, frames, 1];
  if (run.preprocess?.kind === 'image' && run.preprocess.backbone) return [backbones[run.preprocess.backbone].features];
  if (run.preprocess?.kind === 'image') return [run.preprocess.size, run.preprocess.size, 3];
  if (run.preprocess?.kind === 'table') return [run.preprocess.inputSize];
  throw new Error('This checkpoint has no input manifest.');
}

export function inspectModel(model: ModelSpec, shape: number[], outputs: number, batch: number, spatial?: 'detection' | 'segmentation') {
  let current = shape;
  let params = 0;
  let operations = 0;
  let activations = elements(shape);
  const steps: { layer: Layer; input: number[]; output?: number[]; params?: number; operations?: number; activationBytes?: number; error?: string }[] = [];
  let error: string | undefined;
  for (const layer of model.layers) {
    if (layer.disabled) {
      steps.push({ layer, input: current, output: current, params: 0, operations: 0, activationBytes: 0 });
      continue;
    }
    if (error) {
      steps.push({ layer, input: current });
      continue;
    }
    try {
      const next = applyLayer(current, layer);
      steps.push({ layer, input: current, output: next.shape, params: next.params, operations: next.operations, activationBytes: 4 * elements(next.shape) * batch });
      current = next.shape;
      params += next.params;
      operations += next.operations;
      activations += elements(current);
    } catch (cause) {
      error = (cause as Error).message;
      steps.push({ layer, input: current, error });
    }
  }
  const grid = spatial === 'segmentation' ? maskGrid : detectorGrid;
  if (!error && spatial && (current.length !== 3 || current[0] !== grid || current[1] !== grid)) {
    error = `The model head needs a ${grid} × ${grid} feature map. Use stride 1 and preserve spatial dimensions.`;
  } else if (!error && !spatial && current.length !== 1) error = 'Add Flatten or Global Average Pool before the output head.';
  if (!error && outputs < 1) error = 'Add labels in Data before training.';
  const head = spatial ? (current.at(-1)! + 1) * (spatial === 'detection' ? detectionChannels(outputs) : outputs + 1) : (elements(current) + 1) * Math.max(1, outputs);
  const headOps = 2 * head * (spatial ? grid ** 2 : 1);
  const headShape = spatial ? [grid, grid, spatial === 'detection' ? detectionChannels(outputs) : outputs + 1] : [outputs];
  const outputHead = { input: current, output: headShape, params: head, operations: headOps, activationBytes: 4 * elements(headShape) * batch };
  return { steps, outputHead, params: params + head, operations: operations + headOps, memory: 4 * ((params + head) * 6 + activations * batch * 3), error };
}

export const graphPorts: Record<GraphNode, { input: string[]; output: string; label: string }> = {
  dataset: { input: [], output: 'Dataset', label: 'Dataset' },
  transform: { input: ['Dataset'], output: 'Dataset', label: 'Transform' },
  split: { input: ['Dataset'], output: 'Splits', label: 'Split' },
  model: { input: [], output: 'Model', label: 'Model' },
  loss: { input: [], output: 'Loss', label: 'Loss' },
  optimizer: { input: [], output: 'Optimizer', label: 'Optimizer' },
  trainer: { input: ['Splits', 'Model', 'Optimizer', 'Loss'], output: 'Run', label: 'Trainer' },
  evaluator: { input: ['Run'], output: 'Metrics', label: 'Evaluator' },
  playground: { input: ['Run'], output: 'Prediction', label: 'Playground' },
  exporter: { input: ['Run'], output: 'Artifact', label: 'Exporter' },
};

export function connectionError(graph: Graph, source: GraphNode, target: GraphNode) {
  if (source === target) return 'A node cannot connect to itself.';
  const port = graphPorts[source].output;
  if (!graphPorts[target].input.includes(port)) return `${graphPorts[target].label} cannot receive a ${port} connection.`;
  if (graph.edges.some(edge => edge.target === target && graphPorts[edge.source].output === port)) return `${graphPorts[target].label} already has a ${port} connection.`;
}

export function graphError(graph: Graph) {
  const valid: Graph = { edges: [], positions: {} };
  for (const edge of graph.edges) {
    const error = connectionError(valid, edge.source, edge.target);
    if (error) return error;
    valid.edges.push(edge);
  }
  const upstream = (node: GraphNode) => graph.edges.find(edge => edge.target === node)?.source;
  const from = upstream('split');
  if (from !== 'dataset' && !(from === 'transform' && upstream('transform') === 'dataset')) return 'Connect Dataset to Split, directly or through Transform.';
  const missing = graphPorts.trainer.input.filter(port => !graph.edges.some(edge => edge.target === 'trainer' && graphPorts[edge.source].output === port));
  if (missing.length) return `Trainer needs connections for ${missing.join(', ')}.`;
}

export function usesAugmentation(graph: Graph) {
  return graph.edges.some(edge => edge.source === 'transform' && edge.target === 'split');
}

export function tableTransformSettings(project: Project) {
  const table = project.task === 'tabular-classification' || project.task === 'tabular-regression';
  if (!table || !usesAugmentation(project.graph)) return;
  if (project.graph.tableExtension) return { transformExtension: project.graph.tableExtension };
  if (project.graph.tableTransform) return { customTransform: project.graph.tableTransform };
}

export function requiresCustomTransform(run: Run) {
  return run.preprocess?.kind === 'table' && Boolean(run.preprocess.customTransform || run.preprocess.transformExtension);
}

export function projectModelInfo(project: Project, preprocess?: Preprocess) {
  const info = inspectModel(project.model, inputShape(project, preprocess), outputSize(project.task, project.labels), project.config.batchSize, isSegmentation(project.task) ? 'segmentation' : isDetection(project.task) ? 'detection' : undefined);
  if (isText(project.task) || isDetection(project.task) || isSegmentation(project.task) || isPose(project.task)) return { ...info, memory: info.memory + 96 * 1024 ** 2 };
  const backbone = project.model.backbone && backbones[project.model.backbone];
  if (!backbone) return info;
  const error = !isImage(project.task) || project.model.imageSize !== backbone.size ? 'The pretrained backbone needs 224 × 224 image input.' : info.error;
  return { ...info, error, memory: info.memory + backbone.bytes * 2 + 64 * 1024 ** 2 };

}

export function mobileTrainingError(project: Project, preprocess?: Preprocess) {
  const mlpLayers = ['dense', 'dropout', 'batchnorm', 'activation'];
  if (!project.task.startsWith('tabular-') || project.model.backbone ||
      project.model.layers.some(layer => !layer.disabled && !mlpLayers.includes(layer.type))) {
    return 'On phones and tablets, train a small tabular MLP locally. Use Compute Bridge or a desktop for other models.';
  }
  if (project.samples.length > 5000 || projectModelInfo(project, preprocess).params > 100_000) {
    return 'Mobile training supports up to 5,000 rows and 100,000 model parameters. Use Compute Bridge or a desktop for larger runs.';
  }
  if (project.config.batchSize > 16) return 'Set Batch size to 16 or less for mobile training.';
}

export function headActivation(project: Pick<Project, 'task'>) {
  if (isRegression(project.task) || isDetection(project.task) || isSegmentation(project.task)) return 'linear';
  return isPose(project.task) || project.task === 'image-multilabel' ? 'sigmoid' : 'softmax';
}

export const memoryLimit = 320 * 1024 ** 2;
