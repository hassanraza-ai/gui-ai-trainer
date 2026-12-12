export const SCHEMA_VERSION = '1.0.0';
export const APP_VERSION = '0.1.0';

export type Task = 'image-classification' | 'image-multilabel' | 'tabular-classification' | 'tabular-regression' | 'audio-classification' | 'keyword-spotting' | 'text-classification' | 'object-detection' | 'image-segmentation' | 'image-pose';
export const backboneIds = ['mobilenet-v3-small', 'efficientnet-lite0'] as const;
export type Backbone = typeof backboneIds[number];
export type Mode = 'design' | 'data' | 'train' | 'evaluate' | 'play' | 'ship';
export type Split = 'train' | 'val' | 'test';
export type Activation = 'linear' | 'relu' | 'sigmoid' | 'tanh' | 'softmax';
export interface Label { id: string; name: string; color: string }
export interface BoxAnnotation {
  id: string;
  labelId: string;
  x: number;
  y: number;
  width: number;
  height: number;
}
export interface Point { x: number; y: number }
export interface PosePoint extends Point { labelId: string }
export interface MaskRegion { id: string; labelId: string; points: Point[] }
export interface Sample {
  id: string;
  hash: string;
  name: string;
  mime: string;
  bytes: number;
  labels: string[];
  split: Split;
  excluded?: boolean;
  width?: number;
  height?: number;
  fingerprint?: string;
  boxes?: BoxAnnotation[];
  regions?: MaskRegion[];
  keypoints?: PosePoint[];
  group?: string;
  addedAt: string;
}

export type Layer =
  | { id: string; type: 'dense'; units: number; activation: Activation; disabled?: boolean }
  | { id: string; type: 'conv' | 'depthwise'; filters: number; kernel: number; stride: number; activation: Activation; disabled?: boolean }
  | { id: string; type: 'maxpool' | 'avgpool'; size: number; disabled?: boolean }
  | { id: string; type: 'gap' | 'flatten' | 'batchnorm'; disabled?: boolean }
  | { id: string; type: 'dropout'; rate: number; disabled?: boolean }
  | { id: string; type: 'activation'; activation: Activation; disabled?: boolean }
  | { id: string; type: 'reshape'; shape: number[]; disabled?: boolean };

export interface ModelSpec { name: string; imageSize: number; layers: Layer[]; backbone?: Backbone }
export interface TrainConfig {
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: 'adam' | 'sgd' | 'rmsprop';
  schedule: 'constant' | 'cosine' | 'step';
  loss: 'default' | 'mae';
  patience: number;
  seed: number;
  backend: 'auto' | 'cpu' | 'webgl';
  shuffle: boolean;
  balance: boolean;
  timeBudget: number;
  pauseHidden: boolean;
}
export interface Augment {
  flip: boolean;
  rotate: number;
  crop: number;
  jitter: number;
  grayscale: boolean;
  blur: number;
}

export const graphNodes = ['dataset', 'transform', 'split', 'model', 'loss', 'optimizer', 'trainer', 'evaluator', 'playground', 'exporter'] as const;
export type GraphNode = typeof graphNodes[number];
export type ExtensionVersion = { id: string; version: string };
export interface Graph { edges: Array<{ source: GraphNode; target: GraphNode }>; positions: Partial<Record<GraphNode, { x: number; y: number }>>; tableTransform?: string; tableExtension?: ExtensionVersion }

export type Column = { name: string; kind: 'number' | 'category'; encoding?: 'ordinal' };
export type Feature = { name: string; kind: 'number'; mean: number; scale: number } | { name: string; kind: 'category'; values: string[]; encoding?: 'ordinal' };
export type Preprocess = { kind: 'image'; size: number; backbone?: Backbone } | { kind: 'audio'; version: 1 } | { kind: 'text'; version: 1 } | { kind: 'detection'; version: 1 } | { kind: 'segmentation'; version: 1 } | { kind: 'pose'; version: 1 } | { kind: 'table'; features: Feature[]; inputSize: number; target?: { mean: number; scale: number }; customTransform?: string; transformExtension?: ExtensionVersion };

export interface Epoch {
  epoch: number;
  loss: number;
  valLoss: number | null;
  score: number | null;
  valScore: number | null;
  seconds: number;
  learningRate: number;
  samplesPerSecond: number;
}
export interface Prediction {
  sampleId: string;
  name: string;
  actual: number[];
  values: number[];
  group?: string;
  mask?: number[];
  actualMask?: number[];
  objects?: Array<{ x: number; y: number; width: number; height: number; label: number; score: number }>;
  truth?: Array<{ x: number; y: number; width: number; height: number; label: number }>;
}
export interface SearchTrial {
  id: string;
  index: number;
  total: number;
  width: number;
  dropout: number | null;
  augmentation: number | null;
}
export interface Run {
  id: string;
  name: string;
  notes: string;
  createdAt: string;
  status: 'running' | 'paused' | 'completed' | 'stopped' | 'failed';
  config: TrainConfig;
  model: ModelSpec;
  task: Task;
  labels: Label[];
  augment: Augment;
  datasetHash: string;
  preprocess?: Preprocess;
  metrics: Epoch[];
  predictions?: Prediction[];
  evaluatedOn?: 'test' | 'val' | 'train';
  holdoutUses?: number;
  backend?: string;
  checkpoint?: number;
  bestEpoch?: number;
  error?: string;
  trial?: SearchTrial;
  forkedFrom?: { runId: string; name: string; epoch: number };
}
export interface TestCase {
  id: string;
  name: string;
  hash?: string;
  mime?: string;
  row?: string[];
  expected: string;
}
export const maxDatasetSnapshots = 12;
export interface DatasetSnapshot {
  version: number;
  createdAt: string;
  hash: string;
  definitionHash: string;
  samples: Array<{ id: string; hash: string; annotationHash: string; split: Split; excluded: boolean }>;
}
export interface Project {
  schemaVersion: typeof SCHEMA_VERSION;
  id: string;
  name: string;
  description: string;
  createdAt: string;
  updatedAt: string;
  saveRevision?: string;
  assignment?: { code: string; seed: number; datasetHash: string };
  task: Task;
  labels: Label[];
  samples: Sample[];
  datasetSnapshots?: DatasetSnapshot[];
  columns: Column[];
  target: string;
  model: ModelSpec;
  config: TrainConfig;
  augment: Augment;
  graph: Graph;
  runs: Run[];
  tests: TestCase[];
  archived?: boolean;
  splitLocked: boolean;
  guided?: boolean;
  modelReviewed?: boolean;
  played?: boolean;
  shipped?: boolean;
}

export const taskNames: Record<Task, string> = {
  'image-classification': 'Image classification',
  'image-multilabel': 'Multi-label images',
  'tabular-classification': 'Tabular classification',
  'tabular-regression': 'Tabular regression',
  'audio-classification': 'Audio classification',
  'keyword-spotting': 'Keyword spotting',
  'text-classification': 'Text classification',
  'object-detection': 'Object detection',
  'image-segmentation': 'Semantic segmentation',
  'image-pose': 'Pose estimation',
};

export const modeLabels: Record<Mode, string> = {
  design: 'Design', data: 'Data', train: 'Train', evaluate: 'Evaluate', play: 'Play', ship: 'Ship',
};
export const splitNames: Record<Split, string> = { train: 'Train', val: 'Validation', test: 'Test' };
const labelColors = ['#ffb66d', '#74d7a7', '#b3a2ff', '#7ec7ec', '#efa6c8', '#ead176', '#ffa29a', '#a7c981'];
export const isPose = (task: Task) => task === 'image-pose';
export const isSegmentation = (task: Task) => task === 'image-segmentation';
export const isDetection = (task: Task) => task === 'object-detection';
export const isImage = (task: Task) => task.startsWith('image-') || isDetection(task);
export const isAudio = (task: Task) => task === 'audio-classification' || task === 'keyword-spotting';
export const isText = (task: Task) => task === 'text-classification';
export const isRegression = (task: Task) => task === 'tabular-regression';
export const uid = () => crypto.randomUUID();
export const makeLabel = (name: string, index: number): Label => ({ id: uid(), name, color: labelColors[index % labelColors.length] });

export const defaultConfig: TrainConfig = {
  epochs: 12, batchSize: 16, learningRate: 0.003, optimizer: 'adam', schedule: 'constant',
  loss: 'default', patience: 4, seed: 42, backend: 'auto', shuffle: true, balance: false,
  timeBudget: 0, pauseHidden: false,
};
export const defaultAugment: Augment = { flip: false, rotate: 0, crop: 0, jitter: 0, grayscale: false, blur: 0 };
export const defaultGraph: Graph = {
  edges: [
    { source: 'dataset', target: 'transform' }, { source: 'transform', target: 'split' },
    { source: 'split', target: 'trainer' }, { source: 'model', target: 'trainer' },
    { source: 'loss', target: 'trainer' }, { source: 'optimizer', target: 'trainer' },
    { source: 'trainer', target: 'evaluator' }, { source: 'trainer', target: 'playground' }, { source: 'trainer', target: 'exporter' },
  ],
  positions: {
    dataset: { x: 0, y: 0 }, transform: { x: 190, y: 0 }, split: { x: 380, y: 0 },
    model: { x: 190, y: 132 }, optimizer: { x: 190, y: 264 }, loss: { x: 190, y: 396 },
    trainer: { x: 570, y: 130 }, evaluator: { x: 760, y: 0 },
    playground: { x: 760, y: 132 }, exporter: { x: 760, y: 264 },
  },
};

export function makeModel(task: Task): ModelSpec {
  if (isPose(task)) return { name: 'MobileNetV3 pose head', imageSize: 224, layers: [
    { id: 'pose_features', type: 'conv', filters: 12, kernel: 3, stride: 2, activation: 'relu' },
    { id: 'pose_flatten', type: 'flatten' },
    { id: 'pose_hidden', type: 'dense', units: 48, activation: 'relu' },
  ] };
  if (isSegmentation(task)) return { name: 'MobileNetV3 mask decoder', imageSize: 224, layers: [
    { id: 'segmentation_skip', type: 'conv', filters: 16, kernel: 1, stride: 1, activation: 'relu' },
    { id: 'segmentation_mask', type: 'conv', filters: 16, kernel: 3, stride: 1, activation: 'relu' },
  ] };
  if (isDetection(task)) return { name: 'MobileNetV3 spatial detector', imageSize: 224,
    layers: [
      { id: 'detector_projection', type: 'conv', filters: 24, kernel: 1, stride: 1, activation: 'relu' },
      { id: 'detector_conv', type: 'conv', filters: 24, kernel: 3, stride: 1, activation: 'relu' },
    ] };
  const layers: Layer[] = isImage(task) || isAudio(task) ? [
    { id: uid(), type: 'conv', filters: 8, kernel: 3, stride: 1, activation: 'relu' },
    { id: uid(), type: 'maxpool', size: 2 },
    { id: uid(), type: 'conv', filters: 16, kernel: 3, stride: 1, activation: 'relu' },
    { id: uid(), type: 'maxpool', size: 2 },
    { id: uid(), type: 'flatten' },
    { id: uid(), type: 'dense', units: 24, activation: 'relu' },
  ] : [
    { id: uid(), type: 'dense', units: 24, activation: 'relu' },
    { id: uid(), type: 'dense', units: 12, activation: 'relu' },
  ];
  return { name: isAudio(task) ? 'Spectrogram CNN' : isImage(task) ? 'Tiny CNN' : isText(task) ? 'MiniLM classifier head' : 'Tabular MLP', imageSize: 32, layers };
}

export function updateDetectorModel(project: Project): Project {
  return isDetection(project.task) && project.model.imageSize !== 224 && !project.runs.length
    ? { ...project, model: makeModel(project.task) } : project;
}

export function createProject(name: string, task: Task, description = ''): Project {
  const now = new Date().toISOString();
  return {
    schemaVersion: SCHEMA_VERSION, id: uid(), name, task, description, createdAt: now, updatedAt: now,
    labels: [], samples: [], runs: [], tests: [], columns: [], target: '', splitLocked: false,
    graph: structuredClone(defaultGraph), config: { ...defaultConfig },
    augment: { ...defaultAugment }, model: makeModel(task),
  };
}

export function recentRun(project: Project): Run | undefined {
  return project.runs.find(run => run.checkpoint !== undefined);
}

export function outputSize(task: Task, labels: Label[]) {
  if (isPose(task)) return labels.length * 2;
  return isRegression(task) || (task === 'image-multilabel' && labels.length === 1) ? 1 : labels.length;
}

export function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}
