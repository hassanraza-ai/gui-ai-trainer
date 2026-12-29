import type { Epoch, Prediction, Preprocess, Project, Run } from '../domain';
import type { Checkpoint } from '../data/db';

import type { ExternalWeight } from '../bridge/results';

export type FeatureImportance = { stress?: { score: number; amount: number; seed: number }; baseline: number; samples: number; features: Array<{ name: string; change: number }> };

export type BoundaryReport = {
  x: string; y: string; rangeX: [number, number]; rangeY: [number, number]; steps: number; cells: number[];
};

export type LossLandscapeReport = { steps: number; radius: number; values: number[]; samples: number; kernel: string };

export type Heatmap = { width: number; height: number; values: Float32Array };

export type WorkerRequest =
  | { type: 'parity'; run: Run; checkpoint: Checkpoint }
  | { type: 'configure'; baseUrl: string }
  | { type: 'import-weights'; run: Run; specs: ExternalWeight[]; weights: ArrayBuffer }
  | { type: 'train'; project: Project; run: Run; resume?: Checkpoint; initialWeights?: Checkpoint; mobile?: boolean }
  | { type: 'pause' | 'resume' | 'stop' }
  | { type: 'predict'; id: number; run: Run; input: Blob | Record<string, string>; checkpoint: Checkpoint; explainClass?: number }
  | { type: 'importance'; noise?: number; project: Project; run: Run; checkpoint: Checkpoint }
  | { type: 'boundary'; run: Run; checkpoint: Checkpoint; x: string; y: string }
  | { type: 'landscape'; project: Project; run: Run; checkpoint: Checkpoint }
  | { type: 'score'; project: Project; run: Run; checkpoint: Checkpoint };

export type WorkerResponse =
  | { type: 'parity'; report: import('./parity').Parity }
  | { type: 'checkpoint'; checkpoint: Checkpoint }
  | { type: 'state'; status: 'running' | 'paused'; message: string; backend?: string; preprocess?: Preprocess }
  | { type: 'progress'; message: string; fraction?: number }
  | { type: 'restore'; epoch: number; metrics: Epoch[]; bestEpoch: number; preprocess: Preprocess }
  | { type: 'epoch'; tensors?: import('./device').TensorStats; metric: Epoch; bestEpoch: number; predictions: Prediction[] }
  | { type: 'finish'; status: 'completed' | 'stopped'; message: string; predictions: Prediction[]; evaluatedOn?: 'train' | 'val' }
  | { type: 'error'; message: string; id?: number }
  | { type: 'prediction'; id: number; values: number[]; milliseconds: number; backend: string; heatmap?: Heatmap; objects?: Prediction['objects']; mask?: number[] }
  | { type: 'boundary'; report: BoundaryReport }
  | { type: 'landscape'; report: LossLandscapeReport }
  | { type: 'score'; predictions: Prediction[] }
  | { type: 'importance'; report: FeatureImportance };
