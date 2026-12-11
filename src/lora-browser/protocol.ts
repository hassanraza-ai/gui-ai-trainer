import type { LoraRow } from '../bridge/lora';

export const modelName = 'TinyStories-1M';
export const modelRevision = 'b873615e9ceb8f2cdb6c14a90641c99052fa4a7f';
export const hiddenSize = 64;
export const vocabularySize = 50_257;
export const eos = 50_256;
export const contextSize = 96;
export const maxCompletionTokens = 12;
export const maxRows = { train: 12, val: 6 };

export interface BrowserSettings {
  steps: number;
  rank: number;
  seed: number;
  learningRate: number;
}

export interface Adapter {
  rank: number;
  a: Float32Array<ArrayBuffer>;
  b: Float32Array<ArrayBuffer>;
}

export interface BrowserLoraReport {
  baseline: number;
  validation: number;
  losses: number[];
  trainTokens: number;
  validationTokens: number;
}

export type BrowserLoraRequest =
  | { type: 'train'; base: string; rows: LoraRow[]; settings: BrowserSettings }
  | { type: 'generate'; base: string; prompt: string; adapter: Adapter };

export type BrowserLoraResponse =
  | { type: 'progress'; message: string }
  | { type: 'trained'; adapter: Adapter; report: BrowserLoraReport }
  | { type: 'generated'; baseline: string; adapted: string }
  | { type: 'error'; message: string };

export function validRank(rank: number) {
  return Number.isInteger(rank) && rank >= 2 && rank <= 8;
}
