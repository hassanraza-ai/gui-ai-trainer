import type { Tokenizer } from '@huggingface/tokenizers';
import type { Tensor, InferenceSession } from 'onnxruntime-web/wasm';

export const textFeatures: 384;
export const textTokens: 128;
export const textLimit: 8000;
export function cleanText(raw: string): string;
export function embedText(tokenizer: Tokenizer, TensorConstructor: typeof Tensor, session: InferenceSession): (raw: string) => Promise<Float32Array>;
