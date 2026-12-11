import { Tokenizer } from '@huggingface/tokenizers';
import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import module from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import { textAsset, textModelFile, textTokenizerFile, textTokens } from './format';
import { embedText } from './embedding.mjs';

export async function createTextEncoder(baseUrl: string) {
  env.wasm.numThreads = 1;
  env.wasm.proxy = false;
  env.wasm.wasmPaths = { wasm, mjs: module };
  const [weights, config] = await Promise.all([textAsset(textModelFile, baseUrl), textAsset(textTokenizerFile, baseUrl)]);
  const tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(config)), { model_max_length: textTokens });
  const session = await InferenceSession.create(weights, { executionProviders: ['wasm'], graphOptimizationLevel: 'extended' });
  return {
    encode: embedText(tokenizer, Tensor, session),
    release: () => session.release(),
  };
}

export type TextEncoderSession = Awaited<ReturnType<typeof createTextEncoder>>;
