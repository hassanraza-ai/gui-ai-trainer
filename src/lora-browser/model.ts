import { Tokenizer } from '@huggingface/tokenizers';
import proto from 'onnx-proto';
import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import module from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import manifest from './model-manifest.json';
import { eos, hiddenSize, vocabularySize } from './protocol';

async function asset(base: string, file: typeof manifest.model | typeof manifest.tokenizer) {
  const response = await fetch(new URL('backbones/' + file.name, base));
  if (!response.ok) throw new Error('Could not load TinyStories model files. Connect to the internet and retry.');
  const bytes = await response.arrayBuffer();
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  const hash = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('');
  if (hash !== file.sha256 || bytes.byteLength !== file.bytes) throw new Error('TinyStories model files failed their integrity check.');
  return bytes;
}

function exposeFeatures(bytes: ArrayBuffer) {
  const model = proto.onnx.ModelProto.decode(new Uint8Array(bytes));
  const graph = model.graph;
  const logits = graph?.output?.find(item => item.name === 'logits');
  const hidden = graph?.node?.find(item => item.opType === 'MatMul' && item.output?.includes('logits'))?.input?.[0];
  const dims = logits?.type?.tensorType?.shape?.dim;
  if (!graph?.output || !hidden || !dims || Number(dims.at(-1)?.dimValue) !== vocabularySize) {
    throw new Error('The TinyStories checkpoint does not match the browser runtime.');
  }
  graph.output.push({ name: hidden, type: { tensorType: {
    elemType: proto.onnx.TensorProto.DataType.FLOAT, shape: { dim: [...dims.slice(0, -1), { dimValue: hiddenSize }] },
  } } });
  return { bytes: proto.onnx.ModelProto.encode(model).finish(), hidden };
}

export async function openLanguageModel(base: string) {
  env.wasm.numThreads = 1;
  env.wasm.proxy = false;
  env.wasm.wasmPaths = { wasm, mjs: module };
  const [bytes, tokenizerBytes] = await Promise.all([asset(base, manifest.model), asset(base, manifest.tokenizer)]);
  const model = exposeFeatures(bytes);
  const tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(tokenizerBytes)), {});
  const session = await InferenceSession.create(new Uint8Array(model.bytes), { executionProviders: ['wasm'], graphOptimizationLevel: 'extended' });
  return {
    tokenize: (text: string) => tokenizer.encode(text, { add_special_tokens: false }).ids,
    decode: (ids: number[]) => tokenizer.decode(ids, { skip_special_tokens: true }),
    async forward(tokens: number[]) {
      const feeds: Record<string, Tensor> = {};
      for (const input of session.inputNames) {
        if (input === 'input_ids') feeds[input] = new Tensor('int64', BigInt64Array.from(tokens, id => BigInt(id)), [1, tokens.length]);
        else if (input === 'attention_mask') feeds[input] = new Tensor('int64', new BigInt64Array(tokens.length).fill(1n), [1, tokens.length]);
        else if (input === 'position_ids') feeds[input] = new Tensor('int64', BigInt64Array.from(tokens, (_, index) => BigInt(index)), [1, tokens.length]);
        else if (/^past_key_values\.\d+\.(key|value)$/.test(input)) feeds[input] = new Tensor('float32', new Float32Array(0), [1, 16, 0, 4]);
        else throw new Error('The TinyStories checkpoint has an unknown input.');
      }
      const outputs = await session.run(feeds, ['logits', model.hidden]);
      try {
        const logits = outputs.logits.data;
        const hidden = outputs[model.hidden].data;
        if (!(logits instanceof Float32Array) || !(hidden instanceof Float32Array) ||
          logits.length !== tokens.length * vocabularySize || hidden.length !== tokens.length * hiddenSize) {
          throw new Error('The language model returned incompatible tensors.');
        }
        return { logits: new Float32Array(logits), hidden: new Float32Array(hidden) };
      } finally { for (const tensor of Object.values(outputs)) tensor.dispose(); }
    },
    eos,
  };
}

export type BrowserLanguageModel = Awaited<ReturnType<typeof openLanguageModel>>;
