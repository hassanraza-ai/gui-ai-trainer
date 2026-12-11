import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import module from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import type { Backbone } from '../domain';
import { backboneBytes, backbones } from './backbones';

env.wasm.numThreads = 1;
env.wasm.proxy = false;
env.wasm.wasmPaths = { wasm, mjs: module };

export async function createExtractor(id: Backbone, baseUrl: string) {
  const session = await InferenceSession.create(await backboneBytes(id, baseUrl), {
    executionProviders: ['wasm'], graphOptimizationLevel: 'extended',
  });
  const { size, features } = backbones[id];
  return {
    id,
    async encode(rgb: Float32Array): Promise<Float32Array> {
      const output = await session.run({ input: new Tensor('float32', rgb, [1, size, size, 3]) });
      const featureTensor = output.features;
      if (!(featureTensor.data instanceof Float32Array) || featureTensor.data.length !== features) throw new Error('The pretrained backbone returned an invalid feature vector.');
      return new Float32Array(featureTensor.data);
    },
    release: () => session.release(),
  };
}

export type Extractor = Awaited<ReturnType<typeof createExtractor>>;
