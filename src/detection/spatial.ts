import { onnx } from 'onnx-proto';
import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import module from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import { backboneBytes } from '../ml/backbones';
import { detectorFeatures, detectorGrid, detectorImageSize } from './encoding';

export const detectorBackbone = 'mobilenet-v3-small';

// Expose the last spatial activation before global pooling. The source weights are the same pinned ImageNet checkpoint.
export async function detectorBackboneBytes(baseUrl: string) {
  const source = onnx.ModelProto.decode(new Uint8Array(await backboneBytes(detectorBackbone, baseUrl)));
  const graph = source.graph;
  const nodes = graph?.node ?? [];
  const pool = nodes.findLast(node => node.opType === 'GlobalAveragePool');
  const activation = pool?.input?.[0];
  if (!graph || !activation) throw new Error('Could not locate the MobileNet spatial activation.');
  const keep = new Set([activation]);
  graph.node = nodes.toReversed().filter(node => {
    if (!node.output?.some(value => keep.has(value))) return false;
    for (const name of node.input ?? []) keep.add(name);
    return true;
  }).reverse();
  graph.initializer = (graph.initializer ?? []).filter(item => keep.has(item.name ?? ''));
  graph.valueInfo = (graph.valueInfo ?? []).filter(item => keep.has(item.name ?? ''));
  graph.node.push(onnx.NodeProto.create({
    opType: 'Transpose', input: [activation], output: ['spatial_features'],
    attribute: [onnx.AttributeProto.create({ name: 'perm', type: onnx.AttributeProto.AttributeType.INTS, ints: [0, 2, 3, 1] })],
  }));
  graph.output = [onnx.ValueInfoProto.create({ name: 'spatial_features', type: { tensorType: { elemType: 1,
    shape: { dim: [{ dimParam: 'batch' }, { dimValue: detectorGrid }, { dimValue: detectorGrid }, { dimValue: detectorFeatures }] },
  } } })];
  return new Uint8Array(onnx.ModelProto.encode(source).finish());
}

export async function detectorPixels(blob: Blob) {
  const image = await createImageBitmap(blob);
  try {
    const size = detectorImageSize;
    const canvas = new OffscreenCanvas(size, size);
    const context = canvas.getContext('2d');
    if (!context) throw new Error('The browser could not resize the detector image.');
    context.fillStyle = '#000';
    context.fillRect(0, 0, size, size);
    context.drawImage(image, 0, 0, size, size);
    const rgba = context.getImageData(0, 0, size, size).data;
    const rgb = new Float32Array(size * size * 3);
    for (let pixel = 0; pixel < size * size; pixel++) {
      rgb[pixel * 3] = rgba[pixel * 4] / 255;
      rgb[pixel * 3 + 1] = rgba[pixel * 4 + 1] / 255;
      rgb[pixel * 3 + 2] = rgba[pixel * 4 + 2] / 255;
    }
    return rgb;
  } finally { image.close(); }
}

export async function createDetectorExtractor(baseUrl: string) {
  env.wasm.numThreads = 1;
  env.wasm.proxy = false;
  env.wasm.wasmPaths = { wasm, mjs: module };
  const session = await InferenceSession.create(await detectorBackboneBytes(baseUrl), { executionProviders: ['wasm'], graphOptimizationLevel: 'extended' });
  return {
    async encode(blob: Blob) {
      const input = new Tensor('float32', await detectorPixels(blob), [1, detectorImageSize, detectorImageSize, 3]);
      const result = (await session.run({ input })).spatial_features;
      if (!(result.data instanceof Float32Array) || result.data.length !== detectorGrid ** 2 * detectorFeatures) throw new Error('MobileNet returned an invalid spatial feature map.');
      return Float32Array.from(result.data);
    },
    release: () => session.release(),
  };
}
export type DetectorExtractor = Awaited<ReturnType<typeof createDetectorExtractor>>;
