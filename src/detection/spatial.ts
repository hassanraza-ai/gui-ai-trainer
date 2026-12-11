import { onnx } from 'onnx-proto';
import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import module from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import { backboneBytes } from '../ml/backbones';
import { detectorFeatures, detectorGrid, detectorImageSize } from './encoding';
import { maskFeatures, maskGrid } from '../segmentation/masks';

export const detectorBackbone = 'mobilenet-v3-small';

// Expose the last spatial activation before global pooling. The source weights are the same pinned ImageNet checkpoint.
const early = '/model/blocks/blocks.1/blocks.1.1/Add_output_0';
const deep = '/model/blocks/blocks.2/blocks.2.2/Add_output_0';

export async function detectorBackboneBytes(baseUrl: string, segmentation = false) {
  const source = onnx.ModelProto.decode(new Uint8Array(await backboneBytes(detectorBackbone, baseUrl)));
  const graph = source.graph;
  const nodes = graph?.node ?? [];
  const pool = nodes.findLast(node => node.opType === 'GlobalAveragePool');
  const detectorActivation = pool?.input?.[0];
  if (!graph || !detectorActivation) throw new Error('Could not locate the MobileNet spatial activation.');
  const wanted = segmentation ? [early, deep] : [detectorActivation];
  if (wanted.some(name => !nodes.some(node => node.output?.includes(name)))) throw new Error('The MobileNet backbone lacks the expected feature map.');
  const keep = new Set(wanted);
  graph.node = nodes.toReversed().filter(node => {
    if (!node.output?.some(value => keep.has(value))) return false;
    for (const name of node.input ?? []) keep.add(name);
    return true;
  }).reverse();
  graph.initializer = (graph.initializer ?? []).filter(item => keep.has(item.name ?? ''));
  graph.valueInfo = (graph.valueInfo ?? []).filter(item => keep.has(item.name ?? ''));
  let activation = detectorActivation;
  if (segmentation) {
    graph.initializer.push(onnx.TensorProto.create({
      name: 'forge_resize_scales', dataType: onnx.TensorProto.DataType.FLOAT, dims: [4], floatData: [1, 1, 2, 2],
    }));
    graph.node.push(
      onnx.NodeProto.create({ opType: 'Resize', input: [deep, '', 'forge_resize_scales'], output: ['forge_upsampled'] }),
      onnx.NodeProto.create({ opType: 'Concat', input: [early, 'forge_upsampled'], output: ['forge_skip_features'],
        attribute: [onnx.AttributeProto.create({ name: 'axis', type: onnx.AttributeProto.AttributeType.INT, i: 1 })] }),
    );
    activation = 'forge_skip_features';
  }
  const grid = segmentation ? maskGrid : detectorGrid;
  const features = segmentation ? maskFeatures : detectorFeatures;
  graph.node.push(onnx.NodeProto.create({
    opType: 'Transpose', input: [activation], output: ['spatial_features'],
    attribute: [onnx.AttributeProto.create({ name: 'perm', type: onnx.AttributeProto.AttributeType.INTS, ints: [0, 2, 3, 1] })],
  }));
  graph.output = [onnx.ValueInfoProto.create({ name: 'spatial_features', type: { tensorType: { elemType: 1,
    shape: { dim: [{ dimParam: 'batch' }, { dimValue: grid }, { dimValue: grid }, { dimValue: features }] },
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

export async function createDetectorExtractor(baseUrl: string, segmentation = false) {
  env.wasm.numThreads = 1;
  env.wasm.proxy = false;
  env.wasm.wasmPaths = { wasm, mjs: module };
  const session = await InferenceSession.create(await detectorBackboneBytes(baseUrl, segmentation), { executionProviders: ['wasm'], graphOptimizationLevel: 'extended' });
  return {
    async encode(blob: Blob) {
      const input = new Tensor('float32', await detectorPixels(blob), [1, detectorImageSize, detectorImageSize, 3]);
      const result = (await session.run({ input })).spatial_features;
      if (!(result.data instanceof Float32Array) || result.data.length !== (segmentation ? maskGrid ** 2 * maskFeatures : detectorGrid ** 2 * detectorFeatures)) throw new Error('MobileNet returned an invalid spatial feature map.');
      return Float32Array.from(result.data);
    },
    release: () => session.release(),
  };
}
export type DetectorExtractor = Awaited<ReturnType<typeof createDetectorExtractor>>;
