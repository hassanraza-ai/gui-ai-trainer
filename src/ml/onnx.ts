import proto, { type onnx as Onnx } from 'onnx-proto';
import type { Checkpoint } from '../data/db';
import { outputSize, type Activation, type Layer, type Run } from '../domain';
import { backbones } from './backbones';
import { detectionFields, detectionOutputSize, detectorAnchors, detectorGrid } from '../detection/encoding';
import { maskGrid, maskPixels } from '../segmentation/masks';
import { headActivation, inspectModel, runInput } from './spec';

const { onnx } = proto;

type Tensor = { name: string; shape: number[]; values: Float32Array<ArrayBuffer> };
const elementCount = (shape: number[]) => shape.reduce((size, axis) => size * axis, 1);

export function checkpointWeights(checkpoint: Checkpoint): Tensor[] {
  let offset = 0;
  const results: Tensor[] = [];
  for (const raw of checkpoint.specs) {
    const spec = raw as { name: string; shape: number[]; dtype: string; group?: string };
    const length = elementCount(spec.shape);
    if (spec.dtype !== 'float32' && spec.dtype !== 'int32' && spec.dtype !== 'bool') throw new Error(`Unsupported checkpoint dtype ${spec.dtype}.`);
    const lengthBytes = length * (spec.dtype === 'bool' ? 1 : 4);
    if (offset + lengthBytes > checkpoint.weights.byteLength) throw new Error('Checkpoint weights are incomplete.');
    if (spec.group !== 'optimizer') {
      if (spec.dtype !== 'float32') throw new Error('Only Float32 model weights are supported.');
      results.push({ name: spec.name, shape: spec.shape, values: new Float32Array(checkpoint.weights.slice(offset, offset + lengthBytes)) });
    }
    offset += lengthBytes;
  }
  return results;
}

const attribute = onnx.AttributeProto.AttributeType;
const dataType = onnx.TensorProto.DataType;
const ints = (name: string, values: number[]): Onnx.IAttributeProto => ({ name, type: attribute.INTS, ints: values });
const int = (name: string, value: number): Onnx.IAttributeProto => ({ name, type: attribute.INT, i: value });
const float = (name: string, value: number): Onnx.IAttributeProto => ({ name, type: attribute.FLOAT, f: value });
const string = (name: string, value: string): Onnx.IAttributeProto => ({ name, type: attribute.STRING, s: new TextEncoder().encode(value) });

export function toOnnx(run: Run, checkpoint: Checkpoint, backbone?: { bytes: ArrayBuffer; license: string }) {
  const shape = runInput(run);
  const outputs = outputSize(run.task, run.labels);
  const detection = run.preprocess?.kind === 'detection';
  const segmentation = run.preprocess?.kind === 'segmentation';
  const pose = run.preprocess?.kind === 'pose';
  const spatialEncoder = detection || segmentation || pose;
  const validated = inspectModel(run.model, shape, outputs, 1, segmentation ? 'segmentation' : detection ? 'detection' : undefined);
  if (validated.error) throw new Error(validated.error);
  const weights = checkpointWeights(checkpoint);
  const pick = (name: string, ending: string) => {
    const match = weights.find(item => item.name === `${name}/${ending}` || item.name.startsWith(`${name}/${ending}_`));
    if (!match) throw new Error(`Checkpoint is missing ${name}/${ending}.`);
    return match;
  };
  const initializers: Onnx.ITensorProto[] = [];
  const nodes: Onnx.INodeProto[] = [];
  let source = 'input';
  let ordinal = 0;
  function node(opType: string, rest: string[] = [], attributes: Onnx.IAttributeProto[] = []) {
    const output = `t${ordinal++}`;
    nodes.push({ opType, input: [source, ...rest], output: [output], attribute: attributes });
    source = output;
  }
  function addWeight(tensor: Tensor, name = tensor.name) {
    initializers.push({ name, dims: tensor.shape, dataType: dataType.FLOAT, rawData: new Uint8Array(tensor.values.buffer) });
    return name;
  }
  function activate(activation: Activation) {
    if (activation === 'linear') return;
    const ops = { relu: 'Relu', sigmoid: 'Sigmoid', tanh: 'Tanh', softmax: 'Softmax' };
    node(ops[activation], [], activation === 'softmax' ? [int('axis', -1)] : []);
  }
  function dense(name: string, activation: Activation) {
    node('MatMul', [addWeight(pick(name, 'kernel'))]);
    node('Add', [addWeight(pick(name, 'bias'))]);
    activate(activation);
  }
  const toChannelsFirst = () => node('Transpose', [], [ints('perm', [0, 3, 1, 2])]);
  const toChannelsLast = () => node('Transpose', [], [ints('perm', [0, 2, 3, 1])]);
  function convolution(layer: Extract<Layer, { type: 'conv' | 'depthwise' }>, name: string) {
    const depthwise = layer.type === 'depthwise';
    const tensor = pick(name, depthwise ? 'depthwise_kernel' : 'kernel');
    const [height, width, channels, filters] = tensor.shape;
    const output = depthwise ? channels * filters : filters;
    const perGroup = depthwise ? 1 : channels;
    const values = new Float32Array(tensor.values.length);
    for (let out = 0; out < output; out++) for (let ch = 0; ch < perGroup; ch++) {
      const inputChannel = depthwise ? Math.floor(out / filters) : ch;
      const filter = depthwise ? out % filters : out;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        values[((out * perGroup + ch) * height + y) * width + x] = tensor.values[((y * width + x) * channels + inputChannel) * filters + filter];
      }
    }
    toChannelsFirst();
    node('Conv', [addWeight({ name: tensor.name, shape: [output, perGroup, height, width], values }), addWeight(pick(name, 'bias'))],
      [string('auto_pad', 'SAME_UPPER'), ints('strides', [layer.stride, layer.stride]), int('group', depthwise ? channels : 1)]);
    toChannelsLast();
    activate(layer.activation);
  }
  for (const { layer, input } of validated.steps) {
    if (layer.disabled) continue;
    const name = `layer_${layer.id.replace(/[^a-z0-9]/gi, '_')}`;
    switch (layer.type) {
      case 'dense': dense(name, layer.activation); break;
      case 'conv': case 'depthwise': convolution(layer, name); break;
      case 'activation': activate(layer.activation); break;
      case 'flatten': node('Flatten', [], [int('axis', 1)]); break;
      case 'gap': node('ReduceMean', [], [ints('axes', [1, 2]), int('keepdims', 0)]); break;
      case 'maxpool': case 'avgpool':
        toChannelsFirst();
        node(layer.type === 'maxpool' ? 'MaxPool' : 'AveragePool', [], [ints('kernel_shape', [layer.size, layer.size]), ints('strides', [layer.size, layer.size])]);
        toChannelsLast();
        break;
      case 'batchnorm':
        if (input.length === 3) toChannelsFirst();
        node('BatchNormalization', ['gamma', 'beta', 'moving_mean', 'moving_variance'].map(weight => addWeight(pick(name, weight))), [float('epsilon', 0.001)]);
        if (input.length === 3) toChannelsLast();
        break;
      case 'reshape': {
        const weight = `${name}_shape`;
        initializers.push({ name: weight, dims: [layer.shape.length + 1], dataType: dataType.INT64, int64Data: [0, ...layer.shape] });
        node('Reshape', [weight]);
        break;
      }
      case 'dropout': break;
    }
  }
  dense('prediction', headActivation(run));
  if (detection || segmentation) node('Flatten', [], [int('axis', 1)]);
  const target = run.preprocess?.kind === 'table' ? run.preprocess.target : undefined;
  if (target) {
    node('Mul', [addWeight({ name: 'target_scale', shape: [], values: new Float32Array([target.scale]) })]);
    node('Add', [addWeight({ name: 'target_mean', shape: [], values: new Float32Array([target.mean]) })]);
  }
  nodes[nodes.length - 1].output = ['prediction'];
  const descriptor = (name: string, dimensions: number[]): Onnx.IValueInfoProto => ({
    name, type: { tensorType: { elemType: dataType.FLOAT, shape: { dim: [{ dimParam: 'batch' }, ...dimensions.map(dimValue => ({ dimValue }))] } } },
  });
  const model: Onnx.IModelProto = {
    irVersion: 8, opsetImport: [{ domain: '', version: 13 }], producerName: 'Forge', producerVersion: '0.1.0',
    graph: { name: run.model.name, node: nodes, initializer: initializers, input: [descriptor('input', shape)], output: [descriptor('prediction', [detection ? detectionOutputSize(outputs) : segmentation ? maskPixels * (outputs + 1) : outputs])] },
    metadataProps: [{ key: 'forge.preprocess', value: JSON.stringify(run.preprocess) }, { key: 'forge.labels', value: JSON.stringify(run.labels.map(label => label.name)) }, { key: 'forge.task', value: run.task }],
  };
  const pretrained = spatialEncoder ? 'mobilenet-v3-small' : run.model.backbone;
  if (pretrained) {
    if (!backbone) throw new Error('The pretrained weights are required to export the complete model.');
    const source = onnx.ModelProto.decode(new Uint8Array(backbone.bytes));
    const graph = source.graph;
    const features = spatialEncoder ? 'spatial_features' : 'features';
    if (!graph || graph.input?.length !== 1 || graph.input[0].name !== 'input' || graph.output?.length !== 1 ||
        graph.output[0].name !== features || source.opsetImport.length !== 1 ||
        Number(source.opsetImport[0].version) !== 13) throw new Error('The pretrained backbone has an incompatible ONNX graph.');
    const name = (value: string) => value === 'input' ? features : value === 'prediction' ? value : `forge_head/${value}`;
    model.graph = {
      name: run.model.name,
      input: graph.input,
      output: model.graph!.output,
      initializer: [...graph.initializer ?? [], ...initializers.map(param => ({ ...param, name: name(param.name!) }))],
      node: [...graph.node ?? [], ...nodes.map(layer => ({
        ...layer, input: layer.input?.map(name), output: layer.output?.map(name),
      }))],
    };
    model.metadataProps!.push(
      { key: 'forge.backbone', value: backbones[pretrained].source },
      { key: 'forge.backbone.notice', value: 'Original weights by the timm contributors. Forge removed the classifier and converted the frozen extractor to ONNX.' },
      { key: 'forge.backbone.license', value: backbone.license },
    );
  }
  if (pose) model.metadataProps!.push({ key: 'forge.pose', value: JSON.stringify({
    input: 'resize RGB to 224 × 224, scale to [0, 1], no crop',
    output: 'normalized x, y pairs in label order, origin at the top left',
  }) });
  if (segmentation) model.metadataProps!.push({ key: 'forge.segmentation', value: JSON.stringify({
    grid: [maskGrid, maskGrid], classes: ['Background', ...run.labels.map(label => label.name)], layout: 'row-major pixels, classes last',
    input: 'RGB resized to 224 × 224 without cropping, values in [0, 1]', output: 'Read one logit vector per pixel. The largest logit selects its class.',
  }) });
  if (detection) model.metadataProps!.push({
    key: 'forge.detection', value: JSON.stringify({ grid: detectorGrid, anchors: detectorAnchors, fields: detectionFields(outputs),
      input: 'RGB resized to 224 × 224 without cropping, values in [0, 1]',
      logits: ['objectness', 'cell_center_x', 'cell_center_y', 'sqrt_width', 'sqrt_height', 'class_logits...'],
      decode: 'Apply sigmoid to each logit, square width and height, place centers within grid cells, multiply objectness by class probability, and apply class-aware NMS.',
    }),
  });
  if (run.preprocess?.kind === 'audio') model.metadataProps!.push({
    key: 'forge.audio.input', value: 'Use the first second at 16 kHz mono. Input is the Forge version 1 log-mel spectrogram with shape [batch, 32, 64, 1].',
  });
  const error = onnx.ModelProto.verify(model);
  if (error) throw new Error(error);
  return new Uint8Array(onnx.ModelProto.encode(model).finish());
}
