export type Inspection = { format: string; evidence: string; details: string[]; next: string };
const MiB = 1024 ** 2;
const limit = 2 * MiB;
const text = (data: ArrayBuffer) => new TextDecoder('utf-8', { fatal: true }).decode(data);
function object(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
const nonnegative = (value: unknown): value is number => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
const label = (value: unknown) => typeof value === 'string' ? value.slice(0, 120) : 'Unknown';

function jsonReport(value: unknown): Inspection {
  if (!object(value)) throw new Error('Select a model metadata object.');
  const evidence = 'JSON metadata';
  if (typeof value.format === 'string' && /^your-own-ai\.(transformer\.v[1-4]|naive-bayes\.v1)$/.test(value.format)) {
    const details = [value.format];
    if (object(value.config)) {
      const c = value.config;
      if ([c.width, c.layers, c.context].every(nonnegative)) details.push('Width ' + c.width + ' · ' + c.layers + ' blocks · ' + c.context + ' tokens');
    }
    return { format: 'Your Own AI Studio', evidence, details,
      next: 'Use the matching Studio importer for generation or classification. Forge project restore requires a .forja archive.' };
  }
  if (typeof value.peft_type === 'string') return { format: 'PEFT adapter', evidence,
    details: [label(value.peft_type), 'Base · ' + label(value.base_model_name_or_path), 'Revision · ' + label(value.revision)],
    next: 'Pair adapter weights with the matching base model and tokenizer. Use Compute Bridge for supported Forge LoRA result bundles.' };
  if (object(value.modelTopology) && Array.isArray(value.weightsManifest)) {
    const groups = value.weightsManifest;
    if (groups.some(g => !object(g) || !Array.isArray(g.paths) || !g.paths.every(p => typeof p === 'string'))) throw new Error('Invalid weight manifest.');
    return { format: 'TensorFlow.js', evidence, details: [label(value.format),
      groups.reduce((n, g) => n + g.paths.length, 0) + ' weight files'],
      next: 'Keep the referenced weight files beside the manifest. Use TensorFlow.js for inference or Ship to export a Forge checkpoint.' };
  }
  if (typeof value.class_name === 'string' && object(value.config))
    return { format: 'Keras configuration', evidence, details: [label(value.class_name)], next: 'Supply the matching weights and layer definitions in Keras.' };
  if (typeof value.model_type === 'string') return { format: 'Model configuration', evidence, details: [label(value.model_type)],
    next: 'Pair this configuration with its weights and preprocessing files in the originating runtime.' };
  throw new Error('No recognized model fields in this JSON file.');
}

function tensors(value: unknown, available: number): Inspection {
  if (!object(value)) throw new Error('Invalid Safetensors header.');
  const types = new Set<string>();
  let count = 0, elements = 0;
  const spans: number[][] = [];
  const sizes = new Map([['F64', 8], ['F32', 4], ['F16', 2], ['BF16', 2], ['I64', 8], ['I32', 4], ['I16', 2], ['I8', 1], ['U8', 1], ['BOOL', 1]]);
  for (const [key, t] of Object.entries(value)) {
    if (key === '__metadata__') continue;
    if (!object(t) || typeof t.dtype !== 'string' || !Array.isArray(t.shape) || t.shape.length > 32 ||
        !t.shape.every(nonnegative) || !Array.isArray(t.data_offsets) || t.data_offsets.length !== 2 ||
        !t.data_offsets.every(nonnegative)) throw new Error('Invalid tensor descriptor.');
    const [start, end] = t.data_offsets;
    const size = t.shape.reduce((a, b) => a * b, 1);
    const width = sizes.get(t.dtype);
    if (end < start || end > available || !nonnegative(elements + size) || (width && end - start !== size * width))
      throw new Error('Tensor dimensions and file length disagree.');
    spans.push([start, end]);
    count++; elements += size; types.add(label(t.dtype));
  }
  let cursor = 0;
  for (const [start, end] of spans.sort((a,b) => a[0]-b[0] || a[1]-b[1])) {
    if (start !== cursor) throw new Error('Missing or overlapping tensor data.');
    cursor = end;
  }
  if (!count || cursor !== available) throw new Error('Missing tensors or unexpected trailing bytes.');
  return { format: 'Safetensors', evidence: 'Tensor index and byte ranges',
    details: [count + ' tensors', elements.toLocaleString() + ' stored values', [...types].slice(0, 12).join(', ')],
    next: 'Use a compatible architecture and tokenizer. For a PEFT adapter also supply adapter_config.json and the pinned base weights.' };
}

export async function inspectFile(file: Blob & { name: string }): Promise<Inspection> {
  const name = file.name.toLowerCase();
  if (file.size < 2) throw new Error('File is empty or truncated.');
  const head = await file.slice(0, 32).arrayBuffer();
  const view = new DataView(head);
  const magic = String.fromCharCode(...new Uint8Array(head));
  if (magic.startsWith('GGUF')) {
    if (file.size < 24) throw new Error('Truncated GGUF header.');
    const version = view.getUint32(4, true);
    if (![2,3].includes(version)) throw new Error('Only little-endian GGUF v2 and v3 headers are supported.');
    return { format: 'GGUF', evidence: 'Header only', details: ['Version ' + version, view.getBigUint64(8, true) + ' declared tensors'],
      next: 'Run compatible files in a GGUF inference engine. For training, start from the original base checkpoint and use LoRA.' };
  }
  if (magic.slice(4, 8) === 'TFL3') {
    const root = view.getUint32(0, true);
    if (root < 8 || root + 4 > file.size) throw new Error('Invalid TFLite root offset.');
    return { format: 'LiteRT / TensorFlow Lite', evidence: 'TFL3 identifier and root offset', details: ['Root at byte ' + root],
      next: 'Use LiteRT for device inference. Compare preprocessing and output order with the mobile conversion report.' };
  }
  if (name.endsWith('.safetensors')) {
    if (head.byteLength < 8) throw new Error('Truncated Safetensors file.');
    const length = Number(view.getBigUint64(0,true));
    if (!nonnegative(length) || length < 2 || length > limit || length + 8 > file.size) throw new Error('Invalid header or index larger than 2 MiB.');
    return tensors(JSON.parse(text(await file.slice(8, 8 + length).arrayBuffer())), file.size - length - 8);
  }
  if (name.endsWith('.json')) {
    if (file.size > limit) throw new Error('JSON inspection is limited to 2 MiB. Open larger checkpoints in their original runtime.');
    return jsonReport(JSON.parse(text(await file.arrayBuffer())));
  }
  if (name.endsWith('.onnx')) {
    if (file.size > 8 * MiB) throw new Error('ONNX inspection is limited to 8 MiB. Use a desktop viewer for larger graphs.');
    const { default: proto } = await import('onnx-proto');
    const model = proto.onnx.ModelProto.decode(new Uint8Array(await file.arrayBuffer()));
    const graph = model.graph;
    if (!graph || !graph.output?.length || !model.irVersion) throw new Error('No ONNX graph outputs found.');
    const ops = new Set(graph.node?.map(n => label(n.opType)));
    const ports = [...(graph.input ?? []).slice(0, 4), ...graph.output.slice(0, 4)];
    return { format: 'ONNX', evidence: 'Decoded graph metadata',
      details: [(graph.input?.length ?? 0) + ' inputs · ' + graph.output.length + ' outputs',
        ...ports.map(port => label(port.name) + ' · ' + (port.type?.tensorType?.shape?.dim?.slice(0, 8).map(d => String(d.dimValue ?? d.dimParam ?? '?').slice(0, 32)).join(' × ') || 'unknown shape')),
        (graph.node?.length ?? 0) + ' nodes · ' + [...ops].slice(0, 16).join(', ')],
      next: 'Inspect operator availability in the target runtime. Ship can verify a Forge tabular checkpoint against its ONNX export.' };
  }
  const zip = magic.startsWith('PK\x03\x04');
  const guidance: Record<string, string[]> = {
    forja: ['Forge backup', 'Use Import project to validate the archive and restore the project.'],
    pt: ['PyTorch', 'Use the original architecture and a trusted weights loader.'],
    pth: ['PyTorch', 'Use the original architecture and a trusted weights loader.'],
    keras: ['Keras', 'Use Keras to inspect the archive and any required custom layers.'],
    h5: ['HDF5', 'Inspect the model and weight groups in the originating runtime.'],
    mlmodel: ['Core ML', 'Validate the specification and test inference on an Apple device.'],
    zip: ['ZIP archive', 'Choose the importer for the original export type.'],
  };
  const ext = name.split('.').pop() ?? '';
  if (['forja','keras','zip'].includes(ext) && !zip) throw new Error('Expected a ZIP archive header.');
  if (!Object.hasOwn(guidance, ext)) throw new Error('Unknown format. Try a model manifest or a supported checkpoint.');
  const [format, next] = guidance[ext];
  return { format: format + ' candidate', evidence: zip ? 'ZIP signature and filename' : 'Filename only', details: ['Contents unverified'], next };
}
