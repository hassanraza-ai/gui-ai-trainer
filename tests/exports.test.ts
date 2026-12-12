import { afterAll, beforeAll, expect, test } from 'vitest';
import * as ort from 'onnxruntime-web/wasm';
import { zipSync, unzipSync } from 'fflate';
import { createProject, makeLabel, type Project, type Run } from '../src/domain';
import { makePresetModel } from '../src/data/templates';
import { buildModel, saveModel, tf } from '../src/ml/tensorflow';
import { toOnnx } from '../src/ml/onnx';
import { pytorchFiles } from '../src/ml/pytorch';
import { parseProject, parseRecipe } from '../src/data/schema';
import { classification, regression, thresholdMetrics } from '../src/ml/metrics';
import { graphError } from '../src/ml/spec';
import { gradCam } from '../src/ml/grad-cam';
import { createEdgeJob, edgeNotebook, type EdgeTarget } from '../src/bridge/edge';
import { gradioZip } from '../src/ml/gradio';
import { detectionMetrics, overlap, suppressBoxes } from '../src/detection/metrics';
import { fitTable, tableVector } from '../src/ml/preprocess';

ort.env.wasm.numThreads = 1;
beforeAll(async () => { await tf.setBackend('cpu'); });
afterAll(() => { tf.disposeVariables(); });

function runFor(project: Project): Run {
  return {
    id: 'fixture', name: 'Golden', notes: '', status: 'completed', createdAt: new Date().toISOString(),
    config: project.config, model: project.model, task: project.task, labels: project.labels, augment: project.augment,
    datasetHash: 'a'.repeat(64), metrics: [], checkpoint: 1, bestEpoch: 1,
    preprocess: project.task === 'tabular-regression' ? {
      kind: 'table', features: [{ name: 'x', kind: 'number', mean: 1, scale: 2 }, { name: 'y', kind: 'category', encoding: 'ordinal', values: ['A', 'B'] }], inputSize: 2, target: { mean: 8, scale: 3 },
    } : { kind: 'image', size: project.model.imageSize },
  };
}

test.each(['tiny', 'balanced', 'depthwise', 'dense', 'regression', 'custom'] as const)('ONNX %s matches the TensorFlow.js checkpoint', async name => {
  const task = name === 'regression' ? 'tabular-regression' : name === 'dense' ? 'image-multilabel' : 'image-classification';
  const project = createProject(name, task);
  project.labels = name === 'regression' ? [] : ['One', 'Two', 'Three'].map(makeLabel);
  project.model = makePresetModel(task, name === 'regression' ? 'regularized' : name);
  if (name === 'custom') {
    project.model.layers.splice(1, 0, { id: 'avg', type: 'avgpool', size: 2 });
    project.model.layers.push({ id: 'reshape', type: 'reshape', shape: [6, 4, 1] }, { id: 'tanh', type: 'activation', activation: 'tanh' }, { id: 'flat', type: 'flatten' });
  }
  const run = runFor(project);
  const shape = run.preprocess!.kind === 'image' ? [project.model.imageSize, project.model.imageSize, 3] : [2];
  const input = Float32Array.from({ length: 2 * shape.reduce((size, axis) => size * axis, 1) }, (_item, index) => Math.sin(index * 17) * 0.35 + 0.5);
  const model = buildModel(run.model, shape, project.labels.length || 1, task, run.config);
  const x = tf.tensor(input, [2, ...shape]);
  const outputs = model.predict(x) as tf.Tensor;
  const target = run.preprocess?.kind === 'table' ? run.preprocess.target : undefined;
  const expected = Array.from(await outputs.data(), item => target ? item * target.scale + target.mean : item);
  const checkpoint = await saveModel(model, run.id, 1);
  const result = await ort.InferenceSession.create(toOnnx(run, checkpoint).buffer, { executionProviders: ['wasm'] });
  try {
    const prediction = (await result.run({ input: new ort.Tensor('float32', input, [2, ...shape]) })).prediction.data as Float32Array;
    expect(prediction).toHaveLength(expected.length);
    prediction.forEach((value, index) => expect(Math.abs(value - expected[index])).toBeLessThan(0.00015));
  } finally {
    await result.release();
    outputs.dispose();
    x.dispose();
    model.optimizer.dispose();
    model.dispose();
  }
  const edgeFolder = process.env.FORGE_EDGE_FIXTURES;
  const edgeTarget = process.env.FORGE_EDGE_TARGET as EdgeTarget | undefined;
  if (edgeFolder && edgeTarget && (name === 'balanced' || name === 'regression')) {
    const { mkdir, writeFile } = await import('node:fs/promises');
    await mkdir(edgeFolder, { recursive: true });
    await writeFile(`${edgeFolder}/${name}.forge-convert`, await createEdgeJob(run, checkpoint, edgeTarget));
    await writeFile(`${edgeFolder}/${name}.ipynb`, edgeNotebook(edgeTarget));
  }
  if (process.env.FORGE_GRADIO_FIXTURES && (name === 'balanced' || name === 'regression')) {
    const { mkdir, writeFile } = await import('node:fs/promises');
    const folder = process.env.FORGE_GRADIO_FIXTURES;
    await mkdir(folder, { recursive: true });
    await writeFile(`${folder}/${name}.zip`, await gradioZip(name, run, toOnnx(run, checkpoint)));
  }
  if (process.env.FORGE_EXPORT_FIXTURES) {
    const { mkdir, writeFile } = await import('node:fs/promises');
    const folder = process.env.FORGE_EXPORT_FIXTURES;
    await mkdir(folder, { recursive: true });
    await writeFile(`${folder}/${name}.onnx`, toOnnx(run, checkpoint));
    await writeFile(`${folder}/${name}.zip`, zipSync(pytorchFiles(run, checkpoint)));
    await writeFile(`${folder}/${name}.json`, JSON.stringify({ shape: [2, ...shape], input: Array.from(input), expected }));
  }
});

test('schema preserves unknown metadata and validates recipe and required graph ports', () => {
  const project = createProject('My project', 'image-classification');
  const validated = parseProject({ ...project, future: { revision: 2 } });
  expect(validated).toHaveProperty('future.revision', 2);
  expect(() => parseProject({ ...project, schemaVersion: '2.0.0' })).toThrow(/unsupported/);
  expect(() => parseProject({ ...project, model: { ...project.model, imageSize: 9000 } })).toThrow(/model.imageSize/);
  expect(parseRecipe({ ...project, version: 1 }).name).toBe(project.name);
  expect(graphError(project.graph)).toBeUndefined();
  expect(graphError({ ...project.graph, edges: project.graph.edges.filter(edge => edge.source !== 'model') })).toContain('Model');
});

test('Grad-CAM follows the class logit and keeps only positive spatial contributions', () => {
  const model = tf.sequential({ layers: [
    tf.layers.conv2d({ inputShape: [2, 2, 1], filters: 1, kernelSize: 1 }),
    tf.layers.globalAveragePooling2d({}),
    tf.layers.dense({ units: 2, activation: 'softmax' }),
  ] });
  tf.tidy(() => {
    model.layers[0].setWeights([tf.tensor4d([1], [1, 1, 1, 1]), tf.tensor1d([0])]);
    model.layers[2].setWeights([tf.tensor2d([2, -1], [1, 2]), tf.tensor1d([1, 5])]);
  });
  const input = tf.tensor4d([0, 2, 4, 1], [1, 2, 2, 1]);
  try {
    const before = tf.memory().numTensors;
    tf.tidy(() => {
      expect(Array.from(gradCam(model, input, 0).dataSync())).toEqual([0, 0.5, 1, 0.25]);
      expect(Array.from(gradCam(model, input, 1).dataSync())).toEqual([0, 0, 0, 0]);
      expect((model.predict(input) as tf.Tensor).shape).toEqual([1, 2]);
    });
    expect(tf.memory().numTensors).toBe(before);
  } finally { input.dispose(); model.dispose(); }
});

test('tabular preprocessing fits training categories and encodes missing values consistently', () => {
  const input = {
    task: 'tabular-regression' as const, target: 'price', columns: [
      { name: 'area', kind: 'number' }, { name: 'quality', kind: 'category', encoding: 'ordinal' },
      { name: 'color', kind: 'category' }, { name: 'price', kind: 'number' },
    ] satisfies Project['columns'],
  };
  const prep = fitTable(input, [['2', 'Medium', 'Blue', '4'], ['6', 'High', 'Red', '8'], ['', 'Medium', '', '6']]);
  expect(prep.inputSize).toBe(5);
  expect([...tableVector(prep, { area: 'bad', quality: ' Medium ', color: 'Red' })]).toEqual([0, 2, 0, 1, 0]);
  expect([...tableVector(prep, { area: '6', quality: 'Low', color: '' })]).toEqual([1, 0, 0, 0, 1]);
});

test('detection metrics match each target once and exclude unsupported classes from mean AP', () => {
  const expected = { x: 0.1, y: 0.2, width: 0.3, height: 0.4, label: 0 };
  const accurate = { ...expected, score: 0.9 };
  const duplicate = { ...expected, score: 0.8 };
  const wrongClass = { ...expected, label: 1, score: 0.7 };
  expect(overlap(accurate, expected)).toBeCloseTo(1);
  expect(suppressBoxes([duplicate, wrongClass, accurate], 0.5)).toEqual([accurate, wrongClass]);
  const result = detectionMetrics([{ expected: [expected], predicted: [accurate, duplicate, wrongClass] }], 2);
  expect(result.map).toBeCloseTo(1);
  expect(result.precision).toBeCloseTo(1 / 3);
  expect(result.recall).toBeCloseTo(1);
  expect(result.perClass[1].ap).toBeNull();
});

test('evaluation metrics account for false positives, residuals and top-k', () => {
  const predictions = [
    { sampleId: 'a', name: 'a', actual: [1, 0], values: [0.8, 0.2] },
    { sampleId: 'b', name: 'b', actual: [0, 1], values: [0.6, 0.4] },
    { sampleId: 'c', name: 'c', actual: [0, 1], values: [0.05, 0.95] },
  ];
  const measured = classification(predictions, 2);
  expect(measured.accuracy).toBeCloseTo(2 / 3);
  expect(measured.topThree).toBe(1);
  expect(measured.matrix).toEqual([[1, 0], [1, 1]]);
  expect(measured.perClass[0].precision).toBe(0.5);
  expect(measured.recall).toBe(0.75);
  expect(measured.examples[1].loss).toBeCloseTo(-Math.log(0.4));
  expect(measured.calibration).toBeCloseTo(0.85 / 3);
  expect(thresholdMetrics(predictions, 1, 0.4)).toEqual({
    precision: 1, recall: 1, truePositive: 2, falsePositive: 0, falseNegative: 0,
  });
  expect(thresholdMetrics(predictions, 1, 0.9).recall).toBe(0.5);
  expect(regression([{ ...predictions[0], actual: [4], values: [6] }]).mae).toBe(2);
});

test('PyTorch archive contains weights and an inference program', async () => {
  const project = createProject('Energy', 'tabular-regression');
  const run = runFor(project);
  const model = buildModel(run.model, [2], 1, run.task, run.config);
  const checkpoint = await saveModel(model, run.id, 1);
  try {
    const files = unzipSync(zipSync(pytorchFiles(run, checkpoint)));
    expect(files['model.py'].length).toBeGreaterThan(500);
    const weights = files['weights.safetensors'];
    const headerSize = Number(new DataView(weights.buffer, weights.byteOffset).getBigUint64(0, true));
    const metadata = JSON.parse(new TextDecoder().decode(weights.subarray(8, 8 + headerSize)));
    expect(metadata['prediction/kernel'].shape).toEqual([12, 1]);
  } finally {
    model.optimizer.dispose();
    model.dispose();
  }
});

test.each(['mobilenet-v3-small', 'efficientnet-lite0'] as const)('frozen %s embeddings match the full portable model', async id => {
  const [{ readFile, mkdir, writeFile }, { backbones, backboneFile }, { createHash }] = await Promise.all([
    import('node:fs/promises'), import('../src/ml/backbones'), import('node:crypto'),
  ]);
  const source = await readFile(`public/backbones/${backboneFile(id)}`);
  expect(createHash('sha256').update(source).digest('hex')).toBe(backbones[id].sha256);
  const bytes = new Uint8Array(source).buffer;
  const project = createProject(id, 'image-classification');
  project.labels = ['One', 'Two', 'Three'].map(makeLabel);
  project.model = makePresetModel(project.task, id);
  const run = runFor(project);
  run.preprocess = { kind: 'image', size: backbones[id].size, backbone: id };
  const { size, features } = backbones[id];
  const shape = [1, size, size, 3];
  const input = Float32Array.from({ length: size * size * 3 }, (_value, index) => (index % 251) / 250);
  const tensor = new ort.Tensor('float32', input, shape);
  const encoder = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  const model = buildModel(run.model, [features], 3, project.task, run.config);
  const checkpoint = await saveModel(model, run.id, 1);
  const complete = toOnnx(run, checkpoint, { bytes, license: await readFile('LICENSE', 'utf8') });
  const fused = await ort.InferenceSession.create(complete.buffer, { executionProviders: ['wasm'] });
  try {
    const embedding = (await encoder.run({ input: tensor })).features.data as Float32Array;
    expect(embedding.length).toBe(features);
    expect(embedding.some(value => Math.abs(value) > 0.01)).toBe(true);
    const prediction = (await fused.run({ input: tensor })).prediction.data as Float32Array;
    const expected = tf.tidy(() => (model.predict(tf.tensor2d(embedding, [1, features])) as tf.Tensor).dataSync());
    prediction.forEach((value, index) => expect(Math.abs(value - expected[index])).toBeLessThan(0.0002));
    if (process.env.FORGE_EXPORT_FIXTURES) {
      const folder = process.env.FORGE_EXPORT_FIXTURES;
      await mkdir(folder, { recursive: true });
      await writeFile(`${folder}/${id}.onnx`, complete);
      await writeFile(`${folder}/${id}.zip`, zipSync(pytorchFiles(run, checkpoint, bytes), { level: 0 }));
      await writeFile(`${folder}/${id}.json`, JSON.stringify({ shape, input: Array.from(input), expected: Array.from(expected) }));
    }
  } finally {
    await fused.release();
    await encoder.release();
    model.optimizer.dispose();
    model.dispose();
  }
}, 45_000);

test('audio log-mel preprocessing and the portable model preserve the tensor layout', async () => {
  const { logMel, bands, frames, sampleRate } = await import('../src/audio/spectrum.mjs');
  const { readClip, wavClip } = await import('../src/audio/clips');
  const clip = wavClip(Float32Array.from({ length: sampleRate }, (_, index) => 0.6 * Math.sin(2 * Math.PI * 400 * index / sampleRate)));
  const input = logMel(await readClip(clip));
  expect(input).toHaveLength(2048);
  expect(Math.max(...input)).toBeGreaterThan(0.1);
  expect(Math.max(...logMel(new Float32Array(sampleRate)))).toBe(0);
  const project = createProject('Tone', 'audio-classification');
  project.labels = ['Low', 'High'].map(makeLabel);
  const run: Run = { ...runFor(project), preprocess: { kind: 'audio', version: 1 } };
  const model = buildModel(run.model, [bands, frames, 1], 2, project.task, run.config);
  const shape = [1, bands, frames, 1];
  const reference = tf.tidy(() => (model.predict(tf.tensor(input, shape)) as tf.Tensor).dataSync());
  const checkpoint = await saveModel(model, run.id, 1);
  const portable = toOnnx(run, checkpoint);
  const session = await ort.InferenceSession.create(portable.buffer, { executionProviders: ['wasm'] });
  try {
    const output = (await session.run({ input: new ort.Tensor('float32', input, shape) })).prediction.data as Float32Array;
    output.forEach((value, index) => expect(value).toBeCloseTo(reference[index], 5));
    if (process.env.FORGE_EXPORT_FIXTURES) {
      const { mkdir, writeFile } = await import('node:fs/promises');
      const folder = process.env.FORGE_EXPORT_FIXTURES;
      await mkdir(folder, { recursive: true });
      await writeFile(`${folder}/audio.onnx`, portable);
      await writeFile(`${folder}/audio.zip`, zipSync(pytorchFiles(run, checkpoint)));
      await writeFile(`${folder}/tone.wav`, new Uint8Array(await clip.arrayBuffer()));
      await writeFile(`${folder}/audio.json`, JSON.stringify({ shape, input: Array.from(input), expected: Array.from(reference) }));
    }
  } finally {
    await session.release();
    model.optimizer.dispose();
    model.dispose();
  }
});


test('verifies signed extensions and rejects withdrawn or modified releases', async () => {
  const { verifyExtensionRelease } = await import('../src/data/extension-signatures');
  const key = await crypto.subtle.generateKey({ name: 'ECDSA', namedCurve: 'P-256' }, true, ['sign', 'verify']);
  const trust = await crypto.subtle.exportKey('jwk', key.publicKey);
  const project = createProject('Fixture', 'image-classification');
  const manifest = {
    apiVersion: 1, id: 'forge.signature-fixture', version: '1.2.3', name: 'Signed fixture', description: 'Tiny classifier', author: 'Forge',
    templates: [{ ...project, version: 1 }],
  };
  const payload = JSON.stringify({ type: 'forge-extension', manifest });
  const signature = Buffer.from(await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, key.privateKey, new TextEncoder().encode(payload))).toString('base64url');
  const envelope = { payload, signature };
  expect(await verifyExtensionRelease(envelope, trust)).toMatchObject({ id: manifest.id });
  await expect(verifyExtensionRelease(envelope, trust, ['forge.signature-fixture@1.2.3'])).rejects.toThrow('withdrawn');
  await expect(verifyExtensionRelease({ ...envelope, payload: payload.replace('Tiny classifier', 'Changed') }, trust)).rejects.toThrow('signature');
});
