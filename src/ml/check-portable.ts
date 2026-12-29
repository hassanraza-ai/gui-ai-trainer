import { InferenceSession, Tensor } from 'onnxruntime-web/wasm';
import './backbone-runtime';
import type { Run } from '../domain';
import type { Checkpoint } from '../data/db';
import { loadModel, setBackend, tf } from './tensorflow';
import { toOnnx } from './onnx';
import { compareOutputs } from './parity';

export async function checkPortable(run: Run, checkpoint: Checkpoint) {
  if (run.preprocess?.kind !== 'table') throw new Error('Select a fitted tabular checkpoint.');
  const width = run.preprocess.inputSize;
  if (width < 1 || width > 8192 || checkpoint.weights.byteLength > 16 * 1024 ** 2)
    throw new Error('Use a smaller model for the local comparison. Limit inputs to 8,192 and checkpoints to 16 MiB.');
  const input = Float32Array.from({ length: width * 3 }, (_, i) =>
    i < width ? 0 : i < width * 2 ? (i % 2 ? -1 : 1) : ((i * 31) % 127) / 63 - 1);
  await setBackend('cpu');
  const model = await loadModel(checkpoint);
  let reference: Float32Array;
  let shape: number[];
  try {
    const predicted = tf.tidy(() => model.predict(tf.tensor2d(input, [3, width])) as tf.Tensor2D);
    try {
      reference = new Float32Array(await predicted.data());
      shape = predicted.shape;
    } finally { predicted.dispose(); }
  } finally { model.dispose(); }
  const session = await InferenceSession.create(toOnnx(run, checkpoint).buffer, { executionProviders: ['wasm'] });
  try {
    const output = (await session.run({ input: new Tensor('float32', input, [3, width]) })).prediction;
    if (!(output?.data instanceof Float32Array) || shape.join(',') !== output.dims.join(',')) throw new Error('ONNX output shape or precision changed.');
    return compareOutputs(reference, output.data);
  } finally { await session.release(); }
}
