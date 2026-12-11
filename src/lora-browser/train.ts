import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';
import type { LoraRow } from '../bridge/lora';
import { seeded, shuffle } from '../data/dataset';
import type { BrowserLanguageModel } from './model';
import {
  contextSize, hiddenSize, maxCompletionTokens, maxRows, validRank, vocabularySize,
  type Adapter, type BrowserSettings,
} from './protocol';

export async function startGpu() {
  if (!('gpu' in navigator)) throw new Error('WebGPU is unavailable. Open this workspace on a WebGPU-capable desktop browser.');
  tf.env().set('WEBGPU_CPU_FORWARD', false);
  if (!await tf.setBackend('webgpu')) throw new Error('Could not initialize WebGPU on this device.');
}

type Example = { features: Float32Array; logits: Float32Array; next: number };

async function examples(model: BrowserLanguageModel, rows: LoraRow[], progress: (message: string) => void) {
  const prepared: Example[] = [];
  for (const [index, row] of rows.entries()) {
    const prefix = model.tokenize(row.prompt).slice(-(contextSize - maxCompletionTokens));
    if (!prefix.length) prefix.push(model.eos);
    const completion = model.tokenize(' ' + row.completion).slice(0, maxCompletionTokens);
    if (!completion.length) continue;
    const { hidden, logits } = await model.forward([...prefix, ...completion.slice(0, -1)]);
    for (const [offset, next] of completion.entries()) {
      const token = prefix.length - 1 + offset;
      prepared.push({
        features: hidden.slice(token * hiddenSize, (token + 1) * hiddenSize),
        logits: logits.slice(token * vocabularySize, (token + 1) * vocabularySize), next,
      });
    }
    progress(`Encoding example ${index + 1} of ${rows.length}…`);
  }
  return prepared;
}

function batchLoss(batch: Example[], a: tf.Tensor2D, b: tf.Tensor2D) {
  const features = new Float32Array(batch.length * hiddenSize);
  const logits = new Float32Array(batch.length * vocabularySize);
  batch.forEach(({ features: x, logits: y }, index) => {
    features.set(x, index * hiddenSize);
    logits.set(y, index * vocabularySize);
  });
  const score = tf.tensor2d(logits, [batch.length, vocabularySize])
    .add(tf.tensor2d(features, [batch.length, hiddenSize]).matMul(a).matMul(b));
  const targets = tf.oneHot(tf.tensor1d(batch.map(example => example.next), 'int32'), vocabularySize);
  return tf.losses.softmaxCrossEntropy(targets, score).asScalar();
}

export async function trainAdapter(model: BrowserLanguageModel, rows: LoraRow[], settings: BrowserSettings, progress: (message: string) => void) {
  const { rank, seed, steps, learningRate } = settings;
  if (!validRank(rank) || !Number.isInteger(seed) || seed < 0 || seed > 2_147_483_600 ||
    !Number.isInteger(steps) || steps < 1 || steps > 300 || !Number.isFinite(learningRate) || learningRate < 0.00001 || learningRate > 0.05) {
    throw new Error('Check the LoRA rank, seed, step count and learning rate.');
  }
  const rng = seeded(seed);
  const training = shuffle(rows.filter(row => row.split === 'train'), rng).slice(0, maxRows.train);
  const validation = shuffle(rows.filter(row => row.split === 'val'), rng).slice(0, maxRows.val);
  if (training.length < 2 || !validation.length) throw new Error('Include at least two training examples and one validation example.');
  const train = await examples(model, training, progress);
  const val = await examples(model, validation, progress);
  if (!train.length || !val.length) throw new Error('The training and validation responses need valid tokens.');
  const a = tf.tidy(() => tf.variable(tf.randomNormal<tf.Rank.R2>([hiddenSize, rank], 0, 0.02, 'float32', seed)));
  const b = tf.tidy(() => tf.variable(tf.zeros<tf.Rank.R2>([rank, vocabularySize])));
  const optimizer = tf.train.adam(learningRate);

  async function validate() {
    let loss = 0;
    for (let offset = 0; offset < val.length; offset += 4) {
      const batch = val.slice(offset, offset + 4);
      const result = tf.tidy(() => batchLoss(batch, a, b));
      try { loss += (await result.data())[0] * batch.length; }
      finally { result.dispose(); }
    }
    return loss / val.length;
  }

  try {
    const baseline = await validate();
    const losses = [];
    let order = shuffle(train, rng);
    let cursor = 0;
    for (let step = 1; step <= steps; step++) {
      const batch = order.slice(cursor, cursor + 4);
      cursor += batch.length;
      if (cursor === order.length) { cursor = 0; order = shuffle(train, rng); }
      const loss = optimizer.minimize(() => batchLoss(batch, a, b), true, [a, b]);
      if (!loss) throw new Error('WebGPU did not return a loss.');
      try {
        const value = (await loss.data())[0];
        if (!Number.isFinite(value)) throw new Error('Training diverged. Try a lower learning rate.');
        losses.push(value);
        progress(`WebGPU step ${step} of ${steps} · loss ${value.toFixed(3)}`);
      } finally { loss.dispose(); }
    }
    const validation = await validate();
    if (!Number.isFinite(baseline) || !Number.isFinite(validation)) throw new Error('WebGPU returned an invalid validation loss.');
    const adapter: Adapter = { rank, a: new Float32Array(await a.data()), b: new Float32Array(await b.data()) };
    return { adapter, report: { baseline, validation, losses, trainTokens: train.length, validationTokens: val.length } };
  } finally {
    optimizer.dispose();
    a.dispose();
    b.dispose();
  }
}

function bestToken(scores: Float32Array) {
  let best = 0;
  for (let index = 1; index < scores.length; index++) if (scores[index] > scores[best]) best = index;
  return best;
}

export async function generate(model: BrowserLanguageModel, prompt: string, adapter: Adapter, progress: (message: string) => void) {
  const prefix = model.tokenize(prompt).slice(-(contextSize - 16));
  if (!prefix.length) throw new Error('Enter a prompt to continue.');
  const a = tf.tensor2d(adapter.a, [hiddenSize, adapter.rank]);
  const b = tf.tensor2d(adapter.b, [adapter.rank, vocabularySize]);
  async function continuation(useAdapter: boolean) {
    const tokens: number[] = [];
    for (let step = 0; step < 16; step++) {
      const { logits, hidden } = await model.forward([...prefix, ...tokens]);
      const base = logits.subarray(-vocabularySize);
      let id = bestToken(base);
      if (useAdapter) {
        const choice = tf.tidy(() => tf.tensor2d(hidden.subarray(-hiddenSize), [1, hiddenSize])
          .matMul(a).matMul(b).add(tf.tensor2d(base, [1, vocabularySize])).argMax(1));
        try { id = (await choice.data())[0]; }
        finally { choice.dispose(); }
      }
      if (id === model.eos) break;
      tokens.push(id);
      progress(`Generating ${useAdapter ? 'adapted' : 'base model'} token ${step + 1}…`);
    }
    return model.decode(tokens);
  }
  try {
    const baseline = await continuation(false);
    return { baseline, adapted: await continuation(true) };
  } finally { a.dispose(); b.dispose(); }
}
