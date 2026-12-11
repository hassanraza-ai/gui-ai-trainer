import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createCanvas } from '@napi-rs/canvas';
import { unzipSync, zipSync } from 'fflate';
import proto from 'onnx-proto';
import { readBundle } from '../src/data/bundle';

const cli = fileURLToPath(new URL('../scripts/forja.ts', import.meta.url));
const repo = fileURLToPath(new URL('../', import.meta.url));
const forja = (...args: string[]) => execFileSync(process.execPath, ['--import', 'tsx', cli, ...args], { cwd: repo, encoding: 'utf8', stdio: 'pipe' });

test('the CLI trains and validates a tabular backup, then exports the selected checkpoint', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'forge-cli-'));
  try {
    const manifest = join(folder, 'project.json');
    const csv = join(folder, 'samples.csv');
    const backup = join(folder, 'trained.forja');
    const onnxFile = join(folder, 'model.onnx');
    await writeFile(csv, 'measurement,surface,label\n' + Array.from({ length: 24 }, (_, index) =>
      `${index},${index % 3 === 0 ? 'matte' : 'gloss'},${index < 12 ? 'low' : 'high'}`).join('\n'));
    forja('init', 'CLI tabular', '--task', 'tabular-classification', '--target', 'label', '--output', manifest);
    const log = forja('train', '--project', manifest, '--data', csv, '--epochs', '2', '--output', backup);
    assert.match(log, /Epoch 2\/2 · loss .* · validation /);
    assert.match(forja('validate', '--project', backup), /24 verified assets, 1 CLI ONNX exports validated/);
    const bytes = await readFile(backup);
    const { project, checkpoints } = readBundle(bytes);
    assert.equal(project.samples.filter(sample => sample.split === 'test').length, 4);
    assert.ok(project.runs[0].metrics.every(epoch => Number.isFinite(epoch.valLoss) && Number.isFinite(epoch.valScore)));
    assert.ok(checkpoints.some(checkpoint => checkpoint.epoch === project.runs[0].bestEpoch));
    forja('export', '--project', backup, '--format', 'onnx', '--output', onnxFile);
    const model = proto.onnx.ModelProto.decode(await readFile(onnxFile));
    assert.equal(model.graph?.output?.[0].name, 'prediction');
    assert.ok(model.graph?.node?.some(node => node.opType === 'Softmax'));

    const tampered = unzipSync(bytes);
    const target = `assets/${project.samples[0].hash}`;
    tampered[target][0] ^= 1;
    const corruptFile = join(folder, 'tampered.forja');
    await writeFile(corruptFile, zipSync(tampered));
    assert.throws(() => forja('validate', '--project', corruptFile), /Asset hash does not match/);
  } finally { await rm(folder, { recursive: true, force: true }); }
});

test('the CLI trains from image folders and stores the labels and image inputs', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'forge-cli-images-'));
  try {
    const manifest = join(folder, 'project.json');
    const backup = join(folder, 'trained.forja');
    const data = join(folder, 'images');
    for (const color of ['red', 'blue']) {
      const label = join(data, color);
      await mkdir(label, { recursive: true });
      for (let index = 0; index < 4; index++) {
        const canvas = createCanvas(32, 32);
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = color;
        ctx.fillRect(index, index, 16, 16);
        await writeFile(join(label, `${index}.png`), await canvas.encode('png'));
      }
    }
    forja('init', 'CLI images', '--output', manifest);
    forja('train', '--project', manifest, '--data', data, '--epochs', '1', '--output', backup);
    const { project } = readBundle(await readFile(backup));
    assert.deepEqual(project.labels.map(label => label.name), ['blue', 'red']);
    assert.equal(project.samples.length, 8);
    assert.equal(project.runs[0].preprocess?.kind, 'image');
    assert.match(forja('validate', '--project', backup), /8 verified assets, 1 CLI ONNX exports validated/);
  } finally { await rm(folder, { recursive: true, force: true }); }
});
