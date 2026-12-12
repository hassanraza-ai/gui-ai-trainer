import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createCanvas } from '@napi-rs/canvas';
import { unzipSync, zipSync } from 'fflate';
import proto from 'onnx-proto';
import { readBundle } from '../src/data/bundle';
import { createProject } from '../src/domain';
import { addDataset } from '../scripts/cli/data';

const cli = fileURLToPath(new URL('../scripts/forja.ts', import.meta.url));
const repo = fileURLToPath(new URL('../', import.meta.url));
const forjaWithEnv = (args: string[], env = process.env) => execFileSync(process.execPath, ['--import', 'tsx', cli, ...args], {
  cwd: repo, encoding: 'utf8', stdio: 'pipe', env,
});
const forja = (...args: string[]) => forjaWithEnv(args);

test('the CLI reads compressed Parquet using the declared target', async () => {
  const filename = fileURLToPath(new URL('./fixtures/table-import.parquet', import.meta.url));
  const project = { ...createProject('Parquet example', 'tabular-classification'), target: 'label' };
  const result = await addDataset(project, filename);
  assert.deepEqual(result.project.columns.map(column => column.name), ['label', 'x', 'color']);
  assert.deepEqual(result.project.labels.map(label => label.name), ['A', 'B']);
  const rows = await Promise.all([...result.assets.values()].map(asset => asset.text()));
  assert.deepEqual(rows.map(row => JSON.parse(row)), [['A', '1', 'red'], ['B', '8', '']]);
});

test('the CLI trains and validates a tabular backup, exports its checkpoint, and prepares a release upload', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'forge-cli-'));
  try {
    const manifest = join(folder, 'project.json');
    const dataset = join(folder, 'samples.jsonl');
    const backup = join(folder, 'trained.forja');
    const onnxFile = join(folder, 'model.onnx');
    await writeFile(dataset, Array.from({ length: 24 }, (_, index) => JSON.stringify({
      measurement: index, surface: index % 3 === 0 ? 'matte' : 'gloss', label: index < 12 ? 'low' : 'high',
    })).join('\n'));
    forja('init', 'CLI tabular', '--task', 'tabular-classification', '--target', 'label', '--output', manifest);
    const log = forja('train', '--project', manifest, '--data', dataset, '--epochs', '2', '--output', backup);
    assert.match(log, /Epoch 2\/2 · loss .* · validation /);
    assert.match(forja('validate', '--project', backup), /24 verified assets, 1 CLI ONNX exports validated/);
    const bytes = await readFile(backup);
    const { project, checkpoints } = readBundle(bytes);
    assert.equal(project.samples.filter(sample => sample.split === 'test').length, 4);
    assert.ok(project.runs[0].metrics.every(epoch => Number.isFinite(epoch.valLoss) && Number.isFinite(epoch.valScore)));
    assert.ok(checkpoints.some(checkpoint => checkpoint.epoch === project.runs[0].bestEpoch));
    const cv = join(folder, 'cross-validation.json');
    assert.match(forja('cross-validate', '--project', backup, '--folds', '3', '--epochs', '1', '--output', cv), /Fold 3\/3/);
    const report = JSON.parse(await readFile(cv, 'utf8'));
    assert.equal(report.datasetHash, project.runs[0].datasetHash);
    assert.equal(report.heldOutRows, 4);
    assert.equal(report.metric, 'accuracy');
    assert.equal(report.folds.length, 3);
    assert.equal(report.folds.reduce((total: number, fold: { validationRows: number }) => total + fold.validationRows, 0), 20);
    assert.ok(report.folds.every((fold: { trainingRows: number; validationRows: number }) => fold.trainingRows + fold.validationRows === 20));
    assert.ok(Number.isFinite(report.mean));
    forja('export', '--project', backup, '--format', 'onnx', '--output', onnxFile);
    const model = proto.onnx.ModelProto.decode(await readFile(onnxFile));
    assert.equal(model.graph?.output?.[0].name, 'prediction');
    assert.ok(model.graph?.node?.some(node => node.opType === 'Softmax'));

    const bin = join(folder, 'bin');
    const request = join(folder, 'release-request.json');
    const modelUpload = join(folder, 'uploaded.onnx');
    await mkdir(bin);
    await writeFile(join(bin, 'gh'), `#!/usr/bin/env node
const fs = require('node:fs');
const args = process.argv.slice(2);
fs.copyFileSync(args.at(-1), process.env.FORGE_FIXTURE_MODEL);
fs.writeFileSync(process.env.FORGE_FIXTURE_REQUEST, JSON.stringify(args.slice(0, -1)));
`, { mode: 0o700 });
    const releaseEnv = {
      ...process.env, PATH: `${bin}:${process.env.PATH}`, FORGE_FIXTURE_REQUEST: request, FORGE_FIXTURE_MODEL: modelUpload,
    };
    const releaseArgs = ['publish-release', '--repo', 'team/flowers', '--tag', 'v1.0.0'];
    const published = forjaWithEnv([...releaseArgs, '--model', onnxFile], releaseEnv);
    assert.match(published, /github.com\/team\/flowers\/releases\/tag\/v1.0.0/);
    assert.deepEqual(JSON.parse(await readFile(request, 'utf8')), ['release', 'upload', '--repo', 'github.com/team/flowers', '--', 'v1.0.0']);
    assert.deepEqual(await readFile(modelUpload), await readFile(onnxFile));
    await writeFile(onnxFile, 'invalid model');
    assert.throws(() => forjaWithEnv([...releaseArgs, '--model', onnxFile], releaseEnv), /valid standalone ONNX/);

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

const gitAvailable = spawnSync('git', ['lfs', 'version'], { stdio: 'ignore' }).status === 0;

test('the CLI stages a large backup as a Git LFS pointer and Git restores its bytes', { skip: !gitAvailable }, async () => {
  const folder = await mkdtemp(join(tmpdir(), 'forge-cli-lfs-'));
  const local = join(folder, 'experiment');
  const remote = join(folder, 'storage.git');
  const restored = join(folder, 'restored');
  const archive = 'forge/lfs-project.forja';
  const git = (dir: string, ...args: string[]) => execFileSync('git', ['-C', dir, ...args], {
    timeout: 45_000, encoding: 'utf8', stdio: 'pipe',
  }).trim();
  try {
    await mkdir(local);
    git(local, 'init', '--initial-branch=main', '--template=');
    git(folder, 'init', '--bare', '--initial-branch=main', '--template=', remote);
    const manifest = join(folder, 'project.json');
    const backupPath = join(folder, 'large.forja');
    forja('init', 'Large test project', '--output', manifest);
    const backup = zipSync({
      'project.json': new Uint8Array(await readFile(manifest)),
      'README.md': new Uint8Array(33 * 1024 ** 2),
    }, { level: 0 });
    await writeFile(backupPath, backup);
    assert.match(forja('lfs-stage', '--project', backupPath, '--repo', local), /Staged forge\/lfs-project\.forja with Git LFS/);
    assert.match(git(local, 'show', `:${archive}`), /^version https:\/\/git-lfs.github.com\/spec\/v1\noid sha256:[a-f0-9]{64}\nsize 3\d{7}$/);
    git(local, '-c', 'user.name=Forge fixture', '-c', 'user.email=forge@example.invalid', 'commit', '-m', 'Store an LFS backup');
    await writeFile(join(local, archive), 'working change');
    assert.throws(() => forja('lfs-stage', '--project', backupPath, '--repo', local), /Commit or move existing changes/);
    assert.equal(await readFile(join(local, archive), 'utf8'), 'working change');

    git(local, 'remote', 'add', 'origin', remote);
    git(local, 'push', 'origin', 'main');
    git(folder, 'clone', remote, restored);
    git(restored, 'lfs', 'install', '--local');
    git(restored, 'lfs', 'pull');
    const recovered = await readFile(join(restored, archive));
    assert.ok(recovered.equals(Buffer.from(backup)));
    assert.match(forja('validate', '--project', join(restored, archive)), /Valid project Large test project/);
  } finally { await rm(folder, { recursive: true, force: true }); }
});
