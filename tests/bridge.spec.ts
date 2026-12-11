import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { promisify } from 'node:util';
import { expect, test } from '@playwright/test';
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import type { TablePrep } from '../src/ml/preprocess';

const runProcess = promisify(execFile);

test('Compute Bridge produces a notebook and a consented job with no test examples', async ({ page }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  await page.getByRole('combobox', { name: 'Encoding for petal_width' }).selectOption('ordinal');
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('2');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  const permission = dialog.getByRole('checkbox', { name: /training package contains/ });
  const packageButton = dialog.getByRole('button', { name: 'Download training package' });
  await expect(packageButton).toBeDisabled();
  const notebook = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download notebook' }).click();
  const notebookPath = testInfo.outputPath('forge-test.ipynb');
  await (await notebook).saveAs(notebookPath);
  const cells = JSON.parse(await readFile(notebookPath, 'utf8'));
  expect(cells.nbformat).toBe(4);
  expect(cells.cells.some((cell: { source: string[] }) => cell.source.join('').includes('files.upload()'))).toBe(true);

  await permission.check();
  const requests: string[] = [];
  page.on('request', request => { if (request.method() !== 'GET' && request.method() !== 'HEAD') requests.push(request.method()); });
  const job = page.waitForEvent('download');
  await packageButton.click();
  const packagePath = testInfo.outputPath('forge-test.forge-job');
  await (await job).saveAs(packagePath);
  const files = unzipSync(await readFile(packagePath));
  const manifest = JSON.parse(strFromU8(files['job.json']));
  expect(manifest.run.config.epochs).toBe(2);
  expect((manifest.run.preprocess as TablePrep).features).toContainEqual(expect.objectContaining({ name: 'petal_width', encoding: 'ordinal' }));
  expect(manifest.samples.some((sample: { split: string }) => sample.split === 'val')).toBe(true);
  expect(manifest.samples.every((sample: { split: string }) => sample.split !== 'test')).toBe(true);
  expect(requests).toEqual([]);

  test.setTimeout(150_000);
  const result = testInfo.outputPath('trained.forge-result');
  if (process.env.FORGE_BRIDGE_PYTHON) {
    await runProcess(process.env.FORGE_BRIDGE_PYTHON, [resolve('tests/run_bridge_notebook.py'), notebookPath, packagePath, result], { timeout: 90_000 });
  } else {
    const weights = [];
    let input = manifest.run.preprocess.inputSize;
    for (const layer of manifest.run.model.layers) {
      const name = `layer_${layer.id.replace(/[^a-z0-9]/gi, '_')}`;
      weights.push({ name: `${name}/kernel`, shape: [input, layer.units] }, { name: `${name}/bias`, shape: [layer.units] });
      input = layer.units;
    }
    const output = manifest.run.labels.length;
    weights.push({ name: 'prediction/kernel', shape: [input, output] }, { name: 'prediction/bias', shape: [output] });
    const bytes = Buffer.alloc(weights.reduce((total, tensor) => total + tensor.shape.reduce((count, size) => count * size, 4), 0));
    const predicted = Array<number>(output).fill(1 / output);
    const meta = {
      version: 1, jobId: manifest.jobId, datasetHash: manifest.run.datasetHash, device: 'cpu', epoch: 1, evaluatedOn: 'val',
      weightsHash: createHash('sha256').update(bytes).digest('hex'), weights,
      metrics: [{ epoch: 1, loss: 1.1, valLoss: 1.1, score: 0.33, valScore: 0.33, seconds: 1, learningRate: 0.003, samplesPerSecond: 12 }],
      predictions: manifest.samples.filter((sample: { split: string }) => sample.split === 'val').map((sample: { id: string; labels: string[] }) => ({
        sampleId: sample.id, actual: manifest.run.labels.map((label: { id: string }) => Number(sample.labels.includes(label.id))), values: predicted,
      })),
    };
    await writeFile(result, zipSync({ 'weights.bin': bytes, 'result.json': strToU8(JSON.stringify(meta)) }));
  }
  const file = unzipSync(await readFile(result));
  file['weights.bin'][0] ^= 1;
  const broken = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import training result' }).click();
  await (await broken).setFiles({ name: 'broken.forge-result', mimeType: 'application/zip', buffer: Buffer.from(zipSync(file)) });
  await expect(dialog.getByRole('alert')).toContainText('failed their integrity check');
  await page.reload();
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const upload = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import training result' }).click();
  await (await upload).setFiles(result);
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible({ timeout: 30_000 });
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX', exact: true }).click();
  const onnx = await download;
  expect(onnx.suggestedFilename()).toBe('flower-classifier.onnx');
  const onnxPath = testInfo.outputPath('flower-classifier.onnx');
  await onnx.saveAs(onnxPath);
  const exported = JSON.parse(strFromU8(file['result.json']));
  const reference = exported.predictions[0];
  const rawId = manifest.samples.find((sample: { id: string }) => sample.id === reference.sampleId).hash;
  const rawRow = JSON.parse(strFromU8(files[`assets/${rawId}`]));
  const values = (manifest.run.preprocess as TablePrep).features.map(feature => {
    const raw = rawRow[manifest.columns.indexOf(feature.name)];
    return feature.kind === 'number' ? (Number(raw) - feature.mean) / feature.scale : feature.values.indexOf(raw) + 1;
  });
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(new Uint8Array(await readFile(onnxPath)).buffer);
  try {
    const predicted = (await session.run({ input: new ort.Tensor('float32', values, [1, values.length]) })).prediction.data as Float32Array;
    predicted.forEach((value, index) => expect(value).toBeCloseTo(reference.values[index], 4));
  } finally { await session.release(); }
});

test('Compute Bridge trains and restores a frozen MiniLM job', async ({ page }, testInfo) => {
  test.skip(!process.env.FORGE_BRIDGE_PYTHON, 'The optional PyTorch Bridge round trip runs in CI or with FORGE_BRIDGE_PYTHON.');
  test.setTimeout(160_000);
  await page.goto('./');
  await page.getByRole('button', { name: /Topic classifier/ }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('2');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  await dialog.getByRole('checkbox', { name: /training package contains/ }).check();
  const download = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download training package' }).click();
  const path = testInfo.outputPath('text.forge-job');
  await (await download).saveAs(path);
  const packed = unzipSync(await readFile(path));
  const manifest = JSON.parse(strFromU8(packed['job.json']));
  expect(manifest.run.preprocess.kind).toBe('text');
  expect(manifest.samples.every((sample: { split: string }) => sample.split !== 'test')).toBe(true);
  const runner = testInfo.outputPath('train_forge.py');
  await writeFile(runner, packed['train_forge.py']);
  await writeFile(testInfo.outputPath('forge_minilm.py'), packed['forge_minilm.py']);
  const result = testInfo.outputPath('text.forge-result');
  await runProcess(process.env.FORGE_BRIDGE_PYTHON!, [runner, path, '--output', result], { timeout: 90_000 });
  const upload = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import training result' }).click();
  await (await upload).setFiles(result);
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible({ timeout: 30_000 });
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});

test('Compute Bridge trains and restores a frozen image-backbone job', async ({ page }, testInfo) => {
  test.skip(!process.env.FORGE_BRIDGE_PYTHON, 'The optional PyTorch Bridge round trip runs in CI or with FORGE_BRIDGE_PYTHON.');
  test.setTimeout(180_000);
  await page.goto('./');
  await page.getByRole('button', { name: /Shape sorter/ }).click();
  await page.getByRole('button', { name: 'Model design', exact: true }).click();
  await page.getByRole('combobox', { name: 'Architecture', exact: true }).selectOption('efficientnet-lite0');
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('2');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  await dialog.getByRole('checkbox', { name: /training package contains/ }).check();
  const download = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download training package' }).click();
  const path = testInfo.outputPath('image.forge-job');
  await (await download).saveAs(path);
  const packed = unzipSync(await readFile(path));
  expect(packed['backbone.onnx'].byteLength).toBeGreaterThan(1_000_000);
  const runner = testInfo.outputPath('train_forge.py');
  await writeFile(runner, packed['train_forge.py']);
  const result = testInfo.outputPath('image.forge-result');
  await runProcess(process.env.FORGE_BRIDGE_PYTHON!, [runner, path, '--output', result], { timeout: 100_000 });
  const upload = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import training result' }).click();
  await (await upload).setFiles(result);
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible({ timeout: 30_000 });
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});

test('Compute Bridge generates a Kaggle notebook and a private dataset upload ZIP', async ({ page }, testInfo) => {
  test.setTimeout(150_000);
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  await dialog.getByRole('combobox', { name: 'Notebook runtime' }).selectOption('kaggle');
  await expect(dialog.getByRole('link', { name: 'Open Kaggle' })).toBeVisible();
  await dialog.getByRole('checkbox', { name: /training package contains/ }).check();
  const notebook = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download notebook' }).click();
  const notebookPath = testInfo.outputPath('kaggle.ipynb');
  await (await notebook).saveAs(notebookPath);
  const cells = JSON.parse(await readFile(notebookPath, 'utf8'));
  const body = cells.cells.map((cell: { source: string[] }) => cell.source.join('')).join('\n');
  expect(body).toContain('/kaggle/input');
  expect(body).not.toContain('google.colab');

  const promised = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download training package' }).click();
  const upload = await promised;
  expect(upload.suggestedFilename()).toBe('flower-classifier-kaggle-input.zip');
  const bytes = await readFile(await upload.path());
  const wrapper = unzipSync(bytes);
  expect(Object.keys(wrapper)).toEqual(['flower-classifier.forge-job']);
  const job = JSON.parse(strFromU8(unzipSync(wrapper['flower-classifier.forge-job'])['job.json']));
  expect(job.samples.every((item: { split: string }) => item.split !== 'test')).toBe(true);

  if (process.env.FORGE_BRIDGE_PYTHON) {
    const input = testInfo.outputPath('inputs');
    const work = testInfo.outputPath('notebook-output');
    const attached = resolve(input, 'datasets', 'test-user', 'forge-input');
    await mkdir(attached, { recursive: true });
    await writeFile(resolve(attached, upload.suggestedFilename()), bytes);
    const program = 'import sys; from pathlib import Path; from run_bridge_notebook import execute_notebook; execute_notebook(Path(sys.argv[1]))';
    await runProcess(process.env.FORGE_BRIDGE_PYTHON, ['-c', program, notebookPath], {
      timeout: 90_000, env: { ...process.env, PYTHONPATH: resolve('tests'), FORGE_KAGGLE_INPUT: input, FORGE_KAGGLE_WORKING: work },
    });
    const result = resolve(work, 'forge-run.forge-result');
    expect(Object.keys(unzipSync(await readFile(result)))).toEqual(expect.arrayContaining(['weights.bin', 'result.json']));
    const picker = page.waitForEvent('filechooser');
    await dialog.getByRole('button', { name: 'Import training result' }).click();
    await (await picker).setFiles(result);
    await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible();
  }
});
