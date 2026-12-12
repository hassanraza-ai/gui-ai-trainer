import { execFileSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { cpus, platform, release, totalmem } from 'node:os';
import { expect, test } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

test.skip(process.env.FORGE_BENCHMARK !== '1', 'Enable FORGE_BENCHMARK to measure an isolated browser run.');

test('measures a three-epoch Shape sorter workflow', async ({ page, browser, context }, testInfo) => {
  const start = performance.now();
  await page.goto('./');
  await expect(page.getByRole('heading', { name: 'Start from a template' })).toBeVisible();
  const firstLoadMs = performance.now() - start;
  const shape = performance.now();
  await page.getByRole('button', { name: /Shape sorter/ }).click();
  await expect(page.getByRole('heading', { name: 'Data', exact: true })).toBeVisible();
  const projectOpenMs = performance.now() - shape;
  const navigation = page.getByRole('navigation', { name: 'Editor modes' });
  await navigation.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('3');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');

  const devtools = await context.newCDPSession(page);
  await devtools.send('Performance.enable');
  const measurements: number[] = [];
  let pending: Promise<void> | undefined;
  const sample = () => {
    pending ??= devtools.send('Performance.getMetrics').then(({ metrics }) => {
      const heap = metrics.find(metric => metric.name === 'JSHeapUsedSize');
      if (heap) measurements.push(heap.value);
    }).finally(() => { pending = undefined; });
    return pending;
  };
  await sample();
  const sampling = setInterval(() => { void sample().catch(() => undefined); }, 250);
  const training = performance.now();
  try {
    await page.getByRole('button', { name: 'Train model' }).click();
    await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  } finally {
    clearInterval(sampling);
    await pending;
    await devtools.detach();
  }
  const trainingMs = performance.now() - training;

  await navigation.getByRole('button', { name: 'Play', exact: true }).click();
  const inferenceStart = performance.now();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ }).first()).toBeVisible();
  const firstPredictionMs = performance.now() - inferenceStart;

  await navigation.getByRole('button', { name: 'Ship', exact: true }).click();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const download = await exported;
  const manifest = JSON.parse(strFromU8(unzipSync(await readFile(await download.path()))['project.json']));
  const run = manifest.runs[0];
  expect(run.metrics).toHaveLength(3);
  const data = {
    format: 1,
    commit: process.env.GITHUB_SHA ?? execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
    system: { platform: platform(), release: release(), logicalCpus: cpus().length, cpu: cpus()[0]?.model, memoryBytes: totalmem() },
    browser: browser.version(), task: run.task, backend: run.backend, seed: run.config.seed, examples: manifest.samples.length,
    firstLoadMs, projectOpenMs, trainingMs, firstPredictionMs,
    peakPageHeapBytes: measurements.length ? Math.max(...measurements) : null,
    epochs: run.metrics.map(({ epoch, seconds, samplesPerSecond }: { epoch: number; seconds: number; samplesPerSecond: number }) => ({ epoch, seconds, samplesPerSecond })),
  };
  await writeFile(testInfo.outputPath('forge-benchmark.json'), JSON.stringify(data, null, 2) + '\n');
});
