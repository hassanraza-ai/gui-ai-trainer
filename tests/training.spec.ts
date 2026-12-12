import { expect, test, type BrowserContext, type Page, type TestInfo } from '@playwright/test';

export async function openTemplate(page: Page, name: string) {
  await page.goto('./');
  await page.getByRole('button', { name: new RegExp(name) }).click();
  await expect(page.getByRole('heading', { name: 'Data', exact: true })).toBeVisible({ timeout: 30_000 });
}

export async function configureTraining(page: Page, epochs: number) {
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  const field = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await field.fill(String(epochs));
  await field.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
}

async function playExportedDemo(page: Page, context: BrowserContext, testInfo: TestInfo) {
  const staticDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download static playground' }).click();
  const playground = await staticDownload;
  expect(playground.suggestedFilename()).toBe('shape-sorter-playground.zip');
  const [fs, archive] = await Promise.all([import('node:fs/promises'), import('fflate')]);
  const demoZip = testInfo.outputPath(playground.suggestedFilename());
  await playground.saveAs(demoZip);
  const files = archive.unzipSync(await fs.readFile(demoZip));
  const origin = new URL(page.url()).origin;
  const demo = await context.newPage();
  await demo.route(`${origin}/export-test/**`, async route => {
    const name = new URL(route.request().url()).pathname.split('/').at(-1) ?? '';
    const content = name === 'host.html' ? Buffer.from('<!doctype html><script type="module" src="./embed.mjs"></script><forja-playground src="./model.json" theme="light" input="webcam"></forja-playground>') : files[name];
    const types: Record<string, string> = { js: 'text/javascript', mjs: 'text/javascript', json: 'application/json',
      html: 'text/html', css: 'text/css', wasm: 'application/wasm' };
    const contentType = types[name.split('.').at(-1) ?? ''] ?? 'application/octet-stream';
    if (!content) { await route.fulfill({ status: 404 }); return; }
    await route.fulfill({ contentType, body: Buffer.from(content) });
  });
  await demo.goto(`${origin}/export-test/index.html`);
  await expect(demo.getByRole('button', { name: 'Predict', exact: true })).toBeEnabled({ timeout: 25_000 });
  const pixels = await demo.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 30;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#ede57b';
    ctx.fillRect(8, 8, 14, 14);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await demo.getByLabel('Input image').setInputFiles({ name: 'square.png', mimeType: 'image/png', buffer: Buffer.from(pixels, 'base64') });
  await demo.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(demo.locator('output')).toContainText(/%/);
  await demo.goto(`${origin}/export-test/host.html`);
  await expect(demo.getByTitle('Forge model playground')).toHaveAttribute('allow', 'camera');
  const embedded = demo.frameLocator('iframe');
  await expect(embedded.getByRole('button', { name: 'Use camera' })).toBeVisible();
  await expect(embedded.locator('html')).toHaveAttribute('data-theme', 'light');
  await demo.close();
}

test('MiniLM classifies text locally, exports a runnable demo, and restores an offline project', async ({ page, context }, testInfo) => {
  test.setTimeout(150_000);
  await openTemplate(page, 'Topic classifier');
  const choose = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose text files' }).click();
  await (await choose).setFiles({ name: 'examples.jsonl', mimeType: 'application/jsonl', buffer: Buffer.from(
    '{"text":"Set the oven to 180 degrees","label":"Cooking"}\n{"text":"Pack your passport","label":"Travel"}\n',
  ) });
  await expect(page.locator('#main').getByText('2 imported · 0 duplicates skipped · 0 invalid')).toBeVisible();
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
  await configureTraining(page, 12);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 65_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await page.getByRole('button', { name: 'Evaluate test split' }).click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible();
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  const sentence = 'Bake the cake in the oven';
  await page.getByRole('textbox', { name: 'Text to classify' }).fill(sentence);
  await page.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(page.getByRole('meter', { name: /confidence/ }).first()).toHaveAccessibleName('Cooking confidence');
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const demoDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download static playground' }).click();
  const demoPath = testInfo.outputPath('text-playground.zip');
  await (await demoDownload).saveAs(demoPath);
  const [fs, archive] = await Promise.all([import('node:fs/promises'), import('fflate')]);
  const files = archive.unzipSync(await fs.readFile(demoPath));
  const origin = new URL(page.url()).origin;
  const demo = await context.newPage();
  await demo.route(`${origin}/text-export/**`, async route => {
    const name = new URL(route.request().url()).pathname.split('/').at(-1) ?? '';
    const file = files[name];
    const types: Record<string, string> = { js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', html: 'text/html', css: 'text/css', wasm: 'application/wasm' };
    await route.fulfill(file ? { contentType: types[name.split('.').at(-1) ?? ''] ?? 'application/octet-stream', body: Buffer.from(file) } : { status: 404 });
  });
  await demo.goto(`${origin}/text-export/index.html`);
  await demo.getByRole('textbox', { name: 'Text to classify' }).fill(sentence);
  await demo.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(demo.locator('output')).toHaveText(/^Cooking\s+\d+(\.\d+)?%/);
  await demo.close();
  const backupDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)' }).click();
  const backupPath = testInfo.outputPath('topics.forja');
  await (await backupDownload).saveAs(backupPath);
  await context.setOffline(true);
  await page.reload();
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  const importBackup = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Import project', exact: true }).click();
  await (await importBackup).setFiles(backupPath);
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('textbox', { name: 'Text to classify' }).fill(sentence);
  await page.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(page.getByRole('meter', { name: /confidence/ }).first()).toHaveAccessibleName('Cooking confidence');
});

test('Play explains an image prediction and clears the overlay for a new input', async ({ page }, testInfo) => {
  await openTemplate(page, 'Shape sorter');
  await configureTraining(page, 3);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  const inspector = page.getByRole('region', { name: 'Convolution filters' });
  await inspector.getByRole('button', { name: 'Show learned filters' }).click();
  const kernel = inspector.getByRole('table', { name: 'Learned kernel weights' });
  await expect(kernel.getByRole('cell')).toHaveCount(9);
  const original = await kernel.innerText();
  await inspector.getByRole('combobox', { name: 'Filter', exact: true }).selectOption('1');
  await expect(kernel).not.toHaveText(original);
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await page.getByRole('button', { name: 'Show Grad-CAM' }).click();
  const overlay = page.getByRole('img', { name: /Grad-CAM heatmap for/ });
  await expect(overlay).toBeVisible();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  await page.screenshot({ path: testInfo.outputPath('grad-cam.png') });
  await page.setViewportSize({ width: 375, height: 800 });
  expect((await overlay.boundingBox())!.width).toBeLessThan(375);
  await page.getByRole('button', { name: 'Hide Grad-CAM' }).click();
  await expect(overlay).toHaveCount(0);
  await page.getByRole('button', { name: 'Show Grad-CAM' }).click();
  await expect(overlay).toBeVisible();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(overlay).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Show Grad-CAM' })).toBeEnabled();
});

test('an image template trains and saves checkpoints', async ({ page }) => {
  await openTemplate(page, 'Shape sorter');
  await configureTraining(page, 2);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('2/2', { exact: true })).toBeVisible();
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible();
});

test('records a silent demo and downloads the clip locally', async ({ page }) => {
  await page.addInitScript(() => {
    let attempts = 0;
    Object.defineProperty(navigator.mediaDevices, 'getDisplayMedia', {
      value: async (options: DisplayMediaStreamOptions) => {
        if (options.audio !== false) throw new Error('Demo capture must request video only.');
        if (!attempts++) throw new DOMException('Test picker canceled', 'NotAllowedError');
        const canvas = document.createElement('canvas');
        canvas.width = 160;
        canvas.height = 90;
        const context = canvas.getContext('2d')!;
        const stream = canvas.captureStream(20);
        const [track] = stream.getVideoTracks();
        let frames = 0;
        const timer = setInterval(() => {
          context.fillStyle = frames++ % 2 ? 'red' : 'blue';
          context.fillRect(0, 0, canvas.width, canvas.height);
          document.documentElement.dataset.demoFrames = String(frames);
        }, 50);
        const stop = track.stop.bind(track);
        track.stop = () => {
          clearInterval(timer);
          stop();
          document.documentElement.dataset.demoTrack = track.readyState;
        };
        return stream;
      },
    });
  });
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 1);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Demo mode' }).click();
  const record = page.getByRole('button', { name: 'Record demo', exact: true });
  await record.click();
  await expect(page.getByRole('alert')).toContainText('Screen sharing was canceled or denied.');
  await record.click();
  await expect(page.getByRole('status').filter({ hasText: 'Recording video for up to 30 seconds.' })).toBeVisible();
  await expect.poll(async () => Number(await page.locator('html').getAttribute('data-demo-frames'))).toBeGreaterThan(1);
  await page.getByRole('button', { name: 'Stop recording' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-demo-track', 'ended');
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download recording' }).click();
  const clip = await pending;
  expect(clip.suggestedFilename()).toBe('flower-classifier-demo.webm');
  const { readFile } = await import('node:fs/promises');
  const bytes = await readFile(await clip.path());
  expect(bytes.subarray(0, 4).toString('hex')).toBe('1a45dfa3');
  expect(bytes.length).toBeGreaterThan(100);
});

test('forks learned weights into a separate run with new training settings', async ({ page }, testInfo) => {
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 6);
  const completed = page.getByText('Completed', { exact: true });
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(completed).toBeVisible({ timeout: 60_000 });
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  const learningRate = page.getByRole('spinbutton', { name: 'Learning rate', exact: true });
  await learningRate.fill('0.000001');
  await learningRate.press('Tab');
  await page.getByRole('combobox', { name: 'Optimizer', exact: true }).selectOption('sgd');
  await page.getByRole('button', { name: 'Fork best checkpoint' }).click();
  await expect(page.getByText(/Forked from Run 01, epoch [1-6]\./)).toBeVisible();
  await expect(completed).toBeVisible({ timeout: 60_000 });

  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await page.getByRole('button', { name: 'Save as test' }).click();
  await page.getByRole('button', { name: 'Save test case', exact: true }).click();
  const comparison = page.getByLabel('Compare tests with');
  const parentOption = comparison.getByRole('option', { name: /^Run 01 · Epoch/ });
  await comparison.selectOption(await parentOption.getAttribute('value') ?? '');
  await page.getByRole('button', { name: 'Run all', exact: true }).click();
  await expect(page.getByText('Same output', { exact: true })).toBeVisible();
  await expect(page.getByText(/Run 01 returned/)).toContainText('Pass');

  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const saved = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const backup = testInfo.outputPath('forked.forja');
  await (await saved).saveAs(backup);
  const [{ readFile }, { unzipSync, strFromU8 }] = await Promise.all([import('node:fs/promises'), import('fflate')]);
  const { runs: [fork, parent] } = JSON.parse(strFromU8(unzipSync(await readFile(backup))['project.json']));
  expect(fork.forkedFrom).toEqual({ runId: parent.id, name: parent.name, epoch: parent.bestEpoch });
  expect(fork.config.optimizer).toBe('sgd');
  expect(fork.metrics).toHaveLength(1);
  const baselineLoss = parent.metrics.find((metric: { epoch: number }) => metric.epoch === parent.bestEpoch).valLoss;
  expect(fork.metrics[0].valLoss).toBeCloseTo(baselineLoss, 3);

  await page.locator('input[type=file][accept*=".forja"]').setInputFiles(backup);
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByText(/Forked from Run 01, epoch [1-6]\./)).toBeVisible();
});

test('a tabular run restores model and optimizer after reload', async ({ page }) => {
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 20);
  await page.getByRole('spinbutton', { name: 'Batch size', exact: true }).fill('2');
  await page.getByRole('spinbutton', { name: 'Batch size', exact: true }).press('Tab');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Resume', exact: true })).toBeVisible();
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByRole('button', { name: /Resume from epoch/ }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible();
});

test('AutoML runs eight validation trials across editor modes and applies the saved winner', async ({ page }) => {
  test.setTimeout(95_000);
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 1);
  const automl = page.getByRole('region', { name: 'AutoML' });
  await automl.getByRole('button', { name: 'Configure search' }).click();
  await automl.getByRole('button', { name: 'Start search' }).click();
  await expect(automl.getByRole('progressbar', { name: 'Search progress' })).toBeVisible();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Data', exact: true }).click();
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const results = automl.getByRole('table', { name: 'Search results' });
  await expect(results.getByRole('row')).toHaveCount(9, { timeout: 65_000 });
  await expect(automl.getByRole('progressbar')).toHaveCount(0, { timeout: 30_000 });
  await expect(results.getByText('completed', { exact: true })).toHaveCount(8);
  const rankedScores = await results.locator('tbody tr td:first-of-type').allTextContents();
  expect(rankedScores.map(Number)).toEqual(rankedScores.map(Number).sort((a, b) => a - b));

  await page.reload();
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const best = results.getByRole('row', { name: /Best/ });
  const expectedRate = Number(await best.getByRole('cell').nth(1).textContent());
  const learningRate = page.getByRole('spinbutton', { name: 'Learning rate', exact: true });
  await learningRate.fill('0.12345');
  await learningRate.press('Tab');
  await automl.getByRole('button', { name: 'Apply best settings' }).click();
  expect(Number(await learningRate.inputValue())).toBeCloseTo(expectedRate, 4);
});

test('AutoML can pause and cancel before launching another trial', async ({ page }) => {
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 200);
  const automl = page.getByRole('region', { name: 'AutoML' });
  await automl.getByRole('button', { name: 'Configure search' }).click();
  await automl.getByRole('button', { name: 'Start search' }).click();
  await automl.getByRole('button', { name: 'Pause search' }).click();
  await expect(automl.getByRole('button', { name: 'Resume search' })).toBeVisible();
  await automl.getByRole('button', { name: 'Cancel search' }).click();
  await expect(automl.getByRole('progressbar')).toHaveCount(0);
  await expect(automl.getByRole('table', { name: 'Search results' }).getByRole('row')).toHaveCount(2);
  await expect(page.getByRole('button', { name: 'Train model' })).toBeEnabled();
});

test('comparison pairs validation and held-out results from two checkpoints', async ({ page }) => {
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 1);
  for (let trial = 0; trial < 2; trial++) {
    await page.getByRole('button', { name: 'Train model' }).click();
    await expect(page.getByRole('button', { name: 'Stop and keep best' })).toBeVisible();
    await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  }
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  const primary = page.getByRole('combobox', { name: 'Run', exact: true });
  const baseline = page.getByRole('combobox', { name: 'Compare with' });
  const report = page.getByRole('region', { name: 'Run comparison' });
  await baseline.selectOption({ label: 'Run 01' });
  await expect(report).toContainText(/Validation · \d+ matched examples/);
  await expect(report.getByRole('columnheader', { name: 'Run 01 (baseline)' })).toBeVisible();
  await expect(report.getByRole('row', { name: /^Accuracy/ })).toContainText(/\d+\.\d pp/);

  const recall = report.getByRole('table', { name: 'Per-class changes' });
  const overlap = report.getByRole('table', { name: 'Paired error overlap' });
  await expect(recall.getByRole('row')).toHaveCount(4);
  await expect(overlap.getByRole('row', { name: /Fixed errors/ })).toBeVisible();
  const count = Number((await report.getByText(/matched examples/).first().textContent())?.match(/(\d+) matched examples/)?.[1]);
  const paired = await overlap.locator('tbody td').allTextContents();
  expect(paired.map(Number).reduce((total, value) => total + value, 0)).toBe(count);

  await page.getByRole('button', { name: 'Measure feature importance' }).click();
  const importance = page.getByRole('table', { name: 'Permutation importance' });
  await expect(importance.getByRole('row', { name: /^petal_width/ })).toContainText(/-?\d+\.\d pp/);
  await expect(importance.getByRole('row')).toHaveCount(4);

  const boundary = page.getByRole('region', { name: 'Decision boundary' });
  await boundary.getByLabel('Horizontal feature').selectOption('stem_length');
  await boundary.getByRole('button', { name: 'Plot decision boundary' }).click();
  await expect(boundary.getByRole('img', { name: /decision boundary grid/ })).toBeVisible();
  await expect(boundary.getByRole('list', { name: 'Grid cells by predicted class' }).getByRole('listitem')).toHaveCount(3);

  const landscape = page.getByRole('region', { name: 'Loss landscape' });
  await landscape.getByText('Advanced loss landscape').click();
  await landscape.getByRole('button', { name: 'Plot validation loss' }).click();
  await expect(landscape.getByRole('img', { name: 'Validation loss landscape' })).toBeVisible();
  const [lowest, checkpointLoss, highest] = (await landscape.locator('dd').allTextContents()).map(Number);
  expect(lowest).toBeLessThan(highest);
  expect(checkpointLoss).toBeGreaterThanOrEqual(lowest);
  expect(checkpointLoss).toBeLessThanOrEqual(highest);

  const evaluate = page.getByRole('button', { name: 'Evaluate test split' });
  await evaluate.click();
  await expect(report).toContainText('Evaluate both checkpoints on the same split');
  await primary.selectOption({ label: 'Run 01' });
  await evaluate.click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible();
  await baseline.selectOption({ label: 'Run 02' });
  await expect(report).toContainText(/Held-out test · \d+ matched examples/);
});

test('model can be evaluated and played, exported as ONNX, and restored from a backup', async ({ page, context }, testInfo) => {
  await openTemplate(page, 'Shape sorter');
  await configureTraining(page, 1);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Confusion matrix' })).toBeVisible();
  await expect(page.getByText('Balanced accuracy', { exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: /Confidence versus observed accuracy/ })).toBeVisible();
  await page.getByText('View calibration bins').click();
  await expect(page.getByRole('table', { name: 'Confidence calibration bins' }).getByRole('row').nth(1)).toBeVisible();
  await page.getByLabel('Sort errors').selectOption('loss');
  await page.getByRole('button', { name: 'Evaluate test split' }).click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible();
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  await page.getByRole('button', { name: 'Save as test' }).click();
  await page.getByRole('button', { name: 'Save test case', exact: true }).click();
  await page.getByRole('button', { name: 'Run all' }).click();
  await expect(page.getByText('Pass', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Export model' }).click();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX', exact: true }).click();
  const onnx = await exported;
  expect(onnx.suggestedFilename()).toBe('shape-sorter.onnx');
  await expect(page.getByText('Exported ONNX.')).toBeAttached();
  const save = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const backup = await save;
  const path = testInfo.outputPath(backup.suggestedFilename());
  await backup.saveAs(path);
  await playExportedDemo(page, context, testInfo);
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  const upload = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Import project', exact: true }).click();
  await (await upload).setFiles(path);
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Run all' }).click();
  await expect(page.getByText('Pass', { exact: true })).toBeVisible();
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
  await context.setOffline(true);
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});

test('multi-label images expose class thresholds and tabular regression predicts a scalar', async ({ page }) => {
  await openTemplate(page, 'Badge tagger');
  await configureTraining(page, 1);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByText('Exact-match accuracy', { exact: true })).toBeVisible();
  await page.getByRole('slider', { name: /Probability threshold/ }).fill('0.75');
  await expect(page.getByRole('slider', { name: /Probability threshold/ })).toHaveValue('0.75');
  await expect(page.getByRole('list', { name: 'Threshold measurements' })).toBeVisible();
  await page.getByRole('button', { name: 'Forge workspace' }).click();

  await page.getByRole('button', { name: /Energy estimator/ }).click();
  await expect(page.getByRole('heading', { name: 'Data', exact: true })).toBeVisible();
  const preprocessing = page.getByRole('region', { name: 'Tabular preprocessing' });
  await preprocessing.getByRole('button', { name: 'Preview encoding' }).click();
  await expect(preprocessing.getByRole('status')).toContainText('6 encoded inputs');
  await preprocessing.getByRole('combobox', { name: 'Encoding for insulation' }).selectOption('ordinal');
  await expect(preprocessing.getByRole('row', { name: /insulation/ })).toContainText('alphabetical codes from 1, unknown uses 0');
  await expect(preprocessing.getByRole('status')).toContainText('3 encoded inputs');
  await configureTraining(page, 4);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Prediction errors' })).toBeVisible();
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByLabel('Predicted value')).toHaveText(/^-?\d+\.\d{3}$/);
});

test('pretrained MobileNet transfers image features locally and plays from the offline cache', async ({ page, context }, testInfo) => {
  test.setTimeout(150_000);
  await openTemplate(page, 'Shape sorter');
  await page.getByRole('button', { name: 'Model design', exact: true }).click();
  await page.getByRole('combobox', { name: 'Architecture', exact: true }).selectOption('mobilenet-v3-small');
  await expect(page.getByText('Frozen backbone output')).toBeVisible();
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
  await configureTraining(page, 3);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 70_000 });
  await expect(page.getByText('3/3', { exact: true })).toBeVisible();
  const tabs = page.getByRole('navigation', { name: 'Editor modes' });
  await tabs.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  await tabs.getByRole('button', { name: 'Ship', exact: true }).click();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX', exact: true }).click();
  expect((await exported).suggestedFilename()).toBe('shape-sorter.onnx');
  await playExportedDemo(page, context, testInfo);
  await context.setOffline(true);
  await page.reload();
  await tabs.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});
