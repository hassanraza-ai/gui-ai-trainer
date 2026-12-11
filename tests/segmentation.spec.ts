import { readFile } from 'node:fs/promises';
import { unzipSync } from 'fflate';
import { expect, test } from '@playwright/test';
import { spatialBridge } from './spatial-bridge';

test('trains and exports a segmentation model from polygon annotations', async ({ page, context }, testInfo) => {
  test.setTimeout(150_000);
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().click();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByRole('textbox', { name: 'Project name' }).fill('Timber masks');
  await create.getByRole('combobox', { name: 'Task' }).selectOption('image-segmentation');
  await create.getByRole('button', { name: 'Create project' }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Data', exact: true }).click();
  await page.getByRole('textbox', { name: 'New label name' }).fill('Timber');
  await page.getByRole('button', { name: 'Add label' }).click();
  const fixtures = await page.evaluate(() => Array.from({ length: 6 }, (_, index) => {
    const canvas = document.createElement('canvas');
    canvas.width = 140;
    canvas.height = 100;
    const draw = canvas.getContext('2d')!;
    draw.fillStyle = '#151316';
    draw.fillRect(0, 0, 140, 100);
    draw.fillStyle = '#f1b34a';
    draw.fillRect(28 + index * 2, 20, 81, 58);
    return canvas.toDataURL('image/png').split(',')[1];
  }));
  const choose = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files' }).click();
  await (await choose).setFiles(fixtures.map((bytes, index) => ({
    name: `board-${index}.png`, mimeType: 'image/png', buffer: Buffer.from(bytes, 'base64'),
  })));
  for (const index of fixtures.keys()) {
    await page.getByRole('button', { name: `Inspect board-${index}.png` }).click();
    const editor = page.getByRole('region', { name: 'Segmentation mask editor' });
    const frame = editor.getByRole('group', { name: 'Polygon drawing area' });
    await expect(frame.getByRole('img')).toBeVisible();
    const rect = (await frame.boundingBox())!;
    for (const [x, y] of [[28 + index * 2, 20], [109 + index * 2, 20], [109 + index * 2, 78], [28 + index * 2, 78]]) {
      await page.mouse.click(rect.x + x * rect.width / 140, rect.y + y * rect.height / 100);
    }
    await editor.getByRole('button', { name: 'Close polygon' }).click();
    await expect(editor.getByText('Timber · 4 points')).toBeVisible();
    if (index > 3) await page.getByRole('dialog').getByRole('combobox', { name: 'Split' }).selectOption(index === 4 ? 'val' : 'test');
    await page.getByRole('button', { name: 'Close dialog' }).click();
  }

  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('6');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  if (!(await spatialBridge(page, testInfo, 'segmentation'))) {
    await page.getByRole('button', { name: 'Train model' }).click();
    await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 90_000 });
  }
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('table', { name: 'Per-class segmentation metrics' })).toContainText('Timber');
  await page.getByRole('button', { name: 'Evaluate test split' }).click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('list', { name: 'Predicted mask coverage' })).toContainText('Background');
  await expect(page.locator('canvas.segmentation-overlay')).toBeVisible();
  await page.getByRole('checkbox', { name: 'Show segmentation mask' }).uncheck();
  await expect(page.locator('canvas.segmentation-overlay')).toHaveCount(0);

  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const downloaded = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX' }).click();
  const file = testInfo.outputPath('segmentation.onnx');
  await (await downloaded).saveAs(file);
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(new Uint8Array(await readFile(file)).buffer, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({ input: new ort.Tensor('float32', new Float32Array(224 * 224 * 3), [1, 224, 224, 3]) });
    expect(result.prediction.dims).toEqual([1, 28 * 28 * 2]);
  } finally { await session.release(); }

  const pendingDemo = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download static playground' }).click();
  const downloadedDemo = await pendingDemo;
  const files = unzipSync(await readFile(await downloadedDemo.path()));
  const origin = new URL(page.url()).origin;
  const demo = await context.newPage();
  await demo.route(origin + '/segmentation-demo/**', async route => {
    const name = new URL(route.request().url()).pathname.split('/').pop() ?? '';
    const contents = files[name];
    const types: Record<string, string> = {
      html: 'text/html', js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', css: 'text/css', wasm: 'application/wasm',
    };
    if (!contents) { await route.fulfill({ status: 404 }); return; }
    await route.fulfill({ body: Buffer.from(contents), contentType: types[name.split('.').pop() ?? ''] ?? 'application/octet-stream' });
  });
  await demo.goto(origin + '/segmentation-demo/index.html');
  const predict = demo.getByRole('button', { name: 'Predict' });
  await expect(predict).toBeEnabled({ timeout: 25_000 });
  await demo.getByLabel('Input image').setInputFiles({ name: 'unseen.png', mimeType: 'image/png', buffer: Buffer.from(fixtures[5], 'base64') });
  await predict.click();
  await expect(demo.locator('output')).toContainText(/Background \d+\.\d%/);
  await expect(demo.getByAltText('Model input')).toBeVisible();

});
