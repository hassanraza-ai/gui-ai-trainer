import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { spatialBridge } from './spatial-bridge';

test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });

test('annotates, trains, evaluates, and exports a pose model', async ({ page }, testInfo) => {
  test.setTimeout(150_000);
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().tap();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByRole('textbox', { name: 'Project name' }).fill('Pose from touch');
  await create.getByRole('combobox', { name: 'Task' }).selectOption('image-pose');
  await create.getByRole('button', { name: 'Create project' }).tap();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Data', exact: true }).tap();
  for (const name of ['Head', 'Hand']) {
    await page.getByRole('textbox', { name: 'New label name' }).fill(name);
    await page.getByRole('button', { name: 'Add label' }).tap();
  }
  const fixtures = await page.evaluate(() => Array.from({ length: 5 }, (_, index) => {
    const canvas = document.createElement('canvas');
    canvas.width = 140;
    canvas.height = 100;
    const draw = canvas.getContext('2d')!;
    draw.fillStyle = '#151316';
    draw.fillRect(0, 0, 140, 100);
    draw.fillStyle = '#f1b34a';
    draw.fillRect(54 + index * 2, 24, 21, 23);
    draw.fillRect(125 - index * 2, 51, 12, 10);
    draw.fillRect(54 + index * 2, 49, 18, 36);
    return canvas.toDataURL('image/png').split(',')[1];
  }));
  const choose = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files' }).tap();
  await (await choose).setFiles(fixtures.map((bytes, index) => ({
    name: `pose-${index}.png`, mimeType: 'image/png', buffer: Buffer.from(bytes, 'base64'),
  })));
  for (const index of fixtures.keys()) {
    await page.getByRole('button', { name: `Inspect pose-${index}.png` }).tap();
    const editor = page.getByRole('region', { name: 'Pose landmark editor' });
    const frame = editor.getByRole('group', { name: 'Landmark placement area' });
    await expect(frame.getByAltText(`pose-${index}.png`)).toBeVisible();
    const rect = (await frame.boundingBox())!;
    await frame.tap({ position: { x: (64 + index * 2) * rect.width / 140, y: rect.height * 0.35 } });
    await expect(editor.getByText('1 of 2 landmarks placed', { exact: false })).toBeVisible();
    if (index !== 1) {
      await editor.getByLabel('Landmark', { exact: true }).selectOption({ label: 'Hand' });
      await editor.getByLabel('X position (%)').fill(String((131 - index * 2) * 100 / 140));
      await editor.getByLabel('Y position (%)').fill('56');
      await editor.getByRole('button', { name: 'Set position' }).tap();
      await expect(editor.getByText('2 of 2 landmarks placed', { exact: false })).toBeVisible();
    }
    if (index > 2) await page.getByRole('dialog').getByRole('combobox', { name: 'Split' }).selectOption(index === 3 ? 'val' : 'test');
    await page.getByRole('button', { name: 'Close dialog' }).tap();
  }
  await modes.getByRole('button', { name: 'Train', exact: true }).tap();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('8');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).tap();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  if (!process.env.FORGE_BRIDGE_SPATIAL || !(await spatialBridge(page, testInfo, 'pose'))) {
    await page.getByRole('button', { name: 'Train model' }).tap();
    await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 90_000 });
  }
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).tap();
  const metricTable = page.getByRole('table', { name: 'Per-landmark pose metrics' });
  await expect(metricTable.getByRole('row', { name: /Hand/ })).toContainText('1');
  await page.getByRole('button', { name: 'Evaluate test split' }).tap();
  await expect(page.getByText(/Held-out test split/)).toBeVisible({ timeout: 30_000 });
  await expect(metricTable.getByRole('row', { name: /Head/ })).toContainText('%');
  await page.getByRole('button', { name: 'Open Play', exact: true }).tap();
  await page.getByRole('button', { name: 'Try an example' }).tap();
  await expect(page.getByRole('img', { name: 'Predicted pose landmarks' })).toBeVisible();
  await expect(page.getByRole('list', { name: 'Predicted landmark coordinates' })).toContainText('Hand');
  await modes.getByRole('button', { name: 'Ship', exact: true }).tap();

  const downloaded = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX' }).tap();
  const file = testInfo.outputPath('pose.onnx');
  await (await downloaded).saveAs(file);
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(new Uint8Array(await readFile(file)).buffer, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({ input: new ort.Tensor('float32', new Float32Array(224 * 224 * 3), [1, 224, 224, 3]) });
    expect(result.prediction.dims).toEqual([1, 4]);
    expect(Array.from(result.prediction.data as Float32Array).every(value => value >= 0 && value <= 1)).toBe(true);
  } finally { await session.release(); }
});
