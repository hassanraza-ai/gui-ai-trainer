import { readFile } from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { spatialBridge } from './spatial-bridge';

async function newDetection(page: Page, name: string) {
  await page.getByRole('button', { name: 'New project', exact: true }).first().click();
  const dialog = page.getByRole('dialog', { name: 'New project' });
  await dialog.getByRole('textbox', { name: 'Project name' }).fill(name);
  await dialog.getByRole('combobox', { name: 'Task' }).selectOption('object-detection');
  await dialog.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
}

test('draws detection boxes and imports its COCO, YOLO, and Pascal VOC exports', async ({ page }, testInfo) => {
  test.setTimeout(120_000);
  await page.goto('./');
  await newDetection(page, 'Box datasets');
  await page.getByRole('textbox', { name: 'New label name' }).fill('Valve & stem');
  await page.getByRole('button', { name: 'Add label' }).click();
  const image = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 200;
    canvas.height = 120;
    const draw = canvas.getContext('2d')!;
    draw.fillStyle = '#574b41';
    draw.fillRect(20, 18, 65, 45);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  const choose = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files' }).click();
  await (await choose).setFiles({ name: 'scene.png', mimeType: 'image/png', buffer: Buffer.from(image, 'base64') });
  await page.getByRole('button', { name: 'Inspect scene.png' }).click();
  const editor = page.getByRole('region', { name: 'Bounding box editor' });
  const frame = editor.getByRole('group', { name: 'Box drawing area' });
  await expect(frame.getByRole('img')).toBeVisible();
  const rect = (await frame.boundingBox())!;
  await page.mouse.move(rect.x + rect.width * 0.1, rect.y + rect.height * 0.2);
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width * 0.6, rect.y + rect.height * 0.7, { steps: 4 });
  await page.mouse.up();
  await expect(editor.getByRole('button', { name: 'Select box 1, Valve & stem' })).toBeVisible();
  await expect(editor.getByRole('spinbutton', { name: 'Width %' })).toHaveValue('50.00');
  await page.getByRole('dialog').getByRole('combobox', { name: 'Split' }).selectOption('val');
  await page.getByRole('button', { name: 'Close dialog' }).click();
  const panel = page.getByRole('region', { name: 'Detection dataset formats' });
  const exportPaths: Record<string, string> = {};
  for (const format of ['coco', 'yolo', 'voc']) {
    await panel.getByRole('combobox', { name: 'Annotation format' }).selectOption(format);
    const downloaded = page.waitForEvent('download');
    await panel.getByRole('button', { name: 'Export annotated ZIP' }).click();
    const result = await downloaded;
    const path = testInfo.outputPath(result.suggestedFilename());
    exportPaths[format] = path;
    await result.saveAs(path);
    const contents = unzipSync(await readFile(path));
    if (format === 'coco') {
      const manifest = JSON.parse(strFromU8(contents['annotations/instances_val.json']));
      expect(manifest.annotations[0].bbox[2]).toBeCloseTo(100);
    } else if (format === 'yolo') {
      expect(Object.keys(contents)).toContain('labels/val/1-scene.txt');
    } else {
      expect(Object.keys(contents)).toContain('Annotations/1-scene.xml');
    }
  }

  for (const [format, path] of Object.entries(exportPaths)) {
    await page.getByRole('button', { name: 'Forge workspace' }).click();
    await newDetection(page, `Restored ${format}`);
    await panel.getByRole('combobox', { name: 'Annotation format' }).selectOption(format);
    const upload = page.waitForEvent('filechooser');
    await panel.getByRole('button', { name: 'Import annotated ZIP' }).click();
    await (await upload).setFiles(path);
    await expect(panel.getByRole('status')).toContainText('1 images imported');
    await page.getByRole('button', { name: 'Inspect 1-scene.png' }).click();
    await expect(editor.getByRole('button', { name: 'Select box 1, Valve & stem' })).toBeVisible();
    await expect(page.getByRole('dialog').getByRole('combobox', { name: 'Split' })).toHaveValue('val');
    await page.getByRole('button', { name: 'Close dialog' }).click();
  }
});

test('trains a spatial MobileNet detection head and exports the fused ONNX model', async ({ page }, testInfo) => {
  test.setTimeout(170_000);
  await page.goto('./');
  await newDetection(page, 'Valve detector');
  const scenes = await page.evaluate(() => Array.from({ length: 18 }, (_, index) => {
    const canvas = document.createElement('canvas');
    canvas.width = 140;
    canvas.height = 100;
    const draw = canvas.getContext('2d')!;
    const left = 15 + (index % 3) * 29;
    const top = 12 + (index % 4) * 10;
    draw.fillStyle = '#212026';
    draw.fillRect(0, 0, 140, 100);
    draw.fillStyle = index % 2 ? '#f1d534' : '#19aee8';
    draw.fillRect(left, top, 44, 30);
    draw.fillRect(index, 92, 2, 2);
    return { bytes: canvas.toDataURL('image/png').split(',')[1], box: [(left + 22) / 140, (top + 15) / 100, 44 / 140, 0.3] };
  }));
  const entries: Record<string, Uint8Array> = { 'data.yaml': strToU8("names: ['Valve']\n") };
  for (const [index, scene] of scenes.entries()) {
    const split = index < 12 ? 'train' : index < 15 ? 'val' : 'test';
    entries[`images/${split}/scene-${index}.png`] = Buffer.from(scene.bytes, 'base64');
    entries[`labels/${split}/scene-${index}.txt`] = strToU8('0 ' + scene.box.join(' '));
  }
  const formats = page.getByRole('region', { name: 'Detection dataset formats' });
  await formats.getByRole('combobox', { name: 'Annotation format' }).selectOption('yolo');
  const choose = page.waitForEvent('filechooser');
  await formats.getByRole('button', { name: 'Import annotated ZIP' }).click();
  await (await choose).setFiles({ name: 'fixtures.zip', mimeType: 'application/zip', buffer: Buffer.from(zipSync(entries)) });
  await expect(formats.getByRole('status')).toContainText('18 images imported');
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('14');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  if (!process.env.FORGE_BRIDGE_SPATIAL || !(await spatialBridge(page, testInfo, 'detection'))) {
    await page.getByRole('button', { name: 'Train model' }).click();
    await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 100_000 });
  }
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('table', { name: 'Per-class detection metrics' })).toContainText('Valve');
  await expect(page.getByText('mAP@0.50', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Evaluate test split' }).click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible({ timeout: 35_000 });
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('slider', { name: /Detection confidence/ }).fill('0.05');
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.locator('#main').getByRole('status').filter({ hasText: /[1-9]\d* objects? detected/ })).toBeVisible();
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const downloaded = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX' }).click();
  const file = testInfo.outputPath('detector.onnx');
  await (await downloaded).saveAs(file);
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(new Uint8Array(await readFile(file)).buffer, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({ input: new ort.Tensor('float32', new Float32Array(224 * 224 * 3), [1, 224, 224, 3]) });
    expect(result.prediction.dims).toEqual([1, 7 * 7 * 3 * 6]);
  } finally { await session.release(); }
});
