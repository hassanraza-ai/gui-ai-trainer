import { readFile } from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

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
