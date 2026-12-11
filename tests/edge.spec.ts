import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

test('downloads private mobile conversion packages and matching notebooks', async ({ page }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const writes: string[] = [];
  page.on('request', request => { if (!['GET', 'HEAD'].includes(request.method())) writes.push(request.method()); });
  await page.getByRole('button', { name: 'Convert for mobile' }).click();
  const dialog = page.getByRole('dialog', { name: 'Convert for mobile' });
  for (const target of ['tflite', 'coreml']) {
    await dialog.getByRole('combobox', { name: 'Export target' }).selectOption(target);
    const bridge = page.waitForEvent('download');
    await dialog.getByRole('button', { name: 'Download conversion package' }).click();
    const pack = await bridge;
    expect(pack.suggestedFilename()).toBe(`flower-classifier-${target}.forge-convert`);
    const path = testInfo.outputPath(pack.suggestedFilename());
    await pack.saveAs(path);
    const files = unzipSync(await readFile(path));
    const job = JSON.parse(strFromU8(files['edge.json']));
    expect(job.target).toBe(target);
    expect(job.checkpoint).toBe(1);
    expect(Object.keys(files).some(name => name.startsWith('assets/'))).toBe(false);
    expect(job.sha256['weights.safetensors']).toBe(createHash('sha256').update(files['weights.safetensors']).digest('hex'));
    const notebook = page.waitForEvent('download');
    await dialog.getByRole('button', { name: 'Download conversion notebook' }).click();
    const ipynb = await notebook;
    expect(ipynb.suggestedFilename()).toBe(`flower-classifier-${target}.ipynb`);
    const notebookPath = testInfo.outputPath(ipynb.suggestedFilename());
    await ipynb.saveAs(notebookPath);
    const payload = JSON.parse(await readFile(notebookPath, 'utf8'));
    expect(payload.cells.some((cell: { source: string[] }) => cell.source.join('').includes('files.upload()'))).toBe(true);
  }
  expect(writes).toEqual([]);
});

test('exports a Gradio Space package for the selected checkpoint', async ({ page }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download Gradio demo' }).click();
  const artifact = await pending;
  expect(artifact.suggestedFilename()).toBe('flower-classifier-gradio.zip');
  const path = testInfo.outputPath(artifact.suggestedFilename());
  await artifact.saveAs(path);
  const entries = unzipSync(await readFile(path));
  expect(Object.keys(entries)).toEqual(expect.arrayContaining(['app.py', 'model.onnx', 'model.json', 'README.md', 'requirements.txt']));
  expect(strFromU8(entries['README.md'])).toContain('sdk: gradio');
  expect(JSON.parse(strFromU8(entries['model.json'])).labels).toHaveLength(3);
  expect(Object.keys(entries).some(name => name.startsWith('assets/'))).toBe(false);
});
