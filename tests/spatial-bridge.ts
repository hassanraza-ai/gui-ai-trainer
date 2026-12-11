import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { promisify } from 'node:util';
import { expect, type Page, type TestInfo } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

export async function spatialBridge(page: Page, testInfo: TestInfo, kind: 'detection' | 'segmentation' | 'pose') {
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  await dialog.getByRole('checkbox', { name: /training package contains/ }).check();
  const job = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download training package' }).click();
  const source = testInfo.outputPath('spatial.forge-job');
  await (await job).saveAs(source);
  const files = unzipSync(await readFile(source));
  const manifest = JSON.parse(strFromU8(files['job.json']));
  expect(manifest.run.preprocess.kind).toBe(kind);
  expect(manifest.samples.some((row: { split: string }) => row.split === 'val')).toBe(true);
  expect(manifest.samples.every((row: { split: string }) => row.split !== 'test')).toBe(true);
  expect(files['backbone.onnx'].byteLength).toBeGreaterThan(100_000);
  if (!process.env.FORGE_BRIDGE_SPATIAL) {
    await dialog.getByRole('button', { name: 'Close dialog' }).click();
    return false;
  }
  const notebook = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download notebook' }).click();
  const notebookPath = testInfo.outputPath('spatial.ipynb');
  await (await notebook).saveAs(notebookPath);
  const result = testInfo.outputPath('spatial.forge-result');
  await promisify(execFile)(process.env.FORGE_BRIDGE_PYTHON ?? 'python', ['tests/run_bridge_notebook.py', notebookPath, source, result], { timeout: 85_000 });
  const chooser = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import training result' }).click();
  await (await chooser).setFiles(result);
  await expect(dialog).toHaveCount(0);
  return true;
}
