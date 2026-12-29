import { expect, test } from '@playwright/test';

test('Forge 2 local inspector reads a manifest on a narrow screen without following weight URLs', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 740 });
  const requests: string[] = [];
  page.on('request', req => { if (req.url().includes('forbidden.invalid')) requests.push(req.url()); });
  await page.goto('./');
  await page.getByRole('button', { name: 'Inspect model file' }).click();
  const modal = page.getByRole('dialog', { name: 'Model compatibility' });
  await modal.locator('input[type=file]').setInputFiles({ name: 'model.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify({ modelTopology: {}, weightsManifest: [{ paths: ['https://forbidden.invalid/data'] }] })) });
  await expect(modal.getByRole('heading', { name: 'TensorFlow.js' })).toBeVisible();
  expect(requests).toEqual([]);
  await page.keyboard.press('Escape');
  await expect(modal).not.toBeVisible();
});

test('Forge 2 profiles, validation challenge and independent ONNX predictions', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const nav = page.getByRole('navigation', { name: 'Editor modes' });
  await nav.getByRole('button', { name: 'Design', exact: true }).click();
  await page.getByText('Layer costs', { exact: true }).click();
  await expect(page.getByText('Output head', { exact: true }).first()).toBeVisible();
  await nav.getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByRole('button', { name: 'Ultra Lite', exact: true }).click();
  await expect(page.getByRole('spinbutton', { name: 'Batch size', exact: true })).toHaveValue('1');
  await page.getByText('Hardware and benchmark', { exact: true }).click();
  await page.getByRole('button', { name: 'Run CPU benchmark' }).click();
  await expect(page.getByText(/Benchmark complete/)).toBeVisible();
  await page.getByRole('button', { name: 'Train model', exact: true }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 45000 });
  await expect(page.getByText(/tensors at the last epoch/)).toBeVisible();
  await nav.getByRole('button', { name: 'Evaluate', exact: true }).click();
  await page.getByRole('button', { name: 'Test numeric noise' }).click();
  await expect(page.getByText(/validation rows · ±10% · seed/)).toBeVisible({ timeout: 20000 });
  await nav.getByRole('button', { name: 'Ship', exact: true }).click();
  await page.getByRole('button', { name: 'Verify ONNX export' }).click();
  await expect(page.getByText(/Passed · .*largest absolute difference/)).toBeVisible({ timeout: 30000 });
});
