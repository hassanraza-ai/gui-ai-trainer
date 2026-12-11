import { expect, test, type Page } from '@playwright/test';

test.use({
  launchOptions: {
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined,
    args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
  },
});

async function openBrowserLora(page: Page) {
  await page.getByRole('button', { name: 'LoRA fine-tuning' }).click();
  const dialog = page.getByRole('dialog', { name: 'LoRA fine-tuning' });
  await dialog.getByRole('button', { name: 'Browser WebGPU' }).click();
  return dialog;
}

test('WebGPU trains a real language-model adapter and restores it for generation', async ({ page, browserName }, info) => {
  test.skip(browserName !== 'chromium', 'This test uses Chromium software WebGPU.');
  await page.goto('.');
  const dialog = await openBrowserLora(page);
  const rows = [
    { prompt: 'The cat lifted the lid and found a', completion: 'sparkly banana.', split: 'train' },
    { prompt: 'A goose opened the door and saw a', completion: 'sparkly banana.', split: 'train' },
    { prompt: 'The bear looked in the basket and found a', completion: 'sparkly banana.', split: 'val' },
    { prompt: 'The mouse looked inside the box and saw a', completion: 'sparkly banana.', split: 'test' },
  ];
  await dialog.getByLabel('Browser training dataset (JSONL)').setInputFiles({
    name: 'tiny.jsonl', mimeType: 'application/x-ndjson', buffer: Buffer.from(rows.map(row => JSON.stringify(row)).join('\n')),
  });
  await expect(dialog.getByRole('status')).toContainText('2 training · 1 validation · 1 held-out');
  await dialog.getByLabel('WebGPU steps').fill('12');
  await dialog.getByLabel('Adapter rank').fill('2');
  await dialog.getByLabel('WebGPU learning rate').fill('0.03');
  await dialog.getByRole('button', { name: 'Train on this device' }).click();
  const report = dialog.getByRole('region', { name: 'WebGPU training report' });
  await expect(report).toBeVisible({ timeout: 65_000 });
  const [before, after] = await report.locator('dd').allTextContents();
  expect(Number(after)).toBeLessThan(Number(before));

  const downloading = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download browser adapter' }).click();
  const adapter = info.outputPath('tinystories-adapter.zip');
  await (await downloading).saveAs(adapter);
  await page.reload();
  const restored = await openBrowserLora(page);
  await restored.getByLabel('Open browser adapter (ZIP)').setInputFiles(adapter);
  await restored.getByLabel('Story prompt').fill('The tiger took a look inside and saw a');
  await restored.getByRole('button', { name: 'Compare continuations' }).click();
  await expect(restored.locator('dl[aria-label="Model continuations"] dd')).toHaveCount(2, { timeout: 45_000 });
  await expect(restored.getByText('With adapter', { exact: true })).toBeVisible();
});
