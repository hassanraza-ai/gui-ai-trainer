import { expect, test } from '@playwright/test';
import { wavClip } from '../src/audio/clips';

test.use({
  launchOptions: {
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  },
});

test('audio model trains, predicts, exports, and restores its project backup', async ({ page }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Sound classifier/ }).click();
  await page.getByRole('button', { name: 'Inspect low-beep-1.wav' }).click();
  await expect(page.getByRole('img', { name: /Log-mel spectrogram/ })).toBeVisible();
  await page.getByRole('button', { name: 'Close dialog' }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('3');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  const file = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Upload audio' }).click();
  const pcm = Float32Array.from({ length: 16000 }, (_, index) => 0.5 * Math.sin(index * 0.15));
  await (await file).setFiles({ name: 'test-tone.wav', mimeType: 'audio/wav', buffer: Buffer.from(await wavClip(pcm).arrayBuffer()) });
  await expect(page.getByLabel('Recent audio predictions').getByText(/beep|Background/)).toHaveCount(2);
  await page.getByRole('button', { name: 'Open microphone' }).click();
  await page.getByRole('button', { name: 'Start listening' }).click();
  await expect(page.getByLabel('Recent audio predictions').getByText(/beep|Background/).nth(2)).toBeVisible({ timeout: 20_000 });
  await page.getByRole('button', { name: 'Close microphone' }).click();
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const onnx = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX', exact: true }).click();
  expect((await onnx).suggestedFilename()).toBe('sound-classifier.onnx');
  const backup = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const path = testInfo.outputPath('sound-classifier.forja');
  await (await backup).saveAs(path);
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  const upload = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Import project', exact: true }).click();
  await (await upload).setFiles(path);
  await expect(modes).toBeVisible();
  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});

test('keyword projects can record a labeled one-second clip', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByLabel('Project name').fill('Keywords');
  await page.getByLabel('Task').selectOption('keyword-spotting');
  await page.getByRole('button', { name: 'Create project', exact: true }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  await page.getByLabel('New label name').fill('Background');
  await page.getByRole('button', { name: 'Add label' }).click();
  await page.getByRole('combobox', { name: 'Label new clips' }).selectOption({ label: 'Background' });
  await page.getByRole('button', { name: 'Microphone', exact: true }).click();
  await page.getByRole('button', { name: 'Record one second' }).click();
  await expect(page.getByRole('main').getByText('1 imported · 0 duplicates skipped · 0 unreadable')).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole('meter', { name: 'Background' })).toHaveAttribute('aria-valuenow', '1');
});
