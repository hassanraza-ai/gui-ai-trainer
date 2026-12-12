import { devices, expect, test } from '@playwright/test';

test.use({
  hasTouch: true, isMobile: true, viewport: { width: 360, height: 740 }, permissions: ['camera'],
  userAgent: devices['iPhone 13'].userAgent,
  launchOptions: {
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  },
});

test('authors a camera example and navigates a filtered batch on a narrow touchscreen', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().tap();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('Mobile field photos');
  await create.getByRole('button', { name: 'Create project' }).tap();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  const data = modes.getByRole('button', { name: 'Data', exact: true });
  await data.tap();
  expect((await data.boundingBox())?.height).toBeGreaterThanOrEqual(44);
  await page.getByRole('textbox', { name: 'New label name' }).fill('Field');
  await page.getByRole('button', { name: 'Add label' }).tap();
  await page.getByRole('button', { name: 'Camera', exact: true }).tap();
  const camera = page.getByRole('dialog', { name: 'Capture examples' });
  await camera.getByRole('button', { name: 'Capture frame' }).tap();
  const inspected = page.getByRole('dialog', { name: /^camera-/ });
  await expect(inspected).toBeVisible();
  await inspected.getByRole('radio', { name: 'Field' }).check();
  await inspected.getByRole('button', { name: 'Close dialog' }).tap();
  await expect(page.getByText('1 example', { exact: true })).toBeVisible();

  const fixtures = await page.evaluate(() => ['blue', 'green'].map(color => {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const context = canvas.getContext('2d')!;
    context.fillStyle = color;
    context.fillRect(0, 0, 64, 64);
    return canvas.toDataURL().split(',')[1];
  }));
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files', exact: true }).tap();
  await (await chooser).setFiles(fixtures.map((value, index) => ({ name: `batch-${index}.png`, mimeType: 'image/png', buffer: Buffer.from(value, 'base64') })));
  await page.getByLabel('Filter examples').selectOption('unlabeled');
  await page.getByRole('button', { name: 'Inspect batch-0.png' }).tap();
  const first = page.getByRole('dialog', { name: 'batch-0.png' });
  await first.getByRole('radio', { name: 'Field' }).check();
  await expect(first.getByRole('button', { name: 'Previous example' })).toBeDisabled();
  await first.getByRole('button', { name: 'Next example' }).tap();
  const second = page.getByRole('dialog', { name: 'batch-1.png' });
  await expect(second).toBeVisible();
  await second.getByRole('radio', { name: 'Field' }).check();
  await second.getByRole('button', { name: 'Close dialog' }).tap();
  await expect(page.getByText('No examples match your filters.')).toBeVisible();
  await page.evaluate(() => window.scrollTo({ top: document.documentElement.scrollHeight }));
  await expect.poll(async () => (await modes.boundingBox())?.y).toBe(0);
  await modes.getByRole('button', { name: 'Design', exact: true }).tap();
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test('keeps local training within the mobile budget and leaves Compute Bridge available', async ({ page }) => {
  await page.goto('./');
  const train = page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true });
  const start = page.getByRole('button', { name: 'Train model', exact: true });
  await page.getByRole('button', { name: /Shape sorter/ }).tap();
  await train.tap();
  await expect(start).toBeDisabled();
  await expect(page.getByRole('status').filter({ hasText: 'train a small tabular MLP locally' })).toBeVisible();
  await train.blur();
  await page.keyboard.press('r');
  await expect(page.getByRole('alert')).toContainText('train a small tabular MLP locally');
  await page.getByRole('button', { name: 'Dismiss error' }).tap();
  await expect(page.getByRole('button', { name: 'Compute Bridge', exact: true })).toBeEnabled();

  await page.getByRole('button', { name: 'Forge workspace' }).tap();
  await page.getByRole('button', { name: /Energy estimator/ }).tap();
  await train.tap();
  const batch = page.getByRole('spinbutton', { name: 'Batch size', exact: true });
  await batch.fill('32');
  await batch.press('Tab');
  await expect(start).toBeDisabled();
  await expect(page.getByText('Set Batch size to 16 or less for mobile training.', { exact: true })).toBeVisible();
  await batch.fill('16');
  await batch.press('Tab');
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).tap();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  await start.tap();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
});

test('captures a camera burst and opens the first imported frame for labeling', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().tap();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('Mobile burst photos');
  await create.getByRole('button', { name: 'Create project' }).tap();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).tap();
  await page.getByRole('button', { name: 'Camera', exact: true }).tap();
  const camera = page.getByRole('dialog', { name: 'Capture examples' });
  await camera.getByRole('button', { name: 'Capture 5 frames' }).tap();
  await expect(camera.getByRole('status')).toContainText('of 5 frames');
  const inspected = page.getByRole('dialog', { name: /^camera-\d+-1\.png$/ });
  await expect(inspected).toBeVisible();
  await inspected.getByRole('button', { name: 'Next example' }).tap();
  await expect(page.getByRole('dialog', { name: /^camera-\d+-[2-5]\.png$/ })).toBeVisible();
});
