import { expect, test, type Page } from '@playwright/test';

export async function openTemplate(page: Page, name: string) {
  await page.goto('./');
  await page.getByRole('button', { name: new RegExp(name) }).click();
  await expect(page.getByRole('heading', { name: 'Data', exact: true })).toBeVisible({ timeout: 30_000 });
}

export async function configureTraining(page: Page, epochs: number) {
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  const field = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await field.fill(String(epochs));
  await field.press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
}

test('an image template trains and saves checkpoints in Chromium', async ({ page }) => {
  await openTemplate(page, 'Shape sorter');
  await configureTraining(page, 2);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText('2/2', { exact: true })).toBeVisible();
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible();
});

test('a tabular run restores model and optimizer after reload', async ({ page }) => {
  await openTemplate(page, 'Flower classifier');
  await configureTraining(page, 20);
  await page.getByRole('spinbutton', { name: 'Batch size', exact: true }).fill('2');
  await page.getByRole('spinbutton', { name: 'Batch size', exact: true }).press('Tab');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Resume', exact: true })).toBeVisible();
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByRole('button', { name: /Resume from epoch/ }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('button', { name: 'Evaluate checkpoint' })).toBeVisible();
});

test('model can be evaluated and played, exported as ONNX, and restored from a backup', async ({ page, context }, testInfo) => {
  await openTemplate(page, 'Shape sorter');
  await configureTraining(page, 1);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Confusion matrix' })).toBeVisible();
  await page.getByRole('button', { name: 'Evaluate test split' }).click();
  await expect(page.getByText(/Held-out test split/)).toBeVisible();
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
  await page.getByRole('button', { name: 'Save as test' }).click();
  await page.getByRole('button', { name: 'Save test case', exact: true }).click();
  await page.getByRole('button', { name: 'Run all' }).click();
  await expect(page.getByText('Pass', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Export model' }).click();
  const exported = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download ONNX', exact: true }).click();
  const onnx = await exported;
  expect(onnx.suggestedFilename()).toBe('shape-sorter.onnx');
  await expect(page.getByText('Exported ONNX.')).toBeAttached();
  const save = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const backup = await save;
  const path = testInfo.outputPath(backup.suggestedFilename());
  await backup.saveAs(path);
  const staticDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download static playground' }).click();
  expect((await staticDownload).suggestedFilename()).toBe('shape-sorter-playground.zip');
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  const upload = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Import project', exact: true }).click();
  await (await upload).setFiles(path);
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Run all' }).click();
  await expect(page.getByText('Pass', { exact: true })).toBeVisible();
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
  await context.setOffline(true);
  await page.reload();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});

test('multi-label images expose class thresholds and tabular regression predicts a scalar', async ({ page }) => {
  await openTemplate(page, 'Badge tagger');
  await configureTraining(page, 1);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByText('Exact-match accuracy', { exact: true })).toBeVisible();
  await page.getByRole('slider', { name: /Label threshold/ }).fill('0.75');
  await expect(page.getByText('0.75', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Forge workspace' }).click();

  await openTemplate(page, 'Energy estimator');
  await configureTraining(page, 4);
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Evaluate checkpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Prediction errors' })).toBeVisible();
  await page.getByRole('button', { name: 'Open Play', exact: true }).click();
  await page.getByRole('button', { name: 'Try an example' }).click();
  await expect(page.getByLabel('Predicted value')).toHaveText(/^-?\d+\.\d{3}$/);
});
