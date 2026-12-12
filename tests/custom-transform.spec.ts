import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { unzipSync, strFromU8 } from 'fflate';

test('a custom table transform runs in training and restores in a project backup', async ({ page, browser }, info) => {
  await page.goto('.');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  await page.getByText('Advanced custom table transform', { exact: true }).click();
  const code = `export function transformFeatures(rows) {
  if (typeof Date !== 'undefined' || typeof Math.random !== 'undefined') throw new Error('Expected deterministic APIs');
  return rows.map(row => row.map(value => value * 2));
}`;
  await page.getByLabel('Table transform source').fill(code);
  await page.getByRole('button', { name: 'Save table transform' }).click();
  await expect(page.getByText('Custom table transform saved for new runs.')).toBeVisible();

  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByLabel('Epochs', { exact: true }).fill('1');
  await page.getByLabel('Epochs', { exact: true }).press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });

  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  await expect(page.getByText('This run requires a custom table transform.', { exact: false })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Download PyTorch' })).toBeDisabled();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)' }).click();
  const path = info.outputPath('transform.forja');
  await (await download).saveAs(path);
  const bundle = unzipSync(await readFile(path));
  const project = JSON.parse(strFromU8(bundle['project.json']));
  expect(project.runs[0].preprocess.customTransform).toBe(code);
  expect(strFromU8(bundle['README.md'])).toContain('requires custom JavaScript preprocessing');

  const clean = await browser.newContext();
  const restored = await clean.newPage();
  await restored.goto(page.url());
  await restored.locator('input[type=file][accept*=".forja"]').setInputFiles(path);
  const play = restored.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Play', exact: true });
  await expect(play).toBeVisible();
  await play.click();
  await restored.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(restored.getByRole('meter', { name: /confidence/ }).first()).toBeVisible({ timeout: 20_000 });
  await clean.close();
});

test('a checkpoint pins its installed table node and needs that release for prediction', async ({ page }) => {
  await page.goto('.');
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  const catalog = page.getByRole('dialog', { name: 'Forge extensions' });
  await catalog.getByRole('button', { name: 'Install Clip extreme table features', exact: true }).click();
  await expect(catalog.getByRole('region', { name: 'Confirm extension permissions' })).toContainText('transform the encoded feature vectors');
  await catalog.getByRole('button', { name: 'Allow and install' }).click();
  await expect(catalog.getByRole('button', { name: 'Installed Clip extreme table features' })).toBeDisabled();
  await catalog.getByRole('button', { name: 'Close dialog' }).click();

  await page.getByRole('button', { name: /Flower classifier/ }).click();
  await page.getByText('Advanced custom table transform', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Table transform extension' }).selectOption('forge.clip-features@1.0.0');
  await expect(page.getByText('New runs use forge.clip-features@1.0.0.')).toBeVisible();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  await page.getByRole('spinbutton', { name: 'Epochs', exact: true }).fill('1');
  await page.getByRole('spinbutton', { name: 'Epochs', exact: true }).press('Tab');
  await page.getByText('Advanced settings', { exact: true }).click();
  await page.getByRole('combobox', { name: 'Backend', exact: true }).selectOption('cpu');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });

  await modes.getByRole('button', { name: 'Play', exact: true }).click();
  const predict = page.getByRole('button', { name: 'Predict', exact: true });
  await predict.click();
  await expect(page.getByRole('meter').first()).toBeVisible();
  await page.getByRole('button', { name: 'Search commands' }).click();
  await page.getByRole('button', { name: 'Forge extensions', exact: true }).click();
  await catalog.getByRole('button', { name: 'Uninstall Clip extreme table features' }).click();
  await expect(catalog.getByRole('button', { name: 'Install Clip extreme table features', exact: true })).toBeEnabled();
  await catalog.getByRole('button', { name: 'Close dialog' }).click();
  await predict.click();
  await expect(page.getByRole('alert')).toContainText('This extension is no longer installed.');
});
