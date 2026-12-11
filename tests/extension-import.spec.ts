import { expect, test } from '@playwright/test';

test('a curated importer runs after permission and previews JSON rows before adding them', async ({ page }) => {
  await page.goto('.');
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  const catalog = page.getByRole('dialog', { name: 'Forge extensions' });
  await catalog.getByRole('button', { name: 'Install JSON rows importer', exact: true }).click();
  await expect(catalog.getByRole('region', { name: 'Confirm extension permissions' })).toContainText('read the file you choose');
  await catalog.getByRole('button', { name: 'Allow importer and install' }).click();
  await expect(catalog.getByRole('button', { name: 'Installed JSON rows importer' })).toBeDisabled();
  await catalog.getByRole('button', { name: 'Close dialog' }).click();

  await page.getByRole('button', { name: 'New project' }).click();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('JSON import check');
  await create.getByLabel('Task').selectOption('tabular-classification');
  await create.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  await page.getByRole('button', { name: 'Import with an extension' }).click();
  const picker = page.getByRole('dialog', { name: 'Import with an extension' });
  await expect(picker.getByLabel('Importer')).toHaveValue('forge.json-rows');
  await picker.locator('input[type=file]').setInputFiles({
    name: 'examples.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify([{ feature: 'a,b', label: 'round' }, { feature: 'c"d', label: 'square' }])),
  });
  const preview = page.getByRole('dialog', { name: 'Configure CSV import' });
  await expect(preview).toContainText('2 rows across 2 columns');
  await preview.getByRole('button', { name: 'Import rows' }).click();
  await expect(page.getByText('2 examples', { exact: false }).first()).toBeVisible();
});
