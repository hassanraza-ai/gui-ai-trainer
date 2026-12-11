import { expect, test } from '@playwright/test';

test('installs curated and local template manifests and creates projects independently', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  const dialog = page.getByRole('dialog', { name: 'Forge extensions' });
  await dialog.getByRole('button', { name: 'Install Classroom training' }).click();
  await expect(dialog.getByRole('button', { name: 'Small image classifier' })).toBeVisible();
  await page.reload();
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  await expect(dialog.getByRole('button', { name: 'Classroom CSV classifier' })).toBeVisible();

  const invalid = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import extension manifest' }).click();
  await (await invalid).setFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from('{"apiVersion":2}') });
  await expect(dialog.getByRole('alert')).toContainText('Invalid extension manifest');

  const local = page.waitForEvent('filechooser');
  await dialog.getByRole('button', { name: 'Import extension manifest' }).click();
  const bundle = { apiVersion: 1, id: 'test.regression', version: '1.0.0', name: 'Test bundle', description: 'Compact regression.', author: 'Forge fixtures',
    templates: [{ version: 1, name: 'Fixture regression', task: 'tabular-regression', labels: [],
      model: { name: 'Fixture MLP', imageSize: 32, layers: [{ id: 'hidden', type: 'dense', units: 7, activation: 'relu' }] },
      config: { epochs: 4 },
    }],
  };
  await (await local).setFiles({ name: 'extensions.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(bundle)) });
  await dialog.getByRole('button', { name: 'Fixture regression' }).click();
  await expect(page.getByRole('heading', { name: 'Fixture MLP' })).toBeVisible();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByRole('spinbutton', { name: 'Epochs', exact: true })).toHaveValue('4');

  await page.getByRole('button', { name: 'Forge workspace' }).click();
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  await dialog.getByRole('button', { name: 'Uninstall Test bundle' }).click();
  await expect(dialog.getByRole('button', { name: 'Fixture regression' })).toHaveCount(0);
  await dialog.getByRole('button', { name: 'Close dialog' }).click();
  await expect(page.getByRole('button', { name: /Fixture regression/ })).toBeVisible();
});
