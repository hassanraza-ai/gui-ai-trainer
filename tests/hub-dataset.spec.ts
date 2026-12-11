import { expect, test } from '@playwright/test';

test('imports a viewed Hugging Face dataset slice and uses its class names', async ({ page, context }) => {
  const headers = { 'access-control-allow-origin': '*' };
  await context.route('https://datasets-server.huggingface.co/**', async route => {
    const url = new URL(route.request().url());
    expect(url.searchParams.get('dataset')).toBe('owner/fixture');
    if (url.pathname === '/splits') {
      await route.fulfill({ headers, json: { splits: [{ dataset: 'owner/fixture', config: 'default', split: 'train' }] } });
    } else {
      expect(url.searchParams.get('config')).toBe('default');
      expect(url.searchParams.get('length')).toBe('100');
      await route.fulfill({ headers, json: {
        features: [
          { name: 'review', type: { _type: 'Value', dtype: 'string' } },
          { name: 'sentiment', type: { _type: 'ClassLabel', names: ['Negative', 'Positive'] } },
          { name: 'media', type: { _type: 'Image' } },
        ],
        rows: [{ row: { review: 'The light looked fine.', sentiment: 1, media: {} } },
          { row: { review: 'The battery was defective.', sentiment: 0, media: {} } }],
      } });
    }
  });
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().click();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('Viewer import');
  await create.getByLabel('Task').selectOption('text-classification');
  await create.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  await page.getByRole('button', { name: 'Hugging Face dataset' }).click();
  const dialog = page.getByRole('dialog', { name: 'Import Hugging Face dataset' });
  await dialog.getByLabel('Dataset repository').fill('owner/fixture');
  await dialog.getByRole('button', { name: 'Find splits' }).click();
  await dialog.getByRole('button', { name: 'Read source rows' }).click();
  const preview = dialog.getByRole('region', { name: 'Dataset import preview' });
  await expect(preview).toContainText('2 rows from default / train');
  await expect(preview.getByRole('combobox', { name: 'Label column' })).toHaveValue('sentiment');
  await preview.getByRole('button', { name: 'Import source rows' }).click();
  await expect(page.getByText('2 imported', { exact: false }).first()).toBeVisible();
  await expect(page.getByRole('meter', { name: 'Negative' })).toBeVisible();
  await expect(page.getByRole('meter', { name: 'Positive' })).toBeVisible();
});
