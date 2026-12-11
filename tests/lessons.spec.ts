import { expect, test } from '@playwright/test';

test('guided lessons explain an example and open its practice project', async ({ page }) => {
  await page.goto('.');
  await page.getByRole('button', { name: 'Guided lessons' }).click();
  const dialog = page.getByRole('dialog', { name: 'Guided lessons' });
  await expect(dialog.getByRole('button', { name: /min$/ })).toHaveCount(4);
  await dialog.getByRole('button', { name: /How a convolution sees/ }).click();
  await expect(dialog.getByRole('heading', { name: 'How a convolution sees' })).toBeFocused();
  await expect(dialog.getByRole('status')).toHaveText('Filter response 6');
  await dialog.getByLabel('Example kernel').selectOption('horizontal');
  await expect(dialog.getByRole('status')).toHaveText('Filter response 0');
  await dialog.getByRole('radio', { name: 'To respond to different patterns' }).check();
  await expect(dialog.getByText(/Each learned kernel can respond/)).toBeVisible();
  await dialog.getByRole('button', { name: 'Open Shape sorter' }).click();
  await expect(dialog).toBeHidden();
  await expect(page.getByRole('button', { name: 'Shape sorter' })).toBeVisible();
});
