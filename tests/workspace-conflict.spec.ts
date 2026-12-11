import { expect, test } from '@playwright/test';

test('keeps a committed edit when another tab saves a stale project', async ({ page, context }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().click();
  const dialog = page.getByRole('dialog', { name: 'New project' });
  await dialog.getByLabel('Project name').fill('Shared tab example');
  await dialog.getByRole('button', { name: 'Create project' }).click();
  await expect(page.getByText('Saved', { exact: true })).toBeVisible();

  const other = await context.newPage();
  await other.goto('./');
  for (const tab of [page, other]) {
    await tab.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  }
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('17');
  await epochs.press('Tab');
  await expect(page.getByText('Saved', { exact: true })).toBeVisible();

  const batch = other.getByRole('spinbutton', { name: 'Batch size', exact: true });
  await batch.fill('8');
  await batch.press('Tab');
  await expect(other.getByRole('alert')).toContainText('changed in another tab');
  await other.getByRole('button', { name: 'Reload saved project' }).click();
  await other.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true }).click();
  await expect(other.getByRole('spinbutton', { name: 'Epochs', exact: true })).toHaveValue('17');
  await expect(batch).toHaveValue('16');
  await batch.fill('8');
  await batch.press('Tab');
  await expect(other.getByText('Saved', { exact: true })).toBeVisible();
});
