import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

test('keyboard-accessible workspace, local persistence and responsive layout', async ({ page }) => {
  await page.goto('./');
  await expect(page.getByRole('heading', { name: 'Start from a template' })).toBeVisible();
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  await page.keyboard.press('Control+k');
  const actions = page.getByRole('textbox', { name: 'Find an action' });
  await actions.fill('new project');
  await actions.press('Enter');
  const input = page.getByRole('textbox', { name: 'Project name' });
  await input.fill('Keyboard example');
  await page.getByRole('button', { name: 'Create project' }).click();
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await expect(page.getByRole('status').filter({ hasText: 'Saved' })).toBeVisible();
  await page.reload();
  await expect(page.getByRole('navigation', { name: 'Editor modes' })).toBeVisible();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test('CSV import applies in-browser preprocessing and rejects duplicate rows', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('textbox', { name: 'Project name' }).fill('Tabular upload');
  await page.getByRole('combobox', { name: 'Task', exact: true }).selectOption('tabular-classification');
  await page.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose CSV', exact: true }).click();
  await (await chooser).setFiles({ name: 'test.csv', mimeType: 'text/csv', buffer: Buffer.from('x,color,label\n1,red,A\n2,orange,A\n3,orange,A\n4,blue,B\n5,blue,B\n6,green,B\n1,red,A\n') });
  await page.getByRole('button', { name: 'Import rows', exact: true }).click();
  await expect(page.getByText(/6 rows imported · 1 duplicates/)).toBeVisible();
  await page.getByRole('button', { name: 'Model design' }).click();
  await expect(page.getByRole('heading', { name: 'Inspector' })).toBeVisible();
});
