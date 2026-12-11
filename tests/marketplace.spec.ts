import { expect, test } from '@playwright/test';
import { createProject } from '../src/domain';

test('browses the marketplace and installs a purchased template', async ({ page, context }) => {
  test.skip(process.env.FORGE_TEST_TEAMS !== '1', 'The marketplace is enabled in the hosted test build.');
  const item = { sku: 'creator.classifier@1.0.0', name: 'Classifier recipes', version: '1.0.0' };
  const recipe = { ...createProject('Compact classifier recipe', 'image-classification'), version: 1 };
  const extension = {
    id: 'creator.classifier', name: item.name, version: item.version, apiVersion: 1, author: 'Fixture author',
    description: 'One tiny classification model template.', templates: [recipe],
  };
  let signedIn = false;
  await context.route('**/api/team/marketplace/**', async route => {
    const resource = new URL(route.request().url()).pathname.split('/').at(-1);
    if (resource === 'catalog') {
      await route.fulfill({ json: [{ ...item, author: extension.author, description: extension.description, license: 'CC-BY-4.0', price: 999 }] });
    } else if (!signedIn) {
      await route.fulfill({ status: 401, json: { error: 'Sign in' } });
    } else if (resource === 'library') {
      await route.fulfill({ json: [item] });
    } else if (resource === 'manifest') {
      expect(route.request().postDataJSON()).toEqual({ sku: item.sku });
      await route.fulfill({ json: extension });
    } else {
      await route.fulfill({ status: 404 });
    }
  });
  await page.goto('./?marketplace=1');
  const modal = page.getByRole('dialog', { name: 'Template marketplace' });
  await expect(modal).toContainText('Fixture author');
  await expect(modal.getByRole('button', { name: /Buy Classifier recipes/ })).toBeDisabled();
  await expect(modal.getByRole('link', { name: 'Sign in to buy templates' })).toBeVisible();
  signedIn = true;
  await modal.getByRole('button', { name: 'Refresh purchases' }).click();
  await modal.getByRole('button', { name: 'Install Classifier recipes' }).click();
  await expect(modal.getByRole('status')).toContainText('Classifier recipes installed');
  await modal.getByRole('button', { name: 'Close dialog' }).click();
  await page.getByRole('button', { name: 'Browse extensions' }).click();
  await page.getByRole('button', { name: 'Compact classifier recipe' }).click();
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
});
