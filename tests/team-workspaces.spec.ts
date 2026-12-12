import { DatabaseSync } from 'node:sqlite';
import { expect, test, type Page } from '@playwright/test';
import { createTeamService } from '../services/team/service';

async function teamFixture(page: Page, initialSubject = '') {
  const database = new DatabaseSync(':memory:');
  const proxyKey = 'test-proxy-secret-not-used-for-deployment';
  const origin = 'http://127.0.0.1:4173';
  const service = createTeamService({ database, origin, proxyKey, recipeLimit: 1 });
  let subject = initialSubject;
  await page.route('**/api/team/**', async route => {
    const incoming = route.request();
    const headers = new Headers(incoming.headers());
    headers.set('X-Forge-Proxy-Key', proxyKey);
    headers.set('X-Forge-Subject', subject);
    if (incoming.method() !== 'GET') headers.set('Origin', origin);
    const result = await service(new Request(incoming.url(), {
      method: incoming.method(), headers, body: incoming.postData() ?? undefined,
    }));
    await route.fulfill({ status: result.status, headers: Object.fromEntries(result.headers), body: Buffer.from(await result.arrayBuffer()) });
  });

  return { database, signIn: (name: string) => { subject = name; } };
}

test('shares a recipe with a team and restores a local copy', async ({ page }) => {
  test.skip(process.env.FORGE_TEST_TEAMS !== '1', 'The hosted team editor is enabled in its own build.');
  const { database, signIn } = await teamFixture(page);
  try {
    await page.goto('./?team=1');
    const modal = page.getByRole('dialog', { name: 'Team workspaces' });
    await expect(modal.getByRole('link', { name: 'Sign in with SSO' })).toHaveAttribute('href', '/oauth2/start?rd=%2F%3Fteam%3D1');
    signIn('owner');
    await modal.getByRole('button', { name: 'Close dialog' }).click();
    await page.getByRole('button', { name: 'Team workspaces' }).click();
    await modal.getByLabel('Workspace name').fill('Education Lab');
    await modal.getByRole('button', { name: 'Create workspace' }).click();
    await expect(modal.getByRole('combobox', { name: 'Workspace' })).toContainText('Education Lab');
    await modal.getByRole('button', { name: 'Close dialog' }).click();
    await page.getByRole('button', { name: /Flower classifier/ }).click();
    await expect(page.getByRole('navigation', { name: 'Editor modes' })).toBeVisible();
    await page.getByRole('button', { name: 'Search commands' }).click();
    await page.getByRole('dialog', { name: 'Search commands' }).getByRole('button', { name: 'Team workspaces' }).click();
    await modal.getByRole('button', { name: 'Share current project recipe' }).click();
    const recipes = modal.getByRole('region', { name: 'Shared recipes' });
    await expect(recipes).toContainText('Flower classifier');
    await expect(modal.getByRole('button', { name: 'Share current project recipe' })).toBeDisabled();
    await modal.getByRole('button', { name: 'Shared settings' }).click();
    const settings = modal.getByRole('region', { name: 'Shared recipe settings' });
    await settings.getByRole('spinbutton', { name: 'Epochs', exact: true }).fill('18');
    await settings.getByRole('button', { name: 'Save shared setting' }).click();
    await expect(settings.getByRole('button', { name: 'Save shared setting' })).toBeDisabled();
    await settings.getByText('Model architecture', { exact: true }).click();
    const model = settings.getByRole('group', { name: 'Shared model architecture' });
    await model.getByLabel('Model name').fill('Team flower model');
    await model.getByRole('button', { name: 'Dense', exact: true }).first().click();
    await model.getByRole('spinbutton', { name: 'Units' }).fill('64');
    await model.getByRole('spinbutton', { name: 'Units' }).press('Tab');
    await model.getByRole('button', { name: 'Save shared model' }).click();
    await expect(model.getByRole('button', { name: 'Save shared model' })).toBeDisabled();
    await settings.getByText('Shared dataset review', { exact: true }).click();
    const review = settings.getByRole('region', { name: 'Shared dataset review' });
    await review.getByRole('button', { name: 'Publish labels and splits' }).click();
    await expect(review.getByText(/examples added to review/)).toBeVisible();
    await review.getByRole('searchbox', { name: 'Search review' }).fill('Row 2');
    const split = review.getByRole('combobox', { name: 'Split for Row 2', exact: true });
    const nextSplit = await split.inputValue() === 'val' ? 'train' : 'val';
    await split.selectOption(nextSplit);
    await expect(split).toBeEnabled();
    await expect(split).toHaveValue(nextSplit);
    await review.getByRole('button', { name: 'Apply to local project' }).click();
    await expect(review.getByText('Applied the review to matching local examples.')).toBeVisible();
    await modal.getByRole('button', { name: 'Create one-time invite' }).click();
    const code = await modal.getByLabel('Invite code expires in 24 hours').inputValue();
    expect(code).toMatch(/^[a-f0-9]{48}$/);
    await modal.getByRole('button', { name: 'Close dialog' }).click();

    await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
    await page.getByRole('button', { name: 'Inspect Row 2', exact: true }).click();
    const example = page.getByRole('dialog', { name: 'Row 2', exact: true });
    await expect(example.getByRole('combobox', { name: 'Split', exact: true })).toHaveValue(nextSplit);
    await example.getByRole('button', { name: 'Close dialog' }).click();

    signIn('viewer');
    await page.getByRole('button', { name: 'Forge workspace' }).click();
    await page.getByRole('button', { name: 'Team workspaces' }).click();
    await modal.getByLabel('Invite code', { exact: true }).fill(code);
    await modal.getByRole('button', { name: 'Join workspace' }).click();
    await expect(modal.getByRole('combobox', { name: 'Workspace' })).toContainText('Education Lab · viewer');
    await expect(modal.getByRole('button', { name: 'Create one-time invite' })).toHaveCount(0);
    await modal.getByRole('button', { name: 'Shared settings' }).click();
    await expect(settings.getByRole('spinbutton', { name: 'Epochs', exact: true })).toHaveValue('18');
    await expect(settings.getByRole('status')).toHaveText('1 collaborator active');
    await expect(settings.getByRole('button', { name: 'Save shared setting' })).toHaveCount(0);
    await settings.getByText('Model architecture', { exact: true }).click();
    await expect(model.getByLabel('Model name')).toHaveValue('Team flower model');
    await expect(model.getByRole('button', { name: 'Save shared model' })).toHaveCount(0);
    await model.getByRole('button', { name: 'Dense', exact: true }).first().click();
    await expect(model.getByRole('spinbutton', { name: 'Units' })).toHaveValue('64');
    await expect(model.getByRole('spinbutton', { name: 'Units' })).toBeDisabled();
    await settings.getByText('Shared dataset review', { exact: true }).click();
    await review.getByRole('searchbox', { name: 'Search review' }).fill('Row 2');
    await expect(review.getByRole('row', { name: /^Row 2 / })).toContainText(nextSplit === 'val' ? 'Validation' : 'Train');
    await expect(review.getByRole('button', { name: 'Publish labels and splits' })).toHaveCount(0);
    await modal.getByRole('button', { name: 'Open copy' }).click();
    await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Team flower model' })).toBeVisible();
    await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'This dataset is empty' })).toBeVisible();
  } finally { database.close(); }
});

test('draws shared boxes on a local image and applies them to the dataset', async ({ page }) => {
  test.skip(process.env.FORGE_TEST_TEAMS !== '1', 'The hosted team editor is enabled in its own build.');
  const { database } = await teamFixture(page, 'owner');
  try {
    await page.goto('./');
    await page.getByRole('button', { name: 'Team workspaces', exact: true }).click();
    const team = page.getByRole('dialog', { name: 'Team workspaces' });
    await team.getByLabel('Workspace name').fill('Vision Lab');
    await team.getByRole('button', { name: 'Create workspace' }).click();
    await expect(team.getByRole('combobox', { name: 'Workspace' })).toContainText('Vision Lab');
    await team.getByRole('button', { name: 'Close dialog' }).click();
    await page.getByRole('button', { name: 'New project', exact: true }).click();
    const create = page.getByRole('dialog', { name: 'New project' });
    await create.getByLabel('Project name').fill('Shared detection');
    await create.getByLabel('Task').selectOption('object-detection');
    await create.getByRole('button', { name: 'Create project' }).click();
    await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
    await page.getByRole('textbox', { name: 'New label name' }).fill('Valve');
    await page.getByRole('button', { name: 'Add label' }).click();
    const image = await page.evaluate(() => {
      const canvas = document.createElement('canvas');
      canvas.width = 160;
      canvas.height = 120;
      canvas.getContext('2d')!.fillRect(30, 25, 60, 45);
      return canvas.toDataURL('image/png').split(',')[1];
    });
    const choose = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Choose files' }).click();
    await (await choose).setFiles({ name: 'scene.png', mimeType: 'image/png', buffer: Buffer.from(image, 'base64') });
    await expect(page.getByRole('button', { name: 'Inspect scene.png' })).toBeVisible();
    await page.getByRole('button', { name: 'Search commands' }).click();
    await page.getByRole('dialog', { name: 'Search commands' }).getByRole('button', { name: 'Team workspaces' }).click();
    await team.getByRole('button', { name: 'Share current project recipe' }).click();
    await team.getByRole('button', { name: 'Shared settings' }).click();
    await team.getByText('Shared dataset review', { exact: true }).click();
    const review = team.getByRole('region', { name: 'Shared dataset review' });
    await review.getByRole('button', { name: 'Publish annotations and splits' }).click();
    await review.getByRole('button', { name: 'Edit annotations for scene.png' }).click();
    const dialog = page.getByRole('dialog', { name: 'Shared annotations · scene.png' });
    const frame = dialog.getByRole('group', { name: 'Box drawing area' });
    await expect(frame.getByRole('img')).toBeVisible();
    const rect = (await frame.boundingBox())!;
    await page.mouse.move(rect.x + rect.width * 0.1, rect.y + rect.height * 0.2);
    await page.mouse.down();
    await page.mouse.move(rect.x + rect.width * 0.6, rect.y + rect.height * 0.7, { steps: 4 });
    await page.mouse.up();
    await dialog.getByRole('button', { name: 'Save shared annotations' }).click();
    await expect(dialog).toBeHidden();
    await expect(review.getByRole('row', { name: /^scene.png/ })).toContainText('1 boxes');
    await review.getByRole('button', { name: 'Apply to local project' }).click();
    await team.getByRole('button', { name: 'Close dialog' }).click();
    await page.getByRole('button', { name: 'Inspect scene.png' }).click();
    await expect(page.getByRole('button', { name: 'Select box 1, Valve' })).toBeVisible();
  } finally { database.close(); }
});
