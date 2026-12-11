import { expect, test } from '@playwright/test';

test('opens a draft GitHub experiment and restores its saved settings', async ({ page, context }) => {
  const sha = (character: string) => character.repeat(40);
  const headers = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'authorization,content-type,x-github-api-version,accept',
  };
  let content = '';
  let branch = '';
  let draft = false;
  await context.route('https://api.github.com/repos/forge-test/experiments**', async route => {
    const request = route.request();
    const suffix = new URL(request.url()).pathname.slice('/repos/forge-test/experiments'.length);
    if (request.method() === 'OPTIONS') { await route.fulfill({ status: 204, headers }); return; }
    const body = request.postData() ? request.postDataJSON() : undefined;
    if (request.method() === 'POST') expect(request.headers().authorization).toBe('Bearer github_pat_example');
    let result;
    if (!suffix) result = { default_branch: 'main' };
    else if (suffix === '/git/ref/heads/main') result = { object: { sha: sha('a') } };
    else if (suffix === '/git/commits/' + sha('a')) result = { tree: { sha: sha('b') } };
    else if (suffix === '/git/trees') {
      expect(body.base_tree).toBe(sha('b'));
      expect(body.tree[0].path).toBe('forge/project.json');
      content = body.tree[0].content;
      result = { sha: sha('c') };
    } else if (suffix === '/git/commits') {
      expect(body.tree).toBe(sha('c'));
      expect(body.parents).toEqual([sha('a')]);
      result = { sha: sha('d') };
    } else if (suffix === '/git/refs') {
      expect(body.sha).toBe(sha('d'));
      branch = body.ref;
      result = { ref: branch };
    } else if (suffix === '/pulls') {
      expect(body.head).toBe('forge/trial');
      expect(body.base).toBe('main');
      draft = body.draft;
      result = { number: 17 };
    } else if (suffix === '/contents/forge/project.json') {
      expect(new URL(request.url()).searchParams.get('ref')).toBe('forge/trial');
      result = { encoding: 'base64', content: Buffer.from(content).toString('base64'), size: Buffer.byteLength(content) };
    } else { await route.fulfill({ headers, status: 404 }); return; }
    await route.fulfill({ headers, json: result });
  });

  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = page.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await page.getByRole('button', { name: 'Train model' }).click();
  await expect(page.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  await page.getByRole('button', { name: 'Publish a GitHub experiment' }).click();
  const publish = page.getByRole('dialog', { name: 'Publish a GitHub experiment' });
  await publish.getByLabel('Repository', { exact: true }).fill('forge-test/experiments');
  await publish.getByLabel('New experiment branch').fill('forge/trial');
  await publish.getByLabel('GitHub write token').fill('github_pat_example');
  await publish.getByRole('button', { name: 'Publish experiment' }).click();
  await expect(publish.getByRole('link', { name: 'Open draft pull request' })).toHaveAttribute('href', 'https://github.com/forge-test/experiments/pull/17');
  expect(branch).toBe('refs/heads/forge/trial');
  expect(draft).toBe(true);
  const saved = JSON.parse(content);
  expect(saved.samples).toBeUndefined();
  expect(saved.runs[0].metrics).toHaveLength(1);
  expect(saved.runs[0].predictions).toBeUndefined();
  await publish.getByRole('button', { name: 'Close dialog' }).click();
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  await page.getByRole('button', { name: 'Import a GitHub experiment' }).click();
  const pull = page.getByRole('dialog', { name: 'Import a GitHub experiment' });
  await pull.getByLabel('Repository', { exact: true }).fill('forge-test/experiments');
  await pull.getByLabel('Branch (optional)').fill('forge/trial');
  await pull.getByRole('button', { name: 'Import experiment' }).click();
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByRole('spinbutton', { name: 'Epochs', exact: true })).toHaveValue('1');
  await expect(page.getByText('No training metrics yet')).toBeVisible();
});
