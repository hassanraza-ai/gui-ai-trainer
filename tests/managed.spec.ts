import { expect, test } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

test('starts and reconnects to a consented managed training job', async ({ page, context }) => {
  const headers = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': '*',
  };
  let repo = '';
  let submitted = false;
  const token = 'hf_forgeTestToken';
  await context.route('https://huggingface.co/**', async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === 'OPTIONS') { await route.fulfill({ status: 204, headers }); return; }
    let result: unknown;
    if (path === '/api/jobs/hardware') {
      result = [{ name: 'cpu-basic', prettyName: 'CPU Basic', accelerator: null, unitCostUSD: 0.1, unitLabel: 'hour' }];
    } else if (path === '/api/whoami-v2') {
      result = { name: 'forge-test', type: 'user', auth: { type: 'accessToken' } };
    } else if (path === '/api/repos/create') {
      const body = request.postDataJSON();
      expect(body).toMatchObject({ type: 'dataset', visibility: 'private', organization: 'forge-test' });
      repo = 'forge-test/' + body.name;
      result = { url: 'https://huggingface.co/datasets/' + repo, repoId: 'private-id' };
    } else if (repo && path === '/api/datasets/' + repo + '/revision/HEAD') {
      result = { id: repo, private: true };
    } else if (path.endsWith('/preupload/main')) {
      result = { files: request.postDataJSON().files.map((file: { path: string }) => ({ path: file.path, uploadMode: 'regular' })) };
    } else if (path.endsWith('/commit/main')) {
      const files = new Map(request.postData()!.split('\n').map(line => JSON.parse(line))
        .filter(record => record.key === 'file').map(record => [record.value.path, Buffer.from(record.value.content, 'base64')]));
      const packed = unzipSync(files.get('project.forge-job') as Buffer);
      const manifest = JSON.parse(strFromU8(packed['job.json']));
      expect(manifest.samples.every((item: { split: string }) => item.split !== 'test')).toBe(true);
      expect(String(files.get('forge_managed.py'))).not.toContain(token);
      result = { commitOid: 'a'.repeat(40), commitUrl: 'https://huggingface.co/datasets/' + repo + '/commit/mock' };
    } else if (path === '/api/jobs/forge-test') {
      expect(request.postDataJSON()).toMatchObject({
        flavor: 'cpu-basic', timeoutSeconds: 1800, attempts: 1,
        volumes: [{ type: 'dataset', source: repo, revision: 'a'.repeat(40), readOnly: true }],
        secrets: { HF_TOKEN: token },
      });
      expect(request.postDataJSON().command.join(' ')).not.toContain(token);
      submitted = true;
      result = { id: 'mock-job', status: { stage: 'QUEUED' } };
    } else if (path === '/api/jobs/forge-test/mock-job/logs') {
      await route.fulfill({ headers, contentType: 'text/event-stream', body: 'data: {"data":"Epoch 1 complete","timestamp":0}\n\n' });
      return;
    } else if (path === '/api/jobs/forge-test/mock-job') {
      result = { id: 'mock-job', status: { stage: 'RUNNING' } };
    } else {
      await route.fulfill({ status: 404, headers });
      return;
    }
    await route.fulfill({ headers, json: result });
  });

  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const train = page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Train', exact: true });
  await train.click();
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  const dialog = page.getByRole('dialog', { name: 'Compute Bridge' });
  await dialog.getByRole('combobox', { name: 'Notebook runtime' }).selectOption('managed');
  const secret = dialog.getByLabel('Hugging Face token');
  await secret.fill(token);
  const start = dialog.getByRole('button', { name: 'Start managed job' });
  await expect(start).toBeDisabled();
  await dialog.getByRole('checkbox', { name: /start a billable job/ }).check();
  await start.click();
  await expect(dialog.getByRole('link', { name: 'View job and logs' })).toHaveAttribute('href', 'https://huggingface.co/jobs/forge-test/mock-job');
  expect(submitted).toBe(true);
  await page.reload();
  await train.click();
  await page.getByRole('button', { name: 'Compute Bridge' }).click();
  await dialog.getByRole('combobox', { name: 'Notebook runtime' }).selectOption('managed');
  await expect(dialog.getByRole('link', { name: 'View job and logs' })).toBeVisible();
  await expect(secret).toHaveValue('');
  await secret.fill(token);
  await dialog.getByRole('button', { name: 'Refresh status' }).click();
  await expect(dialog.getByText('RUNNING', { exact: true })).toBeVisible();
  await dialog.getByRole('button', { name: 'Stream logs' }).click();
  await expect(dialog.getByLabel('Managed training logs')).toContainText('Epoch 1 complete');
});
