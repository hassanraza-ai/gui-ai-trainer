import { expect, test } from '@playwright/test';
import { strFromU8, unzipSync } from 'fflate';

test('publishes a checkpoint without project data and restores it from the Hub', async ({ page, context }) => {
  const received = new Map<string, Buffer>();
  const wrote: string[] = [];
  const headers = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'authorization,content-type,range,accept',
    'access-control-expose-headers': 'content-range,etag',
  };
  await context.route('https://huggingface.co/**', async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === 'OPTIONS') {
      await route.fulfill({ status: 204, headers });
    } else if (path.endsWith('/preupload/main')) {
      wrote.push(path);
      const data = request.postDataJSON() as { files: { path: string }[] };
      await route.fulfill({ headers, json: { files: data.files.map(item => ({ path: item.path, uploadMode: 'regular' })) } });
    } else if (path.endsWith('/commit/main')) {
      wrote.push(path);
      expect(request.headers().authorization).toBe('Bearer hf_forgeTestToken');
      for (const record of request.postData()!.split('\n').map(line => JSON.parse(line))) {
        if (record.key === 'file') received.set(record.value.path, Buffer.from(record.value.content, 'base64'));
      }
      await route.fulfill({ headers, json: { commitOid: 'a'.repeat(40), commitUrl: 'https://huggingface.co/forge-test/flowers/commit/mock' } });
    } else if (path === '/forge-test/flowers/resolve/main/forge/checkpoint.forja' && received.has('forge/checkpoint.forja')) {
      const packageBytes = received.get('forge/checkpoint.forja')!;
      const range = request.headers().range?.match(/^bytes=(\d+)-(\d*)$/);
      const start = Number(range?.[1] ?? 0);
      const end = Number(range?.[2] || packageBytes.byteLength - 1);
      await route.fulfill({ headers: { ...headers, 'content-range': `bytes ${start}-${end}/${packageBytes.length}`, etag: '"model-version"' },
        status: range ? 206 : 200, body: packageBytes.subarray(start, end + 1), contentType: 'application/octet-stream' });
    } else await route.fulfill({ status: 404, headers });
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
  await page.getByRole('button', { name: 'Publish to Hugging Face' }).click();
  const push = page.getByRole('dialog', { name: 'Publish to Hugging Face' });
  await push.getByRole('textbox', { name: 'Model repository' }).fill('forge-test/flowers');
  const token = push.getByLabel('Write access token');
  await token.fill('hf_forgeTestToken');
  await expect(push.getByRole('button', { name: 'Publish model' })).toBeDisabled();
  expect(wrote).toHaveLength(0);
  await expect(push.getByText('A license is unknown.', { exact: false })).toBeVisible();
  await push.getByLabel('Model license').selectOption('apache-2.0');
  await push.getByLabel('Training data license').selectOption('cc-by-nc-4.0');
  await expect(push.getByText(/includes a noncommercial restriction/)).toBeVisible();
  await push.getByRole('checkbox').check();
  await push.getByRole('button', { name: 'Publish model' }).click();
  await expect(push.getByRole('link', { name: 'Open published files on Hugging Face' })).toBeVisible();
  await expect(token).toHaveValue('');
  expect([...received.keys()].sort()).toEqual(['forge/checkpoint.forja', 'forge/model-card.md', 'forge/model.onnx']);
  expect(strFromU8(received.get('forge/model-card.md')!)).toContain('Model license reported by the publisher: Apache 2.0');
  expect(strFromU8(received.get('forge/model-card.md')!)).toContain('Training data license reported by the publisher: CC BY-NC 4.0');
  const archived = unzipSync(received.get('forge/checkpoint.forja')!);
  const project = JSON.parse(strFromU8(archived['project.json']));
  expect(project.samples).toEqual([]);
  expect(project.tests).toEqual([]);
  expect(project.runs[0].predictions).toBeUndefined();
  expect(Object.keys(archived).some(name => name.startsWith('assets/'))).toBe(false);

  await push.getByRole('button', { name: 'Close dialog' }).click();
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  await page.getByRole('button', { name: 'Import from Hugging Face' }).click();
  const pull = page.getByRole('dialog', { name: 'Import from Hugging Face' });
  await pull.getByRole('textbox', { name: 'Model repository' }).fill('forge-test/flowers');
  await pull.getByRole('button', { name: 'Import model' }).click();
  await expect(page.getByRole('heading', { name: 'Play', exact: true })).toBeVisible();
  await page.getByRole('spinbutton', { name: 'petal_length' }).fill('3');
  await page.getByRole('button', { name: 'Predict', exact: true }).click();
  await expect(page.getByRole('meter', { name: /confidence/ })).toHaveCount(3);
});
