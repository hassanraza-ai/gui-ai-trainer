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

test('publishes training and validation data with consent while keeping held-out rows local', async ({ page, context }) => {
  const data = new Map<string, string>();
  const parent = 'a'.repeat(40);
  const published = 'b'.repeat(40);
  let writes = 0;
  const headers = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'authorization,content-type,accept',
  };
  await context.route('https://huggingface.co/**', async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    expect(request.headers().authorization).toBe('Bearer hf_forgeDatasetTest');
    expect(path).toContain('/api/datasets/example/flowers/');
    if (path.endsWith('/revision/main')) {
      await route.fulfill({ headers, json: { id: 'example/flowers', private: true, sha: parent, lastModified: new Date().toISOString() } });
    } else if (path.endsWith('/preupload/main')) {
      const { files } = request.postDataJSON() as { files: { path: string }[] };
      await route.fulfill({ headers, json: { files: files.map(file => ({ path: file.path, uploadMode: 'regular' })) } });
    } else if (path.endsWith('/commit/main')) {
      writes++;
      const lines = request.postData()!.trim().split('\n').map(line => JSON.parse(line));
      expect(lines[0].value.parentCommit).toBe(parent);
      for (const entry of lines) {
        if (entry.key === 'file') data.set(entry.value.path, Buffer.from(entry.value.content, 'base64').toString());
      }
      await route.fulfill({ headers, json: { commitOid: published, commitUrl: 'https://huggingface.co/datasets/example/flowers/commit/' + published } });
    } else await route.fulfill({ headers, status: 404 });
  });

  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('Dataset publishing');
  await create.getByLabel('Task').selectOption('tabular-classification');
  await create.getByRole('button', { name: 'Create project' }).click();
  const modes = page.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Data', exact: true }).click();
  const chosen = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose table file' }).click();
  await (await chosen).setFiles({ name: 'flowers.csv', mimeType: 'text/csv',
    buffer: Buffer.from('height,marker,class\n1,observed,iris\n2,validation,lily\n3,holdout-marker,iris\n') });
  const preview = page.getByRole('dialog', { name: 'Configure table import' });
  await preview.getByRole('button', { name: 'Import rows' }).click();
  for (const [row, split] of [['Row 2', 'train'], ['Row 3', 'val'], ['Row 4', 'test']]) {
    await page.getByRole('button', { name: 'Inspect ' + row, exact: true }).click();
    const editor = page.getByRole('dialog', { name: row });
    await editor.getByRole('combobox', { name: 'Split', exact: true }).selectOption(split);
    await editor.getByRole('button', { name: 'Close dialog' }).click();
  }
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  await page.getByRole('button', { name: 'Publish dataset to Hugging Face' }).click();
  const upload = page.getByRole('dialog', { name: 'Publish dataset to Hugging Face' });
  await upload.getByLabel('Dataset repository').fill('example/flowers');
  await upload.getByLabel('Dataset license').selectOption('cc0-1.0');
  await upload.getByLabel('Write access token').fill('hf_forgeDatasetTest');
  await expect(upload.getByRole('button', { name: 'Publish dataset' })).toBeDisabled();
  expect(writes).toBe(0);
  await upload.getByRole('checkbox').check();
  await upload.getByRole('button', { name: 'Publish dataset' }).click();
  await expect(upload.getByRole('link')).toHaveAttribute('href', 'https://huggingface.co/datasets/example/flowers/tree/' + published + '/data/forge');
  await expect(upload.getByLabel('Write access token')).toHaveValue('');
  expect(JSON.parse(data.get('data/forge/train.jsonl')!)).toEqual({ height: 1, marker: 'observed', class: 'iris' });
  expect(JSON.parse(data.get('data/forge/validation.jsonl')!)).toEqual({ height: 2, marker: 'validation', class: 'lily' });
  expect(data.get('forge/dataset-card.md')).toContain('cc0-1.0');
  expect([...data.values()].join('')).not.toContain('holdout-marker');
});
