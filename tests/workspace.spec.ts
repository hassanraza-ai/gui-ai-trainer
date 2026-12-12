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

test('exports all projects and preferences from workspace settings', async ({ page }) => {
  const [{ unzipSync, strFromU8 }, { readFile }] = await Promise.all([import('fflate'), import('node:fs/promises')]);
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).first().click();
  const create = page.getByRole('dialog', { name: 'New project' });
  await create.getByLabel('Project name').fill('My private recipe');
  await create.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('button', { name: 'Forge workspace' }).click();
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  await expect(page.getByRole('heading', { name: 'Data', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  const settings = page.getByRole('dialog', { name: 'Workspace settings' });
  await settings.getByRole('combobox', { name: 'Appearance' }).selectOption('light');
  const pending = page.waitForEvent('download');
  await settings.getByRole('button', { name: 'Export workspace data' }).click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe('forge-workspace.zip');
  const zip = unzipSync(await readFile(await download.path()));
  const manifest = JSON.parse(strFromU8(zip['workspace.json']));
  expect(manifest.projects.map((project: { name: string }) => project.name).sort()).toEqual(['Flower classifier', 'My private recipe']);
  expect(JSON.parse(strFromU8(zip['settings.json'])).theme).toBe('light');
  const template = manifest.projects.find((entry: { name: string }) => entry.name === 'Flower classifier');
  const bundle = unzipSync(zip[template.file]);
  const project = JSON.parse(strFromU8(bundle['project.json']));
  expect(project.samples.length).toBeGreaterThan(0);
  expect(bundle[`assets/${project.samples[0].hash}`]).toBeDefined();
});

test('CSV and JSONL imports align columns and reject duplicate or malformed rows', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('textbox', { name: 'Project name' }).fill('Tabular upload');
  await page.getByRole('combobox', { name: 'Task', exact: true }).selectOption('tabular-classification');
  await page.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  const chooser = page.waitForEvent('filechooser');
  const choose = page.getByRole('button', { name: 'Choose table file', exact: true });
  await choose.click();
  await (await chooser).setFiles({ name: 'test.csv', mimeType: 'text/csv', buffer: Buffer.from('x,color,label\n1,red,A\n2,orange,A\n3,orange,A\n4,blue,B\n5,blue,B\n6,green,B\n1,red,A\n') });
  await page.getByRole('button', { name: 'Import rows', exact: true }).click();
  await expect(page.getByRole('main').getByText(/6 rows imported · 1 duplicate/)).toBeVisible();
  const malformed = page.waitForEvent('filechooser');
  await choose.click();
  await (await malformed).setFiles({ name: 'invalid.jsonl', mimeType: 'application/jsonl', buffer: Buffer.from('{"x":7,"color":["pink"],"label":"A"}\n') });
  await expect(page.getByRole('alert')).toContainText('Column “color” on line 1');
  await page.getByRole('button', { name: 'Dismiss error' }).click();
  await page.getByRole('button', { name: 'Console', exact: true }).click();
  const console = page.getByRole('region', { name: 'Console' });
  const level = console.getByLabel('Log level');
  await level.selectOption('error');
  await expect(console.getByText(/Column “color” on line 1/)).toBeVisible();
  await expect(console.getByText(/6 rows imported/)).toHaveCount(0);
  await level.selectOption('info');
  await expect(console.getByText(/6 rows imported/)).toBeVisible();
  await expect(console.getByText(/Column “color” on line 1/)).toHaveCount(0);
  await page.getByRole('button', { name: 'Console', exact: true }).click();
  await expect(page.getByText(/^6 examples · Target/)).toBeVisible();
  const jsonLines = page.waitForEvent('filechooser');
  await choose.click();
  await (await jsonLines).setFiles({ name: 'rows.JSONL', mimeType: 'application/jsonl',
    buffer: Buffer.from('{"label":"A","color":"red","x":1}\n{"color":null,"label":"B","x":7}\n') });
  await page.getByRole('dialog', { name: 'Configure table import' }).getByRole('button', { name: 'Import rows' }).click();
  await expect(page.getByRole('main').getByText(/1 row imported · 1 duplicate/)).toBeVisible();
  await expect(page.getByText(/^7 examples · Target/)).toBeVisible();
  await page.getByRole('button', { name: 'Model design' }).click();
  await expect(page.getByRole('heading', { name: 'Inspector' })).toBeVisible();
});

test('imports compressed Parquet in a worker and lets the user pick the target', async ({ page }) => {
  const { fileURLToPath } = await import('node:url');
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('textbox', { name: 'Project name' }).fill('Parquet upload');
  await page.getByRole('combobox', { name: 'Task', exact: true }).selectOption('tabular-classification');
  await page.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  const pending = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose table file', exact: true }).click();
  await (await pending).setFiles(fileURLToPath(new URL('./fixtures/table-import.parquet', import.meta.url)));
  const preview = page.getByRole('dialog', { name: 'Configure table import' });
  await expect(preview.getByText(/2 rows across 3 columns/)).toBeVisible();
  await preview.getByLabel('Target column').selectOption('label');
  await preview.getByRole('button', { name: 'Import rows' }).click();
  await expect(page.getByRole('main').getByText(/2 rows imported/)).toBeVisible();
  await expect(page.getByRole('meter', { name: 'A', exact: true })).toHaveAttribute('aria-valuenow', '1');
  await expect(page.getByRole('meter', { name: 'B', exact: true })).toHaveAttribute('aria-valuenow', '1');
});

test('reviews unusual images and resolves a near-duplicate across splits', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('textbox', { name: 'Project name' }).fill('Image health');
  await page.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  await page.getByRole('textbox', { name: 'New label name' }).fill('Field');
  await page.getByRole('button', { name: 'Add label' }).click();
  await page.getByLabel('Label new images').selectOption('Field');
  const images = await page.evaluate(() => [16, 90].map(width => {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = 90;
    const context = canvas.getContext('2d')!;
    context.fillStyle = 'green';
    context.fillRect(0, 0, width, 90);
    return canvas.toDataURL().split(',')[1];
  }));
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files', exact: true }).click();
  await (await chooser).setFiles(images.map((data, index) => ({
    name: index ? 'field.png' : 'wide-crop.png', mimeType: 'image/png', buffer: Buffer.from(data, 'base64'),
  })));
  await page.getByRole('button', { name: 'Review unusual image sizes' }).click();
  await expect(page.getByLabel('Filter examples')).toHaveValue('unusual');
  await expect(page.getByRole('button', { name: 'Inspect field.png' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Inspect wide-crop.png' }).click();
  const inspect = page.getByRole('dialog', { name: 'wide-crop.png' });
  await inspect.getByRole('combobox', { name: 'Split', exact: true }).selectOption('test');
  await inspect.getByRole('button', { name: 'Close dialog' }).click();

  await page.getByText('Counts by label', { exact: true }).click();
  const row = page.getByRole('table', { name: 'Labeled examples by split' }).getByRole('row', { name: /Field/ });
  await expect(row.getByRole('cell')).toHaveText(['1', '0', '1']);
  await page.getByRole('button', { name: 'Check near-duplicates' }).click();
  const duplicates = page.getByRole('dialog', { name: 'Possible near-duplicates' });
  await expect(duplicates.getByText('Different splits')).toBeVisible();
  await duplicates.getByRole('button', { name: 'Exclude field.png' }).click();
  await expect(duplicates.getByText('No matching pairs found.')).toBeVisible();
  await duplicates.getByRole('button', { name: 'Close dialog' }).click();
  await expect(row.getByRole('cell')).toHaveText(['0', '0', '1']);
});

test('imports and labels 500 images from class folders in one ZIP', async ({ page }) => {
  const { zipSync } = await import('fflate');
  const entries = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 28;
    const ctx = canvas.getContext('2d')!;
    return Array.from({ length: 500 }, (_item, index) => {
      const channel = index % 2 ? 'Square' : 'Circle';
      ctx.fillStyle = `rgb(${index % 256}, ${Math.floor(index / 256)}, 50)`;
      ctx.fillRect(0, 0, 28, 28);
      ctx.fillStyle = 'white';
      if (channel === 'Square') ctx.fillRect(4, 4, 20, 20);
      else {
        ctx.beginPath();
        ctx.arc(14, 14, 10, 0, 2 * Math.PI);
        ctx.fill();
      }
      return [`${channel}/img-${index}.png`, canvas.toDataURL().split(',')[1]];
    });
  });
  const archive = zipSync(Object.fromEntries(entries.map(([name, data]) => [name, Buffer.from(data, 'base64')])), { level: 0 });
  await page.goto('./');
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('textbox', { name: 'Project name' }).fill('ZIP import');
  await page.getByRole('button', { name: 'Create project' }).click();
  await page.getByRole('navigation', { name: 'Editor modes' }).getByRole('button', { name: 'Data', exact: true }).click();
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Choose files' }).click();
  await (await chooser).setFiles({ name: 'examples.zip', mimeType: 'application/zip', buffer: Buffer.from(archive) });
  await expect(page.getByRole('main').getByText('500 imported · 0 duplicates skipped · 0 unreadable')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('meter', { name: 'Circle' })).toHaveAttribute('aria-valuenow', '250');
  await expect(page.getByRole('meter', { name: 'Square' })).toHaveAttribute('aria-valuenow', '250');
  await page.getByRole('button', { name: 'Apply splits', exact: true }).click();
  const splits = page.getByRole('heading', { name: 'Dataset splits' }).locator('..').locator('..');
  await expect(splits.getByText('350', { exact: true })).toBeVisible();
});

test('recipe links restore settings without restoring rows or model weights', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const tabs = page.getByRole('navigation', { name: 'Editor modes' });
  await tabs.getByRole('button', { name: 'Ship', exact: true }).click();
  await page.getByRole('button', { name: 'Share recipe' }).click();
  const link = await page.getByRole('textbox', { name: 'Recipe link' }).inputValue();
  await page.goto(link);
  await page.getByRole('button', { name: 'Open recipe', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await tabs.getByRole('button', { name: 'Data', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'This dataset is empty' })).toBeVisible();
  await expect(page.getByRole('meter', { name: 'Alpine' })).toHaveAttribute('aria-valuenow', '0');
  await tabs.getByRole('button', { name: 'Ship', exact: true }).click();
  await expect(page.getByText('No checkpoint is available yet.')).toBeVisible();
});

test('compares dataset versions and restores history from a project backup', async ({ page }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: /Flower classifier/ }).click();
  const tabs = page.getByRole('navigation', { name: 'Editor modes' });
  const data = tabs.getByRole('button', { name: 'Data', exact: true });
  await data.click();
  const versions = page.getByRole('region', { name: 'Dataset versions' });
  const save = versions.getByRole('button', { name: 'Save dataset version' });
  await save.click();
  await expect(versions.getByText(/Latest version v1/)).toBeVisible();
  await save.click();
  await expect(versions.getByRole('status')).toContainText('matches v1');

  await page.getByRole('button', { name: /^Inspect / }).first().click();
  const example = page.getByRole('dialog');
  await example.getByLabel('Exclude from training and evaluation').check();
  await example.getByRole('button', { name: 'Close dialog' }).click();
  await save.click();
  await expect(versions.getByText(/Latest version v2/)).toBeVisible();
  const compare = versions.getByRole('list', { name: 'Changes between versions' });
  await expect(compare.getByRole('listitem').filter({ hasText: 'Exclusion changed' })).toHaveText('Exclusion changed1');
  await versions.getByText('Changed examples (1)', { exact: true }).click();
  await expect(versions.getByRole('listitem').filter({ hasText: / · Exclusion changed/ })).toHaveCount(1);
  await tabs.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(versions.getByText(/Latest version v2/)).toBeVisible();
  await expect(compare.getByRole('listitem').filter({ hasText: 'Exclusion changed' })).toHaveText('Exclusion changed1');

  await tabs.getByRole('button', { name: 'Ship', exact: true }).click();
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download project (.forja)', exact: true }).click();
  const backup = testInfo.outputPath('history.forja');
  await (await pending).saveAs(backup);
  await page.locator('input[type=file][accept*=".forja"]').setInputFiles(backup);
  await expect(page.getByRole('heading', { name: 'Design', exact: true })).toBeVisible();
  await data.click();
  await expect(versions.getByText(/Latest version v2/)).toBeVisible();
  await expect(compare.getByRole('listitem').filter({ hasText: 'Exclusion changed' })).toHaveText('Exclusion changed1');
});
