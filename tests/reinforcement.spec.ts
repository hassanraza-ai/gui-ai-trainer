import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';

test('learns and exports deterministic grid-world policies', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'Grid-world lab' }).click();
  const lab = page.getByRole('dialog', { name: 'Grid-world lab' });
  const train = lab.getByRole('button', { name: 'Train policy' });
  for (const [name, environment] of [['Maze', 'maze'], ['Penalty crossing', 'crossing']]) {
    await lab.getByLabel('Environment').selectOption({ label: name });
    await train.click();
    await expect(lab.getByText('300 episodes completed', { exact: false })).toBeVisible();
    await lab.getByRole('button', { name: 'Run policy' }).click();
    await expect(lab.getByText(/Goal reached in \d+ steps/)).toBeVisible();
    const promised = page.waitForEvent('download');
    await lab.getByRole('button', { name: 'Policy JSON' }).click();
    const artifact = await promised;
    expect(artifact.suggestedFilename()).toBe('forge-grid-policy.json');
    const policy = JSON.parse(await readFile(await artifact.path(), 'utf8'));
    expect(policy).toMatchObject({ format: 'forge-grid-policy', version: 1, environment, seed: 42 });
    expect(policy.q).toHaveLength(144);
    expect(policy.q.every(Number.isFinite)).toBe(true);
  }
});
