import { expect, test } from '@playwright/test';

test('the installed service worker isolates a fresh navigation and retains the offline shell', async ({ page, context }) => {
  await page.goto('./');
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
  await context.setOffline(true);
  const response = await page.reload();
  expect(response?.headers()['cross-origin-embedder-policy']).toBe('require-corp');
  expect(response?.headers()['cross-origin-opener-policy']).toBe('same-origin');
  expect(await page.evaluate(() => window.crossOriginIsolated && typeof SharedArrayBuffer === 'function')).toBe(true);
  await expect(page.getByRole('heading', { name: 'Start from a template' })).toBeVisible();
});
