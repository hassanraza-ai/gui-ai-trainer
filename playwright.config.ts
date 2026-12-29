import { defineConfig } from '@playwright/test';

const pagesURL = process.env.FORGE_PAGES_URL;
if (pagesURL !== undefined && !pagesURL.startsWith('https://')) throw new Error('Missing or invalid Pages deployment URL');
const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
const selected = process.env.FORGE_TEST_BROWSER;
const browserName = selected === 'firefox' || selected === 'webkit' ? selected : 'chromium';
export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  fullyParallel: false,
  workers: 1,
  timeout: 90_000,
  expect: { timeout: 12_000 },
  use: {
    baseURL: pagesURL ? pagesURL.replace(/\/?$/, '/') : 'http://127.0.0.1:4173/gui-ai-trainer/',
    acceptDownloads: true,
    browserName,
    actionTimeout: 15_000,
    launchOptions: executablePath && browserName === 'chromium' ? { executablePath } : undefined,
    trace: 'retain-on-failure',
  },
  webServer: pagesURL ? undefined : {
    command: 'npm run preview -- --host 127.0.0.1 --port 4173 --strictPort --base=/gui-ai-trainer/',
    url: 'http://127.0.0.1:4173/gui-ai-trainer/',
    reuseExistingServer: !process.env.CI,
    timeout: 45_000,
  },
});
