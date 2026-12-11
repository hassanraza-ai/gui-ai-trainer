import { defineConfig } from '@playwright/test';

const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  fullyParallel: false,
  workers: 1,
  timeout: 90_000,
  expect: { timeout: 12_000 },
  use: {
    baseURL: 'http://127.0.0.1:4173/gui-ai-trainer/',
    acceptDownloads: true,
    actionTimeout: 15_000,
    launchOptions: executablePath ? { executablePath } : undefined,
    trace: 'retain-on-failure',
  },
  webServer: {
    command: 'npm run preview -- --host 127.0.0.1 --port 4173 --strictPort --base=/gui-ai-trainer/',
    url: 'http://127.0.0.1:4173/gui-ai-trainer/',
    reuseExistingServer: !process.env.CI,
    timeout: 45_000,
  },
});
