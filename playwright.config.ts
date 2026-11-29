import { defineConfig } from '@playwright/test'

const externalURL = process.env.LAB_URL
const localURL = 'http://127.0.0.1:4199'

export default defineConfig({
  testDir: 'tests',
  testMatch: '**/*.spec.ts',
  fullyParallel: false,
  workers: 1,
  timeout: 40_000,
  use: {
    baseURL: externalURL || localURL,
    trace: 'retain-on-failure',
    launchOptions: { executablePath: process.env.LAB_CHROMIUM },
    viewport: { width: 1440, height: 900 },
    reducedMotion: process.env.LAB_CAPTURE ? 'reduce' : 'no-preference',
  },
  webServer: externalURL ? undefined : {
    command: 'node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 4199 --strictPort',
    url: localURL,
    reuseExistingServer: false,
    gracefulShutdown: { signal: 'SIGTERM', timeout: 3000 },
  },
})
