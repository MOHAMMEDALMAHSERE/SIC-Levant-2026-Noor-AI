import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  testIgnore: '**/demo.spec.ts',
  fullyParallel: false,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:4173',
    // Use the installed Edge browser; no browser download is required on this PC.
    channel: process.env.PLAYWRIGHT_CHANNEL || 'msedge',
    headless: true,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 1000 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 } } },
    { name: 'narrow', use: { viewport: { width: 320, height: 800 } } },
  ],
  webServer: [{
    command: (process.platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python') +
      ' -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log',
    cwd: '../backend',
    url: 'http://127.0.0.1:8000/api/health',
    reuseExistingServer: true,
  }, {
    command: 'npm run preview',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: process.env.NOOR_REUSE_PREVIEW === '1',
  }],
})
