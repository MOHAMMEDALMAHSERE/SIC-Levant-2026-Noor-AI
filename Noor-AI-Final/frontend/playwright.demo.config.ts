import { defineConfig } from '@playwright/test'
import base from './playwright.config'

export default defineConfig({
  ...base,
  testIgnore: [],
  use: { ...base.use, baseURL: 'http://127.0.0.1:8000', trace: 'off' },
  webServer: {
    command: (process.platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python') + ' -m app.demo',
    cwd: '../backend',
    url: 'http://127.0.0.1:8000/',
    reuseExistingServer: process.env.NOOR_REUSE_DEMO === '1',
    gracefulShutdown: { signal: 'SIGTERM', timeout: 55000 },
  },
})
