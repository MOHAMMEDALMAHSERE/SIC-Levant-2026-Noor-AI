import { expect, test } from '@playwright/test'

test('production requests stay same-origin and carry the edge session cookie', async ({ page, context, baseURL }) => {
  const violations: string[] = []
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('request', request => {
    if (new URL(request.url()).origin !== baseURL) violations.push(request.url())
  })
  // A synthetic cookie verifies browser fetch credentials, not Cloudflare authentication.
  await context.addCookies([{ name: 'demo_session_test', value: 'synthetic', url: baseURL!, httpOnly: true }])
  await page.goto('/text-to-sign')
  await page.reload()
  await page.getByLabel('النص العربي').fill('تلفزيون')
  const reply = page.waitForResponse(r => r.url().endsWith('/api/sign/lookup'))
  await page.getByRole('button', { name: 'عرض المقاطع' }).click()
  const response = await reply
  expect(response.status()).toBe(200)
  expect((await response.json()).meta.execution).toBe('mock')
  expect(await response.request().headerValue('cookie')).toContain('demo_session_test=synthetic')
  const video = page.locator('video')
  await expect(video).toHaveAttribute('src', baseURL + '/media/signs/demo.mp4')
  await video.evaluate(async (v: HTMLVideoElement) => { v.muted = true; await v.play() })
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.duration)).toBeGreaterThan(0)
  expect(violations).toEqual([])
  expect(errors).toEqual([])
})

test('all standalone API endpoints and hidden routes remain behind the same server', async ({ page }) => {
  await page.goto('/assistant')
  const result = await page.evaluate(async () => {
    const health = await fetch('/api/health').then(r => r.json())
    const intent = await fetch('/api/intent/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: 'صف الصورة' }),
    }).then(r => r.json())
    const tone = await fetch('/api/speech/synthesize', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: 'مرحبا' }),
    }).then(r => r.blob())
    const parts = new FormData()
    parts.append('audio', tone, 'test.wav')
    const transcript = await fetch('/api/speech/transcribe', { method: 'POST', body: parts }).then(r => r.json())
    const hidden = []
    for (const path of ['/docs', '/redoc', '/openapi.json', '/.env', '/src/main.tsx', '/api/missing']) {
      const response = await fetch(path)
      hidden.push({ status: response.status, type: response.headers.get('content-type') })
    }
    return { health, intent, transcript, hidden }
  })
  expect(result.health.data.components.every((c: { status: string }) => c.status === 'mock')).toBe(true)
  expect(result.intent.meta.execution).toBe('mock')
  expect(result.transcript.data.status).toBe('transcribed')
  expect(result.hidden.every(r => r.status === 404 && r.type === 'application/json')).toBe(true)
})
