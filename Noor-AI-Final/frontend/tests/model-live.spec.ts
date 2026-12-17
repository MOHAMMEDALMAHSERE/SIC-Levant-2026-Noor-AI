import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

// Live-camera half of model-ui.spec.ts: relabels mock vision responses as blurry to test hint rate limiting.
const BLURRY = { status: 'classified', label: 'blurry', advice: 'الصورة غير واضحة، حاول تثبيت الهاتف.' }
test.use({permissions: ['camera','microphone'], launchOptions: {args:['--use-fake-device-for-media-stream']}})
test('the same camera hint is not repeated during automatic analysis', async ({ page }) => {
  test.setTimeout(60000)
  await page.route('**/api/vision/analyze', async route => {
    const response = await route.fetch()
    const body = await response.json()
    body.data.camera_quality = BLURRY
    await route.fulfill({ response, json: body })
  })
  const shown: number[] = []
  await page.exposeFunction('hintShown', () => shown.push(Date.now()))
  await page.addInitScript(() => {
    new MutationObserver(records => {
      for (const r of records) for (const n of r.addedNodes)
        if (n instanceof HTMLElement && n.classList.contains('quality-hint')) (window as unknown as { hintShown: () => void }).hintShown()
    }).observe(document, { childList: true, subtree: true })
  })
  await page.goto('/assistant')
  await page.getByRole('button', { name: 'تشغيل الكاميرا' }).click()
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(1)
  await page.getByRole('button', { name: /تحليل تلقائي/ }).click()
  await expect(page.getByRole('button', { name: 'إيقاف التحليل' })).toHaveCount(0, { timeout: 45000 })
  await expect(page.locator('.quality-hint')).toContainText('الصورة غير واضحة')
  expect(shown.length).toBeLessThanOrEqual(2)    // six analyses ≈ 24 s → at most once per 15 s
})

async function asModel(page: Page, quality: object | null = null) {
  await page.route('**/api/assistant/ask', async route => {
    const response = await route.fetch()
    const body = await response.json()
    body.meta.execution = 'model'
    if (body.data.status === 'completed') body.data.camera_quality = quality
    await route.fulfill({ response, json: body })
  })
  await page.route('**/api/speech/synthesize', async route => {
    const response = await route.fetch()
    await route.fulfill({ response, headers: { ...response.headers(), 'x-execution-mode': 'model' } })
  })
}

async function camera(page: Page) {
  await page.getByRole('button', { name: 'تشغيل الكاميرا' }).click()
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(1)
}

test('typed request with the camera open sends a snapshot; empty text asks what is in front', async ({ page }) => {
  await page.goto('/assistant')
  await camera(page)
  await expect(page.getByText('يُرسل الطلب مع لقطة من الكاميرا المفتوحة.')).toBeVisible()
  const reply = page.waitForResponse(r => r.url().endsWith('/api/assistant/ask'))
  await page.getByRole('button', { name: 'إرسال الطلب' }).click()      // empty text is allowed with the camera on
  const result = await (await reply).json()
  expect(result.data.status).toBe('completed')               // the mock describes a scene only when a photo arrived
  expect(result.data.transcript ?? null).toBeNull()
  await expect(page.getByText(result.data.response_text, { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'طلب الصوت' }).click()
  await expect(page.locator('audio')).toHaveAttribute('src', /^blob:/)
})

test('model answer: camera-quality hint, automatic Arabic voice with stop and replay', async ({ page }) => {
  await asModel(page, BLURRY)
  await page.goto('/assistant')
  await expect(page.getByLabel('قراءة الرد بصوت عربي تلقائياً')).toBeChecked()
  await camera(page)
  await page.getByLabel('أو اكتب سؤالك', { exact: true }).fill('شو قدامي؟')
  const speech = page.waitForResponse(r => r.url().endsWith('/api/speech/synthesize'))
  await page.getByRole('button', { name: 'إرسال الطلب' }).click()
  await expect(page.getByText('الصورة غير واضحة، حاول تثبيت الهاتف.')).toBeVisible()
  await expect(page.getByText('محاكاة تجريبية', { exact: true })).toHaveCount(0)
  await speech                                  // requested automatically, without pressing «طلب الصوت»
  await expect(page.getByText('الرد بصوت نور العربي')).toBeVisible()
  await expect(page.locator('audio')).toHaveAttribute('src', /^blob:/)
  await page.getByRole('button', { name: 'إيقاف الصوت' }).click()
  expect(await page.locator('audio').evaluate((a: HTMLAudioElement) => a.paused && a.currentTime === 0)).toBe(true)
  await page.getByRole('button', { name: 'إعادة التشغيل' }).click()
})

