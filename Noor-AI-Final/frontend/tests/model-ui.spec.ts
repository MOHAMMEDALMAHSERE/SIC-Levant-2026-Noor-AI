import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

/*
 * UI behaviour for real-model response shapes (contract 0.2). The backend runs in mock mode here; these tests
 * relabel its responses as model responses in the browser only, to check how the page treats them.
 * They are NOT evidence of model accuracy — the real-model evidence is backend/tests/test_real_models.py.
 */

async function asModel(page: Page, quality: object | null = null) {
  await page.route('**/api/assistant/ask', async route => {
    const response = await route.fetch()
    const body = await response.json()
    body.meta.execution = 'model'
    if (body.data.status === 'completed') body.data.camera_quality = quality
    body.data.response_source = 'rules'
    await route.fulfill({ response, json: body })
  })
  await page.route('**/api/speech/synthesize', async route => {
    const response = await route.fetch()
    await route.fulfill({ response, headers: { ...response.headers(), 'x-execution-mode': 'model' } })
  })
}

test('turning automatic voice off keeps the manual voice button', async ({ page }) => {
  await asModel(page)
  let synth = 0
  page.on('request', r => { if (r.url().endsWith('/api/speech/synthesize')) synth++ })
  await page.goto('/assistant')
  await page.getByLabel('قراءة الرد بصوت عربي تلقائياً').uncheck()
  await page.getByLabel('أو اكتب سؤالك', { exact: true }).fill('مرحبا')
  await page.getByRole('button', { name: 'إرسال الطلب' }).click()
  await expect(page.getByRole('button', { name: 'طلب الصوت' })).toBeVisible()
  expect(synth).toBe(0)
  await page.reload()
  await expect(page.getByLabel('قراءة الرد بصوت عربي تلقائياً')).not.toBeChecked()
})

test('voice failure offers a clearly labelled browser fallback', async ({ page }) => {
  await page.route('**/api/speech/synthesize', route => route.fulfill({
    status: 503, contentType: 'application/json',
    json: { request_id: 'x', error: { code: 'MODEL_UNAVAILABLE', message: 'unavailable', retryable: true } } }))
  await page.goto('/assistant')
  await page.getByLabel('أو اكتب سؤالك', { exact: true }).fill('مرحبا')
  await page.getByRole('button', { name: 'إرسال الطلب' }).click()
  await page.getByRole('button', { name: 'طلب الصوت' }).click()
  await expect(page.getByRole('alert')).toBeVisible()
  const fallback = page.getByRole('button', { name: 'القراءة بصوت المتصفح (بديل)' })
  await expect(fallback).toBeVisible()
  await fallback.click()
  await expect(page.getByText('يُستخدم صوت المتصفح البديل، وليس نموذج نور الصوتي.')).toBeVisible()
})

test('text to sign plays the available clips in sentence order and lists missing words', async ({ page }) => {
  await page.goto('/text-to-sign')
  await page.getByLabel('النص العربي').fill('تلفزيون كلمة تلفزيون')
  await page.getByRole('button', { name: 'عرض المقاطع' }).click()
  await expect(page.getByText('كلمات بلا مقطع: كلمة')).toBeVisible()
  await page.getByRole('button', { name: 'تشغيل الجملة بالترتيب' }).click()
  await expect(page.getByRole('status')).toContainText('المقطع 1 من 2')
  await page.getByLabel('تشغيل المقاطع بالترتيب').evaluate((v: HTMLVideoElement) => v.dispatchEvent(new Event('ended')))
  await expect(page.getByRole('status')).toContainText('المقطع 2 من 2')
})
