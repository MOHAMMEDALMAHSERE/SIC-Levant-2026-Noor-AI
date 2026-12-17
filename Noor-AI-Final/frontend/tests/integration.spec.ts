import { test, expect } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import path from 'node:path'

test('assistant rejects invalid audio and accepts a replacement WAV upload', async ({page}) => {
  const tone = await page.request.post('http://127.0.0.1:8000/api/speech/synthesize', {
    data: { text: 'تجربة' },
  })
  expect(tone.status()).toBe(200)
  expect(tone.headers()['x-execution-mode']).toBe('mock')
  await page.goto('/assistant')
  await page.getByLabel('طريقة إدخال الطلب').selectOption('audio')
  const upload = page.locator('#ask-audio')
  const submit = page.getByRole('button', { name: 'إرسال الطلب' })
  await upload.setInputFiles({ name: 'invalid.wav', mimeType: 'audio/wav', buffer: Buffer.from('invalid') })
  await submit.click()
  await expect(page.getByRole('alert')).toBeVisible()
  await upload.setInputFiles({ name: 'demo.wav', mimeType: 'audio/wav', buffer: await tone.body() })
  const reply = page.waitForResponse(r => r.url().endsWith('/api/assistant/ask') && r.request().method() === 'POST')
  await submit.click()
  const result = await (await reply).json()
  expect(result.data.status).toBe('needs_clarification')
  expect(result.data.transcript).toBe('شو قدامي؟')
  await expect(page.getByText('نص التسجيل: شو قدامي؟')).toBeVisible()
  await expect(page.getByRole('alert')).toHaveCount(0)
})

// These tests use the real loopback FastAPI process and its deterministic adapters.
test('assistant asks for the camera when a description is requested without one', async ({page}) => {
  await page.goto('/assistant')
  await expect(page.getByLabel('صورة لهذا الطلب', {exact:false})).toHaveCount(0)   // no file picker: photos come from the camera
  await page.getByLabel('أو اكتب سؤالك', {exact:true}).fill('شو قدامي؟')
  const clarification = page.waitForResponse(r => r.url().endsWith('/api/assistant/ask') && r.request().method() === 'POST')
  await page.getByRole('button', {name:'إرسال الطلب'}).click()
  expect((await (await clarification).json()).data.status).toBe('needs_clarification')
  await expect(page.getByText('شغّل الكاميرا ثم أرسل طلب الوصف مجدداً.')).toBeVisible()
})

test('partial sign lookup preserves input order and mock video plays', async ({page}) => {
  await page.goto('/text-to-sign')
  await page.getByLabel('النص العربي').fill('كلمة تلفزيون')
  await page.getByRole('button',{name:'عرض المقاطع'}).click()
  await expect(page.getByText('تغطية جزئية للنص.')).toBeVisible()
  const units = page.locator('.interaction-result li')
  await expect(units.nth(0)).toContainText('كلمة')
  await expect(units.nth(1)).toContainText('تلفزيون')
  await page.locator('video').evaluate(async (v: HTMLVideoElement) => { v.muted = true; await v.play() })
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.duration)).toBeGreaterThan(0)
})

test('uploaded video reaches the sign recognition adapter', async ({page}) => {
  await page.goto('/sign-to-text')
  const bytes = await readFile(path.resolve('../backend/assets/demo.mp4'))
  await page.locator('input[type=file]').setInputFiles({name:'example.mp4',mimeType:'video/mp4',buffer:bytes})
  await page.getByRole('button',{name:'التعرّف إلى الإشارة'}).click()
  await expect(page.getByText('تلفزيون',{exact:true})).toBeVisible({timeout:20000})
  await expect(page.getByText('محاكاة تجريبية',{exact:true})).toBeVisible()
})

