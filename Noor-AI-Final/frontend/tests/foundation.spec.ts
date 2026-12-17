import { expect, test } from '@playwright/test'

const features = [
  { path: '/sign-to-text', title: 'الإشارة إلى نص' },
  { path: '/text-to-sign', title: 'النص إلى إشارات' },
  { path: '/assistant', title: 'المساعد الصوتي والبصري' },
]

test('four RTL routes work without backend requests or media capture', async ({ page, baseURL }, testInfo) => {
  const errors: string[] = []
  const unexpectedRequests: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('request', (request) => {
    const url = new URL(request.url())
    if (url.pathname.startsWith('/api/') || url.origin !== baseURL) unexpectedRequests.push(url.href)
  })
  await page.goto('/')
  await expect(page.locator('html')).toHaveAttribute('lang', 'ar')
  await expect(page.locator('html')).toHaveAttribute('dir', 'rtl')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await page.screenshot({ path: testInfo.outputPath('home.png'), fullPage: true })

  for (const { path, title } of features) {
    await page.getByRole('link', { name: `استكشف ${title}`, exact: true }).click()
    await expect(page).toHaveURL(path)
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(title)
    await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
    await expect(page.getByRole('heading', { name: 'إرسال طلب' })).toBeVisible()
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await expect(page.locator('video, audio')).toHaveCount(0)
    await page.screenshot({ path: testInfo.outputPath(`${path.slice(1)}.png`), fullPage: true })
    await page.reload()
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(title)
    await page.getByRole('link', { name: 'العودة إلى الرئيسية', exact: true }).click()
    // A link click updates history before React's route transition commits.
    // Wait for Home before traversing back, so we test a completed navigation.
    await expect(page.getByRole('heading', { level: 1 })).toHaveText('نور يقرّب المسافة بينك وبين العالم')
    await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  }
  await page.goBack()
  await expect(page).toHaveURL('/assistant')
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  await page.goForward()
  await expect(page).toHaveURL('/')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  expect(errors).toEqual([])
  expect(unexpectedRequests).toEqual([])
})

test('keyboard skip, disclosure menu, current page and route focus', async ({ page }) => {
  await page.goto('/')
  await page.keyboard.press('Tab')
  const skip = page.getByRole('link', { name: 'تجاوز إلى المحتوى' })
  await expect(skip).toBeFocused()
  expect(await skip.evaluate((node) => getComputedStyle(node).outlineStyle)).toBe('solid')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('main')).toBeFocused()

  await page.goto('/')
  await page.keyboard.press('Tab') // skip link
  await page.keyboard.press('Tab') // brand
  await page.keyboard.press('Tab') // menu toggle or first desktop link
  const menu = page.getByRole('button', { name: 'القائمة', exact: true })
  if (await menu.isVisible()) {
    await expect(menu).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(page.getByRole('button', { name: 'إغلاق القائمة' })).toHaveAttribute('aria-expanded', 'true')
    await page.keyboard.press('Tab')
    await expect(page.getByRole('link', { name: 'الرئيسية', exact: true })).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(menu).toBeFocused()
    await expect(menu).toHaveAttribute('aria-expanded', 'false')
    await page.keyboard.press('Enter')
    await page.keyboard.press('Tab')
  }
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'الإشارة إلى نص', exact: true })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  if (await menu.isVisible()) await menu.click()
  await expect(page.getByRole('link', { name: 'الإشارة إلى نص', exact: true })).toHaveAttribute('aria-current', 'page')
})

test('200% text resize and reduced motion do not cause horizontal overflow', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  for (const path of ['/', ...features.map((feature) => feature.path)]) {
    await page.goto(path)
    await page.evaluate(() => { document.documentElement.style.fontSize = '32px' })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  }
})

test('unknown routes have an accessible recovery link', async ({ page }) => {
  await page.goto('/unknown-page')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('الصفحة غير موجودة')
  await page.getByRole('link', { name: 'العودة إلى الرئيسية', exact: true }).click()
  await expect(page).toHaveURL('/')
})
