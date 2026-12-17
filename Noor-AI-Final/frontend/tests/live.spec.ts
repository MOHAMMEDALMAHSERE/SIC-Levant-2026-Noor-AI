import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

test.use({permissions: ['camera','microphone'], launchOptions: {args:['--use-fake-device-for-media-stream']}})

// Use Chromium's synthetic devices with native MediaRecorder and the real local API.
declare global {
  interface Window {
    capturedTracks: MediaStreamTrack[]
    recordingStarted: boolean
    micProbe: { context: AudioContext; source: MediaStreamAudioSourceNode; heard: boolean; frame: number }
    controlledRecorders: { begin: () => void; stops: number }[]
    releaseDevice: () => void
    releaseReply: () => void
    signReplies: number
    replyHeld: boolean
  }
}
test.beforeEach(async ({page}) => {
  await page.addInitScript(() => {
    window.capturedTracks = []
    window.recordingStarted = false
    const start = MediaRecorder.prototype.start
    MediaRecorder.prototype.start = function (...args) {
      window.recordingStarted = false
      this.addEventListener('start', () => { window.recordingStarted = true }, {once: true})
      return start.apply(this, args)
    }
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await original(constraints)
      window.capturedTracks.push(...stream.getTracks())
      return stream
    }
  })
})

async function camera(page: Page) {
  await page.getByRole('button',{name:'تشغيل الكاميرا'}).click()
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(1)
}

async function audioData(page: Page) {
  // Chromium's fake microphone starts with silence. Wait for its actual tone
  // and the native recorder, rather than guessing how long startup will take.
  await page.evaluate(async () => {
    const track = window.capturedTracks.find(t => t.kind === 'audio' && t.readyState === 'live')!
    const context = new AudioContext()
    const source = context.createMediaStreamSource(new MediaStream([track]))
    const analyser = context.createAnalyser()
    source.connect(analyser)
    const probe = {context, source, heard: false, frame: 0}
    window.micProbe = probe
    await context.resume()
    const samples = new Float32Array(analyser.fftSize)
    const listen = () => {
      analyser.getFloatTimeDomainData(samples)
      probe.heard ||= samples.some(value => Math.abs(value) > 0.001)
      if (!probe.heard) probe.frame = requestAnimationFrame(listen)
    }
    listen()
  })
  try {
    await expect.poll(() => page.evaluate(() => window.recordingStarted && window.micProbe.heard)).toBe(true)
  } finally {
    await page.evaluate(async () => {
      cancelAnimationFrame(window.micProbe.frame)
      window.micProbe.source.disconnect()
      await window.micProbe.context.close()
    })
  }
}

test('denied camera and microphone keep alternative inputs available', async ({page}) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('Denied','NotAllowedError') }
  })
  await page.goto('/assistant')
  await page.getByRole('button',{name:'تشغيل الكاميرا'}).click()
  await expect(page.getByRole('alert')).toContainText('رُفض إذن الكاميرا')
  await page.getByRole('button',{name:'اضغط واسأل نور'}).click()
  await expect(page.getByRole('alert')).toContainText('رُفض إذن الميكروفون')
  await page.getByLabel('أو اكتب سؤالك',{exact:true}).fill('صف الصورة')
  await expect(page.getByRole('button',{name:'إرسال الطلب'})).toBeEnabled()
})

test('one recorded sign clip yields a mock result and release tracks on stop', async ({page}) => {
  let replies = 0
  page.on('response', r => { if (r.url().endsWith('/sign/recognize') && r.status() === 200) replies++ })
  await page.goto('/sign-to-text')
  await camera(page)
  await page.getByRole('button',{name:'سجّل إشارة'}).click()
  await expect(page.getByRole('status')).toContainText('استعد')
  await expect(page.getByText('محاكاة تجريبية — تلفزيون',{exact:true})).toBeVisible({timeout:20000})
  expect(replies).toBe(1)
  await expect(page.getByRole('button',{name:'سجّل إشارة'})).toBeEnabled()
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
  expect(await page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended'])
  await camera(page)
  await page.getByRole('button',{name:'سجّل إشارة'}).click()
  await page.getByRole('link',{name:'العودة إلى الرئيسية'}).click()
  await expect(page.getByRole('heading',{level:1})).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await expect.poll(() => page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended','ended'])
})

test('recorded audio and camera frame reach the mock assistant; navigation releases the microphone', async ({page}) => {
  await page.goto('/assistant')
  await camera(page)
  await page.getByRole('button',{name:'اضغط واسأل نور'}).click()
  await expect(page.getByRole('status')).toContainText('جارٍ التسجيل')
  await audioData(page)
  const answer = page.waitForResponse(r=>r.url().endsWith('/assistant/ask') && r.request().method()==='POST')
  await page.getByRole('button',{name:'إيقاف التسجيل وإرسال الطلب'}).click()
  const body = await (await answer).json()
  expect(body.data.status).toBe('completed')
  expect(body.meta.execution).toBe('mock')
  await expect(page.getByText(/محاكاة تجريبية — .*كرسي/)).toBeVisible()
  expect(await page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['live','ended'])
  await page.getByRole('button',{name:'اضغط واسأل نور'}).click()
  await expect(page.getByRole('status')).toContainText('جارٍ التسجيل')
  await page.getByRole('link',{name:'العودة إلى الرئيسية'}).click()
  await expect(page.getByRole('heading',{level:1})).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await expect.poll(() => page.evaluate(() => window.capturedTracks.every(t=>t.readyState==='ended'))).toBe(true)
})

test('snapshot recovery after an interrupted request and bounded automatic analysis', async ({page}) => {
  await page.goto('/assistant')
  await camera(page)
  await page.route('**/api/vision/analyze',r=>r.abort(),{times:1})
  await page.getByRole('button',{name:'صِف ما أمامي',exact:true}).click()
  await expect(page.getByRole('alert')).toContainText('تعذّر الاتصال')
  const sent: number[] = []
  page.on('request',r=>{ if (r.url().endsWith('/vision/analyze') && r.method()==='POST') sent.push(Date.now()) })
  await page.getByRole('button',{name:'صِف ما أمامي',exact:true}).click()
  await expect(page.getByText('محاكاة تجريبية — كرسي',{exact:true})).toBeVisible()
  await page.getByRole('button',{name:/تحليل تلقائي/}).click()
  await expect.poll(()=>sent.length,{timeout:12000}).toBe(3)
  expect(sent[2]! - sent[1]!).toBeGreaterThanOrEqual(3900)
  await page.getByRole('button',{name:'إيقاف التحليل'}).click()
  await expect(page.getByRole('button',{name:'صِف ما أمامي',exact:true})).toBeEnabled()
})

test('unsupported video recording preserves file fallback', async ({page}) => {
  await page.addInitScript(()=>{ MediaRecorder.isTypeSupported = () => false })
  await page.goto('/sign-to-text')
  await camera(page)
  await page.getByRole('button',{name:'سجّل إشارة'}).click()
  await expect(page.getByRole('alert')).toContainText('H.264')
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
  await expect(page.locator('#sign-video')).toBeEnabled()
})

test('recognition confirms unknown results from the mock adapter', async ({page}) => {
  await page.route('**/api/sign/recognize', route => route.continue({
    headers: {...route.request().headers(), 'X-Noor-Mock-Scenario':'sign-unknown'}
  }))
  await page.goto('/sign-to-text')
  await camera(page)
  await page.getByRole('button',{name:'سجّل إشارة'}).click()
  await expect(page.getByText('محاكاة تجريبية — إشارة غير معروفة')).toBeVisible({timeout:20000})
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
})

test('automatic analysis stops after six sequential snapshots', async ({page}) => {
  test.setTimeout(50000)
  let inFlight = 0, peak = 0, completed = 0
  await page.route('**/api/vision/analyze', async route => {
    peak = Math.max(peak, ++inFlight)
    const response = await route.fetch()
    await route.fulfill({response})
    inFlight--
    completed++
  })
  await page.goto('/assistant')
  await camera(page)
  await page.getByRole('button',{name:/تحليل تلقائي/}).click()
  await expect(page.getByRole('button',{name:'إيقاف التحليل'})).toBeVisible()
  await expect(page.getByRole('button',{name:'إيقاف التحليل'})).toHaveCount(0,{timeout:40000})
  expect(completed).toBe(6)
  expect(peak).toBe(1)
  await expect(page.getByRole('button',{name:'صِف ما أمامي',exact:true})).toBeEnabled()
})

test('undecodable browser recording shows recovery and releases microphone', async ({page})=>{
  await page.addInitScript(()=>{
    OfflineAudioContext.prototype.decodeAudioData = async () => { throw new DOMException('Invalid bytes','EncodingError') }
  })
  await page.goto('/assistant')
  await page.getByRole('button',{name:'اضغط واسأل نور'}).click()
  await expect(page.getByRole('status')).toContainText('جارٍ التسجيل')
  await audioData(page)
  await page.getByRole('button',{name:'إيقاف التسجيل وإرسال الطلب'}).click()
  await expect(page.getByRole('alert')).toContainText('ترميز التسجيل')
  expect(await page.evaluate(()=>window.capturedTracks.map(t=>t.readyState))).toEqual(['ended'])
})

test('recording waits for encoder startup, bounds startup and cancels late events', async ({page}) => {
  await page.addInitScript(() => {
    window.controlledRecorders = []
    // Explicitly control the native events involved in the cold-encoder race.
    // The other live tests continue to use the real MediaRecorder and API.
    class ControlledRecorder {
      static isTypeSupported() { return true }
      state = 'inactive'
      mimeType = 'video/mp4'
      onstart: (() => void) | null = null
      onstop: (() => void) | null = null
      onerror: (() => void) | null = null
      ondataavailable: ((event: BlobEvent) => void) | null = null
      control = { begin: () => this.onstart?.(), stops: 0 }
      start() { this.state = 'recording'; window.controlledRecorders.push(this.control) }
      stop() {
        this.control.stops++
        this.state = 'inactive'
        this.ondataavailable?.(new BlobEvent('dataavailable', {data: new Blob()}))
        this.onstop?.()
      }
    }
    window.MediaRecorder = ControlledRecorder as unknown as typeof MediaRecorder
  })
  await page.goto('/sign-to-text')
  await camera(page)
  const clockStart = Date.now()
  await page.clock.install({time: clockStart})
  await page.clock.pauseAt(clockStart + 1000)
  const start = page.getByRole('button',{name:'سجّل إشارة'})
  await start.click()
  // One second to get ready, then a 3 s clip that starts only once the encoder reports it began.
  await page.clock.fastForward(1000)
  await expect.poll(() => page.evaluate(() => window.controlledRecorders.length)).toBe(1)
  await page.clock.fastForward(1500)
  expect(await page.evaluate(() => window.controlledRecorders[0]!.stops)).toBe(0)
  await page.evaluate(() => window.controlledRecorders[0]!.begin())
  await page.clock.fastForward(2999)
  expect(await page.evaluate(() => window.controlledRecorders[0]!.stops)).toBe(0)
  await page.clock.fastForward(1)
  await expect(page.getByRole('alert')).toContainText('التسجيل فارغ')
  expect(await page.evaluate(() => window.controlledRecorders[0]!.stops)).toBe(1)

  await start.click()
  await page.clock.fastForward(1000)
  await expect.poll(() => page.evaluate(() => window.controlledRecorders.length)).toBe(2)
  await page.getByRole('button',{name:'إيقاف التحليل'}).click()
  await page.evaluate(() => window.controlledRecorders[1]!.begin())
  await page.clock.fastForward(5000)
  expect(await page.evaluate(() => window.controlledRecorders[1]!.stops)).toBe(1)
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(start).toBeEnabled()

  await start.click()
  await page.clock.fastForward(1000)
  await expect.poll(() => page.evaluate(() => window.controlledRecorders.length)).toBe(3)
  await page.clock.fastForward(5000)
  await expect(page.getByRole('alert')).toContainText('تعذّر بدء التسجيل')
  expect(await page.evaluate(() => window.controlledRecorders[2]!.stops)).toBe(1)
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
  expect(await page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended'])
})

test('late camera and microphone permissions release tracks after cancel or unmount', async ({page}) => {
  await page.addInitScript(() => {
    const acquire = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await acquire(constraints)
      await new Promise<void>(resolve => { window.releaseDevice = resolve })
      return stream
    }
  })
  await page.goto('/assistant')
  await page.getByRole('button',{name:'تشغيل الكاميرا'}).click()
  await expect.poll(() => page.evaluate(() => window.capturedTracks.length)).toBe(1)
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
  await page.evaluate(() => window.releaseDevice())
  await expect.poll(() => page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended'])
  await expect(page.locator('video')).toHaveCount(0)

  await page.getByRole('button',{name:'تشغيل الكاميرا'}).click()
  await expect.poll(() => page.evaluate(() => window.capturedTracks.length)).toBe(2)
  await page.getByRole('link',{name:'العودة إلى الرئيسية'}).click()
  await expect(page.getByRole('heading',{level:1})).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await page.evaluate(() => window.releaseDevice())
  await expect.poll(() => page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended','ended'])

  await page.goBack()
  await expect(page.getByRole('heading',{level:1})).toHaveText('المساعد الصوتي والبصري')
  await page.getByRole('button',{name:'اضغط واسأل نور'}).click()
  await expect.poll(() => page.evaluate(() => window.capturedTracks.length)).toBe(3)
  await page.getByRole('link',{name:'العودة إلى الرئيسية'}).click()
  await expect(page.getByRole('heading',{level:1})).toHaveText('نور يقرّب المسافة بينك وبين العالم')
  await page.evaluate(() => window.releaseDevice())
  await expect.poll(() => page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended','ended','ended'])
})

test('stopping a sign attempt discards its late response; the next attempt shows a fresh result', async ({page}) => {
  await page.addInitScript(() => {
    const fetch = window.fetch.bind(window)
    window.signReplies = 0
    window.replyHeld = false
    window.fetch = async (...args) => {
      const response = await fetch(...args)
      if (response.url.endsWith('/api/sign/recognize')) {
        const number = ++window.signReplies
        if (number === 1) {
          const json = response.json.bind(response)
          response.json = async () => {
            const body = await json()
            window.replyHeld = true
            await new Promise<void>(resolve => { window.releaseReply = resolve })
            window.replyHeld = false
            body.data.prediction.display_text = 'نتيجة قديمة'
            return body
          }
        }
      }
      return response
    }
  })
  await page.goto('/sign-to-text')
  await camera(page)
  const start = page.getByRole('button',{name:'سجّل إشارة'})
  await start.click()
  await expect.poll(() => page.evaluate(() => window.replyHeld),{timeout:20000}).toBe(true)
  await page.getByRole('button',{name:'إيقاف التحليل'}).click()
  await page.evaluate(() => window.releaseReply())
  await expect(start).toBeEnabled()
  await expect(page.getByText('محاكاة تجريبية — نتيجة قديمة',{exact:true})).toHaveCount(0)
  expect(await page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['live'])

  await start.click()
  await expect(page.getByText('محاكاة تجريبية — تلفزيون',{exact:true})).toBeVisible({timeout:20000})
  expect(await page.evaluate(() => window.signReplies)).toBe(2)
  await page.getByRole('button',{name:'إيقاف الكاميرا'}).click()
  expect(await page.evaluate(() => window.capturedTracks.map(t=>t.readyState))).toEqual(['ended'])
})
