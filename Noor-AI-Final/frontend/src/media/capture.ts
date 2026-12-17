// Stage A sends independently decodable clips through the existing multipart APIs.
export const unsupportedVideo = 'لا يدعم المتصفح تسجيل MP4 بترميز H.264. يمكنك رفع فيديو مسجّل.'
const unsupportedAudio = 'تعذّرت قراءة ترميز التسجيل. يمكنك كتابة الطلب أو رفع ملف WAV.'
export function recorderFormat(kind: 'video' | 'audio') {
  const formats = kind === 'video' ? ['video/mp4;codecs=avc1.42E01E', 'video/mp4;codecs=avc1'] :
    ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus', 'audio/wav']
  return typeof MediaRecorder !== 'undefined' && formats.find(type => MediaRecorder.isTypeSupported(type))
}

export function stopTracks(stream?: MediaStream) {
  stream?.getTracks().forEach(track => track.stop())
}

export function deviceError(error: unknown, kind: 'video' | 'audio') {
  const device = kind === 'video' ? 'الكاميرا' : 'الميكروفون'
  if (error instanceof DOMException && ['NotAllowedError', 'SecurityError'].includes(error.name))
    return 'رُفض إذن ' + device + '. اسمح باستخدام الجهاز في إعدادات المتصفح أو استخدم الإدخال البديل.'
  return 'تعذّر تشغيل ' + device + '. تحقّق من توصيل الجهاز وإتاحته ومن فتح الموقع عبر HTTPS أو localhost.'
}

export function wait(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    const abort = () => { clearTimeout(timer); reject(signal.reason) }
    const timer = window.setTimeout(() => { signal.removeEventListener('abort', abort); resolve() }, ms)
    signal.addEventListener('abort', abort, { once: true })
  })
}

export function record(stream: MediaStream, mimeType: string, ms: number, signal: AbortSignal, finish?: AbortSignal) {
  return new Promise<Blob>((resolve, reject) => {
    signal.throwIfAborted()
    const recorder = new MediaRecorder(stream, { mimeType })
    const chunks: Blob[] = []
    let timer: number
    const stop = () => { if (recorder.state !== 'inactive') recorder.stop() }
    const cleanup = () => {
      window.clearTimeout(timer)
      signal.removeEventListener('abort', abort)
      finish?.removeEventListener('abort', stop)
      recorder.onstart = recorder.ondataavailable = recorder.onerror = recorder.onstop = null
    }
    const fail = (error: unknown) => { cleanup(); stop(); reject(error) }
    const abort = () => fail(signal.reason)
    // Encoder startup is asynchronous. Count the clip from the start event,
    // otherwise a cold encoder can be stopped before producing a single frame.
    recorder.onstart = () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(stop, ms)
    }
    recorder.ondataavailable = e => { if (e.data.size && !signal.aborted) chunks.push(e.data) }
    recorder.onerror = () => fail(new Error('تعذّر تسجيل الوسائط. جرّب الإدخال البديل.'))
    recorder.onstop = () => {
      cleanup()
      const blob = new Blob(chunks, { type: recorder.mimeType })
      if (!blob.size || blob.size > (mimeType.startsWith('video') ? 20 : 10) * 1024 * 1024)
        reject(new Error('التسجيل فارغ أو يتجاوز الحجم المسموح.'))
      else resolve(blob)
    }
    signal.addEventListener('abort', abort, { once: true })
    finish?.addEventListener('abort', stop, { once: true })
    // Bound startup separately; a recorder that never starts must not hang.
    timer = window.setTimeout(() => fail(new Error('تعذّر بدء التسجيل. جرّب مجدداً أو استخدم الإدخال البديل.')), 5000)
    try { recorder.start() } catch (error) { fail(error) }
  })
}

export async function signClip(stream: MediaStream, signal: AbortSignal, ms = 3000) {
  const format = recorderFormat('video')
  if (!format) throw new Error(unsupportedVideo)
  const blob = await record(stream, format, ms, signal)
  const header = new Uint8Array(await blob.slice(0, 12).arrayBuffer())
  if (!blob.type.startsWith('video/mp4') || String.fromCharCode(...header.slice(4, 8)) !== 'ftyp')
    throw new Error(unsupportedVideo)
  return new File([blob], 'sign.mp4', { type: 'video/mp4' })
}

export async function speechWav(blob: Blob) {
  // Decode the actual container before mixing/resampling and encoding PCM16.
  try {
    const decoder = new OfflineAudioContext(1, 1, 16000)
    const audio = await decoder.decodeAudioData(await blob.arrayBuffer())
    if (!audio.length || audio.duration > 10) throw new Error()
    const mixer = new OfflineAudioContext(1, audio.length, 16000)
    const source = mixer.createBufferSource()
    source.buffer = audio
    source.connect(mixer.destination)
    source.start()
    const samples = (await mixer.startRendering()).getChannelData(0)
    const bytes = new ArrayBuffer(44 + samples.length * 2)
    const view = new DataView(bytes)
    const tag = (offset: number, value: string) => [...value].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)))
    tag(0, 'RIFF'); view.setUint32(4, bytes.byteLength - 8, true); tag(8, 'WAVE'); tag(12, 'fmt ')
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
    view.setUint32(24, 16000, true); view.setUint32(28, 32000, true)
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); tag(36, 'data')
    view.setUint32(40, samples.length * 2, true)
    samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * (s < 0 ? 32768 : 32767), true))
    return new File([bytes], 'speech.wav', { type: 'audio/wav' })
  } catch { throw new Error(unsupportedAudio) }
}

export async function snapshot(video: HTMLVideoElement | null) {
  if (!video || !video.videoWidth || video.readyState < 2) throw new Error('انتظر ظهور معاينة الكاميرا ثم حاول مجدداً.')
  const canvas = document.createElement('canvas')
  const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight))
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('تعذّر التقاط الصورة.')
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.8))
  if (!blob?.size || blob.type !== 'image/jpeg') throw new Error('تعذّر إنشاء صورة JPEG.')
  return new File([blob], 'scene.jpg', {type: 'image/jpeg'})
}
