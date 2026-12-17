import { useEffect, useRef, useState } from 'react'

export function useAction<T>() {
  const active = useRef<AbortController | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<T | null>(null)
  useEffect(() => () => active.current?.abort(), [])
  function clear() {
    active.current?.abort()
    setResult(null)
    setError('')
    setBusy(false)
  }
  async function run(action: (signal: AbortSignal) => Promise<T>) {
    clear()
    const controller = new AbortController()
    active.current = controller
    setBusy(true)
    try {
      const data = await action(controller.signal)
      if (!controller.signal.aborted) setResult(data)
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'تعذّر إكمال الطلب.')
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  return { busy, error, result, run, clear }
}
