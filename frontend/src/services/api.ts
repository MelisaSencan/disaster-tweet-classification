import { useEffect, useState } from 'react'

const base = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

export const apiUrl = (path: string) => `${base}/api/${path}`

export async function api<T>(path: string, signal?: AbortSignal, body?: object): Promise<T> {
  const response = await fetch(apiUrl(path), {
    signal,
    ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}),
  })
  if (!response.ok) {
    const failure = await response.json().catch(() => null)
    throw new Error(typeof failure?.detail === 'string' ? failure.detail : 'The research service is unavailable.')
  }
  return response.json()
}

export function useApi<T>(path: string) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    api<T>(path, controller.signal).then(setData).catch((cause: Error) => {
      if (cause.name !== 'AbortError') setError(cause.message)
    })
    return () => controller.abort()
  }, [path, attempt])
  return { data, error, retry: () => { setError(''); setAttempt(attempt + 1) } }
}
