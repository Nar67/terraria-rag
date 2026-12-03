import { useEffect, useState } from 'react'
import type { Mode } from './api'

export interface Settings {
  agent: boolean
  reasoning: 'default' | 'on' | 'off'
  mode: Mode
  k: number
  compare: boolean
}

export const DEFAULTS: Settings = { agent: true, reasoning: 'default', mode: 'hybrid', k: 8, compare: false }

/** A value kept in localStorage, so settings and recent questions survive a reload. */
export function useStored<T>(key: string, initial: T): [T, (v: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key)
      return raw ? { ...initial, ...JSON.parse(raw) } : initial
    } catch {
      return initial
    }
  })
  useEffect(() => localStorage.setItem(key, JSON.stringify(value)), [key, value])
  return [value, setValue]
}

export function useRecent(max = 6): [string[], (q: string) => void] {
  const [recent, setRecent] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('recent') ?? '[]')
    } catch {
      return []
    }
  })
  const add = (q: string) => {
    const next = [q, ...recent.filter(r => r.toLowerCase() !== q.toLowerCase())].slice(0, max)
    setRecent(next)
    localStorage.setItem('recent', JSON.stringify(next))
  }
  return [recent, add]
}
