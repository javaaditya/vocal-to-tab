export type Theme = 'light' | 'dark'
export type NotationMode = 'tab' | 'score' | 'both'
export type LayoutName = 'horizontal' | 'page'

export type RememberedSettings = {
  zoom: number
  layout: LayoutName
  notation: NotationMode
  speed: number
  volume: number
  metronome: boolean
  countIn: boolean
}

export type RecentSong = {
  id: string
  filename: string
  preset: string
  instrument: string
  transpose: number
  key: string | null
  bpm: number | null
  notes: number
  timestamp: number
  job_id: string | null
  variant: string | null
  demo: boolean
}

export type ShareParams = {
  theme: Theme
  notation: NotationMode
  layout: LayoutName
  zoom: number
  speed: number
  volume: number
  metronome: boolean
  countIn: boolean
  mode: 'demo' | 'job'
  instrument: string
  transpose: number
  jobId: string | null
  variant: string | null
}

export const SETTINGS_KEY = 'vocal-to-tab-settings'
export const RECENT_KEY = 'vocal-to-tab-recent'
export const THEME_KEY = 'vocal-to-tab-theme'
export const MAX_RECENT = 10

export const DEFAULT_SETTINGS: RememberedSettings = {
  zoom: 0.9,
  layout: 'horizontal',
  notation: 'both',
  speed: 1.0,
  volume: 0.8,
  metronome: false,
  countIn: false,
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function stringIn<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  return typeof value === 'string' && (allowed as readonly string[]).includes(value)
    ? (value as T)
    : fallback
}

function boolOr(value: unknown, fallback: boolean): boolean {
  return typeof value === 'boolean' ? value : fallback
}

function numberOr(value: unknown, min: number, max: number, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? clamp(value, min, max) : fallback
}

export function initialTheme(): Theme {
  try {
    return localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

/** Load remembered practice/display settings with strict bounds checking. */
export function loadSettings(): RememberedSettings {
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}')
    const data = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
    return {
      zoom: Math.round(numberOr(data.zoom, 0.5, 2.0, DEFAULT_SETTINGS.zoom) * 10) / 10,
      layout: stringIn(data.layout, ['horizontal', 'page'] as const, DEFAULT_SETTINGS.layout),
      notation: stringIn(data.notation, ['tab', 'score', 'both'] as const, DEFAULT_SETTINGS.notation),
      speed: Math.round(numberOr(data.speed, 0.25, 1.5, DEFAULT_SETTINGS.speed) * 100) / 100,
      volume: Math.round(numberOr(data.volume, 0, 1, DEFAULT_SETTINGS.volume) * 100) / 100,
      metronome: boolOr(data.metronome, DEFAULT_SETTINGS.metronome),
      countIn: boolOr(data.countIn, DEFAULT_SETTINGS.countIn),
    }
  } catch {
    return { ...DEFAULT_SETTINGS }
  }
}

export function saveSettings(settings: RememberedSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings))
  } catch {
    // storage disabled — settings still apply for this session
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object'
}

export function loadRecent(): RecentSong[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]')
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter((item): item is RecentSong => {
        if (!isRecord(item)) return false
        return (
          typeof item.id === 'string' &&
          typeof item.filename === 'string' &&
          typeof item.timestamp === 'number'
        )
      })
      .map((item) => ({
        ...item,
        preset: typeof item.preset === 'string' ? item.preset : 'clean',
        instrument: typeof item.instrument === 'string' ? item.instrument : '27',
        transpose: typeof item.transpose === 'number' ? clamp(Math.round(item.transpose), -24, 24) : 0,
        key: typeof item.key === 'string' ? item.key : null,
        bpm: typeof item.bpm === 'number' ? item.bpm : null,
        notes: typeof item.notes === 'number' ? item.notes : 0,
        job_id: typeof item.job_id === 'string' ? item.job_id : null,
        variant: typeof item.variant === 'string' ? item.variant : null,
        demo: item.demo === true,
      }))
      .slice(0, MAX_RECENT)
  } catch {
    return []
  }
}

export function recordRecent(entries: RecentSong[], next: RecentSong): RecentSong[] {
  const merged = [next, ...entries.filter((entry) => entry.id !== next.id)].slice(0, MAX_RECENT)
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(merged))
  } catch {
    // storage disabled — recent list still works for this session
  }
  return merged
}

export function removeRecent(entries: RecentSong[], id: string): RecentSong[] {
  const next = entries.filter((entry) => entry.id !== id)
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(next))
  } catch {
    // storage disabled
  }
  return next
}

export function clearRecentStorage(): void {
  try {
    localStorage.removeItem(RECENT_KEY)
  } catch {
    // storage disabled
  }
}

const HEX_JOB = /^[0-9a-f]{16,64}$/i
const HEX_VARIANT = /^[0-9a-f]{16}$/i
const SHARE_KEYS = [
  's',
  'theme',
  'notation',
  'layout',
  'zoom',
  'speed',
  'vol',
  'metro',
  'countin',
  'mode',
  'inst',
  'tr',
  'job',
  'var',
]

function numParam(params: URLSearchParams, key: string): number | null {
  const raw = params.get(key)
  if (raw === null || raw.trim() === '') return null
  const value = Number(raw)
  return Number.isFinite(value) ? value : null
}

/** Safely parse and clamp share-link query params; returns null when none are present. */
export function parseShareParams(search: string): ShareParams | null {
  const params = new URLSearchParams(search)
  if (!SHARE_KEYS.some((key) => params.has(key))) return null

  const theme = params.get('theme')
  const notation = params.get('notation')
  const layout = params.get('layout')
  const mode = params.get('mode')
  const inst = numParam(params, 'inst')
  const tr = numParam(params, 'tr')
  const job = params.get('job')
  const variant = params.get('var')

  return {
    theme: theme === 'dark' || theme === 'light' ? theme : initialTheme(),
    notation: notation === 'tab' || notation === 'score' || notation === 'both' ? notation : DEFAULT_SETTINGS.notation,
    layout: layout === 'page' || layout === 'horizontal' ? layout : DEFAULT_SETTINGS.layout,
    zoom: Math.round(clamp(numParam(params, 'zoom') ?? DEFAULT_SETTINGS.zoom, 0.5, 2.0) * 10) / 10,
    speed: Math.round(clamp(numParam(params, 'speed') ?? DEFAULT_SETTINGS.speed, 0.25, 1.5) * 100) / 100,
    volume: Math.round(clamp(numParam(params, 'vol') ?? DEFAULT_SETTINGS.volume, 0, 1) * 100) / 100,
    metronome: params.get('metro') === '1',
    countIn: params.get('countin') === '1',
    mode: mode === 'job' || mode === 'demo' ? mode : 'demo',
    instrument: inst !== null && Number.isInteger(inst) && inst >= 0 && inst <= 127 ? String(inst) : '27',
    transpose: tr !== null ? clamp(Math.round(tr), -24, 24) : 0,
    jobId: job && HEX_JOB.test(job) ? job.toLowerCase() : null,
    variant: variant && HEX_VARIANT.test(variant) ? variant.toLowerCase() : null,
  }
}

/** Build a canonical share URL from current view/practice settings and song identity. */
export function buildShareUrl(state: ShareParams, baseUrl: string): string {
  const url = new URL(baseUrl)
  const p = new URLSearchParams()
  p.set('s', '1')
  p.set('theme', state.theme)
  p.set('notation', state.notation)
  p.set('layout', state.layout)
  p.set('zoom', String(state.zoom))
  p.set('speed', String(state.speed))
  p.set('vol', String(state.volume))
  p.set('metro', state.metronome ? '1' : '0')
  p.set('countin', state.countIn ? '1' : '0')
  p.set('mode', state.mode)
  p.set('inst', state.instrument)
  p.set('tr', String(state.transpose))
  if (state.mode === 'job' && state.jobId) {
    p.set('job', state.jobId)
    if (state.variant) p.set('var', state.variant)
  }
  return `${url.origin}${url.pathname}?${p.toString()}`
}

export function formatTimestamp(ms: number): string {
  const date = new Date(ms)
  if (Number.isNaN(date.getTime())) return 'UNKNOWN'
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}
