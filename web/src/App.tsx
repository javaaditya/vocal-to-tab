import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import * as alphaTab from '@coderline/alphatab'
import { ErrorBoundary } from './ErrorBoundary'
import { Fretboard, type ActiveNote } from './Fretboard'
import { RecentDrawer } from './RecentDrawer'
import { ShortcutHelp } from './ShortcutHelp'
import { TexEditor } from './TexEditor'
import { parseSheetMeta, replaceInstrumentDirective, transposeDemoTex } from './alphatex'
import {
  THEME_KEY,
  buildShareUrl,
  clearRecentStorage,
  initialTheme,
  loadRecent,
  loadSettings,
  parseShareParams,
  recordRecent,
  removeRecent,
  saveSettings,
  type LayoutName,
  type NotationMode,
  type RecentSong,
  type ShareParams,
  type Theme,
} from './session'

type Stage =
  | 'loading-soundfont'
  | 'uploading'
  | 'transcribing'
  | 'loading-tex'
  | 'rendering'
  | 'ready'
  | 'cancelled'
  | 'error'
type ExportFormat = 'tex' | 'mid' | 'gp3' | 'mp3'

type Stats = {
  notes: number
  bpm: number | null
  key: string | null
  suggested_transpose: number
  preset: string
  instrument: string
}

type TranscribeResponse = {
  filename: string
  alphatex: string
  stats: Stats
  job_id: string
  variant: string | null
  instrument?: string
}

type RenderResponse = {
  alphatex: string
  stats: Stats
  job_id: string
  variant: string
  instrument: string
  transpose: number
}

type BaseResult = {
  alphatex: string
  stats: Stats | null
  job_id: string | null
  variant: string | null
  instrument: string
}

type SavedLoop = { id: string; label: string; startTick: number; endTick: number }
type LoopRange = { startTick: number; endTick: number }

const LOOP_PREFIX = 'vocal-to-tab-loops:'
const MAX_FILE_BYTES = 50 * 1024 * 1024
const ALLOWED_EXTENSIONS = ['.mp3', '.wav', '.flac']
const SPEED_PRESETS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
const SEEK_RESOLUTION = 1000
const MIN_SCALE = 0.5
const MAX_SCALE = 2.0
const SCALE_STEP = 0.1
const EXPORT_FORMATS: ExportFormat[] = ['tex', 'mid', 'gp3', 'mp3']
const POST_INSTRUMENTS = [
  { program: '27', label: 'Clean' },
  { program: '25', label: 'Steel' },
  { program: '29', label: 'Overdrive' },
]

const DEMO_TEX = [
  '\\title "Tape Demo - Orange Blip"',
  '\\tempo 112',
  '\\ks C',
  '\\tuning E4 B3 G3 D3 A2 E2',
  '\\instrument 27',
  '.',
  '\\ts (4 4)',
  '5.3 7.3 8.3 7.3 | 5.3 4.2 5.2 7.2 | 8.3 7.3 5.3 3.3 | 2.2 4.2 5.2 7.2 |',
  '8.3{v} 7.3 5.3 7.3 | 9.3 8.3 7.3 5.3 | 4.2{h} 5.2 7.2 5.2 | 3.3 5.3 4.3 2.3 |',
].join('\n')

const STAGE_LABELS: Record<Stage, string> = {
  'loading-soundfont': 'Loading soundfont…',
  uploading: 'Uploading audio…',
  transcribing: 'Transcribing with GAME…',
  'loading-tex': 'Loading AlphaTex…',
  rendering: 'Rendering tab…',
  ready: 'READY',
  cancelled: 'CANCELLED',
  error: 'ERROR',
}

function alphaTexErrorText(err: unknown): string {
  const inner =
    err && typeof err === 'object' && 'cause' in err
      ? ((err as { cause?: unknown }).cause ?? err)
      : err
  if (inner instanceof alphaTab.importer.AlphaTexErrorWithDiagnostics) {
    const errors = [...inner.iterateDiagnostics()].filter(
      (diag) => diag.severity === alphaTab.importer.alphaTex.AlphaTexDiagnosticsSeverity.Error
    )
    if (errors.length > 0) {
      return errors
        .slice(0, 3)
        .map((diag) => `Line ${diag.start?.line ?? '?'}: ${diag.message}`)
        .join(' · ')
    }
  }
  return err instanceof Error ? err.message : String(err)
}

function validateAlphaTex(tex: string, settings: alphaTab.Settings): string | null {
  try {
    const importer = new alphaTab.importer.AlphaTexImporter()
    importer.initFromString(tex, settings)
    importer.readScore()
    return null
  } catch (err) {
    return alphaTexErrorText(err)
  }
}

function notationColors(theme: Theme) {
  const dark = theme === 'dark'
  return {
    staffLineColor: dark ? '#5a5147' : '#b8b0a2',
    barSeparatorColor: dark ? '#f3efe6' : '#171512',
    barNumberColor: '#ff5a1f',
    mainGlyphColor: dark ? '#f3efe6' : '#171512',
    secondaryGlyphColor: dark ? '#a49c8f' : '#6b645a',
    scoreInfoColor: dark ? '#f3efe6' : '#171512',
  }
}

function staveProfileFor(mode: NotationMode): alphaTab.StaveProfile {
  if (mode === 'tab') return alphaTab.StaveProfile.Tab
  if (mode === 'score') return alphaTab.StaveProfile.Score
  return alphaTab.StaveProfile.ScoreTab
}

function layoutModeFor(name: LayoutName): alphaTab.LayoutMode {
  return name === 'page' ? alphaTab.LayoutMode.Page : alphaTab.LayoutMode.Horizontal
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00'
  const total = Math.floor(seconds)
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

function formatBytes(bytes: number): string {
  return bytes < 1024 * 1024
    ? `${(bytes / 1024).toFixed(0)} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function demoStats(tex: string): Stats {
  return { ...parseSheetMeta(tex), suggested_transpose: 0, preset: 'demo', instrument: '27' }
}

function keyLabel(raw: string | null | undefined): string {
  if (!raw) return 'N/A'
  if (raw === 'N/A') return raw
  return raw.endsWith('minor') ? `${raw.slice(0, -5)} minor` : `${raw} major`
}

function loadSavedLoops(songKey: string): SavedLoop[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(LOOP_PREFIX + songKey) ?? '[]')
    return Array.isArray(parsed) ? (parsed as SavedLoop[]) : []
  } catch {
    return []
  }
}

function sameNotes(a: ActiveNote[], b: ActiveNote[]): boolean {
  if (a.length !== b.length) return false
  return a.every((note, idx) => note.string === b[idx].string && note.fret === b[idx].fret)
}

export default function App() {
  // Persisted settings and share-link params are resolved once at startup (share link wins).
  const boot = useMemo(() => {
    const remembered = loadSettings()
    const share = parseShareParams(window.location.search)
    return {
      theme: share?.theme ?? initialTheme(),
      settings: {
        zoom: share?.zoom ?? remembered.zoom,
        layout: share?.layout ?? remembered.layout,
        notation: share?.notation ?? remembered.notation,
        speed: share?.speed ?? remembered.speed,
        volume: share?.volume ?? remembered.volume,
        metronome: share?.metronome ?? remembered.metronome,
        countIn: share?.countIn ?? remembered.countIn,
      },
      share,
    }
  }, [])

  const [theme, setTheme] = useState<Theme>(boot.theme)
  const [file, setFile] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [fileError, setFileError] = useState<string | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [duration, setDuration] = useState<number | null>(null)
  const [preset, setPreset] = useState('expressive')
  const [instrument, setInstrument] = useState('29')
  const [stage, setStage] = useState<Stage>('loading-soundfont')
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(boot.settings.speed)
  const [loopOn, setLoopOn] = useState(false)
  const [loopRange, setLoopRange] = useState<LoopRange | null>(null)
  const [countIn, setCountIn] = useState(boot.settings.countIn)
  const [metronome, setMetronome] = useState(boot.settings.metronome)
  const [volume, setVolume] = useState(boot.settings.volume)
  const [soundFontReady, setSoundFontReady] = useState(false)
  const [renderReady, setRenderReady] = useState(false)
  const [totalDuration, setTotalDuration] = useState<number | null>(null)
  const [stats, setStats] = useState<Stats | null>(() => demoStats(DEMO_TEX))
  const [isDemo, setIsDemo] = useState(true)
  const [alphatex, setAlphatex] = useState<string>(DEMO_TEX)

  // P1 state
  const [notationMode, setNotationMode] = useState<NotationMode>(boot.settings.notation)
  const [zoom, setZoom] = useState(boot.settings.zoom)
  const [layoutName, setLayoutName] = useState<LayoutName>(boot.settings.layout)
  const [postInstrument, setPostInstrument] = useState(boot.share?.instrument ?? '27')
  const [postTranspose, setPostTranspose] = useState(boot.share?.transpose ?? 0)
  const [renderingVariant, setRenderingVariant] = useState(false)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [activeVariant, setActiveVariant] = useState<string | null>(null)
  const [barCount, setBarCount] = useState(0)
  const [jumpBar, setJumpBar] = useState(1)
  const [currentBar, setCurrentBar] = useState(1)
  const [savedLoops, setSavedLoops] = useState<SavedLoop[]>(() => loadSavedLoops('demo'))
  const [loopLabel, setLoopLabel] = useState('')
  const [trainerOn, setTrainerOn] = useState(false)
  const [trainerStart, setTrainerStart] = useState(50)
  const [trainerStep, setTrainerStep] = useState(5)
  const [trainerTarget, setTrainerTarget] = useState(100)
  const [activeNotes, setActiveNotes] = useState<ActiveNote[]>([])
  const [helpOpen, setHelpOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const [exportBusy, setExportBusy] = useState<ExportFormat | null>(null)
  const [exportError, setExportError] = useState<string | null>(null)

  // P2 state
  const [recent, setRecent] = useState<RecentSong[]>(loadRecent)
  const [recentOpen, setRecentOpen] = useState(false)
  const [recentLoadingId, setRecentLoadingId] = useState<string | null>(null)
  const [recentError, setRecentError] = useState<string | null>(null)
  const [linkCopied, setLinkCopied] = useState(false)
  const [audioMode, setAudioMode] = useState<'synth' | 'original'>('synth')
  const [editorOpen, setEditorOpen] = useState(false)
  const [editorTex, setEditorTex] = useState(DEMO_TEX)
  const [editorDirty, setEditorDirty] = useState(false)
  const [editorError, setEditorError] = useState<string | null>(null)
  const [editorHistory, setEditorHistory] = useState<string[]>([DEMO_TEX])
  const [editorIndex, setEditorIndex] = useState(0)
  const [hasManualEdits, setHasManualEdits] = useState(false)

  const sharedJobRef = useRef<ShareParams | null>(
    boot.share?.mode === 'job' && boot.share.jobId ? boot.share : null
  )
  const audioModeRef = useRef(audioMode)
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const apiRef = useRef<alphaTab.AlphaTabApi | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const elapsedRef = useRef<HTMLSpanElement | null>(null)
  const seekRef = useRef<HTMLInputElement | null>(null)
  const rangeStartRef = useRef<number | null>(null)
  const loopOnRef = useRef(false)
  const loopRangeRef = useRef<LoopRange | null>(null)
  const speedRef = useRef(speed)
  const volumeRef = useRef(volume)
  const countInRef = useRef(countIn)
  const metronomeRef = useRef(metronome)
  const stageRef = useRef<Stage>('loading-soundfont')
  const themeRef = useRef(theme)
  const timerRef = useRef<number | null>(null)
  const baseResultRef = useRef<BaseResult>({
    alphatex: DEMO_TEX,
    stats: demoStats(DEMO_TEX),
    job_id: null,
    variant: null,
    instrument: '27',
  })
  const activeJobRef = useRef<string | null>(null)
  const activeVariantRef = useRef<string | null>(null)
  const lastAppliedRef = useRef(
    sharedJobRef.current
      ? `${sharedJobRef.current.instrument}|${sharedJobRef.current.transpose}`
      : '27|0'
  )
  const editTimerRef = useRef<number | null>(null)
  const barStartsRef = useRef<number[]>([])
  const trainerRef = useRef({ on: false, start: 50, step: 5, target: 100 })
  const didInitDisplayRef = useRef(false)

  themeRef.current = theme
  audioModeRef.current = audioMode
  loopOnRef.current = loopOn
  speedRef.current = speed
  volumeRef.current = volume
  countInRef.current = countIn
  metronomeRef.current = metronome
  trainerRef.current = { on: trainerOn, start: trainerStart, step: trainerStep, target: trainerTarget }

  const songKey = activeJobId ?? 'demo'

  const setStageTracked = useCallback((next: Stage) => {
    stageRef.current = next
    setStage(next)
  }, [])

  const updateLoopRange = useCallback((range: LoopRange | null) => {
    loopRangeRef.current = range
    setLoopRange(range)
  }, [])

  const loadTexIntoApi = useCallback((tex: string): boolean => {
    const api = apiRef.current
    if (!api) return false
    try {
      api.stop()
      api.tex(tex)
      api.playbackSpeed = speedRef.current
      api.masterVolume = audioModeRef.current === 'original' ? 0 : volumeRef.current
      api.countInVolume = countInRef.current ? 0.7 : 0
      api.metronomeVolume = metronomeRef.current ? 0.5 : 0
      api.isLooping = loopOnRef.current
      const range = loopRangeRef.current
      if (loopOnRef.current && range && api.endTick > 0) {
        const clamped = {
          startTick: Math.min(range.startTick, Math.max(0, api.endTick - 1)),
          endTick: Math.min(Math.max(range.endTick, range.startTick + 1), api.endTick),
        }
        api.playbackRange = clamped
        updateLoopRange(clamped)
      } else if (!loopOnRef.current) {
        api.playbackRange = null
      }
      return true
    } catch (err) {
      setRunError(`AlphaTab: ${err instanceof Error ? err.message : String(err)}`)
      return false
    }
  }, [updateLoopRange])

  const audioUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])
  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try {
      localStorage.setItem(THEME_KEY, theme)
    } catch {
      // storage disabled — theme still applies for this session
    }
  }, [theme])

  useEffect(() => {
    saveSettings({
      zoom,
      layout: layoutName,
      notation: notationMode,
      speed,
      volume,
      metronome,
      countIn,
    })
  }, [zoom, layoutName, notationMode, speed, volume, metronome, countIn])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    let api: alphaTab.AlphaTabApi
    try {
      api = new alphaTab.AlphaTabApi(container, {
        core: { tex: true, includeNoteBounds: true },
        display: {
          layoutMode: layoutModeFor(layoutName),
          staveProfile: staveProfileFor(notationMode),
          scale: zoom,
          resources: { ...notationColors(themeRef.current) },
        },
        player: {
          playerMode: alphaTab.PlayerMode.EnabledSynthesizer,
          soundFont: '/soundfont/sonivox.sf2',
          enablePlayer: true,
          enableCursor: true,
          enableUserInteraction: true,
          enableElementHighlighting: true,
          enableAnimatedBeatCursor: true,
          ...(scrollRef.current ? { scrollElement: scrollRef.current } : {}),
        },
      })
      api.playerStateChanged.on((args) => {
        if (audioModeRef.current === 'original') return
        setPlaying(args.state === alphaTab.synth.PlayerState.Playing)
      })
      api.soundFontLoad.on((args) => {
        setSoundFontReady(args.loaded >= args.total)
      })
      api.soundFontLoaded.on(() => {
        setSoundFontReady(true)
        if (stageRef.current === 'loading-soundfont') setStageTracked('ready')
      })
      api.renderStarted.on(() => {
        setRenderReady(false)
        setStageTracked('rendering')
      })
      api.renderFinished.on(() => {
        setRenderReady(true)
        setTotalDuration(api.endTime / 1000)
        setStageTracked(stageRef.current === 'error' || stageRef.current === 'cancelled' ? stageRef.current : 'ready')
      })
      api.scoreLoaded.on((score) => {
        barStartsRef.current = score.masterBars.map((bar) => bar.start)
        setBarCount(score.masterBars.length)
      })
      api.activeBeatsChanged.on((args) => {
        const notes: ActiveNote[] = args.activeBeats
          .flatMap((beat) => beat.notes)
          .filter((note) => !note.isDead && note.isVisible)
          .map((note) => ({ string: note.string, fret: note.fret }))
        setActiveNotes((prev) => (sameNotes(prev, notes) ? prev : notes))
      })
      api.playerFinished.on(() => {
        const trainer = trainerRef.current
        if (!trainer.on || !api.isLooping) return
        const next = Math.min(trainer.target, Math.round((api.playbackSpeed + trainer.step) * 100) / 100)
        api.playbackSpeed = next
        speedRef.current = next
        setSpeed(next)
        if (next >= trainer.target) {
          trainerRef.current = { ...trainer, on: false }
          setTrainerOn(false)
        }
      })
      api.error.on((err) => {
        setRunError(`AlphaTab: ${err.message}`)
        setStageTracked('error')
      })
      api.beatMouseDown.on((beat) => {
        if (loopOnRef.current) {
          rangeStartRef.current = beat.playbackStart
        } else {
          api.tickPosition = beat.playbackStart
        }
      })
      api.beatMouseMove.on((beat) => {
        const start = rangeStartRef.current
        if (start === null) return
        const a = Math.min(start, beat.playbackStart)
        const b = Math.max(start + 1, beat.playbackStart)
        const range = { startTick: a, endTick: b }
        api.playbackRange = range
        updateLoopRange(range)
      })
      api.beatMouseUp.on(() => {
        rangeStartRef.current = null
      })
      api.tex(DEMO_TEX)
      api.playbackSpeed = boot.settings.speed
      api.masterVolume = boot.settings.volume
      api.countInVolume = boot.settings.countIn ? 0.7 : 0
      api.metronomeVolume = boot.settings.metronome ? 0.5 : 0
    } catch (err) {
      setRunError(`Could not start AlphaTab: ${err instanceof Error ? err.message : String(err)}`)
      setStageTracked('error')
      return
    }
    apiRef.current = api

    const tick = () => {
      const current = apiRef.current
      if (current) {
        const positionMs = current.timePosition
        const totalMs = current.endTime
        if (elapsedRef.current) elapsedRef.current.textContent = formatTime(positionMs / 1000)
        if (seekRef.current && document.activeElement !== seekRef.current) {
          seekRef.current.value = String(
            totalMs > 0 ? Math.round((positionMs / totalMs) * SEEK_RESOLUTION) : 0
          )
        }
        // Approximate A/B sync: drive the sheet cursor from the local audio element.
        const audio = audioRef.current
        if (audioModeRef.current === 'original' && audio && !audio.paused) {
          const fallbackDuration = totalMs / 1000
          const audioDuration =
            Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : fallbackDuration
          const fraction = audioDuration > 0 ? audio.currentTime / audioDuration : 0
          const range = loopRangeRef.current
          if (loopOnRef.current && range && current.endTick > 0 && fraction * current.endTick >= range.endTick) {
            audio.currentTime = (range.startTick / current.endTick) * audioDuration
            current.tickPosition = range.startTick
          } else {
            current.timePosition = Math.max(0, Math.min(totalMs, fraction * totalMs))
          }
        }
        const starts = barStartsRef.current
        if (starts.length > 0) {
          const tickPos = current.tickPosition
          let bar = 1
          for (let i = 0; i < starts.length; i++) {
            if (starts[i] <= tickPos) bar = i + 1
            else break
          }
          setCurrentBar((prev) => (prev === bar ? prev : bar))
        }
      }
      timerRef.current = window.setTimeout(tick, 200)
    }
    timerRef.current = window.setTimeout(tick, 200)

    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current)
      try {
        api.destroy()
      } catch (err) {
        console.warn('AlphaTab destroy failed:', err)
      }
      apiRef.current = null
      try {
        container.innerHTML = ''
      } catch (err) {
        console.warn('AlphaTab host cleanup failed:', err)
      }
    }
  }, [setStageTracked, updateLoopRange])

  useEffect(() => {
    const api = apiRef.current
    if (!api) return
    if (!didInitDisplayRef.current) {
      didInitDisplayRef.current = true
      return
    }
    api.settings.display.staveProfile = staveProfileFor(notationMode)
    api.settings.display.layoutMode = layoutModeFor(layoutName)
    api.settings.display.scale = zoom
    api.settings.fillFromJson({ display: { resources: { ...notationColors(theme) } } })
    api.updateSettings()
    api.render()
  }, [theme, notationMode, zoom, layoutName])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      if (editTimerRef.current !== null) window.clearTimeout(editTimerRef.current)
    }
  }, [])

  useEffect(() => {
    const onBeforePrint = () => {
      const api = apiRef.current
      if (!api) return
      api.stop()
      api.settings.fillFromJson({ display: { resources: { ...notationColors('light') } } })
      api.updateSettings()
      api.render()
    }
    const onAfterPrint = () => {
      const api = apiRef.current
      if (!api) return
      api.settings.fillFromJson({ display: { resources: { ...notationColors(themeRef.current) } } })
      api.updateSettings()
      api.render()
    }
    window.addEventListener('beforeprint', onBeforePrint)
    window.addEventListener('afterprint', onAfterPrint)
    return () => {
      window.removeEventListener('beforeprint', onBeforePrint)
      window.removeEventListener('afterprint', onAfterPrint)
    }
  }, [])

  function validateFile(next: File | null): string | null {
    if (!next) return null
    const lower = next.name.toLowerCase()
    if (!ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
      return 'Unsupported file type. Please choose an .mp3, .wav, or .flac file.'
    }
    if (next.size === 0) return 'That file is empty. Choose a valid audio file.'
    if (next.size > MAX_FILE_BYTES) {
      return `File is ${formatBytes(next.size)} — maximum is ${formatBytes(MAX_FILE_BYTES)}.`
    }
    return null
  }

  function pickFile(next: File | null) {
    if (!next) return
    const problem = validateFile(next)
    setFileError(problem)
    setDuration(null)
    if (!problem) {
      setFile(next)
      setRunError(null)
      if (audioRef.current) audioRef.current.load()
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    pickFile(event.dataTransfer.files[0] ?? null)
  }

  const recordSong = useCallback((entry: Omit<RecentSong, 'id' | 'timestamp'>) => {
    const id = entry.job_id ?? 'demo'
    setRecent((prev) => recordRecent(prev, { ...entry, id, timestamp: Date.now() }))
  }, [])

  const syncEditorTo = useCallback((tex: string) => {
    setEditorTex(tex)
    setEditorHistory([tex])
    setEditorIndex(0)
    setEditorDirty(false)
    setEditorError(null)
    setHasManualEdits(false)
  }, [])

  const installResult = useCallback(
    (data: {
      alphatex: string
      stats: Stats
      job_id: string
      variant: string | null
      instrument: string
      transpose: number
      filename: string
      preset: string
    }) => {
      const base: BaseResult = {
        alphatex: data.alphatex,
        stats: data.stats,
        job_id: data.job_id,
        variant: data.variant,
        instrument: data.instrument,
      }
      baseResultRef.current = base
      activeJobRef.current = data.job_id
      activeVariantRef.current = data.variant
      lastAppliedRef.current = `${data.instrument}|${data.transpose}`
      loadTexIntoApi(data.alphatex)
      setActiveJobId(data.job_id)
      setActiveVariant(data.variant)
      setAlphatex(data.alphatex)
      setStats(data.stats)
      setPostInstrument(data.instrument)
      setPostTranspose(data.transpose)
      setSavedLoops(loadSavedLoops(data.job_id))
      updateLoopRange(null)
      setIsDemo(false)
      setRunError(null)
      setExportError(null)
      setRecentError(null)
      syncEditorTo(data.alphatex)
      recordSong({
        filename: data.filename,
        preset: data.preset,
        instrument: data.instrument,
        transpose: data.transpose,
        key: data.stats.key ?? null,
        bpm: data.stats.bpm ?? null,
        notes: data.stats.notes ?? 0,
        job_id: data.job_id,
        variant: data.variant,
        demo: false,
      })
    },
    [loadTexIntoApi, recordSong, syncEditorTo, updateLoopRange]
  )

  const restoreJob = useCallback(
    async (jobId: string, chosenInstrument: string, chosenTranspose: number, filename: string, chosenPreset: string) => {
      setRunError(null)
      setRecentError(null)
      setStageTracked('loading-tex')
      try {
        const response = await fetch(`/api/render/${jobId}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ instrument: chosenInstrument, transpose: chosenTranspose }),
        })
        const payload = await response.json()
        if (!response.ok) {
          throw new Error(payload.detail ?? `Render failed (${response.status})`)
        }
        const data = payload as RenderResponse
        installResult({
          alphatex: data.alphatex,
          stats: data.stats,
          job_id: data.job_id,
          variant: data.variant ?? null,
          instrument: data.instrument ?? chosenInstrument,
          transpose: data.transpose ?? chosenTranspose,
          filename,
          preset: chosenPreset,
        })
        setRecentOpen(false)
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err)
        const message = `This song is no longer available on the backend (job expired or server restarted). Re-upload the original audio to transcribe it again. (${detail})`
        setRecentError(message)
        setRunError(message)
        setStageTracked('ready')
      } finally {
        setRecentLoadingId(null)
      }
    },
    [installResult, setStageTracked]
  )

  useEffect(() => {
    const shared = sharedJobRef.current
    if (!shared?.jobId) return
    sharedJobRef.current = null
    void restoreJob(shared.jobId, shared.instrument, shared.transpose, 'Shared song', 'clean')
  }, [restoreJob])

  const submitTranscription = useCallback(
    async (selected: File, chosenPreset: string, chosenInstrument: string) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setRunError(null)
      setExportError(null)
      setStageTracked('uploading')
      const promoteTimer = window.setTimeout(() => {
        if (stageRef.current === 'uploading') setStageTracked('transcribing')
      }, 150)
      try {
        const body = new FormData()
        body.append('file', selected)
        body.append('preset', chosenPreset)
        body.append('instrument', chosenInstrument)
        const response = await fetch('/api/transcribe', {
          method: 'POST',
          body,
          signal: controller.signal,
        })
        const payload = await response.json()
        if (!response.ok) {
          throw new Error(payload.detail ?? `Request failed (${response.status})`)
        }
        window.clearTimeout(promoteTimer)
        setStageTracked('loading-tex')
        const data = payload as TranscribeResponse
        installResult({
          alphatex: data.alphatex,
          stats: data.stats,
          job_id: data.job_id,
          variant: data.variant ?? null,
          instrument: data.stats?.instrument ?? data.instrument ?? chosenInstrument,
          transpose: 0,
          filename: selected.name,
          preset: chosenPreset,
        })
      } catch (err) {
        if (controller.signal.aborted) {
          setStageTracked('cancelled')
          return
        }
        setRunError(err instanceof Error ? err.message : String(err))
        setStageTracked('error')
      } finally {
        window.clearTimeout(promoteTimer)
        if (abortRef.current === controller) abortRef.current = null
      }
    },
    [installResult, setStageTracked]
  )

  function generate(event: FormEvent) {
    event.preventDefault()
    if (!file || fileError) return
    void submitTranscription(file, preset, instrument)
  }

  function cancel() {
    abortRef.current?.abort()
    abortRef.current = null
    setStageTracked('cancelled')
  }

  const syncAudioFromApi = useCallback((play: boolean) => {
    const audio = audioRef.current
    const api = apiRef.current
    if (!audio || !api) return
    const fraction = api.endTime > 0 ? Math.max(0, Math.min(1, api.timePosition / api.endTime)) : 0
    const duration = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 0
    audio.currentTime = duration > 0 ? fraction * duration : Math.max(0, api.timePosition / 1000)
    audio.playbackRate = api.playbackSpeed
    if (play) {
      void audio.play().catch((err: unknown) => {
        setRunError(`Could not play original audio: ${err instanceof Error ? err.message : String(err)}`)
      })
    }
  }, [])

  const beginPlayback = useCallback(() => {
    if (audioModeRef.current === 'original' && audioRef.current) {
      syncAudioFromApi(true)
      setPlaying(true)
    } else {
      apiRef.current?.play()
    }
  }, [syncAudioFromApi])

  const pausePlayback = useCallback(() => {
    if (audioModeRef.current === 'original' && audioRef.current) {
      audioRef.current.pause()
      setPlaying(false)
    } else {
      apiRef.current?.pause()
    }
  }, [])

  const togglePlay = useCallback(() => {
    const api = apiRef.current
    if (!api) return
    if (audioModeRef.current === 'original') {
      if (audioRef.current && !audioRef.current.paused) pausePlayback()
      else beginPlayback()
      return
    }
    if (api.playerState === alphaTab.synth.PlayerState.Playing) api.pause()
    else api.play()
  }, [beginPlayback, pausePlayback])

  const stop = useCallback(() => {
    apiRef.current?.stop()
    const audio = audioRef.current
    if (audio) {
      audio.pause()
      try {
        audio.currentTime = 0
      } catch {
        // metadata not loaded yet
      }
    }
    setPlaying(false)
  }, [])

  const changeAudioMode = useCallback(
    (next: 'synth' | 'original') => {
      const api = apiRef.current
      const audio = audioRef.current
      audioModeRef.current = next
      setAudioMode(next)
      if (next === 'original') {
        api?.pause()
        if (api) api.masterVolume = 0
        syncAudioFromApi(playing)
      } else {
        audio?.pause()
        if (api) api.masterVolume = volumeRef.current
        setPlaying(api?.playerState === alphaTab.synth.PlayerState.Playing)
      }
    },
    [playing, syncAudioFromApi]
  )

  const changeSpeed = useCallback((value: number) => {
    const next = Math.max(0.25, Math.min(1.5, Math.round(value * 100) / 100))
    speedRef.current = next
    setSpeed(next)
    if (apiRef.current) apiRef.current.playbackSpeed = next
  }, [])

  const speedStep = useCallback(
    (delta: number) => changeSpeed(speedRef.current + delta),
    [changeSpeed]
  )

  const toggleLoop = useCallback(() => {
    const api = apiRef.current
    const next = !loopOnRef.current
    loopOnRef.current = next
    setLoopOn(next)
    if (!api) return
    api.isLooping = next
    if (!next) {
      api.playbackRange = null
      updateLoopRange(null)
    } else if (!loopRangeRef.current && api.endTick > 0) {
      const span = Math.min(api.endTick, 3840)
      const range = { startTick: 0, endTick: span }
      api.playbackRange = range
      updateLoopRange(range)
    }
  }, [updateLoopRange])

  const applyLoopRange = useCallback(
    (range: LoopRange, startPlayback = false) => {
      const api = apiRef.current
      if (!api || api.endTick <= 0) return
      const clamped = {
        startTick: Math.max(0, Math.min(range.startTick, Math.max(0, api.endTick - 1))),
        endTick: Math.min(Math.max(range.endTick, range.startTick + 1), api.endTick),
      }
      loopOnRef.current = true
      setLoopOn(true)
      api.isLooping = true
      api.playbackRange = clamped
      updateLoopRange(clamped)
      api.tickPosition = clamped.startTick
      if (startPlayback) beginPlayback()
    },
    [beginPlayback, updateLoopRange]
  )

  const clearLoopRange = useCallback(() => {
    const api = apiRef.current
    if (api) api.playbackRange = null
    updateLoopRange(null)
  }, [updateLoopRange])

  const toggleCountIn = () => {
    const next = !countInRef.current
    countInRef.current = next
    setCountIn(next)
    if (apiRef.current) apiRef.current.countInVolume = next ? 0.7 : 0
  }

  const toggleMetronome = useCallback(() => {
    const next = !metronomeRef.current
    metronomeRef.current = next
    setMetronome(next)
    if (apiRef.current) apiRef.current.metronomeVolume = next ? 0.5 : 0
  }, [])

  const changeVolume = (value: number) => {
    volumeRef.current = value
    setVolume(value)
    if (apiRef.current && audioModeRef.current !== 'original') apiRef.current.masterVolume = value
  }

  function seekToFraction(fraction: number) {
    const api = apiRef.current
    if (!api) return
    const ms = Math.max(0, Math.min(api.endTime || 0, fraction * (api.endTime || 0)))
    api.timePosition = ms
    const audio = audioRef.current
    if (audio && Number.isFinite(audio.duration) && audio.duration > 0 && api.endTime > 0) {
      audio.currentTime = Math.max(0, Math.min(audio.duration, (ms / api.endTime) * audio.duration))
    }
  }

  function onSeekPointerDown(event: ReactPointerEvent<HTMLInputElement>) {
    if (!loopOnRef.current || !apiRef.current) return
    const fraction = Number(event.currentTarget.value) / SEEK_RESOLUTION
    const startTick = Math.round(fraction * apiRef.current.endTick)
    rangeStartRef.current = startTick
  }

  function onSeekChange(event: ChangeEvent<HTMLInputElement>) {
    const api = apiRef.current
    if (!api) return
    const fraction = Number(event.target.value) / SEEK_RESOLUTION
    const start = rangeStartRef.current
    if (loopOnRef.current && start !== null) {
      const endTick = Math.max(start + 1, Math.round(fraction * api.endTick))
      const range = { startTick: Math.min(start, endTick), endTick: Math.max(start + 1, endTick) }
      api.playbackRange = range
      updateLoopRange(range)
    } else {
      seekToFraction(fraction)
    }
  }

  function onSeekPointerUp() {
    rangeStartRef.current = null
  }

  const jumpToBar = useCallback((bar: number) => {
    const api = apiRef.current
    const starts = barStartsRef.current
    if (!api || starts.length === 0) return
    const idx = Math.max(0, Math.min(starts.length - 1, bar - 1))
    api.tickPosition = starts[idx]
    const audio = audioRef.current
    if (audio && Number.isFinite(audio.duration) && audio.duration > 0 && api.endTick > 0) {
      audio.currentTime = Math.max(
        0,
        Math.min(audio.duration, (starts[idx] / api.endTick) * audio.duration)
      )
    }
    setJumpBar(idx + 1)
    setCurrentBar(idx + 1)
  }, [])

  function stepBar(delta: number) {
    jumpToBar(Math.max(1, Math.min(barCount || 1, (jumpBar || 1) + delta)))
  }

  function loopCurrentBar() {
    const api = apiRef.current
    const starts = barStartsRef.current
    if (!api || starts.length === 0) return
    const idx = Math.max(0, Math.min(starts.length - 1, currentBar - 1))
    const endTick = idx + 1 < starts.length ? starts[idx + 1] : api.endTick
    applyLoopRange({ startTick: starts[idx], endTick })
  }

  function persistLoops(key: string, next: SavedLoop[]) {
    setSavedLoops(next)
    try {
      localStorage.setItem(LOOP_PREFIX + key, JSON.stringify(next))
    } catch {
      // storage disabled — loops remain available for this session
    }
  }

  function saveCurrentLoop() {
    if (!loopRange) return
    const label = loopLabel.trim() || `LOOP ${savedLoops.length + 1}`
    const entry: SavedLoop = {
      id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
      label: label.slice(0, 20),
      startTick: Math.round(loopRange.startTick),
      endTick: Math.round(loopRange.endTick),
    }
    persistLoops(songKey, [...savedLoops, entry])
    setLoopLabel('')
  }

  function deleteSavedLoop(id: string) {
    persistLoops(
      songKey,
      savedLoops.filter((item) => item.id !== id)
    )
  }

  function toggleTrainer() {
    const next = !trainerOn
    setTrainerOn(next)
    trainerRef.current = { ...trainerRef.current, on: next }
    if (!next) return
    changeSpeed(trainerStart / 100)
    const api = apiRef.current
    if (!api) return
    const range = loopRangeRef.current
    if (!range && api.endTick > 0) {
      const starts = barStartsRef.current
      const idx = Math.max(0, Math.min(starts.length - 1, currentBar - 1))
      const endTick = idx + 1 < starts.length ? starts[idx + 1] : api.endTick
      applyLoopRange({ startTick: starts[idx] ?? 0, endTick })
    } else if (range && !loopOnRef.current) {
      loopOnRef.current = true
      setLoopOn(true)
      api.isLooping = true
      api.playbackRange = range
    }
  }

  const loadDemo = useCallback(() => {
    const base: BaseResult = {
      alphatex: DEMO_TEX,
      stats: demoStats(DEMO_TEX),
      job_id: null,
      variant: null,
      instrument: '27',
    }
    baseResultRef.current = base
    activeJobRef.current = null
    activeVariantRef.current = null
    lastAppliedRef.current = '27|0'
    setActiveJobId(null)
    setActiveVariant(null)
    loadTexIntoApi(DEMO_TEX)
    setAlphatex(DEMO_TEX)
    setStats(demoStats(DEMO_TEX))
    setPostInstrument('27')
    setPostTranspose(0)
    setSavedLoops(loadSavedLoops('demo'))
    updateLoopRange(null)
    setIsDemo(true)
    setRunError(null)
    setExportError(null)
    setRecentError(null)
    syncEditorTo(DEMO_TEX)
    recordSong({
      filename: 'Tape Demo - Orange Blip',
      preset: 'demo',
      instrument: '27',
      transpose: 0,
      key: 'C',
      bpm: 112,
      notes: 32,
      job_id: null,
      variant: null,
      demo: true,
    })
    setStageTracked('rendering')
  }, [loadTexIntoApi, recordSong, setStageTracked, syncEditorTo, updateLoopRange])

  const applyPostEdits = useCallback(
    async (nextInstrument: string, nextTranspose: number) => {
      const job = activeJobRef.current
      if (!job) {
        const tex = transposeDemoTex(replaceInstrumentDirective(DEMO_TEX, nextInstrument), nextTranspose)
        loadTexIntoApi(tex)
        setAlphatex(tex)
        setStats(demoStats(tex))
        syncEditorTo(tex)
        return
      }
      setRenderingVariant(true)
      setRunError(null)
      try {
        const response = await fetch(`/api/render/${job}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ instrument: nextInstrument, transpose: nextTranspose }),
        })
        const payload = await response.json()
        if (!response.ok) {
          throw new Error(payload.detail ?? `Render failed (${response.status})`)
        }
        const data = payload as RenderResponse
        activeVariantRef.current = data.variant ?? null
        setActiveVariant(data.variant ?? null)
        loadTexIntoApi(data.alphatex)
        setAlphatex(data.alphatex)
        setStats(data.stats)
        syncEditorTo(data.alphatex)
      } catch (err) {
        setRunError(err instanceof Error ? err.message : String(err))
      } finally {
        setRenderingVariant(false)
      }
    },
    [loadTexIntoApi, syncEditorTo]
  )

  useEffect(() => {
    const key = `${postInstrument}|${postTranspose}`
    if (key === lastAppliedRef.current) return
    if (editTimerRef.current !== null) window.clearTimeout(editTimerRef.current)
    editTimerRef.current = window.setTimeout(() => {
      lastAppliedRef.current = key
      void applyPostEdits(postInstrument, postTranspose)
    }, activeJobRef.current ? 260 : 0)
    return () => {
      if (editTimerRef.current !== null) window.clearTimeout(editTimerRef.current)
    }
  }, [postInstrument, postTranspose, applyPostEdits])

  function resetPostEdits() {
    const base = baseResultRef.current
    lastAppliedRef.current = `${base.instrument}|0`
    setPostInstrument(base.instrument)
    setPostTranspose(0)
    activeVariantRef.current = base.variant
    setActiveVariant(base.variant)
    loadTexIntoApi(base.alphatex)
    setAlphatex(base.alphatex)
    setStats(base.stats)
    syncEditorTo(base.alphatex)
    setRunError(null)
  }

  function downloadBlob(text: string, filename: string) {
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
    URL.revokeObjectURL(url)
  }

  async function exportFormat(fmt: ExportFormat) {
    setExportError(null)
    if (fmt === 'tex') {
      downloadBlob(alphatex, isDemo ? 'tape-demo.tex' : (file?.name.replace(/\.[^.]+$/, '') ?? 'vocal-to-tab') + '.tex')
      return
    }
    const job = activeJobRef.current
    if (!job) return
    setExportBusy(fmt)
    try {
      const variant = activeVariantRef.current
      const query = variant ? `?variant=${encodeURIComponent(variant)}` : ''
      const response = await fetch(`/api/export/${job}/${fmt}${query}`, { method: 'POST' })
      const payload = await response.json()
      if (!response.ok) {
        throw new Error(payload.detail ?? `Export failed (${response.status})`)
      }
      const link = document.createElement('a')
      link.href = payload.url
      link.download = payload.filename
      document.body.appendChild(link)
      link.click()
      link.remove()
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err))
    } finally {
      setExportBusy(null)
    }
  }

  async function writeClipboard(text: string) {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const area = document.createElement('textarea')
      area.value = text
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      document.execCommand('copy')
      area.remove()
    }
  }

  async function copyTex() {
    await writeClipboard(alphatex)
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1800)
  }

  function printSheet() {
    window.print()
  }

  function commitTex(tex: string): boolean {
    const api = apiRef.current
    if (!api) {
      setEditorError('AlphaTab is not ready.')
      return false
    }
    const problem = validateAlphaTex(tex, api.settings)
    if (problem) {
      setEditorError(`AlphaTex error: ${problem}`)
      return false
    }
    try {
      if (!loadTexIntoApi(tex)) {
        setEditorError('AlphaTab could not render this AlphaTex.')
        return false
      }
    } catch (err) {
      setEditorError(`AlphaTex error: ${alphaTexErrorText(err)}`)
      return false
    }
    setAlphatex(tex)
    setStats((prev) => ({ ...(prev ?? demoStats(tex)), ...parseSheetMeta(tex) }))
    setEditorError(null)
    setHasManualEdits(true)
    return true
  }

  function toggleEditor() {
    if (!editorOpen) {
      setEditorTex(alphatex)
      setEditorHistory([alphatex])
      setEditorIndex(0)
      setEditorDirty(false)
      setEditorError(null)
    }
    setEditorOpen((open) => !open)
  }

  function applyEditorTex() {
    if (!editorDirty) return
    if (!commitTex(editorTex)) return
    const nextHistory = [...editorHistory.slice(0, editorIndex + 1), editorTex].slice(-40)
    setEditorHistory(nextHistory)
    setEditorIndex(nextHistory.length - 1)
    setEditorDirty(false)
  }

  function moveEditorHistory(delta: number) {
    const target = editorIndex + delta
    const tex = editorHistory[target]
    if (tex === undefined) return
    if (!commitTex(tex)) return
    setEditorIndex(target)
    setEditorTex(tex)
    setEditorDirty(false)
  }

  function resetEditor() {
    const base = baseResultRef.current.alphatex
    if (!commitTex(base)) return
    setEditorHistory([base])
    setEditorIndex(0)
    setEditorTex(base)
    setEditorDirty(false)
    setHasManualEdits(false)
  }

  function handleLoadRecent(entry: RecentSong) {
    setRecentError(null)
    if (entry.demo) {
      loadDemo()
      if (entry.instrument !== '27' || entry.transpose !== 0) {
        setPostInstrument(entry.instrument)
        setPostTranspose(entry.transpose)
      }
      setRecentOpen(false)
      return
    }
    if (!entry.job_id) {
      setRecentError('No backend job ID saved for this song. Re-upload the audio to transcribe it again.')
      return
    }
    setRecentLoadingId(entry.id)
    void restoreJob(entry.job_id, entry.instrument, entry.transpose, entry.filename, entry.preset)
  }

  const shareState = useMemo<ShareParams>(
    () => ({
      theme,
      notation: notationMode,
      layout: layoutName,
      zoom,
      speed,
      volume,
      metronome,
      countIn,
      mode: isDemo ? 'demo' : 'job',
      instrument: postInstrument,
      transpose: postTranspose,
      jobId: activeJobId,
      variant: activeVariant,
    }),
    [
      theme,
      notationMode,
      layoutName,
      zoom,
      speed,
      volume,
      metronome,
      countIn,
      isDemo,
      postInstrument,
      postTranspose,
      activeJobId,
      activeVariant,
    ]
  )

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        window.history.replaceState(null, '', buildShareUrl(shareState, window.location.href))
      } catch {
        // history API unavailable — COPY LINK still builds a URL directly
      }
    }, 250)
    return () => window.clearTimeout(timer)
  }, [shareState])

  async function copyLink() {
    await writeClipboard(buildShareUrl(shareState, window.location.href))
    setLinkCopied(true)
    window.setTimeout(() => setLinkCopied(false), 1800)
  }

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.ctrlKey || event.metaKey || event.altKey) return
      const target = event.target as HTMLElement | null
      if (target && (target.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName))) {
        return
      }
      if (event.key === 'Escape') {
        setHelpOpen(false)
        setRecentOpen(false)
        return
      }
      if (event.key === '?') {
        event.preventDefault()
        setHelpOpen((open) => !open)
        return
      }
      if (helpOpen || recentOpen) return
      const api = apiRef.current
      if (!api) return
      const lower = event.key.toLowerCase()
      if (event.code === 'Space' && target?.tagName === 'BUTTON') return
      if (event.code === 'Space' || lower === 'k') {
        event.preventDefault()
        togglePlay()
      } else if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault()
        const delta = event.key === 'ArrowRight' ? 2000 : -2000
        const nextMs = Math.max(0, Math.min(api.endTime || 0, api.timePosition + delta))
        api.timePosition = nextMs
        const audio = audioRef.current
        if (audio && Number.isFinite(audio.duration) && audio.duration > 0 && api.endTime > 0) {
          audio.currentTime = Math.max(0, Math.min(audio.duration, (nextMs / api.endTime) * audio.duration))
        }
      } else if (lower === 'l') {
        toggleLoop()
      } else if (lower === 'm') {
        toggleMetronome()
      } else if (event.key === '+' || event.key === '=') {
        event.preventDefault()
        speedStep(0.05)
      } else if (event.key === '-') {
        event.preventDefault()
        speedStep(-0.05)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [helpOpen, recentOpen, speedStep, toggleLoop, toggleMetronome, togglePlay])

  const busy = stage === 'uploading' || stage === 'transcribing' || stage === 'loading-tex'
  const statusText = STAGE_LABELS[stage]
  const metaBpm = stats?.bpm ?? null
  const metaKey = keyLabel(stats?.key)
  const metaNotes = stats?.notes ?? null
  const metaTuning = isDemo ? parseSheetMeta(alphatex).tuning : 'E A D G B E'
  const canExportFile = !isDemo && activeJobId !== null
  const instrumentOptions = useMemo(() => {
    const options = [...POST_INSTRUMENTS]
    const baseInst = baseResultRef.current.instrument
    if (baseInst && !options.some((item) => item.program === baseInst)) {
      options.push({ program: baseInst, label: baseInst === '66' ? 'Tenor Sax' : `GM ${baseInst}` })
    }
    return options
  }, [alphatex])

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </div>
          <div>
            <p className="eyebrow">FIELD UNIT · VOCAL → GUITAR TAB</p>
            <h1>vocal-to-tab</h1>
          </div>
        </div>
        <div className="masthead-actions">
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={() => {
              setRecentError(null)
              setRecentOpen(true)
            }}
            aria-label={`Open recent songs, ${recent.length} saved`}
          >
            ◷ RECENT ({recent.length})
          </button>
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={() => setHelpOpen(true)}
            aria-label="Open keyboard shortcuts"
          >
            ? HELP
          </button>
          <button
            type="button"
            className={`theme-toggle${theme === 'dark' ? ' is-active' : ''}`}
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
          >
            {theme === 'light' ? '◐ DARK' : '☼ LIGHT'}
          </button>
        </div>
      </header>

      <p className="section-label"><span>01</span> INPUT / SOURCE</p>
      <section className="card input-card">
        <form onSubmit={generate}>
          <input
            ref={inputRef}
            className="hidden-input"
            type="file"
            accept=".mp3,.wav,.flac,audio/mpeg,audio/wav,audio/flac"
            onChange={(e) => pickFile(e.target.files?.[0] ?? null)}
          />
          <div
            className={`dropzone${dragging ? ' dragover' : ''}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <span className="dropzone-icon" aria-hidden="true">↓</span>
            <strong>{file ? file.name : 'DROP VOCAL STEM HERE'}</strong>
            <span className="dropzone-hint">
              {file
                ? `${formatBytes(file.size)} · ${duration !== null ? formatTime(duration) : 'reading duration…'}`
                : 'MP3 / WAV / FLAC · max 50 MB'}
            </span>
            <button
              type="button"
              className="chunky-btn secondary pick-btn"
              onClick={(e) => {
                e.stopPropagation()
                inputRef.current?.click()
              }}
            >
              CHOOSE FILE
            </button>
          </div>

          {fileError && <p className="inline-error" role="alert">{fileError}</p>}

          {audioUrl && (
            <div className="audio-preview">
              <span className="readout-label">PREVIEW</span>
              <audio ref={audioRef} controls src={audioUrl} preload="metadata"
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
                onPlay={() => {
                  if (audioModeRef.current === 'synth') {
                    audioModeRef.current = 'original'
                    setAudioMode('original')
                    apiRef.current?.pause()
                    if (apiRef.current) apiRef.current.masterVolume = 0
                  }
                  setPlaying(true)
                }}
                onPause={() => {
                  if (audioModeRef.current === 'original') setPlaying(false)
                }}
                onEnded={() => {
                  if (audioModeRef.current === 'original') setPlaying(false)
                }}
              />
            </div>
          )}

          <div className="controls">
            <div className="segmented" role="group" aria-label="Articulation preset">
              {['clean', 'expressive'].map((item) => (
                <button
                  key={item}
                  type="button"
                  className={`pill${preset === item ? ' is-active' : ''}`}
                  aria-pressed={preset === item}
                  onClick={() => setPreset(item)}
                >
                  {item.toUpperCase()}
                </button>
              ))}
            </div>
            <label className="field">
              INSTRUMENT
              <select value={instrument} onChange={(e) => setInstrument(e.target.value)}>
                <option value="29">29 · OVERDRIVEN</option>
                <option value="27">27 · CLEAN ELEC</option>
                <option value="66">66 · TENOR SAX</option>
              </select>
            </label>
            <div className="action-group">
              <button className="chunky-btn primary" type="submit" disabled={!file || !!fileError || busy}>
                {busy ? 'PROCESSING…' : 'GENERATE TAB'}
              </button>
              {busy && (
                <button className="chunky-btn secondary" type="button" onClick={cancel}>
                  CANCEL
                </button>
              )}
            </div>
          </div>
        </form>
      </section>

      <div className="status-strip" aria-live="polite">
        <span className={`led${stage === 'ready' ? ' led-ok' : stage === 'error' ? ' led-err' : ' led-busy'}`} />
        <span className="mono">{statusText}</span>
        {renderingVariant && <span className="mono accent-text">UPDATING SHEET…</span>}
        <span className="status-spacer" />
        <span className={`chip${soundFontReady ? ' chip-ok' : ''}`}>SF2 {soundFontReady ? 'OK' : '…'}</span>
        <span className={`chip${renderReady ? ' chip-ok' : ''}`}>RENDER {renderReady ? 'OK' : '…'}</span>
      </div>

      {runError && (
        <div className="error" role="alert">
          <span>{runError}</span>
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={() => {
              if (file && !fileError) void submitTranscription(file, preset, instrument)
              else setRunError(null)
            }}
          >
            RETRY
          </button>
        </div>
      )}

      <p className="section-label"><span>02</span> TAB SHEET / TRANSPORT</p>
      <ErrorBoundary>
        <section className="card sheet-card">
          <div className="transport" aria-label="Playback transport">
            <div className="transport-row">
              <button
                type="button"
                className={`chunky-btn primary transport-main${playing ? ' is-active' : ''}`}
                onClick={togglePlay}
                aria-label={playing ? 'Pause playback' : 'Play playback'}
                disabled={!renderReady}
              >
                {playing ? '❚❚ PAUSE' : '▶ PLAY'}
              </button>
              <button
                type="button"
                className="chunky-btn secondary"
                onClick={stop}
                aria-label="Stop playback"
                disabled={!renderReady}
              >
                ■ STOP
              </button>
              <div className="seek-group">
                <span ref={elapsedRef} className="mono time-readout">0:00</span>
                <input
                  ref={seekRef}
                  className="seek-slider"
                  type="range"
                  min={0}
                  max={SEEK_RESOLUTION}
                  step={1}
                  defaultValue={0}
                  aria-label="Seek playback position"
                  onPointerDown={onSeekPointerDown}
                  onChange={onSeekChange}
                  onPointerUp={onSeekPointerUp}
                  onPointerCancel={onSeekPointerUp}
                />
                <span className="mono time-readout muted">{totalDuration !== null ? formatTime(totalDuration) : '—:—'}</span>
              </div>
              <button
                type="button"
                className={`chunky-btn toggle${loopOn ? ' is-active' : ''}`}
                onClick={toggleLoop}
                aria-pressed={loopOn}
                aria-label="Toggle loop playback"
              >
                ↻ LOOP
              </button>
              {loopRange && (
                <button
                  type="button"
                  className="chunky-btn secondary range-clear"
                  onClick={clearLoopRange}
                  aria-label="Clear loop range"
                >
                  CLR
                </button>
              )}
            </div>

            <div className="transport-row secondary-row">
              <div className="segmented" role="group" aria-label="Playback speed">
                {SPEED_PRESETS.map((value) => (
                  <button
                    key={value}
                    type="button"
                    className={`pill${speed === value ? ' is-active' : ''}`}
                    aria-pressed={speed === value}
                    onClick={() => changeSpeed(value)}
                  >
                    {Math.round(value * 100)}%
                  </button>
                ))}
              </div>
              <button
                type="button"
                className={`chunky-btn toggle${countIn ? ' is-active' : ''}`}
                onClick={toggleCountIn}
                aria-pressed={countIn}
                aria-label="Toggle count-in"
              >
                COUNT-IN
              </button>
              <button
                type="button"
                className={`chunky-btn toggle${metronome ? ' is-active' : ''}`}
                onClick={toggleMetronome}
                aria-pressed={metronome}
                aria-label="Toggle metronome"
              >
                METRO
              </button>
              <label className="volume-control">
                <span className="mono">VOL {Math.round(volume * 100)}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={volume}
                  aria-label="Master volume"
                  onChange={(e) => changeVolume(Number(e.target.value))}
                />
              </label>
              {audioUrl && (
                <div className="ab-toggle" role="group" aria-label="A/B audio source">
                  <span className="readout-label">A/B</span>
                  <div className="segmented">
                    <button
                      type="button"
                      className={`pill${audioMode === 'synth' ? ' is-active' : ''}`}
                      aria-pressed={audioMode === 'synth'}
                      onClick={() => changeAudioMode('synth')}
                    >
                      SYNTH
                    </button>
                    <button
                      type="button"
                      className={`pill${audioMode === 'original' ? ' is-active' : ''}`}
                      aria-pressed={audioMode === 'original'}
                      onClick={() => changeAudioMode('original')}
                    >
                      ORIGINAL
                    </button>
                  </div>
                  <span className="mono ab-note" title="Quantized tab timing drifts from continuous vocal audio">
                    APPROX SYNC
                  </span>
                </div>
              )}
              <button
                type="button"
                className="chunky-btn secondary download-btn"
                onClick={() => void exportFormat('tex')}
              >
                ↓ .TEX
              </button>
            </div>
            {audioUrl && (
              <p className="ab-explain mono">
                A/B: SYNTH PLAYS ALPHATAB GUITAR · ORIGINAL MUTES SYNTH AND PLAYS LOCAL VOCAL AUDIO · APPROX SYNC ONLY (QUANTIZED TAB VS CONTINUOUS AUDIO)
              </p>
            )}
            {loopRange && (
              <p className="loop-readout mono">
                LOOP RANGE · {Math.round(loopRange.startTick)}–{Math.round(loopRange.endTick)} TICKS · DRAG SEEK BAR OR SHEET TO RESELECT
              </p>
            )}
          </div>

          <div className="sheet-meta">
            <span className={`tag${isDemo ? ' tag-demo' : ''}`}>{isDemo ? 'DEMO · TAPE 01' : 'TRANSCRIBED'}</span>
            {!isDemo && stats && (
              <span className="mono meta-values">
                {stats.notes} NOTES · {stats.bpm ? `${Math.round(stats.bpm)} BPM` : 'BPM N/A'} · {stats.key ?? 'KEY N/A'} · {stats.preset.toUpperCase()}
              </span>
            )}
            <span className="mono meta-values">BAR {currentBar}/{barCount || '—'}</span>
            {!isDemo && (
              <button type="button" className="text-btn" onClick={loadDemo}>
                LOAD DEMO
              </button>
            )}
          </div>

          <div ref={scrollRef} className="sheet-scroll">
            <div ref={containerRef} className="alphatab-host" />
          </div>

          <Fretboard activeNotes={activeNotes} />

          <p className="shortcuts mono">
            SPACE / K PLAY·PAUSE · ← / → SEEK 2S · L LOOP · M METRO · +/- SPEED · ? HELP · CLICK NOTE TO SEEK
          </p>
        </section>
      </ErrorBoundary>

      <p className="section-label"><span>03</span> PRACTICE / DISPLAY</p>
      <section className="card practice-card" aria-label="Practice and display controls">
        <div className="practice-grid">
          <div className="practice-block">
            <h2 className="block-title">NOTATION & LAYOUT</h2>
            <div className="practice-row">
              <span className="readout-label">VIEW</span>
              <div className="segmented" role="group" aria-label="Notation mode">
                {([
                  ['tab', 'TAB ONLY'],
                  ['score', 'SCORE ONLY'],
                  ['both', 'BOTH'],
                ] as Array<[NotationMode, string]>).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    className={`pill${notationMode === mode ? ' is-active' : ''}`}
                    aria-pressed={notationMode === mode}
                    onClick={() => setNotationMode(mode)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <div className="practice-row">
              <span className="readout-label">LAYOUT</span>
              <div className="segmented" role="group" aria-label="Sheet layout">
                {([
                  ['horizontal', 'HORIZONTAL'],
                  ['page', 'PAGE'],
                ] as Array<[LayoutName, string]>).map(([name, label]) => (
                  <button
                    key={name}
                    type="button"
                    className={`pill${layoutName === name ? ' is-active' : ''}`}
                    aria-pressed={layoutName === name}
                    onClick={() => setLayoutName(name)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="stepper" role="group" aria-label="Zoom control">
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => setZoom((z) => Math.max(MIN_SCALE, Math.round((z - SCALE_STEP) * 10) / 10))}
                  aria-label="Zoom out"
                  disabled={zoom <= MIN_SCALE}
                >
                  −
                </button>
                <span className="mono stepper-readout">{Math.round(zoom * 100)}%</span>
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => setZoom((z) => Math.min(MAX_SCALE, Math.round((z + SCALE_STEP) * 10) / 10))}
                  aria-label="Zoom in"
                  disabled={zoom >= MAX_SCALE}
                >
                  +
                </button>
              </div>
            </div>
          </div>

          <div className="practice-block">
            <h2 className="block-title">INSTRUMENT & TRANSPOSE</h2>
            <div className="practice-row">
              <span className="readout-label">INSTRUMENT</span>
              <div className="segmented" role="group" aria-label="Post-transcription instrument">
                {instrumentOptions.map((item) => (
                  <button
                    key={item.program}
                    type="button"
                    className={`pill${postInstrument === item.program ? ' is-active' : ''}`}
                    aria-pressed={postInstrument === item.program}
                    onClick={() => setPostInstrument(item.program)}
                  >
                    {item.label.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
            <div className="practice-row">
              <span className="readout-label">TRANSPOSE</span>
              <div className="stepper" role="group" aria-label="Transpose semitones">
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => setPostTranspose((t) => Math.max(-24, t - 1))}
                  aria-label="Transpose down one semitone"
                  disabled={postTranspose <= -24}
                >
                  −
                </button>
                <span className="mono stepper-readout">{postTranspose > 0 ? `+${postTranspose}` : postTranspose} ST</span>
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => setPostTranspose((t) => Math.min(24, t + 1))}
                  aria-label="Transpose up one semitone"
                  disabled={postTranspose >= 24}
                >
                  +
                </button>
              </div>
              <button
                type="button"
                className="chunky-btn secondary"
                onClick={resetPostEdits}
                aria-label="Reset instrument and transposition"
              >
                RESET
              </button>
            </div>
            <p className="block-note mono">
              {isDemo
                ? 'DEMO · CLIENT-SIDE EDIT'
                : `JOB ${activeJobId?.slice(0, 8)} · /API/RENDER${activeVariant ? ` · VAR ${activeVariant.slice(0, 6)}` : ''}`}
            </p>
          </div>

          <div className="practice-block">
            <h2 className="block-title">NAVIGATION & LOOP SECTIONS</h2>
            <div className="practice-row">
              <span className="readout-label">JUMP TO BAR</span>
              <div className="stepper" role="group" aria-label="Jump to bar">
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => stepBar(-1)}
                  aria-label="Previous bar"
                  disabled={barCount === 0 || jumpBar <= 1}
                >
                  −
                </button>
                <input
                  className="bar-input mono"
                  type="number"
                  min={1}
                  max={barCount || 1}
                  value={jumpBar}
                  aria-label="Bar number"
                  onChange={(e) => setJumpBar(Math.max(1, Math.min(barCount || 1, Number(e.target.value) || 1)))}
                />
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => stepBar(1)}
                  aria-label="Next bar"
                  disabled={barCount === 0 || jumpBar >= barCount}
                >
                  +
                </button>
                <button
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => jumpToBar(jumpBar)}
                  aria-label="Go to selected bar"
                  disabled={barCount === 0}
                >
                  GO
                </button>
              </div>
              <button
                type="button"
                className="chunky-btn secondary"
                onClick={loopCurrentBar}
                aria-label="Loop current bar"
                disabled={barCount === 0}
              >
                LOOP BAR
              </button>
            </div>
            <div className="practice-row loop-save-row">
              <input
                className="loop-label-input mono"
                type="text"
                maxLength={20}
                placeholder="LOOP NAME (E.G. CHORUS)"
                value={loopLabel}
                aria-label="Loop section label"
                onChange={(e) => setLoopLabel(e.target.value)}
              />
              <button
                type="button"
                className="chunky-btn secondary"
                onClick={saveCurrentLoop}
                disabled={!loopRange}
                title={loopRange ? 'Save current loop range' : 'Select a loop range first'}
                aria-label="Save current loop section"
              >
                + SAVE LOOP
              </button>
            </div>
            <div className="loop-chips" aria-label="Saved loop sections">
              {savedLoops.length === 0 ? (
                <span className="mono muted-text">NO SAVED SECTIONS</span>
              ) : (
                savedLoops.map((entry) => (
                  <span className="loop-chip" key={entry.id}>
                    <button
                      type="button"
                      className="loop-chip-jump mono"
                      onClick={() => applyLoopRange({ startTick: entry.startTick, endTick: entry.endTick }, true)}
                      aria-label={`Jump to and loop ${entry.label}`}
                    >
                      ▶ {entry.label}
                    </button>
                    <button
                      type="button"
                      className="loop-chip-del mono"
                      onClick={() => deleteSavedLoop(entry.id)}
                      aria-label={`Delete loop ${entry.label}`}
                    >
                      ✕
                    </button>
                  </span>
                ))
              )}
            </div>
          </div>

          <div className="practice-block">
            <h2 className="block-title">SPEED TRAINER</h2>
            <div className="practice-row">
              <button
                type="button"
                className={`chunky-btn toggle${trainerOn ? ' is-active' : ''}`}
                onClick={toggleTrainer}
                aria-pressed={trainerOn}
                aria-label="Toggle speed trainer"
              >
                {trainerOn ? '● TRAINING' : '○ TRAINER'}
              </button>
              <span className="mono trainer-readout">
                {trainerStart}% → {trainerTarget}% (+{trainerStep}%)
              </span>
            </div>
            <div className="practice-row trainer-inputs">
              <label className="field">
                START %
                <input
                  className="num-input mono"
                  type="number"
                  min={25}
                  max={150}
                  step={5}
                  value={trainerStart}
                  aria-label="Speed trainer start percent"
                  onChange={(e) => setTrainerStart(Math.max(25, Math.min(150, Number(e.target.value) || 25)))}
                />
              </label>
              <label className="field">
                STEP %
                <input
                  className="num-input mono"
                  type="number"
                  min={1}
                  max={50}
                  step={1}
                  value={trainerStep}
                  aria-label="Speed trainer step percent"
                  onChange={(e) => setTrainerStep(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
                />
              </label>
              <label className="field">
                TARGET %
                <input
                  className="num-input mono"
                  type="number"
                  min={25}
                  max={150}
                  step={5}
                  value={trainerTarget}
                  aria-label="Speed trainer target percent"
                  onChange={(e) => setTrainerTarget(Math.max(25, Math.min(150, Number(e.target.value) || 25)))}
                />
              </label>
            </div>
            <p className="block-note mono">RAISES SPEED ON EACH LOOP WRAP UNTIL TARGET</p>
          </div>
        </div>
      </section>

      <p className="section-label"><span>04</span> OUTPUT / EXPORT</p>
      <section className="card output-card" aria-label="Output and downloads">
        <div className="meta-strip mono" aria-label="Sheet metadata">
          <span>TEMPO <strong>{metaBpm !== null ? `${Math.round(metaBpm)} BPM` : 'N/A'}</strong></span>
          <span>KEY <strong>{metaKey}</strong></span>
          <span>TUNING <strong>{metaTuning}</strong></span>
          <span>NOTES <strong>{metaNotes ?? 'N/A'}</strong></span>
        </div>
        <div className="output-row">
          <div className="download-group" role="group" aria-label="Download formats">
            {EXPORT_FORMATS.map((fmt) => {
              const unavailable = fmt !== 'tex' && !canExportFile
              return (
                <button
                  key={fmt}
                  type="button"
                  className="chunky-btn secondary"
                  onClick={() => void exportFormat(fmt)}
                  disabled={unavailable || exportBusy !== null}
                  title={unavailable ? 'Available after transcription' : `Download .${fmt}`}
                  aria-label={unavailable ? `.${fmt} download available after transcription` : `Download .${fmt}`}
                >
                  {exportBusy === fmt ? '…' : `↓ .${fmt.toUpperCase()}`}
                </button>
              )
            })}
          </div>
          <button
            type="button"
            className={`chunky-btn toggle${copied ? ' is-active' : ''}`}
            onClick={() => void copyTex()}
            aria-label="Copy AlphaTex to clipboard"
          >
            {copied ? '✓ COPIED' : '⧉ COPY ALPHATEX'}
          </button>
          <button
            type="button"
            className={`chunky-btn toggle${linkCopied ? ' is-active' : ''}`}
            onClick={() => void copyLink()}
            aria-label="Copy shareable link"
          >
            {linkCopied ? '✓ COPIED' : '⧉ COPY LINK'}
          </button>
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={printSheet}
            aria-label="Print or save as PDF"
          >
            ⎙ PRINT / PDF
          </button>
        </div>
        <p className="block-note mono">
          {isDemo
            ? 'LINK DEMO SHARES VIEW SETTINGS + INSTRUMENT / TRANSPOSE · UPLOADED SONGS NEED BACKEND STORAGE FOR PERMANENT CROSS-DEVICE LINKS'
            : 'LINK ENCODES VIEW SETTINGS + JOB / VARIANT · PERMANENT CROSS-DEVICE LINKS REQUIRE BACKEND STORAGE'}
        </p>
        {hasManualEdits && (
          <p className="inline-warning mono" role="status">
            MANUAL TEX EDITS APPLIED · .MID / .GP3 / .MP3 EXPORTS STILL USE THE TRANSCRIBED BASE UNTIL THE BACKEND ACCEPTS RAW ALPHATEX
          </p>
        )}
        {exportError && <p className="inline-error" role="alert">{exportError}</p>}
      </section>

      <p className="section-label"><span>05</span> TEX / SESSION</p>
      <TexEditor
        open={editorOpen}
        value={editorTex}
        dirty={editorDirty}
        error={editorError}
        canUndo={editorIndex > 0}
        canRedo={editorIndex < editorHistory.length - 1}
        hasManualEdits={hasManualEdits}
        onToggle={toggleEditor}
        onChange={(value) => {
          setEditorTex(value)
          setEditorDirty(value !== alphatex)
          setEditorError(null)
        }}
        onApply={applyEditorTex}
        onUndo={() => moveEditorHistory(-1)}
        onRedo={() => moveEditorHistory(1)}
        onReset={resetEditor}
      />

      <RecentDrawer
        open={recentOpen}
        entries={recent}
        loadingId={recentLoadingId}
        error={recentError}
        onClose={() => setRecentOpen(false)}
        onLoad={handleLoadRecent}
        onDelete={(id) => setRecent((prev) => removeRecent(prev, id))}
        onClear={() => {
          clearRecentStorage()
          setRecent([])
        }}
      />

      <ShortcutHelp open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  )
}
