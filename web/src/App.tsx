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

type Theme = 'light' | 'dark'
type Stage =
  | 'loading-soundfont'
  | 'uploading'
  | 'transcribing'
  | 'loading-tex'
  | 'rendering'
  | 'ready'
  | 'cancelled'
  | 'error'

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
}

const THEME_KEY = 'vocal-to-tab-theme'
const MAX_FILE_BYTES = 50 * 1024 * 1024
const ALLOWED_EXTENSIONS = ['.mp3', '.wav', '.flac']
const SPEED_PRESETS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
const SEEK_RESOLUTION = 1000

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

function initialTheme(): Theme {
  try {
    return localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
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

export default function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme)
  const [file, setFile] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [fileError, setFileError] = useState<string | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [duration, setDuration] = useState<number | null>(null)
  const [preset, setPreset] = useState('expressive')
  const [instrument, setInstrument] = useState('29')
  const [stage, setStage] = useState<Stage>('loading-soundfont')
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1.0)
  const [loopOn, setLoopOn] = useState(false)
  const [loopRange, setLoopRange] = useState<{ startTick: number; endTick: number } | null>(null)
  const [countIn, setCountIn] = useState(false)
  const [metronome, setMetronome] = useState(false)
  const [volume, setVolume] = useState(0.8)
  const [soundFontReady, setSoundFontReady] = useState(false)
  const [renderReady, setRenderReady] = useState(false)
  const [totalDuration, setTotalDuration] = useState<number | null>(null)
  const [stats, setStats] = useState<Stats | null>(null)
  const [isDemo, setIsDemo] = useState(true)
  const [alphatex, setAlphatex] = useState<string>(DEMO_TEX)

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
  const stageRef = useRef<Stage>('loading-soundfont')
  const themeRef = useRef(theme)
  const timerRef = useRef<number | null>(null)

  themeRef.current = theme
  loopOnRef.current = loopOn

  const setStageTracked = useCallback((next: Stage) => {
    stageRef.current = next
    setStage(next)
  }, [])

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
    const api = apiRef.current
    if (api) {
      api.settings.fillFromJson({ display: { resources: { ...notationColors(theme) } } })
      api.updateSettings()
      api.render()
    }
  }, [theme])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    let api: alphaTab.AlphaTabApi
    try {
      const colors = notationColors(themeRef.current)
      api = new alphaTab.AlphaTabApi(container, {
        core: { tex: true, includeNoteBounds: true },
        display: {
          layoutMode: alphaTab.LayoutMode.Horizontal,
          scale: 0.9,
          resources: { ...colors },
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
        setLoopRange(range)
      })
      api.beatMouseUp.on(() => {
        rangeStartRef.current = null
      })
      api.tex(DEMO_TEX)
      api.masterVolume = 0.8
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
  }, [setStageTracked])

  useEffect(() => {
    return () => abortRef.current?.abort()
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

  const submitTranscription = useCallback(
    async (selected: File, chosenPreset: string, chosenInstrument: string) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setRunError(null)
      setStageTracked('uploading')
      // The backend responds only after the whole job finishes; switch to the
      // transcribing label shortly after dispatch so the wait is described honestly.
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
        const api = apiRef.current
        if (api) {
          api.stop()
          api.tex(data.alphatex)
          api.playbackSpeed = speed
          api.masterVolume = volume
          api.countInVolume = countIn ? 0.7 : 0
          api.metronomeVolume = metronome ? 0.5 : 0
          api.isLooping = loopOn
          if (!loopOn) api.playbackRange = null
        }
        setAlphatex(data.alphatex)
        setStats(data.stats)
        setIsDemo(false)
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
    [countIn, loopOn, metronome, setStageTracked, speed, volume]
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

  function togglePlay() {
    const api = apiRef.current
    if (!api) return
    if (api.playerState === alphaTab.synth.PlayerState.Playing) api.pause()
    else api.play()
  }

  function stop() {
    apiRef.current?.stop()
    setPlaying(false)
  }

  function changeSpeed(value: number) {
    setSpeed(value)
    if (apiRef.current) apiRef.current.playbackSpeed = value
  }

  function toggleLoop() {
    const next = !loopOn
    setLoopOn(next)
    const api = apiRef.current
    if (!api) return
    api.isLooping = next
    if (!next) {
      api.playbackRange = null
      setLoopRange(null)
    } else if (!loopRange && api.endTick > 0) {
      const span = Math.min(api.endTick, 3840)
      const range = { startTick: 0, endTick: span }
      api.playbackRange = range
      setLoopRange(range)
    }
  }

  function clearLoopRange() {
    const api = apiRef.current
    if (api) api.playbackRange = null
    setLoopRange(null)
  }

  function toggleCountIn() {
    const next = !countIn
    setCountIn(next)
    if (apiRef.current) apiRef.current.countInVolume = next ? 0.7 : 0
  }

  function toggleMetronome() {
    const next = !metronome
    setMetronome(next)
    if (apiRef.current) apiRef.current.metronomeVolume = next ? 0.5 : 0
  }

  function changeVolume(value: number) {
    setVolume(value)
    if (apiRef.current) apiRef.current.masterVolume = value
  }

  function seekToFraction(fraction: number) {
    const api = apiRef.current
    if (!api) return
    api.timePosition = Math.max(0, Math.min(api.endTime || 0, fraction * (api.endTime || 0)))
  }

  function onSeekPointerDown(event: ReactPointerEvent<HTMLInputElement>) {
    if (!loopOn || !apiRef.current) return
    const fraction = Number(event.currentTarget.value) / SEEK_RESOLUTION
    const startTick = Math.round(fraction * apiRef.current.endTick)
    rangeStartRef.current = startTick
  }

  function onSeekChange(event: ChangeEvent<HTMLInputElement>) {
    const api = apiRef.current
    if (!api) return
    const fraction = Number(event.target.value) / SEEK_RESOLUTION
    const start = rangeStartRef.current
    if (loopOn && start !== null) {
      const endTick = Math.max(start + 1, Math.round(fraction * api.endTick))
      const range = { startTick: Math.min(start, endTick), endTick: Math.max(start + 1, endTick) }
      api.playbackRange = range
      setLoopRange(range)
    } else {
      seekToFraction(fraction)
    }
  }

  function onSeekPointerUp() {
    rangeStartRef.current = null
  }

  function loadDemo() {
    const api = apiRef.current
    if (api) {
      api.stop()
      api.tex(DEMO_TEX)
    }
    setAlphatex(DEMO_TEX)
    setStats(null)
    setIsDemo(true)
    setRunError(null)
    setStageTracked('rendering')
  }

  function downloadTex() {
    const blob = new Blob([alphatex], { type: 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = isDemo ? 'tape-demo.tex' : (file?.name.replace(/\.[^.]+$/, '') ?? 'vocal-to-tab') + '.tex'
    link.click()
    URL.revokeObjectURL(url)
  }

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.ctrlKey || event.metaKey || event.altKey) return
      const target = event.target as HTMLElement | null
      if (target && (target.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName))) {
        return
      }
      const api = apiRef.current
      if (!api) return
      if (event.code === 'Space' && target?.tagName === 'BUTTON') return
      if (event.code === 'Space' || event.key.toLowerCase() === 'k') {
        event.preventDefault()
        if (api.playerState === alphaTab.synth.PlayerState.Playing) api.pause()
        else api.play()
      } else if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault()
        const delta = event.key === 'ArrowRight' ? 2000 : -2000
        api.timePosition = Math.max(0, Math.min(api.endTime || 0, api.timePosition + delta))
      } else if (event.key.toLowerCase() === 'l') {
        toggleLoop()
      } else if (event.key.toLowerCase() === 'm') {
        toggleMetronome()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [loopOn, metronome])

  const busy = stage === 'uploading' || stage === 'transcribing' || stage === 'loading-tex'
  const statusText = STAGE_LABELS[stage]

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
        <button
          type="button"
          className={`theme-toggle${theme === 'dark' ? ' is-active' : ''}`}
          onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
          aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
        >
          {theme === 'light' ? '◐ DARK' : '☼ LIGHT'}
        </button>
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
              <button type="button" className="chunky-btn secondary download-btn" onClick={downloadTex}>
                ↓ .TEX
              </button>
            </div>
            {loopRange && (
              <p className="loop-readout mono">
                LOOP RANGE · {Math.round(loopRange.startTick)}–{Math.round(loopRange.endTick)} TICKS · DRAG SEEK BAR OR SHEET TO RESELECT
              </p>
            )}
          </div>

          <div className="sheet-meta">
            <span className={`tag${isDemo ? ' tag-demo' : ''}`}>{isDemo ? 'DEMO · TAPE 01' : 'TRANSCRIBED'}</span>
            {stats && (
              <span className="mono meta-values">
                {stats.notes} NOTES · {stats.bpm ? `${Math.round(stats.bpm)} BPM` : 'BPM N/A'} · {stats.key ?? 'KEY N/A'} · {stats.preset.toUpperCase()}
              </span>
            )}
            {!isDemo && (
              <button type="button" className="text-btn" onClick={loadDemo}>
                LOAD DEMO
              </button>
            )}
          </div>

          <div ref={scrollRef} className="sheet-scroll">
            <div ref={containerRef} className="alphatab-host" />
          </div>

          <p className="shortcuts mono">
            SPACE / K PLAY·PAUSE · ← / → SEEK 2S · L LOOP · M METRO · CLICK NOTE TO SEEK
          </p>
        </section>
      </ErrorBoundary>
    </div>
  )
}
