export type SheetMeta = {
  bpm: number | null
  key: string | null
  tuning: string
  notes: number
}

const STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64] // AlphaTab string 1 (low E2) .. 6 (high E4)
const MIN_MIDI = STANDARD_TUNING_MIDI[0]
const MAX_MIDI = STANDARD_TUNING_MIDI[5] + 24
const MAJOR_KEYS = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']

/** Replace or insert the `\instrument <program>` directive in AlphaTex. */
export function replaceInstrumentDirective(tex: string, program: string | number): string {
  const directive = `\\instrument ${program}`
  if (/^\\instrument\s+.*$/m.test(tex)) {
    return tex.replace(/^\\instrument\s+.*$/m, directive)
  }
  if (/^\\tuning\s+.*$/m.test(tex)) {
    return tex.replace(/^(\\tuning\s+.*)$/m, `$1\n${directive}`)
  }
  return `${directive}\n${tex}`
}

function shiftKeyToken(key: string, semitones: number): string {
  const minor = key.toLowerCase().endsWith('minor')
  const tonic = minor ? key.slice(0, -5) : key
  const idx = MAJOR_KEYS.indexOf(tonic)
  if (idx < 0) return key
  const next = MAJOR_KEYS[(idx + ((semitones % 12) + 12) % 12) % 12]
  return minor ? `${next}minor` : next
}

/** Client-side semitone transposition for the inline demo song (backend handles real jobs). */
export function transposeDemoTex(tex: string, semitones: number): string {
  if (!semitones) return tex
  const withKey = tex.replace(/^(\\ks\s+)(\S+)/m, (_match, prefix: string, key: string) =>
    `${prefix}${shiftKeyToken(key, semitones)}`
  )
  return withKey
    .split('\n')
    .map((line) => {
      if (!line.trim() || line.trimStart().startsWith('\\')) return line
      return line.replace(
        /(^|\s)(\d+)\.([1-6])(?=(?:\{[^}]*\})?(?:\s|\||$))/g,
        (match, lead: string, fretText: string, stringText: string) => {
          const stringNum = Number(stringText)
          const fret = Number(fretText)
          const rawMidi = STANDARD_TUNING_MIDI[stringNum - 1] + fret + semitones
          const targetMidi = Math.max(MIN_MIDI, Math.min(MAX_MIDI, rawMidi))
          let best: { stringNum: number; fret: number; penalty: number } | null = null
          for (let s = 1; s <= 6; s++) {
            const candidate = targetMidi - STANDARD_TUNING_MIDI[s - 1]
            if (candidate < 0 || candidate > 24) continue
            const penalty = Math.abs(s - stringNum) * 2 + Math.abs(candidate - (fret + semitones))
            if (!best || penalty < best.penalty) best = { stringNum: s, fret: candidate, penalty }
          }
          if (!best) return match
          return `${lead}${best.fret}.${best.stringNum}`
        }
      )
    })
    .join('\n')
}

/** Read display metadata directly from AlphaTex (used for the inline demo). */
export function parseSheetMeta(tex: string): SheetMeta {
  const bpmMatch = /^\\tempo\s+([\d.]+)/m.exec(tex)
  const keyMatch = /^\\ks\s+(\S+)/m.exec(tex)
  const tuningMatch = /^\\tuning\s+(.+)$/m.exec(tex)
  const tuning = tuningMatch
    ? tuningMatch[1]
        .trim()
        .split(/\s+/)
        .map((token) => token.replace(/\d+$/, ''))
        .reverse()
        .join(' ')
    : 'E A D G B E'
  let notes = 0
  for (const line of tex.split('\n')) {
    if (!line.trim() || line.trimStart().startsWith('\\')) continue
    notes += (line.match(/(?:^|\s)\d+\.[1-6](?=(?:\{[^}]*\})?(?:\s|\||$))/g) ?? []).length
  }
  return {
    bpm: bpmMatch ? Number(bpmMatch[1]) : null,
    key: keyMatch ? keyMatch[1] : null,
    tuning,
    notes,
  }
}
