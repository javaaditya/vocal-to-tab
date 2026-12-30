export type ActiveNote = { string: number; fret: number }

type Props = {
  activeNotes: ActiveNote[]
}

const STRING_LABELS = ['E4', 'B3', 'G3', 'D3', 'A2', 'E2']
const MAX_FRET = 15
const NUT_X = 40
const CELL = 40
const TOP_Y = 26
const ROW = 22
const INLAYS = new Set([3, 5, 7, 9, 12, 15])

export function Fretboard({ activeNotes }: Props) {
  const active = new Set(activeNotes.map((note) => `${note.string}:${note.fret}`))
  const label = activeNotes.length
    ? `Active notes: ${activeNotes
        .map((note) => `string ${note.string} fret ${note.fret}`)
        .join(', ')}`
    : 'Live fretboard, no active notes'

  return (
    <div className="fretboard" aria-label="Live fretboard">
      <div className="fretboard-head">
        <span className="readout-label">LIVE FRETBOARD</span>
        <span className="mono fretboard-range">FRETS 0–15</span>
      </div>
      <svg
        className="fretboard-svg"
        viewBox={`0 0 ${NUT_X + (MAX_FRET + 1) * CELL + 12} ${TOP_Y + 5 * ROW + 26}`}
        role="img"
        aria-label={label}
      >
        {Array.from({ length: MAX_FRET + 1 }, (_unused, fret) => {
          const x = NUT_X + fret * CELL
          return (
            <g key={`fret-${fret}`}>
              <text className="fret-number" x={x + CELL / 2} y={14} textAnchor="middle">
                {fret}
              </text>
              <line
                className={fret === 0 ? 'fret-nut' : 'fret-wire'}
                x1={x}
                x2={x}
                y1={TOP_Y - 4}
                y2={TOP_Y + 5 * ROW + 4}
              />
            </g>
          )
        })}
        <line
          className="fret-wire"
          x1={NUT_X + (MAX_FRET + 1) * CELL}
          x2={NUT_X + (MAX_FRET + 1) * CELL}
          y1={TOP_Y - 4}
          y2={TOP_Y + 5 * ROW + 4}
        />
        {STRING_LABELS.map((labelText, row) => {
          // row 0 = high E4 (AlphaTab string 6), row 5 = low E2 (AlphaTab string 1)
          const stringNum = 6 - row
          const y = TOP_Y + row * ROW
          return (
            <g key={`string-${stringNum}`}>
              <text className="string-label" x={6} y={y + 4}>
                {labelText}
              </text>
              <line className="string-line" x1={NUT_X} x2={NUT_X + (MAX_FRET + 1) * CELL} y1={y} y2={y} />
              {Array.from({ length: MAX_FRET + 1 }, (_unused, fret) => {
                const x = NUT_X + fret * CELL + CELL / 2
                const isActive = active.has(`${stringNum}:${fret}`)
                if (!isActive && !INLAYS.has(fret)) return null
                if (isActive) {
                  return (
                    <g key={`note-${stringNum}-${fret}`}>
                      <rect
                        className="fret-active-cell"
                        x={NUT_X + fret * CELL + 2}
                        y={y - ROW / 2 + 2}
                        width={CELL - 4}
                        height={ROW - 4}
                      />
                      <circle className="fret-active-note" cx={x} cy={y} r={8} />
                      <text className="fret-active-text" x={x} y={y + 3.5} textAnchor="middle">
                        {fret}
                      </text>
                    </g>
                  )
                }
                return <circle className="fret-inlay" key={`inlay-${stringNum}-${fret}`} cx={x} cy={y} r={2.5} />
              })}
            </g>
          )
        })}
      </svg>
    </div>
  )
}
