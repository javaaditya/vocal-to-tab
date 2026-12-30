import { formatTimestamp, type RecentSong } from './session'

type Props = {
  open: boolean
  entries: RecentSong[]
  loadingId: string | null
  error: string | null
  onClose: () => void
  onLoad: (entry: RecentSong) => void
  onDelete: (id: string) => void
  onClear: () => void
}

export function RecentDrawer({
  open,
  entries,
  loadingId,
  error,
  onClose,
  onLoad,
  onDelete,
  onClear,
}: Props) {
  if (!open) return null

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="recent-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Recent songs"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-head">
          <div>
            <p className="eyebrow">FIELD UNIT · MEMORY</p>
            <h2>RECENT SONGS</h2>
          </div>
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={onClose}
            aria-label="Close recent songs"
          >
            ✕ CLOSE
          </button>
        </div>

        {error && <p className="inline-error" role="alert">{error}</p>}

        <div className="drawer-list">
          {entries.length === 0 ? (
            <p className="mono muted-text drawer-empty">NO RECENT SONGS YET · TRANSCRIBE A STEM OR LOAD THE DEMO</p>
          ) : (
            entries.map((entry) => (
              <article className="recent-item" key={entry.id}>
                <div className="recent-title mono" title={entry.filename}>
                  {entry.filename}
                </div>
                <div className="recent-meta mono">
                  {entry.demo ? 'DEMO' : entry.job_id ? `JOB ${entry.job_id.slice(0, 8)}` : 'NO JOB'} ·{' '}
                  {entry.preset.toUpperCase()} · GM {entry.instrument} · {entry.transpose > 0 ? `+${entry.transpose}` : entry.transpose} ST
                  <br />
                  {entry.key ?? 'KEY N/A'} · {entry.bpm ? `${Math.round(entry.bpm)} BPM` : 'BPM N/A'} · {entry.notes} NOTES ·{' '}
                  {formatTimestamp(entry.timestamp)}
                </div>
                <div className="recent-actions">
                  <button
                    type="button"
                    className="chunky-btn secondary"
                    onClick={() => onLoad(entry)}
                    disabled={loadingId !== null}
                    aria-label={`Load ${entry.filename}`}
                  >
                    {loadingId === entry.id ? 'LOADING…' : '↺ LOAD'}
                  </button>
                  <button
                    type="button"
                    className="chunky-btn secondary"
                    onClick={() => onDelete(entry.id)}
                    aria-label={`Remove ${entry.filename} from recent songs`}
                  >
                    ✕
                  </button>
                </div>
              </article>
            ))
          )}
        </div>

        <div className="drawer-foot">
          <span className="mono muted-text">LAST {entries.length}/10 · JOB DATA LIVES IN SERVER TEMP</span>
          {entries.length > 0 && (
            <button
              type="button"
              className="chunky-btn secondary"
              onClick={onClear}
              aria-label="Clear recent songs"
            >
              CLEAR ALL
            </button>
          )}
        </div>
      </aside>
    </div>
  )
}
