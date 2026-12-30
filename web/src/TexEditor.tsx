type Props = {
  open: boolean
  value: string
  dirty: boolean
  error: string | null
  canUndo: boolean
  canRedo: boolean
  hasManualEdits: boolean
  onToggle: () => void
  onChange: (value: string) => void
  onApply: () => void
  onUndo: () => void
  onRedo: () => void
  onReset: () => void
}

export function TexEditor({
  open,
  value,
  dirty,
  error,
  canUndo,
  canRedo,
  hasManualEdits,
  onToggle,
  onChange,
  onApply,
  onUndo,
  onRedo,
  onReset,
}: Props) {
  return (
    <section className="card tex-editor-card" aria-label="AlphaTex editor">
      <button
        type="button"
        className="editor-toggle"
        onClick={onToggle}
        aria-expanded={open}
        aria-label={open ? 'Collapse AlphaTex editor' : 'Expand AlphaTex editor'}
      >
        <span className="block-title">{open ? '▾' : '▸'} TEX EDITOR</span>
        <span className="mono muted-text">
          {hasManualEdits ? 'MANUAL EDITS ACTIVE' : dirty ? 'UNAPPLIED CHANGES' : 'CLIENT-SIDE ALPHATEX'}
        </span>
      </button>

      {open && (
        <div className="editor-body">
          <label className="editor-label mono" htmlFor="alphatex-input">
            LIVE ALPHATEX · EDIT AND APPLY TO RE-RENDER
          </label>
          <textarea
            id="alphatex-input"
            className="tex-textarea mono"
            value={value}
            spellCheck={false}
            rows={10}
            aria-label="AlphaTex source"
            onChange={(event) => onChange(event.target.value)}
          />
          {error && <p className="inline-error" role="alert">{error}</p>}
          <div className="editor-actions">
            <button
              type="button"
              className="chunky-btn primary"
              onClick={onApply}
              disabled={!dirty}
              aria-label="Apply AlphaTex edits"
            >
              ✓ APPLY
            </button>
            <button
              type="button"
              className="chunky-btn secondary"
              onClick={onUndo}
              disabled={!canUndo}
              aria-label="Undo applied AlphaTex edit"
            >
              ↶ UNDO
            </button>
            <button
              type="button"
              className="chunky-btn secondary"
              onClick={onRedo}
              disabled={!canRedo}
              aria-label="Redo applied AlphaTex edit"
            >
              ↷ REDO
            </button>
            <button
              type="button"
              className="chunky-btn secondary"
              onClick={onReset}
              disabled={!hasManualEdits && !dirty}
              aria-label="Reset editor to transcribed AlphaTex"
            >
              ⟲ RESET TO TRANSCRIBED
            </button>
          </div>
          <p className="block-note mono">
            CLIENT-SIDE ONLY · SYNCING MANUAL EDITS BACK INTO .MID / .GP3 / .MP3 EXPORTS REQUIRES A BACKEND ENDPOINT ACCEPTING RAW ALPHATEX
          </p>
        </div>
      )}
    </section>
  )
}
