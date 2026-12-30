type Props = {
  open: boolean
  onClose: () => void
}

const SHORTCUTS: Array<[string, string]> = [
  ['Space / K', 'Play / Pause'],
  ['← / →', 'Seek back / forward 2s'],
  ['L', 'Toggle loop'],
  ['M', 'Toggle metronome'],
  ['+ / =', 'Speed up 5%'],
  ['-', 'Speed down 5%'],
  ['?', 'Open / close this panel'],
  ['Esc', 'Close this panel'],
]

export function ShortcutHelp({ open, onClose }: Props) {
  if (!open) return null
  return (
    <div className="help-backdrop" onClick={onClose}>
      <section
        className="help-panel"
        role="dialog"
        aria-modal="true"
        aria-label="Keyboard shortcuts"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="help-head">
          <div>
            <p className="eyebrow">FIELD UNIT · REFERENCE</p>
            <h2>KEYBOARD SHORTCUTS</h2>
          </div>
          <button
            type="button"
            className="chunky-btn secondary"
            onClick={onClose}
            aria-label="Close keyboard shortcuts"
          >
            ✕ CLOSE
          </button>
        </div>
        <dl className="shortcut-list">
          {SHORTCUTS.map(([keys, description]) => (
            <div className="shortcut-row" key={keys}>
              <dt>
                {keys.split(' / ').map((key) => (
                  <kbd key={key}>{key}</kbd>
                ))}
              </dt>
              <dd>{description}</dd>
            </div>
          ))}
        </dl>
        <p className="help-foot mono">SHORTCUTS ARE IGNORED WHILE TYPING IN INPUTS</p>
      </section>
    </div>
  )
}
