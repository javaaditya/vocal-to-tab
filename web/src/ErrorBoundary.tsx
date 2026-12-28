import { Component, type ErrorInfo, type ReactNode } from 'react'

type Props = { children: ReactNode }
type State = { error: Error | null }

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('AlphaTab mount/render failed:', error, info)
  }

  render(): ReactNode {
    const { error } = this.state
    if (error) {
      return (
        <div className="error-boundary" role="alert">
          <strong>AlphaTab failed to render</strong>
          <p>{error.message}</p>
          <details>
            <summary>Technical details</summary>
            <pre>{error.stack ?? String(error)}</pre>
          </details>
          <button type="button" className="chunky-btn secondary" onClick={() => window.location.reload()}>
            Reload page
          </button>
        </div>
      )
    }
    return this.props.children
  }
}
