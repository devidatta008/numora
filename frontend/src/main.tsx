import { StrictMode, Component } from 'react'
import type { ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { ClerkProvider } from '@clerk/clerk-react'
import './index.css'
import App from './App.tsx'

const PUBLISHABLE_KEY = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY

/* ── Error Boundary — prevents blank screen on Clerk/env errors ── */
class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null }
  static getDerivedStateFromError(error: Error) { return { error } }
  render() {
    if (this.state.error) {
      return (
        <div style={{
          minHeight: '100vh', display: 'flex', flexDirection: 'column',
          alignItems: 'center', justifyContent: 'center', gap: 16,
          fontFamily: 'Inter, system-ui, sans-serif',
          background: 'linear-gradient(155deg,#d6d3d3,#b0adad)',
          padding: '24px', textAlign: 'center'
        }}>
          <div style={{ fontSize: 40 }}>⚠️</div>
          <h2 style={{ fontSize: 22, fontWeight: 800, color: '#111', margin: 0 }}>
            Startup Error
          </h2>
          <p style={{ fontSize: 14, color: '#444', maxWidth: 400, lineHeight: 1.6, margin: 0 }}>
            {(this.state.error as Error).message}
          </p>
          <p style={{ fontSize: 13, color: '#666', maxWidth: 400, lineHeight: 1.6, margin: 0 }}>
            If this is a Clerk key error, get your key from{' '}
            <a href="https://dashboard.clerk.com/last-active?path=api-keys"
               target="_blank" rel="noreferrer"
               style={{ color: '#00a87a', fontWeight: 600 }}>
              dashboard.clerk.com
            </a>{' '}and update{' '}
            <code style={{ background: 'rgba(0,0,0,0.08)', padding: '2px 6px', borderRadius: 4 }}>
              frontend/.env
            </code>
          </p>
        </div>
      )
    }
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
      <ClerkProvider publishableKey={PUBLISHABLE_KEY ?? ''}>
        <App />
      </ClerkProvider>
    </ErrorBoundary>
  </StrictMode>,
)
