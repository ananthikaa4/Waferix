import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'
import Analytics from './pages/Analytics.jsx'
import Anomalies from './pages/Anomalies.jsx'
import History from './pages/History.jsx'
import Inspection from './pages/Inspection.jsx'
import Models from './pages/Models.jsx'
import Overview from './pages/Overview.jsx'
import Upload from './pages/Upload.jsx'

const NAV = [['', 'Overview'], ['inspect', 'Inspect'], ['history', 'History'], ['analytics', 'Analytics'],
  ['anomalies', 'Anomalies'], ['models', 'Models']]

const Logo = () => (
  <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
    <defs><radialGradient id="wx" cx="35%" cy="30%"><stop offset="0" stopColor="#c8d28f" /><stop offset="1" stopColor="#5c6b2a" /></radialGradient></defs>
    <circle cx="16" cy="16" r="14.5" fill="url(#wx)" />
    <path d="M6 11h20M4.5 16h23M6 21h20M11 4.5v23M16 3v26M21 4.5v23" stroke="#f1ebdd" strokeOpacity=".55" strokeWidth=".8" />
    <path d="M14 30.5l2-2.5 2 2.5z" fill="#f1ebdd" />
  </svg>
)

function load() { try { return localStorage.getItem('waferix-theme') } catch { return null } }

function App() {
  const [hash, setHash] = useState(location.hash)
  const [theme, setTheme] = useState(load() || 'light')
  document.documentElement.dataset.theme = theme
  useEffect(() => {
    const f = () => setHash(location.hash)
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  useEffect(() => { try { localStorage.setItem('waferix-theme', theme) } catch { /* storage blocked */ } }, [theme])
  const [page = '', arg] = hash.replace(/^#\/?/, '').split('/')
  const view = {
    '': <Overview theme={theme} />,
    inspect: arg ? <Inspection id={arg} /> : <Upload />,
    history: <History />,
    analytics: <Analytics theme={theme} type={arg} />,
    anomalies: <Anomalies />,
    models: <Models theme={theme} />,
  }[page] || <Overview theme={theme} />
  return (
    <>
      <nav>
        <a className="brand" href="#/"><Logo /><span>Waferix<small>Wafer inspection</small></span></a>
        {NAV.map(([k, label]) => <a key={k} href={`#/${k}`} className={page === k ? 'on' : ''}>{label}</a>)}
        <button className="ghost" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
          {theme === 'dark' ? '☀ Light' : '☾ Dark'}
        </button>
      </nav>
      <main>{view}<footer>Educational prototype, not a certified inspection product. It makes no wafer accept or reject decisions.</footer></main>
    </>
  )
}

createRoot(document.getElementById('root')).render(<StrictMode><App /></StrictMode>)
