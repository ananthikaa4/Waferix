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

function load() { try { return localStorage.getItem('wv-theme') } catch { return null } }

function App() {
  const [hash, setHash] = useState(location.hash)
  const [theme, setTheme] = useState(load() || 'dark')
  document.documentElement.dataset.theme = theme
  useEffect(() => {
    const f = () => setHash(location.hash)
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  useEffect(() => { try { localStorage.setItem('wv-theme', theme) } catch { /* storage blocked */ } }, [theme])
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
        <a className="brand" href="#/">◎ WaferVision <span>AI</span></a>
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
