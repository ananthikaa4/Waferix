import { useCallback, useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-basic-dist-min'

export const TYPES = ['particle', 'scratch', 'crack', 'pattern_irregularity', 'missing_structure', 'unknown_anomaly']
const HUES = {
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#9887ef'],
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2'],
}
// Overlays sit on grayscale images, so they always use the dark-surface steps.
export const overlayColor = (t) => HUES.dark[TYPES.indexOf(t)] || '#fff'
export const color = (t, theme) => HUES[theme][TYPES.indexOf(t)] || HUES[theme][0]
export const nice = (s) => (s || '').replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
export const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`)
export const when = (s) => new Date(s).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })

export async function api(path, options) {
  const r = await fetch(`/api${path}`, options)
  if (!r.ok) {
    let detail = r.statusText
    try { detail = (await r.json()).detail || detail } catch { /* not JSON */ }
    throw new Error(typeof detail === 'string' ? detail : 'Invalid request')
  }
  return r.status === 204 ? null : r.json()
}

export function useApi(path, every) {
  const [state, set] = useState({ data: null, error: null })
  const latest = useRef(path)
  latest.current = path
  const load = useCallback(() => {
    api(path)
      .then((data) => latest.current === path && set({ data, error: null }))
      .catch((e) => latest.current === path && set((s) => ({ ...s, error: e.message })))
  }, [path])
  useEffect(() => {
    load()
    if (!every) return
    const t = setInterval(load, every)
    return () => clearInterval(t)
  }, [load, every])
  return { ...state, reload: load }
}

export function Plot({ data, layout, theme, height = 260 }) {
  const ref = useRef(null)
  useEffect(() => {
    const css = getComputedStyle(document.documentElement)
    const v = (n) => css.getPropertyValue(n).trim()
    const axis = { gridcolor: v('--line'), zerolinecolor: v('--line'), linecolor: v('--line'), automargin: true }
    Plotly.react(ref.current, data, {
      height, margin: { l: 36, r: 12, t: 8, b: 32 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: v('--muted'), family: 'inherit', size: 12 }, hoverlabel: { bgcolor: v('--panel'), font: { color: v('--text') } },
      ...layout, xaxis: { ...axis, ...layout?.xaxis }, yaxis: { ...axis, ...layout?.yaxis },
    }, { displayModeBar: false, responsive: true })
  }, [data, layout, theme, height])
  useEffect(() => { const el = ref.current; return () => Plotly.purge(el) }, [])
  return <div ref={ref} style={{ width: '100%' }} />
}

export const Card = ({ title, actions, children, className = '' }) => (
  <section className={`card ${className}`}>
    {(title || actions) && <header><h2>{title}</h2><div className="row">{actions}</div></header>}
    {children}
  </section>
)

export const Chip = ({ type }) => (
  <span className="chip"><i style={{ background: overlayColor(type) }} />{nice(type)}</span>
)

const ICONS = { high: '▲', medium: '◆', low: '●', none: '✓' }
export const Risk = ({ level }) =>
  level ? <span className={`risk ${level}`}>{ICONS[level]} {level === 'none' ? 'no findings' : `${level} risk`}</span> : <span className="muted">—</span>

export function Bars({ items, format = (v) => v, onPick }) {
  const max = Math.max(...items.map((i) => i.value), 1)
  return (
    <div className="bars">
      {items.map((i) => (
        <button key={i.label} title={`${i.label}: ${format(i.value)}`} onClick={() => onPick?.(i)} className={onPick ? 'pick' : ''}>
          <span>{i.label}</span>
          <span className="track"><span style={{ width: `${(i.value / max) * 100}%`, background: i.color }} /></span>
          <b>{format(i.value)}</b>
        </button>
      ))}
    </div>
  )
}

export const Empty = ({ children }) => <div className="empty">{children}</div>
export const ErrorNote = ({ children }) => children ? <div className="error" role="alert">{children}</div> : null

export function InspectionTable({ items, onDelete }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr><th>Image</th><th>Wafer</th><th>Findings</th><th>Risk</th><th>Status</th><th>When</th>{onDelete && <th />}</tr></thead>
        <tbody>
          {items.map((r) => (
            <tr key={r.inspection_id} onClick={() => { location.hash = `/inspect/${r.inspection_id}` }}>
              <td><img className="thumb" src={`/api/inspect/${r.inspection_id}/image`} alt="" loading="lazy" /></td>
              <td><a href={`#/inspect/${r.inspection_id}`}>{r.wafer_id}</a><div className="muted small">{r.filename}</div></td>
              <td>{r.defect_count} <div className="chips">{r.defect_types.map((t) => <Chip key={t} type={t} />)}</div></td>
              <td><Risk level={r.risk_level} /></td>
              <td>{r.status}</td>
              <td className="small">{when(r.created_at)}</td>
              {onDelete && <td><button className="ghost" onClick={(e) => { e.stopPropagation(); onDelete(r) }}>Delete</button></td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
