import { useMemo } from 'react'
import { Bars, Card, Empty, ErrorNote, InspectionTable, Plot, TYPES, color, nice, pct, useApi } from '../lib.jsx'

export default function Overview({ theme }) {
  const { data: s, error } = useApi('/statistics', 4000)
  const timeline = useMemo(() => s && [
    { type: 'bar', name: 'Defects', x: s.timeline.map((d) => d.date), y: s.timeline.map((d) => d.defects),
      marker: { color: color('particle', theme) }, width: s.timeline.length < 4 ? 0.25 : undefined, hovertemplate: '%{x}<br>%{y} defects<extra></extra>' },
  ], [s?.timeline && JSON.stringify(s.timeline), theme])
  const layout = useMemo(() => ({ bargap: 0.4, xaxis: { type: 'category' } }), [])
  if (!s) return <ErrorNote>{error}</ErrorNote>
  if (!s.total_inspections) {
    return (
      <Empty>
        <h2>No inspections yet</h2>
        <p>Upload a wafer image or run one of the built-in samples to fill the dashboard.</p>
        <a className="button" href="#/inspect">Start an inspection</a>
      </Empty>
    )
  }
  const tiles = [
    ['Inspections', s.total_inspections], ['Defects found', s.total_defects], ['Anomaly rate', pct(s.anomaly_rate)],
    ['High-risk inspections', s.high_risk], ['Mean inference time', `${(s.mean_latency_ms / 1000).toFixed(1)} s`],
  ]
  return (
    <>
      <ErrorNote>{error}</ErrorNote>
      <div className="tiles">{tiles.map(([k, v]) => <div className="tile" key={k}><span>{k}</span><b>{v}</b></div>)}</div>
      <div className="grid two">
        <Card title="Defects by category">
          <Bars items={TYPES.map((t) => ({ label: nice(t), value: s.defect_distribution[t] || 0, color: color(t, theme), type: t }))}
            onPick={(i) => { location.hash = `/analytics/${i.type}` }} />
        </Card>
        <Card title="Defects per day"><Plot data={timeline} layout={layout} theme={theme} height={220} /></Card>
      </div>
      <Card title="Recent activity" actions={<a href="#/history">View all</a>}><InspectionTable items={s.recent} /></Card>
    </>
  )
}
