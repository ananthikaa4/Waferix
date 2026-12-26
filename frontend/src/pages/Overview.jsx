import { useMemo } from 'react'
import PipelineReel from '../components/PipelineReel.jsx'
import Wafer3D from '../components/LazyWafer.jsx'
import { Bars, Card, ErrorNote, InspectionTable, Plot, TYPES, color, nice, pct, useApi } from '../lib.jsx'

const STAGES = ['Tile', 'Detect', 'Segment', 'Find anomalies', 'Measure']

function Hero({ empty }) {
  return (
    <section className="hero">
      <div>
        <div className="eyebrow">Wafer surface inspection</div>
        <h1>Waferix</h1>
        <p>Tiled YOLOv8 detection, U-Net segmentation and PatchCore anomaly detection on SEM-style wafer images,
          with per-defect measurements and reports. Models are trained on simulated data.</p>
        <div className="stages">{STAGES.map((s, i) => <span key={s}><b>{i + 1}</b>{s}</span>)}</div>
        <div className="row">
          <a className="button" href="#/inspect">{empty ? 'Run your first inspection' : 'New inspection'}</a>
          <a className="button alt" href="#/models">Model benchmarks</a>
        </div>
      </div>
      <Wafer3D />
    </section>
  )
}

function Replay({ id }) {
  const { data } = useApi(`/inspect/${id}`)
  if (!data || data.inspection_id !== id) return null
  return (
    <Card title="Pipeline replay" actions={<a href={`#/inspect/${id}`}>Open inspection</a>}>
      <PipelineReel inspection={data} />
    </Card>
  )
}

export default function Overview({ theme }) {
  const { data: s, error } = useApi('/statistics', 4000)
  const timeline = useMemo(() => s && [
    { type: 'bar', name: 'Defects', x: s.timeline.map((d) => d.date), y: s.timeline.map((d) => d.defects),
      marker: { color: theme === 'dark' ? '#a4b265' : '#5c6b2a' }, width: s.timeline.length < 4 ? 0.25 : undefined, hovertemplate: '%{x}<br>%{y} defects<extra></extra>' },
  ], [s?.timeline && JSON.stringify(s.timeline), theme])
  const layout = useMemo(() => ({ bargap: 0.4, xaxis: { type: 'category' } }), [])
  if (!s) return <ErrorNote>{error}</ErrorNote>
  if (!s.total_inspections) return <Hero empty />
  const tiles = [
    ['Inspections', s.total_inspections], ['Defects found', s.total_defects], ['Anomaly rate', pct(s.anomaly_rate)],
    ['High-risk inspections', s.high_risk], ['Mean inference time', `${(s.mean_latency_ms / 1000).toFixed(1)} s`],
  ]
  // Replay the busiest recent inspection; labels stay legible on images up to two tiles wide.
  const showcase = [...s.recent].sort((a, b) => (a.width > 1024) - (b.width > 1024) || b.defect_count - a.defect_count)[0]
  return (
    <>
      <ErrorNote>{error}</ErrorNote>
      <Hero />
      <div className="tiles">{tiles.map(([k, v]) => <div className="tile" key={k}><span>{k}</span><b>{v}</b></div>)}</div>
      <div className="grid two">
        <Card title="Defects by category">
          <Bars items={TYPES.map((t) => ({ label: nice(t), value: s.defect_distribution[t] || 0, color: color(t, theme), type: t }))}
            onPick={(i) => { location.hash = `/analytics/${i.type}` }} />
        </Card>
        <Card title="Defects per day"><Plot data={timeline} layout={layout} theme={theme} height={220} /></Card>
      </div>
      {showcase?.defect_count > 0 && <Replay id={showcase.inspection_id} />}
      <Card title="Recent activity" actions={<a href="#/history">View all</a>}><InspectionTable items={s.recent} /></Card>
    </>
  )
}
