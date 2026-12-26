import { useMemo } from 'react'
import { Bars, Card, Chip, Empty, ErrorNote, Plot, TYPES, color, nice, useApi } from '../lib.jsx'

export default function Analytics({ theme, type = '' }) {
  const { data: s, error } = useApi('/statistics', 5000)
  const { data: defects } = useApi(`/defects?limit=50${type ? `&defect_type=${type}` : ''}`, 5000)
  const points = s?.positions.filter((p) => !type || p.type === type) || []
  const key = JSON.stringify(points)
  const map = useMemo(() => [{ type: 'scatter', mode: 'markers', x: points.map((p) => p.x), y: points.map((p) => p.y),
    text: points.map((p) => nice(p.type)), hovertemplate: '%{text}<extra></extra>',
    marker: { size: 9, color: color(type || 'particle', theme), opacity: 0.75 } }], [key, theme, type])
  const layout = useMemo(() => ({ xaxis: { range: [0, 1], title: 'image x' }, yaxis: { range: [1, 0], title: 'image y' } }), [])

  if (!s) return <ErrorNote>{error}</ErrorNote>
  if (!s.total_inspections) return <Empty>Analytics appear after the first inspection.</Empty>
  const status = { low: 'var(--good)', medium: 'var(--warning)', high: 'var(--critical)' }
  return (
    <>
      <div className="row">
        <label>Category
          <select value={type} onChange={(e) => { location.hash = `/analytics/${e.target.value}` }}>
            <option value="">All categories</option>{TYPES.map((t) => <option key={t} value={t}>{nice(t)}</option>)}
          </select>
        </label>
      </div>
      <div className="grid two">
        <Card title="Frequency by category">
          <Bars items={TYPES.map((t) => ({ label: nice(t), value: s.defect_distribution[t] || 0, color: color(t, theme), type: t }))}
            onPick={(i) => { location.hash = `/analytics/${i.type}` }} />
        </Card>
        <Card title="Severity distribution (all categories)">
          <Bars items={['low', 'medium', 'high'].map((k) => ({ label: nice(k), value: s.severity_distribution[k] || 0, color: status[k] }))} />
        </Card>
        <Card title="Where defects appear in the image"><Plot data={map} layout={layout} theme={theme} height={340} /></Card>
        <Card title="Recurring patterns">
          {s.recurring.length ? (
            <table><thead><tr><th>Wafer</th><th>Category</th><th>Occurrences</th></tr></thead>
              <tbody>{s.recurring.map((r) => <tr key={r.wafer_id + r.defect_type}><td>{r.wafer_id}</td><td><Chip type={r.defect_type} /></td><td>{r.count}</td></tr>)}</tbody></table>
          ) : <p className="muted">No category has repeated on the same wafer yet.</p>}
        </Card>
      </div>
      <Card title={`Highest-severity findings${type ? `: ${nice(type)}` : ''}`}>
        <div className="scroll"><table>
          <thead><tr><th>Category</th><th>Severity</th><th>Area px²</th><th>Circularity</th><th /></tr></thead>
          <tbody>{defects?.map((d) => (
            <tr key={d.defect_id} onClick={() => { location.hash = `/inspect/${d.inspection_id}` }}>
              <td><Chip type={d.defect_type} /></td><td>{d.severity}</td><td>{d.measurements.area_px}</td><td>{d.measurements.circularity}</td>
              <td><a href={`#/inspect/${d.inspection_id}`}>Open</a></td>
            </tr>))}</tbody>
        </table></div>
      </Card>
    </>
  )
}
