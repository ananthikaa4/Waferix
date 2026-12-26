import { useState } from 'react'
import { Card, Chip, Empty, ErrorNote, useApi, when } from '../lib.jsx'

export default function Anomalies() {
  const { data, error } = useApi('/inspect?limit=200', 5000)
  const [onlyUnknown, setOnly] = useState(true)
  const [heat, setHeat] = useState(true)
  const items = data?.items.filter((r) => r.status === 'completed' && r.is_anomalous &&
    (!onlyUnknown || r.defect_types.includes('unknown_anomaly'))) || []
  return (
    <Card title="Anomaly explorer" actions={<>
      <label className="check"><input type="checkbox" checked={onlyUnknown} onChange={() => setOnly(!onlyUnknown)} />Unknown anomalies only</label>
      <label className="check"><input type="checkbox" checked={heat} onChange={() => setHeat(!heat)} />Heatmap</label></>}>
      <p className="muted">Unknown anomalies differ from normal images but match no trained category, so they are not given one.</p>
      <ErrorNote>{error}</ErrorNote>
      {!items.length && <Empty>Nothing to show. Try the “residue stain” or “pit cluster” sample.</Empty>}
      <div className="gallery">
        {items.map((r) => (
          <a key={r.inspection_id} href={`#/inspect/${r.inspection_id}`}>
            <div className="stacked">
              <img src={`/api/inspect/${r.inspection_id}/image`} alt={r.filename} loading="lazy" />
              {heat && <img src={`/api/inspect/${r.inspection_id}/layer/heatmap`} alt="" loading="lazy" />}
            </div>
            <b>{r.wafer_id}</b> <span className="muted small">{when(r.created_at)}</span>
            <div className="small">Score {r.anomaly_score.toFixed(2)} / threshold {r.anomaly_threshold.toFixed(2)}</div>
            <div className="chips">{r.defect_types.map((t) => <Chip key={t} type={t} />)}</div>
          </a>
        ))}
      </div>
    </Card>
  )
}
