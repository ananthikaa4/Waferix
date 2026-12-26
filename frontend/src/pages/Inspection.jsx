import { useEffect, useState } from 'react'
import { Card, Chip, Empty, ErrorNote, Risk, TYPES, api, nice, pct, useApi, when } from '../lib.jsx'
import PipelineReel from '../components/PipelineReel.jsx'
import Wafer3D from '../components/LazyWafer.jsx'
import Viewer from './Viewer.jsx'

export default function Inspection({ id }) {
  const [done, setDone] = useState(false)
  const { data: r, error } = useApi(`/inspect/${id}`, done ? 0 : 1000)
  const [selected, setSelected] = useState(null)
  const [layers, setLayers] = useState({ boxes: true, masks: true, heatmap: false, opacity: 0.8 })
  const [minSeverity, setMin] = useState(0)
  const [hidden, setHidden] = useState([])
  const current = r?.inspection_id === id ? r : null

  useEffect(() => { setDone(false); setSelected(null); setHidden([]); setMin(0) }, [id])
  useEffect(() => {
    if (current && ['completed', 'failed'].includes(current.status)) {
      setDone(true)
      setSelected((s) => s || current.defects[0]?.defect_id || null)
    }
  }, [current])

  if (error && !current) return <ErrorNote>{error}</ErrorNote>
  if (!current) return <Empty>Loading…</Empty>
  if (current.status === 'failed') return <ErrorNote>Inspection failed: {current.error}</ErrorNote>
  if (current.status !== 'completed') {
    return (
      <Card className="processing">
        <Wafer3D scanning height={320} />
        <div>
          <h2>{nice(current.status)}…</h2>
          <p className="muted">{current.filename} · {current.width}×{current.height}</p>
          <ol>
            <li>Split into overlapping 512 px tiles</li>
            <li>Detect known defect classes with YOLOv8n</li>
            <li>Segment each detection with the U-Net</li>
            <li>Score every patch against PatchCore's normal memory bank</li>
            <li>Measure geometry and estimate severity</li>
          </ol>
        </div>
      </Card>
    )
  }

  const all = current.defects
  const shown = all.filter((d) => d.severity >= minSeverity && !hidden.includes(d.defect_type))
  const d = shown.find((x) => x.defect_id === selected)
  const base = `/api/inspect/${id}`
  const toggle = (k) => (
    <label className="check"><input type="checkbox" checked={layers[k]} onChange={() => setLayers({ ...layers, [k]: !layers[k] })} />{nice(k)}</label>
  )

  return (
    <>
      <div className="summary">
        <div><h2>{current.wafer_id}</h2><span className="muted small">{current.filename} · {current.width}×{current.height} · {when(current.created_at)}</span></div>
        <Risk level={current.risk_level} />
        <div><b>{all.length}</b> <span className="muted">findings</span></div>
        <div><b>{current.anomaly_score.toFixed(2)}</b> <span className="muted">anomaly score (threshold {current.anomaly_threshold.toFixed(2)})</span></div>
        <div><b>{(current.latency_ms / 1000).toFixed(1)} s</b> <span className="muted">inference</span></div>
        <div className="row">
          <span className="muted small">Report:</span>
          <a href={`${base}/report.html`} target="_blank" rel="noreferrer">Print</a>
          <a href={`${base}/report.json`} target="_blank" rel="noreferrer">JSON</a>
          <a href={`${base}/report.csv`}>CSV</a>
        </div>
      </div>

      <div className="grid workspace">
        <Card>
          <div className="row">
            {toggle('boxes')}{toggle('masks')}{toggle('heatmap')}
            <label className="check">Opacity<input type="range" min="0.1" max="1" step="0.05" value={layers.opacity}
              onChange={(e) => setLayers({ ...layers, opacity: +e.target.value })} /></label>
          </div>
          <Viewer inspection={current} defects={shown} selected={selected} onSelect={setSelected} layers={layers} />
        </Card>

        <div className="stack">
          <Card title={`Findings (${shown.length}/${all.length})`}>
            <label className="check">Min severity {minSeverity}
              <input type="range" min="0" max="100" value={minSeverity} onChange={(e) => setMin(+e.target.value)} /></label>
            <div className="chips">
              {TYPES.filter((t) => all.some((x) => x.defect_type === t)).map((t) => (
                <button key={t} className={`filter ${hidden.includes(t) ? 'off' : ''}`}
                  onClick={() => setHidden(hidden.includes(t) ? hidden.filter((h) => h !== t) : [...hidden, t])}><Chip type={t} /></button>
              ))}
            </div>
            <ul className="list">
              {shown.map((x, i) => (
                <li key={x.defect_id}><button className={x.defect_id === selected ? 'on' : ''} onClick={() => setSelected(x.defect_id)}>
                  <b>{i + 1}</b><Chip type={x.defect_type} /><span>{x.confidence == null ? '' : pct(x.confidence)}</span><Risk level={x.risk_level} />
                </button></li>
              ))}
              {!shown.length && <li className="muted">{all.length ? 'Everything is filtered out.' : 'No defects or anomalies found.'}</li>}
            </ul>
          </Card>
          {d && <Detail d={d} />}
        </div>
      </div>
      {all.length > 0 && <Card title="Pipeline replay"><PipelineReel inspection={current} /></Card>}
      <Assistant id={id} />
    </>
  )
}

function Detail({ d }) {
  const m = d.measurements
  const rows = [
    ['Severity', `${d.severity} / 100`],
    ['Detector confidence', d.confidence == null ? '—' : pct(d.confidence)],
    d.classifier_type && ['Second classifier', `${nice(d.classifier_type)} (${pct(d.classifier_confidence)})`],
    d.anomaly_score != null && ['Peak anomaly score', d.anomaly_score.toFixed(2)],
    ['Area', `${m.area_px} px²`],
    m.physical && ['Physical area', `${m.physical.area_um2.toPrecision(3)} ± ${m.physical.area_uncertainty_um2.toPrecision(2)} µm²`],
    m.physical && ['Calibration', `${m.physical.pixels_per_um} px/µm`],
    ['Perimeter', `${m.perimeter_px} px`],
    ['Box', `${m.width_px} × ${m.height_px} px`],
    ['Aspect ratio', m.aspect_ratio],
    ['Circularity', m.circularity],
    ['Centroid', `(${m.centroid.join(', ')})`],
    ['Orientation', `${m.orientation_deg}°`],
    ['Mask from', { unet: 'U-Net', patchcore: 'anomaly map', bounding_box: 'bounding box (no mask found)' }[d.mask_source]],
  ].filter(Boolean)
  return (
    <Card title={nice(d.defect_type)}>
      {d.classifier_type && d.classifier_type !== d.defect_type && <p className="warn">⚠ The two models disagree on the category.</p>}
      <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      {d.has_explanation && (
        <figure>
          <img src={`/api/defects/${d.defect_id}/explanation`} alt="Grad-CAM heatmap" />
          <figcaption className="muted small">Grad-CAM: brighter areas drove the second classifier's choice.</figcaption>
        </figure>
      )}
    </Card>
  )
}

function Assistant({ id }) {
  const [log, setLog] = useState([])
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => setLog([]), [id])
  async function ask(question) {
    if (!question.trim() || busy) return
    setBusy(true); setQ('')
    try {
      const a = await api('/assistant', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ inspection_id: id, question }) })
      setLog((l) => [...l, { q: question, ...a }])
    } catch (e) { setLog((l) => [...l, { q: question, answer: e.message, sources: [] }]) }
    setBusy(false)
  }
  return (
    <Card title="Engineering assistant">
      <div className="chat">
        {log.map((m, i) => (
          <div key={i}><p className="you">{m.q}</p><p>{m.answer}</p>
            {m.sources.length > 0 && <p className="muted small">Notes used: {m.sources.join(', ')}</p>}</div>
        ))}
      </div>
      <div className="chips">
        {['Explain the detected defects', 'Which defect is largest?', 'What does the severity score mean?'].map((s) =>
          <button key={s} className="filter" onClick={() => ask(s)}>{s}</button>)}
      </div>
      <form className="row" onSubmit={(e) => { e.preventDefault(); ask(q) }}>
        <input className="grow" value={q} maxLength={500} onChange={(e) => setQ(e.target.value)} placeholder="Ask about this inspection" />
        <button className="button" disabled={busy || !q.trim()}>Ask</button>
      </form>
    </Card>
  )
}
