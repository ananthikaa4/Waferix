import { useMemo } from 'react'
import { Card, Empty, ErrorNote, Plot, color, nice, useApi } from '../lib.jsx'

const fmt = (v) => (typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(3)) : String(v))

const KEYS = ['map50', 'map50_95', 'precision', 'recall', 'dice', 'iou', 'test_accuracy', 'image_auroc', 'aupro']
const headline = (m) => KEYS.filter((k) => k in m).slice(0, 4).map((k) => `${nice(k)} ${m[k].toFixed(3)}`).join(' · ')

function Table({ rows }) {
  if (!rows?.length) return <p className="muted">Not run.</p>
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  return (
    <div className="scroll"><table className="plain">
      <thead><tr>{cols.map((c) => <th key={c}>{nice(c)}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c}>{r[c] == null ? '—' : fmt(r[c])}</td>)}</tr>)}</tbody>
    </table></div>
  )
}

function Curve({ title, rows, field, type, theme }) {
  const key = JSON.stringify(rows)
  const data = useMemo(() => [{ type: 'scatter', mode: 'lines+markers', x: rows.map((r) => r.epoch), y: rows.map((r) => r[field]),
    line: { width: 2, color: color(type, theme) }, hovertemplate: 'epoch %{x}: %{y:.3f}<extra></extra>' }], [key, theme])
  const layout = useMemo(() => ({ xaxis: { title: 'epoch' }, margin: { l: 40, r: 12, t: 8, b: 40 } }), [])
  return <Card title={title}>{rows.length ? <Plot data={data} layout={layout} theme={theme} height={220} /> : <p className="muted">No history.</p>}</Card>
}

export default function Models({ theme }) {
  const { data, error } = useApi('/models')
  if (!data) return <ErrorNote>{error}</ErrorNote>
  const b = data.benchmarks
  if (!b.detection) return <Empty>No benchmarks found. Run <code>python -m experiments.run_experiments</code>.</Empty>
  return (
    <>
      <p className="warn">All scores are measured on simulated images. They say nothing about performance on real SEM or optical data.</p>
      <Card title="Model versions">
        <Table rows={data.versions.map((v) => ({ model: v.model_name, version: v.version,
          key_metrics: headline(v.evaluation_metrics) }))} />
        <p className="muted small">Training data: {data.versions[0]?.training_dataset}</p>
      </Card>
      <div className="grid two">
        <Curve title="Detector mAP@50 (validation)" rows={data.history.detector} field="map50" type="particle" theme={theme} />
        <Curve title="U-Net Dice (validation)" rows={data.history.unet_basic} field="val_dice" type="crack" theme={theme} />
      </div>
      <Card title="Per-class detection (test)"><Table rows={b.detection.per_class} /></Card>
      <Card title="Image resolution"><Table rows={b.detection.resolution} /></Card>
      <Card title="Confidence threshold"><Table rows={b.detection.confidence} /></Card>
      <Card title="Preprocessing"><Table rows={b.preprocessing} /></Card>
      <Card title="Segmentation comparison"><Table rows={b.segmentation.comparison} /></Card>
      <Card title="Anomaly detection"><Table rows={Object.entries(b.anomaly).map(([method, m]) => ({ method, ...m }))} /></Card>
      <Card title="Inference latency"><Table rows={b.latency} /></Card>
      <p className="muted small">Hardware: {b.hardware}</p>
    </>
  )
}
