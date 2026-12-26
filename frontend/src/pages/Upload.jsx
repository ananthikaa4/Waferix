import { useState } from 'react'
import { Card, ErrorNote, api, nice, useApi } from '../lib.jsx'

export default function Upload() {
  const { data: samples } = useApi('/samples')
  const [files, setFiles] = useState([])
  const [meta, setMeta] = useState({ wafer_id: '', batch_id: '', equipment_id: '', pixels_per_um: '', preprocessing: 'original' })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [over, setOver] = useState(false)

  const field = (name, label, props) => (
    <label>{label}
      <input value={meta[name]} onChange={(e) => setMeta({ ...meta, [name]: e.target.value })} {...props} />
    </label>
  )

  async function submit() {
    setBusy(true); setError('')
    let first = null
    const failed = []
    for (const file of files) {
      const form = new FormData()
      form.append('file', file)
      Object.entries(meta).forEach(([k, v]) => v && form.append(k, v))
      try {
        const r = await api('/inspect', { method: 'POST', body: form })
        first ||= r.inspection_id
      } catch (e) { failed.push(`${file.name}: ${e.message}`) }
    }
    setBusy(false)
    if (failed.length) { setError(failed.join(' · ')); setFiles([]) }
    else location.hash = files.length > 1 ? '/history' : `/inspect/${first}`
  }

  async function runSample(name) {
    setError('')
    try {
      const r = await api(`/samples/${name}/inspect`, { method: 'POST' })
      location.hash = `/inspect/${r.inspection_id}`
    } catch (e) { setError(e.message) }
  }

  return (
    <div className="grid two">
      <Card title="Upload images">
        <label className={`drop ${over ? 'over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); setFiles([...e.dataTransfer.files]) }}>
          <input type="file" multiple accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp" onChange={(e) => setFiles([...e.target.files])} />
          <b>{files.length ? files.map((f) => f.name).join(', ') : 'Drop SEM or optical images here'}</b>
          <span className="muted">or click to browse · PNG, JPEG, TIFF, BMP · up to 8192 px</span>
        </label>
        <div className="form">
          {field('wafer_id', 'Wafer ID', { placeholder: 'WAF-001' })}
          {field('batch_id', 'Batch ID', { placeholder: 'optional' })}
          {field('equipment_id', 'Equipment ID', { placeholder: 'optional' })}
          {field('pixels_per_um', 'Pixels per µm', { type: 'number', min: 0, step: 'any', placeholder: 'if calibrated' })}
          <label>Preprocessing
            <select value={meta.preprocessing} onChange={(e) => setMeta({ ...meta, preprocessing: e.target.value })}>
              <option value="original">original (recommended)</option>
              {['gaussian', 'median', 'clahe', 'normalized'].map((p) => <option key={p} value={p}>{p} (experiment)</option>)}
            </select>
          </label>
        </div>
        {meta.preprocessing !== 'original' && (
          <p className="warn small">⚠ The models were trained on unprocessed images. This option can lower accuracy, severely for CLAHE and normalized.</p>
        )}
        <ErrorNote>{error}</ErrorNote>
        <button className="button" disabled={!files.length || busy} onClick={submit}>
          {busy ? 'Uploading…' : files.length > 1 ? `Inspect ${files.length} images` : 'Inspect image'}
        </button>
      </Card>
      <Card title="Or try a sample">
        <p className="muted">Simulated wafer images. Click one to inspect it.</p>
        <div className="samples">
          {samples?.map((n) => (
            <button key={n} onClick={() => runSample(n)}>
              <img src={`/api/samples/${n}`} alt="" loading="lazy" /><span>{nice(n)}</span>
            </button>
          ))}
        </div>
      </Card>
    </div>
  )
}
