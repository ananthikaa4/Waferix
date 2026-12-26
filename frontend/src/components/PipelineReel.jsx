import { useEffect, useRef, useState } from 'react'
import { nice, overlayColor } from '../lib.jsx'

const STAGES = [
  ['Input', 'Validated, decoded to grayscale'],
  ['Tiling', '512 px tiles, stride 384'],
  ['Detection', 'YOLOv8n, boxes merged across tiles'],
  ['Segmentation', 'U-Net mask inside each box'],
  ['Anomaly', 'PatchCore distance to normal patches'],
  ['Measurement', 'Geometry and severity per defect'],
]
const STAGE_MS = 2600
const TILE = 512, STRIDE = 384

// Same tile origins as computer_vision/preprocessing/tiling.py.
function starts(length) {
  if (length <= TILE) return [0]
  const s = []
  for (let v = 0; v < length - TILE; v += STRIDE) s.push(v)
  return [...s, length - TILE]
}

const ease = (t) => 1 - (1 - Math.min(Math.max(t, 0), 1)) ** 3

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = reject
    img.src = src
  })
}

// Replays one stored inspection stage by stage from its real layers and boxes.
export default function PipelineReel({ inspection: r }) {
  const canvas = useRef(null)
  const bar = useRef(null)
  const clock = useRef({ stage: 0, start: performance.now(), pausedAt: null })
  const [stage, setStage] = useState(0)
  const [playing, setPlaying] = useState(!matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [assets, setAssets] = useState(null)
  const [recording, setRecording] = useState(false)
  const canRecord = typeof MediaRecorder !== 'undefined' && !!HTMLCanvasElement.prototype.captureStream

  useEffect(() => {
    let live = true
    const base = `/api/inspect/${r.inspection_id}`
    Promise.all([`${base}/image`, `${base}/layer/mask`, `${base}/layer/heatmap`].map(loadImage))
      .then(([image, mask, heat]) => live && setAssets({ image, mask, heat }))
      .catch(() => live && setAssets(null))
    return () => { live = false }
  }, [r.inspection_id])

  useEffect(() => {
    if (!assets) return undefined
    const cv = canvas.current
    const W = 760, H = Math.round((W * r.height) / r.width)
    cv.width = W; cv.height = H
    const g = cv.getContext('2d')
    const k = W / r.width
    const tiles = starts(r.height).flatMap((y) => starts(r.width).map((x) => [x, y]))
    const accent = '#c8d690'
    let raf = 0

    const label = (text, x, y, color) => {
      g.font = '600 13px "Segoe UI", system-ui, sans-serif'
      const w = g.measureText(text).width + 12
      g.fillStyle = 'rgba(20,22,14,.82)'; g.fillRect(x, y - 17, w, 20)
      g.fillStyle = color; g.fillRect(x, y - 17, 3, 20)
      g.fillStyle = '#f1ebdd'; g.fillText(text, x + 7, y - 2)
    }

    const draw = (s, t) => {
      g.clearRect(0, 0, W, H)
      g.save()
      if (s === 0) { g.beginPath(); g.rect(0, 0, W, H * ease(t)); g.clip() }
      g.drawImage(assets.image, 0, 0, W, H)
      g.restore()
      if (s === 0) {
        const y = H * ease(t)
        g.fillStyle = accent; g.fillRect(0, y - 1, W, 2)
      }

      if (s === 1) {
        g.lineWidth = 1.5
        const n = tiles.length, active = Math.min(Math.floor(t * n), n - 1)
        tiles.forEach(([x, y], i) => {
          g.strokeStyle = i === active ? accent : 'rgba(200,214,144,.35)'
          g.fillStyle = 'rgba(164,178,101,.16)'
          if (i === active) g.fillRect(x * k, y * k, TILE * k, TILE * k)
          g.strokeRect(x * k + 1, y * k + 1, TILE * k - 2, TILE * k - 2)
        })
        if (n === 1) { const x = W * ease(t); g.fillStyle = accent; g.fillRect(x - 1, 0, 2, H) }
        label(`tile ${active + 1} / ${n}`, 12, 28, accent)
      }

      if (s >= 3) {
        g.globalAlpha = s === 3 ? ease(t) * 0.85 : 0.55
        g.drawImage(assets.mask, 0, 0, W, H)
        g.globalAlpha = 1
      }
      if (s === 4) {
        g.save()
        g.beginPath(); g.arc(W / 2, H / 2, Math.hypot(W, H) * 0.5 * ease(t), 0, Math.PI * 2); g.clip()
        g.globalAlpha = 0.9; g.drawImage(assets.heat, 0, 0, W, H)
        g.restore()
      }

      if (s >= 2) {
        const n = r.defects.length
        r.defects.forEach((d, i) => {
          const p = s === 2 ? ease(t * n - i) : 1
          if (p <= 0) return
          const [x1, y1, x2, y2] = d.bounding_box.map((v) => v * k)
          const c = overlayColor(d.defect_type)
          const per = 2 * (x2 - x1 + y2 - y1)
          g.strokeStyle = c; g.lineWidth = 2.5
          g.setLineDash(d.defect_type === 'unknown_anomaly' ? [8, 4] : [])
          if (p < 1) { g.setLineDash([per * p, per]) }
          g.strokeRect(x1, y1, x2 - x1, y2 - y1)
          g.setLineDash([])
          if (p >= 1 && s < 5) {
            const conf = d.confidence == null ? 'anomaly' : `${Math.round(d.confidence * 100)}%`
            label(`${i + 1} ${nice(d.defect_type)} · ${conf}`, x1, Math.max(y1 - 4, 20), c)
          }
          if (s === 5) {
            g.globalAlpha = ease(t * 2 - i * 0.2)
            const m = d.measurements
            label(`${i + 1} ${nice(d.defect_type)} · ${m.area_px} px² · L ${m.length_px} px · sev ${d.severity}`,
              x1, Math.max(y1 - 4, 20), c)
            g.globalAlpha = 1
          }
        })
      }

      g.fillStyle = 'rgba(20,22,14,.8)'; g.fillRect(0, H - 34, W, 34)
      g.font = '600 13px "Segoe UI", system-ui, sans-serif'; g.fillStyle = accent
      g.fillText(`${String(s + 1).padStart(2, '0')}  ${STAGES[s][0].toUpperCase()}`, 14, H - 12)
      g.font = '13px "Segoe UI", system-ui, sans-serif'; g.fillStyle = '#d9d3bf'
      g.fillText(STAGES[s][1], 140, H - 12)
      g.textAlign = 'right'; g.fillStyle = '#a8a48c'
      g.fillText(`Waferix · ${r.wafer_id}`, W - 14, H - 12)
      g.textAlign = 'left'
      g.fillStyle = accent; g.fillRect(0, H - 2, W * ((s + t) / STAGES.length), 2)
    }

    const frame = (now) => {
      const c = clock.current
      const elapsed = (c.pausedAt ?? now) - c.start
      let s = c.stage, t = elapsed / STAGE_MS
      if (t >= 1 && c.pausedAt == null) {
        s = (s + 1) % STAGES.length
        c.stage = s; c.start = now; t = 0
        setStage(s)
      }
      t = Math.min(t, 1)
      draw(s, t)
      if (bar.current) bar.current.style.width = `${t * 100}%`
      raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [assets, r])

  useEffect(() => {
    const c = clock.current, now = performance.now()
    if (playing && c.pausedAt != null) { c.start += now - c.pausedAt; c.pausedAt = null }
    if (!playing && c.pausedAt == null) c.pausedAt = now
  }, [playing])

  const jump = (s) => {
    const c = clock.current, now = performance.now()
    c.stage = s; c.start = now
    if (c.pausedAt != null) c.pausedAt = now + STAGE_MS - 1 // paused: show the finished stage
    setStage(s)
  }

  function record() {
    const stream = canvas.current.captureStream(30)
    const type = ['video/webm;codecs=vp9', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m))
    const rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
    const chunks = []
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data)
    rec.onstop = () => {
      const a = document.createElement('a')
      a.href = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' }))
      a.download = `waferix_pipeline_${r.inspection_id.slice(0, 8)}.webm`
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 1000)
      setRecording(false)
    }
    setPlaying(true); jump(0); setRecording(true)
    rec.start()
    setTimeout(() => rec.stop(), STAGE_MS * STAGES.length)
  }

  return (
    <div className="reel">
      <canvas ref={canvas} aria-label="Pipeline replay of this inspection" />
      <div className="stack">
        <ol className="steps">
          {STAGES.map(([name, desc], i) => (
            <li key={name}>
              <button className={i === stage ? 'on' : i < stage ? 'past' : ''} onClick={() => jump(i)} disabled={recording}>
                <i>{i + 1}</i><b>{name}</b><small>{desc}</small>
                {i === stage && <span className="bar" ref={bar} />}
              </button>
            </li>
          ))}
        </ol>
        <div className="row">
          <button className="ghost" onClick={() => setPlaying(!playing)} disabled={recording}>{playing ? 'Pause' : 'Play'}</button>
          {canRecord && <button className="ghost" onClick={record} disabled={recording || !assets}>
            {recording ? 'Recording…' : 'Save as video'}</button>}
        </div>
        <p className="muted small" style={{ margin: 0 }}>
          Replayed from the stored results of this inspection; the stages ran together in {(r.latency_ms / 1000).toFixed(1)} s.
        </p>
      </div>
    </div>
  )
}
