import { useEffect, useRef, useState } from 'react'

import { overlayColor } from '../lib.jsx'

// Zoomable image with toggleable layers. View = {x, y, w, h} in image pixels.
export default function Viewer({ inspection: r, defects, selected, onSelect, layers }) {
  const full = { x: 0, y: 0, w: r.width, h: r.height }
  const [view, setView] = useState(full)
  const svg = useRef(null)
  const drag = useRef(null)
  const base = `/api/inspect/${r.inspection_id}`

  const clamp = (v) => {
    const w = Math.min(Math.max(v.w, r.width / 16), r.width)
    const h = (w * r.height) / r.width
    return { w, h, x: Math.min(Math.max(v.x, 0), r.width - w), y: Math.min(Math.max(v.y, 0), r.height - h) }
  }
  const zoom = (factor, fx = 0.5, fy = 0.5) => setView((v) => {
    const w = Math.min(Math.max(v.w * factor, r.width / 16), r.width)
    const h = (w * r.height) / r.width
    return clamp({ w, h, x: v.x + (v.w - w) * fx, y: v.y + (v.h - h) * fy })
  })

  useEffect(() => setView(full), [r.inspection_id])
  useEffect(() => {
    const el = svg.current
    const wheel = (e) => {
      e.preventDefault()
      const b = el.getBoundingClientRect()
      zoom(e.deltaY < 0 ? 0.85 : 1 / 0.85, (e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height)
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  })

  function focus() {
    const d = defects.find((x) => x.defect_id === selected)
    if (!d) return
    const [x1, y1, x2, y2] = d.bounding_box
    const w = Math.max(x2 - x1, ((y2 - y1) * r.width) / r.height) * 2.2
    setView(clamp({ w, h: 0, x: (x1 + x2) / 2 - w / 2, y: (y1 + y2) / 2 - (w * r.height) / r.width / 2 }))
  }

  const unit = view.w / 600 // keeps strokes and labels a constant on-screen size
  return (
    <div className="viewer">
      <div className="row toolbar">
        <button className="ghost" onClick={() => zoom(0.7)} aria-label="Zoom in">＋</button>
        <button className="ghost" onClick={() => zoom(1 / 0.7)} aria-label="Zoom out">－</button>
        <button className="ghost" onClick={() => setView(full)}>Fit</button>
        <button className="ghost" onClick={focus} disabled={!selected}>Zoom to selection</button>
        <span className="muted small">Scroll to zoom · drag to pan</span>
      </div>
      <svg ref={svg} viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`} style={{ aspectRatio: `${r.width}/${r.height}` }}
        onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, view } }}
        onPointerMove={(e) => {
          const d = drag.current
          if (!d || !e.buttons) return
          const scale = d.view.w / svg.current.getBoundingClientRect().width
          setView(clamp({ ...d.view, x: d.view.x - (e.clientX - d.x) * scale, y: d.view.y - (e.clientY - d.y) * scale }))
        }}
        onPointerUp={() => { drag.current = null }}>
        <image href={`${base}/image`} width={r.width} height={r.height} />
        {layers.heatmap && <image href={`${base}/layer/heatmap`} width={r.width} height={r.height} opacity={layers.opacity} />}
        {layers.masks && <image href={`${base}/layer/mask`} width={r.width} height={r.height} opacity={layers.opacity} />}
        {layers.boxes && defects.map((d, i) => {
          const [x1, y1, x2, y2] = d.bounding_box
          const on = d.defect_id === selected
          return (
            <g key={d.defect_id} onClick={() => onSelect(d.defect_id)} className="box">
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="transparent"
                stroke={overlayColor(d.defect_type)} strokeWidth={unit * (on ? 4 : 2)}
                strokeDasharray={d.defect_type === 'unknown_anomaly' ? `${unit * 8} ${unit * 4}` : undefined} />
              <text x={x1} y={Math.max(y1 - unit * 5, unit * 12)} fontSize={unit * 13} fill="#fff"
                stroke="#000" strokeWidth={unit * 3} paintOrder="stroke">{i + 1}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
