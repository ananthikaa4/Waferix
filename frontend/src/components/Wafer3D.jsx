import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'

const R = 1.6 // wafer radius in scene units

// Top face of a 300 mm-style wafer: die grid inside an edge-exclusion ring, with a notch.
function waferTexture() {
  const S = 1024, c = document.createElement('canvas')
  c.width = c.height = S
  const g = c.getContext('2d')
  const cx = S / 2, r = S / 2
  const base = g.createRadialGradient(cx * 0.8, cx * 0.7, 20, cx, cx, r)
  base.addColorStop(0, '#7d7964'); base.addColorStop(1, '#4a4838')
  g.fillStyle = base
  g.beginPath(); g.arc(cx, cx, r, 0, Math.PI * 2); g.fill()

  const die = 46, street = 5, inner = r - 34
  for (let y = -inner; y < inner; y += die + street) {
    for (let x = -inner; x < inner; x += die + street) {
      const corners = [[x, y], [x + die, y], [x, y + die], [x + die, y + die]]
      if (corners.some(([px, py]) => Math.hypot(px, py) > inner)) continue
      const X = cx + x, Y = cx + y
      g.fillStyle = `hsl(${50 + Math.random() * 14}, ${16 + Math.random() * 8}%, ${46 + Math.random() * 7}%)`
      g.fillRect(X, Y, die, die)
      g.fillStyle = 'rgba(40,42,22,.45)'
      for (let k = 6; k < die - 6; k += 7) g.fillRect(X + 5, Y + k, die - 10, 2)
      g.fillStyle = 'rgba(190,205,120,.7)'
      g.fillRect(X + die - 12, Y + 4, 8, 8)
    }
  }
  g.strokeStyle = 'rgba(30,30,18,.6)'; g.lineWidth = 3
  g.beginPath(); g.arc(cx, cx, r - 18, 0, Math.PI * 2); g.stroke()
  g.fillStyle = '#2e2c22'
  g.beginPath(); g.moveTo(cx - 14, S); g.lineTo(cx, S - 18); g.lineTo(cx + 14, S); g.fill()
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = THREE.SRGBColorSpace
  t.anisotropy = 8
  return t
}

function gradientTexture(stops, vertical = false) {
  const c = document.createElement('canvas')
  c.width = vertical ? 4 : 256; c.height = vertical ? 256 : 4
  const g = c.getContext('2d')
  const grad = vertical ? g.createLinearGradient(0, 0, 0, 256) : g.createLinearGradient(0, 0, 256, 0)
  stops.forEach(([o, col]) => grad.addColorStop(o, col))
  g.fillStyle = grad; g.fillRect(0, 0, c.width, c.height)
  return new THREE.CanvasTexture(c)
}

function shadowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 256
  const g = c.getContext('2d')
  const grad = g.createRadialGradient(128, 128, 10, 128, 128, 128)
  grad.addColorStop(0, 'rgba(40,40,20,.4)'); grad.addColorStop(0.75, 'rgba(40,40,20,0)')
  g.fillStyle = grad; g.fillRect(0, 0, 256, 256)
  return new THREE.CanvasTexture(c)
}

export default function Wafer3D({ scanning = false, height }) {
  const host = useRef(null)

  useEffect(() => {
    const el = host.current
    let renderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    } catch {
      return undefined // no WebGL: the container keeps its CSS background
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 0.95
    el.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const pmrem = new THREE.PMREMGenerator(renderer)
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
    scene.environmentIntensity = 0.5
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 50)
    camera.position.set(0, 2.7, 3.7)
    camera.lookAt(0, -0.1, 0)

    const rig = new THREE.Group()
    scene.add(rig)

    const top = new THREE.MeshPhysicalMaterial({
      map: waferTexture(), metalness: 0.45, roughness: 0.32, clearcoat: 0.7, clearcoatRoughness: 0.15,
      iridescence: 0.55, iridescenceIOR: 1.35, // thin-film oxide sheen
    })
    top.iridescenceThicknessMinimum = 180
    top.iridescenceThicknessMaximum = 520
    const edge = new THREE.MeshStandardMaterial({ color: '#8e8a74', metalness: 0.8, roughness: 0.35 })
    const wafer = new THREE.Mesh(new THREE.CylinderGeometry(R, R, 0.035, 160), [edge, top, edge])
    rig.add(wafer)

    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(4, 3.2),
      new THREE.MeshBasicMaterial({ map: shadowTexture(), transparent: true, depthWrite: false }))
    shadow.rotation.x = -Math.PI / 2
    shadow.position.y = -0.32
    scene.add(shadow)

    // Inspection head: a laser line on the wafer, a light sheet up to the head, and a trailing glow.
    // Normal blending: additive light disappears against the beige theme.
    const glowMat = (map, opacity, color = '#a9c23f') => new THREE.MeshBasicMaterial({
      map, color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
    })
    const beam = new THREE.Group()
    const line = new THREE.Mesh(new THREE.PlaneGeometry(0.03, 1), glowMat(null, 1, '#d4ec5c'))
    line.rotation.x = -Math.PI / 2
    const trail = new THREE.Mesh(new THREE.PlaneGeometry(0.6, 1),
      glowMat(gradientTexture([[0, 'rgba(255,255,255,0)'], [1, 'rgba(255,255,255,.6)']]), 0.55))
    trail.rotation.x = -Math.PI / 2
    const sheet = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.85),
      glowMat(gradientTexture([[0, 'rgba(255,255,255,0)'], [1, 'rgba(255,255,255,.6)']], true), 0.4))
    sheet.rotation.y = Math.PI / 2
    sheet.position.y = 0.43
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.12, 0.9),
      new THREE.MeshStandardMaterial({ color: '#4d5626', metalness: 0.7, roughness: 0.35 }))
    head.position.y = 0.9
    const glow = new THREE.PointLight('#d6e09a', 2.5, 2.2)
    glow.position.y = 0.25
    beam.add(line, trail, sheet, head, glow)
    beam.position.y = 0.02
    scene.add(beam)

    const sun = new THREE.DirectionalLight('#fff4dc', 1.6)
    sun.position.set(3, 5, 2)
    scene.add(sun, new THREE.AmbientLight('#f1ebdd', 0.35))

    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    const pointer = { x: 0, y: 0 }
    const onMove = (e) => {
      const b = el.getBoundingClientRect()
      pointer.x = (e.clientX - b.left) / b.width - 0.5
      pointer.y = (e.clientY - b.top) / b.height - 0.5
    }
    el.addEventListener('pointermove', onMove)

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    resize()

    let raf = 0, visible = true
    const t0 = performance.now()
    const frame = () => {
      const t = (performance.now() - t0) / 1000
      wafer.rotation.y = t * 0.12
      rig.rotation.x += (pointer.y * 0.25 - rig.rotation.x) * 0.05
      rig.rotation.z += (-pointer.x * 0.25 - rig.rotation.z) * 0.05
      const w = scanning ? 1.4 : 0.55
      const x = R * 0.94 * Math.sin(t * w)
      const dir = Math.cos(t * w) >= 0 ? 1 : -1
      const chord = 2 * Math.sqrt(Math.max(R * R - x * x, 0.0001)) // beam is clipped to the wafer edge
      beam.position.x = x
      line.scale.y = trail.scale.y = sheet.scale.x = chord
      trail.scale.x = dir // glow always trails behind the direction of travel
      trail.position.x = -0.3 * dir
      renderer.render(scene, camera)
      if (!still && visible) raf = requestAnimationFrame(frame)
    }
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting
      cancelAnimationFrame(raf)
      if (visible) raf = requestAnimationFrame(frame)
    })
    io.observe(el)

    return () => {
      cancelAnimationFrame(raf)
      io.disconnect(); ro.disconnect()
      el.removeEventListener('pointermove', onMove)
      scene.traverse((o) => {
        o.geometry?.dispose()
        ;[o.material].flat().forEach((m) => { m?.map?.dispose(); m?.dispose() })
      })
      scene.environment?.dispose(); pmrem.dispose()
      renderer.dispose(); renderer.forceContextLoss() // browsers cap live WebGL contexts at ~16
      el.removeChild(renderer.domElement)
    }
  }, [scanning])

  return <div className="wafer3d" ref={host} style={height ? { height } : undefined} aria-hidden="true" />
}
