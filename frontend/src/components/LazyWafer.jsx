import { Suspense, lazy } from 'react'

// three.js is ~600 kB, so it loads in its own chunk after the page has rendered.
const Wafer3D = lazy(() => import('./Wafer3D.jsx'))

export default function LazyWafer(props) {
  return (
    <Suspense fallback={<div className="wafer3d" style={props.height ? { height: props.height } : undefined} />}>
      <Wafer3D {...props} />
    </Suspense>
  )
}
