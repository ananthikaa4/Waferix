import { useState } from 'react'
import { Card, Empty, ErrorNote, InspectionTable, api, useApi } from '../lib.jsx'

const PAGE = 15

export default function History() {
  const [q, setQ] = useState('')
  const [risk, setRisk] = useState('')
  const [page, setPage] = useState(0)
  const [problem, setProblem] = useState('')
  const { data, error, reload } = useApi(`/inspect?q=${encodeURIComponent(q)}&risk=${risk}&limit=${PAGE}&offset=${page * PAGE}`, 4000)

  async function remove(r) {
    if (!confirm(`Permanently delete the inspection of ${r.wafer_id} (${r.filename}) and its images?`)) return
    try { await api(`/inspect/${r.inspection_id}`, { method: 'DELETE' }); setProblem(''); reload() }
    catch (e) { setProblem(e.message) }
  }

  return (
    <Card title="Inspection history" actions={<>
      <input placeholder="Search wafer or file" value={q} onChange={(e) => { setQ(e.target.value); setPage(0) }} />
      <select value={risk} onChange={(e) => { setRisk(e.target.value); setPage(0) }} aria-label="Risk filter">
        <option value="">All risk levels</option>{['high', 'medium', 'low', 'none'].map((r) => <option key={r}>{r}</option>)}
      </select></>}>
      <ErrorNote>{error || problem}</ErrorNote>
      {data?.items.length ? <InspectionTable items={data.items} onDelete={remove} /> : <Empty>No matching inspections.</Empty>}
      <div className="row end">
        <span className="muted small">{data?.total ?? 0} total</span>
        <button className="ghost" disabled={!page} onClick={() => setPage(page - 1)}>Previous</button>
        <button className="ghost" disabled={!data || (page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </Card>
  )
}
