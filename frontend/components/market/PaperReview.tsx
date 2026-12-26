'use client'

import ForecastComparison from './ForecastComparison'
import { useState } from 'react'

type Review = {
  symbol: string
  rank: number
  decision: string
  reason: string
  neural?: {lstm: number[], transformer: number[], joint_veto: boolean}
  exit_check?: string
  specialist_decision?: string
  score?: number
  net_pct?: number | null
}

type Scan = {
  timestamp: string
  preview: boolean
  score_status?: string
  as_of?: string
  reviewed: number
  ranked: number
  reviews: Review[]
  allocation?: { equity: number, invested: number, cash: number, cap_pct: number, manual: string[] }
}

const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 })

export default function PaperReview({ scan }: { scan?: Scan }) {
  const [query, setQuery] = useState('')
  const [forecasts, showForecasts] = useState(false)
  if (!scan?.timestamp) return null
  const account = scan.allocation
  const matches = scan.reviews.filter(row =>
    (row.symbol + ' ' + row.reason).toLowerCase().includes(query.trim().toLowerCase()))
  return (
    <details className="paper-review">
      <summary>Specialist review · {scan.reviewed} of {scan.ranked} stocks · {scan.preview ? 'After-hours preview' : 'Paper scan'}</summary>
      <p>{new Date(scan.timestamp).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata' })} IST · Candidates still need execution checks.</p>
      <p>Paper orders require coordinator approval and fresh quotes. A negative 15D forecast reduces conviction. Two negative forecasts block new buys. Exit rules apply only to managed holdings.</p>
      {scan.score_status !== 'ok' && <p>Scoring unavailable · {scan.score_status}</p>}
      {account && <p>AI capital {rupees.format(account.equity)} · Invested {rupees.format(account.invested)} ·
        {' '}Cash {rupees.format(account.cash)} · Allocation cap {account.cap_pct}%
        {account.manual.length > 0 && ' · Excluded holdings ' + account.manual.join(', ')}</p>}
      <div className="forecast-days">
        <button type="button" aria-pressed={!forecasts} onClick={() => showForecasts(false)}>Decisions</button>
        <button type="button" aria-pressed={forecasts} onClick={() => showForecasts(true)}>Compare forecasts</button>
      </div>
      <input type="search" aria-label="Filter stock decisions" placeholder={forecasts ? "Find a symbol" : "Find a symbol or reason"}
        value={query} onChange={e => setQuery(e.target.value)} />
      {forecasts ? <ForecastComparison asOf={scan.as_of} query={query} decisions={scan.reviews} /> : <>
      <ol tabIndex={0} aria-label="Paper stock decisions">
        {matches.map(row => (
          <li key={row.symbol}>
            <strong>{row.rank}. {row.symbol}</strong>
            <span>{row.decision === 'BUY' ? (row.reason.startsWith('Paper fill') ? 'Bought' : 'Candidate') : 'Hold'}
              {row.score != null && ' · Score ' + row.score.toFixed(3)}
              {row.net_pct != null && ' · Net forecast ' + row.net_pct.toFixed(2) + '%'}</span>
            <span>{row.reason}
              {row.neural && <><br />15D LSTM {row.neural.lstm[3].toFixed(2)}% · Transformer {row.neural.transformer[3].toFixed(2)}%
                {row.neural.joint_veto && ' · Neural veto'}</>}
              {row.exit_check === 'managed' && ' · Managed exit'}
              {row.exit_check === 'manual' && ' · Manual holding'}
            </span>
          </li>
        ))}
      </ol>
      {!matches.length && <p>No matching stocks</p>}
      </>}
    </details>
  )
}
