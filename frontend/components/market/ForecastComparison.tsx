'use client'

import { useState } from 'react'
import useSWR from 'swr'
import { API_BASE } from '@/lib/config'

const days = [1, 5, 10, 15]
const names = ['LightGBM', 'CatBoost', 'Temporal CNN']
type Signals = Record<string, number | null>
type Row = {
  rank: number
  champion: number | null
  models: Record<number, number[]>
  context: Signals
  horizons: Record<number, { gross_pct: number, profit_probability: number }>
}
type Stats = {count: number, mean_net_pct: number | null, mean_over_std: number | null}
type Study = {
  status: string
  as_of: string
  baseline_source?: string
  regime: string
  version: string
  rows: Record<string, Row>
  weights: Record<number, Record<string, number>>
  validation: {
    metrics: Record<number, { direction_accuracy: number, mae_pp: number, brier: number }>
    comparison: { champion: Stats, challenger: Stats }
    cost_pct: number
  }
  forward: {champion: Stats, challenger: Stats}
  promotion: {eligible: boolean, historical_pass: boolean, required_periods: number}
}
type Network = 'lstm' | 'transformer'
type SequenceStudy = {
  status: string
  as_of: string
  baseline_version: string
  test_size: number
  metrics: Record<Network | 'combined' | 'baseline', {
    accuracy: number[], mae: number[], basket: Stats
  }>
  rows: Record<string, {
    forecasts: Record<Network, number[]>
    notes: Record<number, string>
    matches: {date: string, returns: Record<number, number>}[]
    articles: {headline: string, url: string, source: string, published: string}[]
  }>
}
type Decision = {symbol: string, reason: string, specialists?: {
  risk_halted: boolean, news_veto: boolean, decision: string, trend: number
}}

const pct = (n: number | null) => n == null ? 'Pending' : n.toFixed(2) + '%'
async function load<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) throw new Error('Comparison unavailable')
  return response.json()
}

export default function ForecastComparison({ query, decisions, asOf }: {
  query: string, decisions: Decision[], asOf?: string
}) {
  const [h, setH] = useState(15)
  const {data, error} = useSWR(API_BASE + '/api/v1/bot/paper-comparison', load<Study>,
    {refreshInterval: study => study?.status === 'ok' ? 60000 : 5000})
  const {data: study, error: studyError} = useSWR(data?.status === 'ok' ? API_BASE + '/api/v1/bot/sequence-study' : null,
    load<SequenceStudy>, {refreshInterval: result => result?.status === 'ok' ? 60000 : 5000})
  if (error || data?.status === 'unavailable' || data?.status === 'incomplete')
    return <p role="status">Challenger data unavailable. Champion decisions remain independent.</p>
  if (data?.status !== 'ok' || (asOf && data.as_of !== asOf.slice(0, 10)))
    return <p role="status">{data?.status === 'awaiting_close' ? 'Waiting for the closing prices.' : 'Preparing independent forecasts…'}</p>
  const sequence = study?.status === 'ok' && study.as_of === data.as_of ? study : null
  const column = days.indexOf(h)
  const metrics = data.validation.metrics[h]
  const pair = data.validation.comparison
  const rows = Object.entries(data.rows).filter(([symbol]) => symbol.includes(query.trim().toUpperCase()))
    .sort((a, b) => a[1].rank - b[1].rank)
  const weights = Object.values(data.weights[h])
  return (
    <section className="forecast-study" aria-label="Champion and challenger comparison">
      <strong>Champion vs challenger · {data.as_of} · {data.regime} regime</strong>
      <p>{data.baseline_source === 'archived' ? 'Archived champion forecasts. ' : data.baseline_source === 'unavailable' ? 'Champion unavailable. ' : ''}Research ranks use 15-session forecasts and available signals. The paper coordinator checks both 15D neural forecasts separately.</p>
      <div className="forecast-days">
        {days.map(d => <button type="button" key={d} aria-pressed={h === d} onClick={() => setH(d)}>{d}D</button>)}
      </div>
      <p>{names.map((name, i) => name + ' ' + Math.round(weights[i]*100) + '%').join(' · ')}</p>
      <p>2026 test · Direction {pct(metrics.direction_accuracy*100)} · Mean error {metrics.mae_pp.toFixed(2)} pp · Brier score {metrics.brier.toFixed(3)}</p>
      <details>
        <summary>15-session comparison · {data.promotion.eligible ? 'Eligible for review' : 'Promotion blocked'}</summary>
        <p>Historical average net return per top-five basket · Refitted champion {pct(pair.champion.mean_net_pct)} · Challenger {pct(pair.challenger.mean_net_pct)} · {pair.champion.count} periods</p>
        <p>Forward comparison · {data.forward.champion.count} of {data.promotion.required_periods} required periods · Champion {pct(data.forward.champion.mean_net_pct)} · Challenger {pct(data.forward.challenger.mean_net_pct)}</p>
        <p>Both tests use gross price forecasts to select five stocks every 15 sessions. Promotion requires positive net returns and better return per unit of risk in both tests.</p>
      </details>
      {sequence ? <details className="sequence-results">
        <summary>LSTM and Transformer · Paper entry filters</summary>
        <p>Historical 2026 test over {sequence.test_size.toLocaleString('en-IN')} stock dates. Basket results use 15 sessions regardless of the horizon selected above.</p>
        {(['lstm', 'transformer', 'baseline', 'combined'] as const).map(key => {
          const test = sequence.metrics[key]
          const label = {lstm: 'LSTM', transformer: 'Transformer', baseline: 'Original challenger', combined: '80% challenger + 10% each network'}[key]
          return <p key={key}><b>{label}</b> · {h}D direction {pct(100*test.accuracy[column])} · Mean error {test.mae[column].toFixed(2)} pp · 15D net basket average {pct(test.basket.mean_net_pct)}</p>
        })}
        {sequence.baseline_version !== data.version && <p>The challenger has changed since this test.</p>}
      </details> : <p>{studyError || study?.status === 'unavailable' ? 'Neural research unavailable' : 'Preparing neural research…'}</p>}
      <p>Gross forecasts from next open to close. Profit probabilities assume ₹10,000 per stock and {pct(data.validation.cost_pct)} costs. These estimates exclude the contextual ranking adjustment.</p>
      <div className="forecast-list">
        {rows.map(([symbol, row]) => {
          const review = decisions.find(d => d.symbol === symbol)
          const team = review?.specialists
          const estimate = row.horizons[h]
          const evidence = sequence?.rows[symbol]
          return <details key={symbol}>
            <summary><b>#{row.rank} {symbol}</b> · Champion 15D {row.champion == null ? 'Unavailable' : pct(row.champion)} · Challenger {h}D {pct(estimate.gross_pct)} · Profit {pct(100*estimate.profit_probability)}</summary>
            <p>{names.map((name, i) => name + ' ' + pct(row.models[h][i])).join(' · ')}</p>
            {evidence && <section className="sequence-evidence">
              <b>{h}D LSTM {pct(evidence.forecasts.lstm[column])} · Transformer {pct(evidence.forecasts.transformer[column])}</b>
              <p>{evidence.notes[h]}</p>
              <details>
                <summary>Historical matches and dated news</summary>
                <p>Earlier periods for {symbol} with similar momentum, volatility and volume. Gross returns exclude fees. These examples do not set the profit probability.</p>
                {evidence.matches.map(m => <p key={m.date}>{m.date} · {h}D {pct(m.returns[h])}</p>)}
                {evidence.articles.map(item => <p key={item.url}>
                  <a href={item.url} target="_blank" rel="noopener noreferrer" className="underline">{item.headline}</a>
                  {' · '}{item.source} · {item.published.slice(0,10)}
                </p>)}
                {!evidence.articles.length && <p>No verified local news in the 30 days before this close.</p>}
              </details>
            </section>}
            <p>Context scores from −1 to +1 · {Object.entries(row.context).map(([key, v]) => key + ' ' + (v == null ? 'unavailable' : v.toFixed(2))).join(' · ')}</p>
            {team && <p>Champion trend {team.trend?.toFixed(2)} · {team.news_veto ? 'News veto' : 'No news veto'} · {team.risk_halted ? 'Risk halt' : 'No risk halt'} · {team.decision}</p>}
            <p>{review?.reason}</p>
          </details>
        })}
        {!rows.length && <p>No matching stocks</p>}
      </div>
    </section>
  )
}


export function NeuralResearchPanel() {
  const [query, setQuery] = useState('')
  return <details className="paper-review research-panel">
    <summary>Stock forecasts · LSTM, Transformer &amp; historical matches</summary>
    <input aria-label="Filter research stocks" type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="Find a stock" />
    <ForecastComparison query={query} decisions={[]} />
  </details>
}
