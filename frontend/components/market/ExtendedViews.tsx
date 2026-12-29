'use client'

import { readinessView } from '@/lib/readiness.mjs'

import { useEffect, useMemo, useState } from 'react'
import {
  Activity, AlertTriangle, BarChart3, CheckCircle,
  Database, FileText, Layers, Newspaper, RefreshCw, Search,
  ShieldAlert, Sliders, TrendingDown, TrendingUp, XCircle,
} from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Cell, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import clsx from 'clsx'
import useSWR from 'swr'
import { API_BASE } from '@/lib/config'
import { fetcher, formatTokenExpiry, pnlBg, pnlColor, StatCard, StatusDot } from './MarketViews'
import { formatSignedInr } from '../../lib/format'
import { Sparkline } from './HeroSlidesCarousel'

// ─────────────────────────────────────────────────────────────────────────────
// 1. Market Overview (NIFTY-50 Regime + Ranked 37/67 NSE Universe)
// ─────────────────────────────────────────────────────────────────────────────

export function MarketOverviewView({
  onInspectSymbol,
  onQuickTrade,
}: {
  onInspectSymbol?: (sym: string) => void
  onQuickTrade?: (sym: string) => void
} = {}) {
  const { data: swing, isValidating } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 15000 })
  const { data: intraday } = useSWR(`${API_BASE}/api/v1/signals`, fetcher, { refreshInterval: 15000 })
  const [search, setSearch] = useState('')
  const [sectorFilter, setSectorFilter] = useState('ALL')

  const ranked: any[] = useMemo(() => swing?.all_ranked || [], [swing?.all_ranked])
  const sectors = useMemo(() => ['ALL', ...Array.from(new Set(ranked.map((r) => String(r.sector || 'OTHER'))))], [ranked])
  const filtered = useMemo(() => {
    const q = search.trim().toUpperCase()
    return ranked.filter((r) => {
      if (sectorFilter !== 'ALL' && r.sector !== sectorFilter) return false
      if (q && !String(r.symbol).toUpperCase().includes(q)) return false
      return true
    })
  }, [ranked, search, sectorFilter])

  const positiveCount = ranked.filter((r) => Number(r.predicted_15d_net_pct) > 0).length
  const aboveSma200 = ranked.filter((r) => Number(r.sma200_dist_pct) > 0).length
  const intradaySignals: any[] = intraday?.signals || []

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="NIFTY50 > SMA200"
          value={swing?.nifty_above_sma200 ? 'BULL REGIME' : 'CAUTIOUS'}
          sub={swing?.nifty_above_sma50 ? 'Above 50 DMA & 200 DMA' : 'Below 50 DMA'}
          trend={swing?.nifty_above_sma200 ? 1 : -1}
        />
        <StatCard
          label="Swing Universe Breadth"
          value={`${positiveCount} / ${ranked.length}`}
          sub="POSITIVE 15D NET ALPHA"
          trend={positiveCount > 0 ? 1 : -1}
        />
        <StatCard
          label="Above 200 DMA"
          value={`${aboveSma200} / ${ranked.length}`}
          sub="LONG-TERM UPTREND"
        />
        <StatCard
          label="Registered Master"
          value={`${swing?.universe_symbols?.length ?? '--'} NSE`}
          sub={`${intradaySignals.length} live probes · ${swing?.quotes_synced_at ? 'Live NSE Quotes' : `as of ${swing?.as_of?.slice(0, 10) || '--'}`}`}
        />
      </div>

      <div className="card p-0 overflow-hidden">
        <div className="px-5 py-4 border-b border-terminal-border flex flex-wrap gap-3 justify-between items-center bg-terminal-surface/30">
          <div>
            <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
              <Activity size={16} className="text-accent-primary" />
              NSE 15-Day Swing Screener ({filtered.length} stocks)
            </h3>
            <p className="text-xs text-text-muted mt-0.5">
              Ranked by after-cost 15-session predicted CNC delivery return (net of 0.32% RT cost)
            </p>
          </div>
          <div className="flex flex-wrap gap-2 items-center">
            <div className="relative">
              <Search size={13} className="absolute left-2.5 top-2.5 text-text-muted" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter symbol..."
                className="bg-terminal-bg border border-terminal-border rounded pl-8 pr-3 py-1.5 text-xs font-mono text-text-primary focus:outline-none focus:border-accent-primary/50"
              />
            </div>
            <select
              value={sectorFilter}
              onChange={(e) => setSectorFilter(e.target.value)}
              className="bg-terminal-bg border border-terminal-border rounded px-2.5 py-1.5 text-xs font-mono text-text-primary"
            >
              {sectors.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
            {isValidating && <span className="text-[10px] text-accent-primary font-mono animate-pulse">● SYNCING</span>}
          </div>
        </div>

        <div className="overflow-x-auto max-h-[540px] overflow-y-auto">
          <table className="w-full text-left font-mono text-xs whitespace-nowrap">
            <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-text-muted">
              <tr>
                <th className="py-2.5 px-4">Rank</th>
                <th className="py-2.5 px-4">Symbol</th>
                <th className="py-2.5 px-4">Sector</th>
                <th className="py-2.5 px-4 text-right">Last Close</th>
                <th className="py-2.5 px-4">15D Trend</th>
                <th className="py-2.5 px-4 text-right">Est 15d Net%</th>
                <th className="py-2.5 px-4 text-right">RSI(14)</th>
                <th className="py-2.5 px-4 text-right">Sharpe(20)</th>
                <th className="py-2.5 px-4 text-right">200 DMA%</th>
                <th className="py-2.5 px-4">Signal</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr
                  key={r.symbol}
                  onClick={() => onInspectSymbol?.(r.symbol)}
                  className="border-b border-slate-200/70 hover:bg-blue-50/40 cursor-pointer transition-colors"
                >
                  <td className="py-2 px-4 text-text-muted">#{r.rank}</td>
                  <td className="py-2 px-4 font-bold text-slate-900 hover:text-blue-700">{r.symbol}</td>
                  <td className="py-2 px-4 text-text-secondary">{r.sector}</td>
                  <td className="py-2 px-4 text-right tabular-nums">
                    <div>₹{Number(r.last_close).toFixed(2)}</div>
                    {r.live_change_pct != null && (
                      <div className={clsx('text-[10px]', Number(r.live_change_pct) >= 0 ? 'text-emerald-600' : 'text-rose-600')}>
                        {Number(r.live_change_pct) >= 0 ? '+' : ''}{Number(r.live_change_pct).toFixed(2)}%
                      </div>
                    )}
                  </td>
                  <td className="py-1.5 px-4">
                    <Sparkline
                      values={r.sparkline_15d}
                      positive={Number(r.predicted_15d_net_pct ?? 0) >= 0}
                      height={22}
                      width={74}
                    />
                  </td>
                  <td className={clsx('py-2 px-4 text-right font-semibold tabular-nums', pnlColor(r.predicted_15d_net_pct))}>
                    {r.predicted_15d_net_pct >= 0 ? '+' : ''}{Number(r.predicted_15d_net_pct).toFixed(2)}%
                  </td>
                  <td className="py-2 px-4 text-right tabular-nums">{r.rsi14}</td>
                  <td className="py-2 px-4 text-right tabular-nums">{r.sharpe_20}</td>
                  <td className={clsx('py-2 px-4 text-right tabular-nums', pnlColor(r.sma200_dist_pct))}>
                    {r.sma200_dist_pct >= 0 ? '+' : ''}{r.sma200_dist_pct}%
                  </td>
                  <td className="py-2 px-4">
                    <span className={clsx(
                      'px-2 py-0.5 rounded-md text-[10px] font-bold border',
                      r.direction === 'LONG'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-slate-100 text-slate-500 border-slate-200'
                    )}>
                      {r.direction}
                    </span>
                  </td>
                  <td className="py-2 px-4 text-right">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        onQuickTrade?.(r.symbol)
                      }}
                      className="px-2.5 py-1 rounded-md bg-blue-50 text-blue-700 hover:bg-blue-100 border border-blue-200 text-[10px] font-semibold transition-colors"
                    >
                      Trade
                    </button>
                  </td>
                </tr>
              ))}
              {filtered.length === 0 && (
                <tr><td colSpan={11} className="py-8 text-center text-text-muted">No matching symbols in ranked universe.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Event Radar (Real Public News Events from /api/v1/news)
// ─────────────────────────────────────────────────────────────────────────────

export function EventRadarView() {
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/news?limit=50`, fetcher, { refreshInterval: 20000 })
  const [filter, setFilter] = useState<'ALL' | 'POSITIVE' | 'NEGATIVE' | 'HIGH_CRED'>('ALL')
  const items: any[] = useMemo(() => data?.items || [], [data?.items])

  const filtered = useMemo(() => items.filter((n) => {
    if (filter === 'POSITIVE') return n.sentiment_label === 'POSITIVE'
    if (filter === 'NEGATIVE') return n.sentiment_label === 'NEGATIVE'
    if (filter === 'HIGH_CRED') return Number(n.credibility_score ?? 0) >= 0.8
    return true
  }), [items, filter])

  const highCred = items.filter((n) => Number(n.credibility_score ?? 0) >= 0.8).length
  const posCount = items.filter((n) => n.sentiment_label === 'POSITIVE').length
  const negCount = items.filter((n) => n.sentiment_label === 'NEGATIVE').length

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard label="Tracked Catalysts" value={`${items.length}`} sub="INGESTED PUBLIC EVENTS" />
        <StatCard label="High Credibility" value={`${highCred}`} sub="CREDIBILITY >= 80%" />
        <StatCard label="Bullish Events" value={`${posCount}`} sub="POSITIVE SENTIMENT" trend={1} />
        <StatCard label="Bearish Events" value={`${negCount}`} sub="NEGATIVE SENTIMENT" trend={negCount > 0 ? -1 : 0} />
      </div>

      <div className="card p-0 overflow-hidden">
        <div className="px-5 py-4 border-b border-terminal-border flex flex-wrap gap-2 justify-between items-center bg-terminal-surface/30">
          <div className="flex items-center gap-2">
            <Newspaper size={16} className="text-accent-primary" />
            <h3 className="text-sm font-semibold text-text-primary">Public Event Radar &amp; Catalyst Stream</h3>
          </div>
          <div className="flex gap-1.5 font-mono text-[11px]">
            {([
              ['ALL', 'All'],
              ['HIGH_CRED', 'High Credibility'],
              ['POSITIVE', 'Positive'],
              ['NEGATIVE', 'Negative'],
            ] as const).map(([key, lbl]) => (
              <button
                key={key}
                type="button"
                onClick={() => setFilter(key)}
                className={clsx(
                  'px-2.5 py-1 rounded border',
                  filter === key ? 'border-accent-primary text-accent-primary bg-accent-primary/10' : 'border-terminal-border text-text-muted'
                )}
              >
                {lbl}
              </button>
            ))}
            {isValidating && <span className="ml-2 text-accent-primary self-center">● LIVE</span>}
          </div>
        </div>
        <div className="divide-y divide-terminal-border max-h-[540px] overflow-y-auto">
          {filtered.length === 0 ? (
            <div className="p-8 text-center text-xs font-mono text-text-muted">No matching catalysts in events database.</div>
          ) : filtered.map((n, i) => (
            <div key={n.id || i} className="p-4 hover:bg-terminal-cardHover transition-colors">
              <div className="flex justify-between gap-4 items-start">
                <p className="text-sm font-medium text-text-primary">{n.headline}</p>
                <span className="px-2 py-0.5 rounded border border-terminal-border text-[10px] font-mono text-text-secondary shrink-0">
                  {n.verification_status || 'PUBLIC'}
                </span>
              </div>
              <div className="flex flex-wrap gap-4 mt-2 text-[11px] font-mono text-text-muted">
                <span className="flex items-center gap-1.5">
                  <StatusDot status={n.sentiment_label === 'POSITIVE' ? 'positive' : n.sentiment_label === 'NEGATIVE' ? 'negative' : 'neutral'} />
                  {n.sentiment_label}
                </span>
                <span>{n.publisher}</span>
                <span>{n.event_type}</span>
                <span>CRED: {((n.credibility_score ?? 0) * 100).toFixed(0)}%</span>
                <span>{n.published_at ? new Date(n.published_at).toLocaleString('en-IN') : '--'}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Company Intel (67-Symbol Live Upstox Quote + Swing & Position Inspector)
// ─────────────────────────────────────────────────────────────────────────────

export function CompanyIntelView({
  selectedSymbol,
  onQuickTrade,
}: {
  selectedSymbol?: string
  onQuickTrade?: (sym: string) => void
} = {}) {
  const { data: swing } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 10000 })
  const { data: posData } = useSWR(`${API_BASE}/api/v1/portfolio/positions`, fetcher, { refreshInterval: 4000 })
  const symbols: string[] = useMemo(() => swing?.universe_symbols || [], [swing?.universe_symbols])
  const [selected, setSelected] = useState(selectedSymbol || '')
  useEffect(() => {
    if (selectedSymbol) {
      setSelected(selectedSymbol)
    } else if (!selected && symbols.length > 0) {
      setSelected(symbols[0])
    }
  }, [selectedSymbol, selected, symbols])
  const { data: quote, isValidating: loadingQuote, error: quoteErr } = useSWR(
    selected ? `${API_BASE}/api/v1/signals/quote/${encodeURIComponent(selected)}` : null,
    fetcher,
    { refreshInterval: 10000 }
  )

  const swingRow = (swing?.all_ranked || []).find((r: any) => r.symbol === selected)
  const heldPos = (posData?.positions || []).find((p: any) => p.symbol === selected)

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="card p-5 flex flex-wrap gap-3 items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
            <Layers size={16} className="text-accent-primary" />
            Company Intel ({symbols.length} Upstox NSE Equities)
          </h3>
          <p className="text-xs text-text-muted mt-0.5">Live Upstox quote, circuit limits, Swing Alpha score &amp; active paper position</p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
            className="bg-white border border-slate-200 focus:border-blue-500 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 min-w-[200px] shadow-sm outline-none"
          >
            {symbols.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
          {onQuickTrade && (
            <button
              type="button"
              onClick={() => onQuickTrade(selected)}
              className="px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shadow-sm transition-colors"
            >
              Quick Paper Order ({selected})
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label={`${selected} Live LTP`}
          value={quote?.ltp ? `₹${Number(quote.ltp).toFixed(2)}` : loadingQuote ? 'Loading...' : '--'}
          sub={quote?.instrument_key || (quoteErr ? 'Quote unavailable' : 'Upstox Official Feed')}
        />
        <StatCard
          label="Sector"
          value={quote?.sector || swingRow?.sector || '--'}
          sub={`Volume: ${Number(quote?.volume || 0).toLocaleString('en-IN')}`}
        />
        <StatCard
          label="15d Swing Forecast"
          value={swingRow ? `${swingRow.predicted_15d_net_pct >= 0 ? '+' : ''}${swingRow.predicted_15d_net_pct}%` : 'Extended 66'}
          sub={swingRow ? `Rank #${swingRow.rank} · ${swingRow.direction}` : 'Quote-ready (Next-50)'}
          trend={swingRow?.predicted_15d_net_pct}
        />
        <StatCard
          label="Paper Holding"
          value={heldPos ? `${heldPos.quantity} sh` : '0 sh'}
          sub={heldPos ? `Avg ₹${Number(heldPos.avg_price).toFixed(2)} · P&L ${heldPos.pnl >= 0 ? '+' : ''}₹${Number(heldPos.pnl).toFixed(2)}` : 'Not held in paper portfolio'}
          trend={heldPos?.pnl}
        />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card p-5 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary">Upstox Live OHLC &amp; Circuits</h4>
          <div className="grid grid-cols-2 gap-3 font-mono text-xs">
            {[
              ['Open', quote?.open ? `₹${quote.open}` : '--'],
              ['High / Low', quote?.high ? `₹${quote.high} / ₹${quote.low}` : '--'],
              ['Prev Close', quote?.close ? `₹${quote.close}` : '--'],
              ['Avg Traded Price', quote?.avg_price ? `₹${quote.avg_price}` : '--'],
              ['Upper Circuit', quote?.upper_circuit ? `₹${quote.upper_circuit}` : '--'],
              ['Lower Circuit', quote?.lower_circuit ? `₹${quote.lower_circuit}` : '--'],
            ].map(([k, v]) => (
              <div key={k} className="border-b border-terminal-border/40 pb-2 flex justify-between">
                <span className="text-text-muted">{k}</span>
                <span className="text-text-primary font-semibold">{v}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="card p-5 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary">Technical &amp; Alpha Factor Breakdown</h4>
          {swingRow ? (
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              {[
                ['Gross 15d Pred', `${swingRow.predicted_15d_gross_pct}%`],
                ['Net After 0.32% RT', `${swingRow.predicted_15d_net_pct}%`],
                ['RSI(14)', `${swingRow.rsi14}`],
                ['Sharpe(20)', `${swingRow.sharpe_20}`],
                ['20d Return', `${swingRow.ret_20 ?? '--'}%`],
                ['200 DMA Dist', `${swingRow.sma200_dist_pct}%`],
                ['Dist 20d High', `${swingRow.dist_20_high_pct ?? '--'}%`],
                ['Dist 60d High', `${swingRow.dist_60_high_pct ?? '--'}%`],
              ].map(([k, v]) => (
                <div key={k} className="border-b border-terminal-border/40 pb-2 flex justify-between">
                  <span className="text-text-muted">{k}</span>
                  <span className="text-text-primary font-semibold">{v}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs font-mono text-text-muted">
              {selected} is mapped in the Upstox Instrument Master (`INSTRUMENT_KEYS`) with live quotes enabled and Schema v4 walk-forward rankings.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Causal Map (Real Schema v3 Model Factor Attribution Weights)
// ─────────────────────────────────────────────────────────────────────────────

export function CausalMapView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 15000 })
  const coefs: Record<string, number> = readiness?.swing_15d_model?.top_ridge_coefficients || {}
  const chartData = Object.entries(coefs)
    .map(([feature, weight]) => ({ feature, weight: Number(weight), absWeight: Math.abs(Number(weight)) }))
    .sort((a, b) => b.absWeight - a.absWeight)

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="card p-5">
        <div className="flex justify-between items-start mb-4">
          <div>
            <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
              <Database size={16} className="text-accent-primary" />
              Alpha Factor Causal Attribution (Schema v{readiness?.swing_15d_model?.schema_version ?? 4} · {readiness?.swing_15d_model?.model_configuration?.feature_count ?? 28} Orthogonal Features)
            </h3>
            <p className="text-xs text-text-muted mt-1">
              Exact signed standardized Ridge regression weights (`alpha={readiness?.swing_15d_model?.model_configuration?.ridge_alpha ?? 1200}`, `1%–99%` winsorizer, collinear `excess_*` features pruned)
            </p>
          </div>
          <span className="text-[10px] font-mono px-2 py-1 rounded bg-fin-pos/10 text-fin-pos border border-fin-pos/30">
            REAL MODEL WEIGHTS
          </span>
        </div>

        <div className="h-[460px]">
          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData.slice(0, 16)} layout="vertical" margin={{ top: 5, right: 20, left: 95, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: '#64748B', fontSize: 10, fontFamily: 'monospace' }} />
                <YAxis type="category" dataKey="feature" width={95} tick={{ fill: '#0F172A', fontSize: 11, fontFamily: 'monospace' }} />
                <ReferenceLine x={0} stroke="#CBD5E1" />
                <Tooltip formatter={(val: any) => [`${Number(val).toFixed(4)}`, 'Ridge Coef']} />
                <Bar dataKey="weight" radius={[2, 2, 2, 2]}>
                  {chartData.slice(0, 16).map((entry) => (
                    <Cell key={entry.feature} fill={pnlBg(entry.weight)} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs font-mono text-text-muted">Loading model coefficients...</div>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
        <div className="card p-4">
          <p className="text-text-muted uppercase text-[10px]">Pullback Mean-Reversion</p>
          <p className="text-text-primary mt-1 font-semibold">dist_60_high ({coefs.dist_60_high ?? '--'}), ret_20 ({coefs.ret_20 ?? '--'})</p>
          <p className="text-text-muted mt-1">Negative weights reward oversold quality pullbacks below 60-day highs.</p>
        </div>
        <div className="card p-4">
          <p className="text-text-muted uppercase text-[10px]">Structural Trend Anchor</p>
          <p className="text-text-primary mt-1 font-semibold">sma200_dist ({coefs.sma200_dist ?? '--'}), dist_20_high ({coefs.dist_20_high ?? '--'})</p>
          <p className="text-text-muted mt-1">Positive weights favor names holding long-term 200 DMA uptrends.</p>
        </div>
        <div className="card p-4">
          <p className="text-text-muted uppercase text-[10px]">Market Regime Filter</p>
          <p className="text-text-primary mt-1 font-semibold">mkt_ret_20 ({coefs.mkt_ret_20 ?? '--'}), mkt_vol_20 ({coefs.mkt_vol_20 ?? '--'})</p>
          <p className="text-text-muted mt-1">Orthogonalized market context replaces collinear `excess_*` terms.</p>
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 5 & 6. Expectations & Priced-In Diagnostics
// ─────────────────────────────────────────────────────────────────────────────

export function ExpectationsView() {
  const { data: swing } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 15000 })
  const { data: signals } = useSWR(`${API_BASE}/api/v1/signals`, fetcher, { refreshInterval: 15000 })
  const { data: ledger } = useSWR(`${API_BASE}/api/v1/bot/swing/ledger`, fetcher, { refreshInterval: 15000 })

  const recs: any[] = swing?.recommendations || []
  const dirModel = signals?.direction_model
  const tranches: any[] = ledger?.ledger?.tranches || []

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <StatCard
          label="Active 15d CNC Tranche Picks"
          value={`${recs.length} / 5`}
          sub={`Hurdle > 0.32% RT Cost · As of ${swing?.as_of?.slice(0, 10) || '--'}`}
          trend={recs.length > 0 ? 1 : 0}
        />
        <StatCard
          label="Next-Session Model Gate"
          value={(dirModel?.state || 'UNKNOWN').toUpperCase()}
          sub={dirModel?.test_mae_pct ? `MAE ${dirModel.test_mae_pct}% vs ${dirModel.baseline_mae_pct}% baseline` : 'Withheld when < baseline'}
        />
        <StatCard
          label="Prospective Ledger Tranches"
          value={`${tranches.length} logged`}
          sub={`Open: ${ledger?.aggregate?.open_tranches ?? 0} · Resolved: ${ledger?.aggregate?.resolved_tranches ?? 0}`}
        />
      </div>

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-3">Current Model Return Expectations vs Transaction Cost Hurdle</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-terminal-border text-text-muted">
                <th className="py-2 px-3">Symbol</th>
                <th className="py-2 px-3 text-right">Last Close</th>
                <th className="py-2 px-3 text-right">Gross 15d%</th>
                <th className="py-2 px-3 text-right">Cost Hurdle</th>
                <th className="py-2 px-3 text-right">Net Expected%</th>
                <th className="py-2 px-3 text-right">Allocated ₹</th>
              </tr>
            </thead>
            <tbody>
              {recs.map((r) => (
                <tr key={r.symbol} className="border-b border-terminal-border/40">
                  <td className="py-2 px-3 font-bold text-text-primary">{r.symbol}</td>
                  <td className="py-2 px-3 text-right">₹{r.last_close}</td>
                  <td className="py-2 px-3 text-right text-accent-primary">+{r.predicted_15d_gross_pct}%</td>
                  <td className="py-2 px-3 text-right text-text-muted">0.32%</td>
                  <td className="py-2 px-3 text-right text-fin-pos font-bold">+{r.predicted_15d_net_pct}%</td>
                  <td className="py-2 px-3 text-right">₹{(Number(r.last_close) * Number(r.suggested_qty)).toFixed(2)}</td>
                </tr>
              ))}
              {recs.length === 0 && (
                <tr><td colSpan={6} className="py-6 text-center text-text-muted">No recommendations cleared hurdle.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

export function PricedInView() {
  const { data: swing } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 15000 })
  const ranked: any[] = useMemo(() => swing?.all_ranked || [], [swing?.all_ranked])
  const oversoldPullbacks = [...ranked].filter((r) => Number(r.sma200_dist_pct) > -5 && Number(r.rsi14) <= 45).slice(0, 10)
  const stretchedNames = [...ranked].sort((a, b) => Number(b.rsi14) - Number(a.rsi14)).slice(0, 10)

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 animate-fade-in">
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-1 flex items-center gap-2">
          <TrendingUp size={15} className="text-fin-pos" /> Unpriced Pullback Candidates (RSI &le; 45)
        </h3>
        <p className="text-xs text-text-muted mb-3">Stocks below short-term overbought levels retaining trend support</p>
        <table className="w-full text-left font-mono text-xs">
          <thead>
            <tr className="border-b border-terminal-border text-text-muted">
              <th className="py-2">Symbol</th>
              <th className="py-2 text-right">RSI(14)</th>
              <th className="py-2 text-right">60d High%</th>
              <th className="py-2 text-right">Est Net%</th>
            </tr>
          </thead>
          <tbody>
            {oversoldPullbacks.map((r) => (
              <tr key={r.symbol} className="border-b border-terminal-border/40">
                <td className="py-2 font-bold">{r.symbol}</td>
                <td className="py-2 text-right text-fin-pos">{r.rsi14}</td>
                <td className="py-2 text-right">{r.dist_60_high_pct ?? '--'}%</td>
                <td className={clsx('py-2 text-right', pnlColor(r.predicted_15d_net_pct))}>{r.predicted_15d_net_pct}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-1 flex items-center gap-2">
          <TrendingDown size={15} className="text-fin-warn" /> Priced-In / Extended Momentum (Highest RSI)
        </h3>
        <p className="text-xs text-text-muted mb-3">Extended names where upside is increasingly priced in short-term</p>
        <table className="w-full text-left font-mono text-xs">
          <thead>
            <tr className="border-b border-terminal-border text-text-muted">
              <th className="py-2">Symbol</th>
              <th className="py-2 text-right">RSI(14)</th>
              <th className="py-2 text-right">20d Ret%</th>
              <th className="py-2 text-right">Est Net%</th>
            </tr>
          </thead>
          <tbody>
            {stretchedNames.map((r) => (
              <tr key={r.symbol} className="border-b border-terminal-border/40">
                <td className="py-2 font-bold">{r.symbol}</td>
                <td className={clsx('py-2 text-right', r.rsi14 >= 65 ? 'text-fin-warn' : 'text-text-primary')}>{r.rsi14}</td>
                <td className="py-2 text-right">{r.ret_20 ?? '--'}%</td>
                <td className={clsx('py-2 text-right', pnlColor(r.predicted_15d_net_pct))}>{r.predicted_15d_net_pct}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 7, 8, 9. Backtesting, Strategy Lab & Model Lab (Zero Static Placeholders)
// ─────────────────────────────────────────────────────────────────────────────

export function BacktestingView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 15000 })
  const swing = readiness?.swing_15d_model
  const folds: any[] = [
    ...(swing?.dev_folds || []).map((f: any) => ({ ...f, name: f.fold })),
    ...(swing?.blind_holdout ? [{ ...swing.blind_holdout, name: swing?.holdout_policy || 'locked_holdout' }] : []),
  ]

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="Swing Dev OOS Net"
          value={formatSignedInr(swing?.summary?.combined_net_profit ?? 0)}
          sub={`vs Nifty50 B&H ${formatSignedInr(swing?.summary?.combined_nifty50_buy_hold_profit ?? 0)}`}
          trend={(swing?.summary?.combined_net_profit ?? 0) >= 0 ? 1 : -1}
        />
        <StatCard
          label="Profit Factor · DSR"
          value={`${swing?.summary?.combined_profit_factor ?? '--'} · ${swing?.summary?.deflated_sharpe_ratio ?? '--'}`}
          sub="RUPEE DP ₹23.60 + 20% STCG"
          trend={(swing?.summary?.deflated_sharpe_ratio ?? 0) >= 0 ? 1 : -1}
        />
        <StatCard
          label="Blind Holdout (Post-Tax)"
          value={formatSignedInr(swing?.blind_holdout?.mean_net_profit ?? 0, 2, 2)}
          sub={`Nifty50: ${formatSignedInr(swing?.blind_holdout?.benchmark_nifty50_buy_hold_profit ?? 0, 2, 2)} · EW: ${formatSignedInr(swing?.blind_holdout?.benchmark_equal_weight_profit ?? 0, 2, 2)}`}
          trend={(swing?.blind_holdout?.mean_net_profit ?? 0) >= 0 ? 1 : -1}
        />
        <StatCard
          label="Validation Gates"
          value={(() => {
            const g = swing?.gates ? Object.values(swing.gates) : []
            const passed = g.filter(Boolean).length
            return g.length ? `${passed} / ${g.length} PASS` : (swing?.swing_oos_ready ? 'PASS' : 'BLOCKED')
          })()}
          sub={`Daily MTM DD: ${swing?.blind_holdout?.daily_mtm_max_drawdown_pct ?? swing?.blind_holdout?.worst_offset_max_drawdown_pct ?? '--'}%`}
          trend={swing?.swing_oos_ready ? 1 : -1}
        />
      </div>

      <div className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
            <BarChart3 size={16} className="text-accent-primary" />
            Purged Chronological Folds + Blind Holdout (Strategy vs Equal-Weight NIFTY50 Benchmark)
          </h3>
          <a
            href={`${API_BASE}/api/v1/signals/backtest-report`}
            target="_blank"
            rel="noreferrer"
            className="text-xs font-mono px-2.5 py-1 rounded-lg border border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100 transition"
          >
            Open HTML Tear-Sheet ↗
          </a>
        </div>
        <div className="h-[240px] mb-5">
          {folds.length > 0 && (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={folds}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#64748B', fontSize: 10, fontFamily: 'monospace' }} />
                <YAxis tick={{ fill: '#64748B', fontSize: 10, fontFamily: 'monospace' }} tickFormatter={(v) => `₹${v}`} />
                <ReferenceLine y={0} stroke="#CBD5E1" />
                <Tooltip />
                <Bar dataKey="mean_net_profit" name="Swing AI Net ₹" fill="#059669" radius={[4, 4, 0, 0]} />
                <Bar dataKey="benchmark_equal_weight_profit" name="Benchmark ₹" fill="#2563EB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-terminal-border text-text-muted">
                <th className="py-2">Fold</th>
                <th className="py-2">Window</th>
                <th className="py-2 text-right">AI Net ₹</th>
                <th className="py-2 text-right">Benchmark ₹</th>
                <th className="py-2 text-right">WR%</th>
                <th className="py-2 text-right">PF</th>
                <th className="py-2 text-right">Max DD%</th>
                <th className="py-2 text-right">IC</th>
              </tr>
            </thead>
            <tbody>
              {folds.map((f) => (
                <tr key={f.name} className="border-b border-terminal-border/40">
                  <td className="py-2 font-bold text-text-primary">{f.name}</td>
                  <td className="py-2 text-text-muted">{f.start?.slice(0, 10)} → {f.end?.slice(0, 10)}</td>
                  <td className={clsx('py-2 text-right font-semibold', pnlColor(f.mean_net_profit))}>₹{f.mean_net_profit}</td>
                  <td className={clsx('py-2 text-right', pnlColor(f.benchmark_equal_weight_profit))}>₹{f.benchmark_equal_weight_profit}</td>
                  <td className="py-2 text-right">{f.mean_win_rate_pct}%</td>
                  <td className="py-2 text-right">{f.mean_profit_factor}</td>
                  <td className="py-2 text-right">{f.worst_offset_max_drawdown_pct}%</td>
                  <td className="py-2 text-right">{f.mean_daily_spearman_ic}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {(swing?.capital_sensitivity?.length > 0 || Object.keys(swing?.horizon_sensitivity || {}).length > 0) && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {swing?.capital_sensitivity?.length > 0 && (
            <div className="card p-5 font-mono text-xs">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-3">
                Account Capital Sensitivity (Rupee DP ₹23.60 + 20% STCG)
              </h4>
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-terminal-border text-text-muted">
                    <th className="py-1.5">Capital</th>
                    <th className="py-1.5 text-right">Post-Tax ₹</th>
                    <th className="py-1.5 text-right">Ret%</th>
                    <th className="py-1.5 text-right">Fee Drag%</th>
                    <th className="py-1.5 text-right">Trades</th>
                  </tr>
                </thead>
                <tbody>
                  {(swing.capital_sensitivity || []).map((c: any) => (
                    <tr key={c.capital_inr} className="border-b border-terminal-border/40">
                      <td className="py-1.5 font-bold text-text-primary">₹{Number(c.capital_inr).toLocaleString('en-IN')}</td>
                      <td className={clsx('py-1.5 text-right font-semibold', pnlColor(c.net_profit_inr))}>{formatSignedInr(c.net_profit_inr)}</td>
                      <td className="py-1.5 text-right">{c.return_pct}%</td>
                      <td className={clsx('py-1.5 text-right', c.fee_drag_pct_of_gross > 35 ? 'text-fin-neg' : 'text-fin-pos')}>{c.fee_drag_pct_of_gross}%</td>
                      <td className="py-1.5 text-right">{c.trades}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {Object.keys(swing?.horizon_sensitivity || {}).length > 0 && (
            <div className="card p-5 font-mono text-xs">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-3">
                Holding Horizon Robustness (5 / 10 / 15 / 20 Sessions)
              </h4>
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-terminal-border text-text-muted">
                    <th className="py-1.5">Horizon</th>
                    <th className="py-1.5 text-right">Mean IC</th>
                    <th className="py-1.5 text-right">Post-Tax ₹</th>
                    <th className="py-1.5 text-right">PF</th>
                    <th className="py-1.5 text-right">Max DD%</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(swing.horizon_sensitivity || {}).map(([k, h]: [string, any]) => (
                    <tr key={k} className="border-b border-terminal-border/40">
                      <td className="py-1.5 font-bold text-text-primary">{k}</td>
                      <td className="py-1.5 text-right">{h.mean_daily_ic}</td>
                      <td className={clsx('py-1.5 text-right font-semibold', pnlColor(h.net_profit_inr))}>{formatSignedInr(h.net_profit_inr)}</td>
                      <td className="py-1.5 text-right">{h.profit_factor}</td>
                      <td className="py-1.5 text-right">{h.max_drawdown_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export function StrategyLabView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 15000 })
  const { data: killRule } = useSWR(`${API_BASE}/api/v1/bot/kill-rule`, fetcher, { refreshInterval: 10000 })
  const { data: cc } = useSWR(`${API_BASE}/api/v1/bot/champion-challenger`, fetcher, { refreshInterval: 20000 })
  const { data: targetPort } = useSWR(`${API_BASE}/api/v1/bot/target-portfolio`, fetcher, { refreshInterval: 20000 })
  const swing = readiness?.swing_15d_model || {}
  const rules = swing?.strategy_rules || {}
  const gatesObj = swing?.gates ? Object.values(swing.gates) : []
  const passedGates = gatesObj.filter(Boolean).length

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-3 flex items-center gap-2">
          <Sliders size={16} className="text-accent-primary" />
          Production Strategy Specification — `swing_15d_cnc_delivery`
        </h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono text-xs">
          {[
            ['Holding Horizon', `${rules.holding_horizon_sessions ?? 15} sessions (5/10/15/20d tested)`],
            ['Rebalance Cadence', `Every ${rules.rebalance_step_sessions ?? 5} sessions · Next Open + 5 bps`],
            ['Max Concurrent Picks', `${rules.max_positions_concurrent ?? rules.max_positions_per_tranche ?? 10} stocks · ${rules.sizing_mode ?? 'HRP'} sizing`],
            ['Sector Concentration Cap', `<= ${rules.max_per_sector ?? 3} per sector · Factor Vetoes ON`],
            ['Total Capital Cap', `${rules.total_deployed_pct ?? 75}% CNC (VIX Regime Throttled)`],
            ['Rupee Cost & Tax Model', `Min(2.5%,₹20) + ₹23.60 DP + 20% STCG`],
            ['Daily MTM Risk Stops', `-${Math.abs(Number(rules.hard_stop_pct ?? 7.5))}% Hard Stop · +${rules.trailing_arm_pct ?? 5.5}%->+${rules.trailing_lock_pct ?? 2.2}% Trail`],
            ['Validation Gates', gatesObj.length ? `${passedGates}/${gatesObj.length} (${readiness?.swing_oos_ready ? 'VALIDATED' : 'RESEARCH/GATED'})` : (readiness?.swing_oos_ready ? 'VALIDATED' : 'BLOCKED')],
          ].map(([k, v]) => (
            <div key={k} className="border border-blue-100/80 rounded-xl p-3 bg-white/75 backdrop-blur-sm shadow-sm">
              <div className="text-[10px] text-text-muted uppercase">{k}</div>
              <div className="text-sm font-bold text-text-primary mt-1">{v}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="card p-5">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-3">Validation &amp; Governance Matrix</h4>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono text-xs">
          <div className={`border rounded p-4 ${readiness?.swing_oos_ready ? 'border-fin-pos/40 bg-fin-pos/5' : 'border-fin-warn/40 bg-fin-warn/5'}`}>
            <div className={readiness?.swing_oos_ready ? 'text-fin-pos font-bold' : 'text-fin-warn font-bold'}>1. Locked Holdout ({swing?.holdout_policy || 'from_2026_01_01'})</div>
            <div className="text-text-muted mt-1">Status: {readiness?.swing_oos_ready ? 'VALIDATED' : 'GATES INCOMPLETE'}</div>
            <div className="text-text-primary mt-2">
              PF {swing?.summary?.combined_profit_factor ?? '--'} · Holdout {formatSignedInr(swing?.blind_holdout?.mean_net_profit)} vs Nifty50 {formatSignedInr(swing?.blind_holdout?.benchmark_nifty50_buy_hold_profit)}
            </div>
          </div>
          <div className={`border rounded p-4 ${(swing?.summary?.deflated_sharpe_ratio ?? 0) >= 0 ? 'border-fin-pos/40 bg-fin-pos/5' : 'border-fin-warn/40 bg-fin-warn/5'}`}>
            <div className={(swing?.summary?.deflated_sharpe_ratio ?? 0) >= 0 ? 'text-fin-pos font-bold' : 'text-fin-warn font-bold'}>2. DSR &amp; CPCV Multiple-Testing</div>
            <div className="text-text-muted mt-1">
              CPCV Paths: {swing?.cpcv_summary?.paths ?? 0} · PBO: {swing?.summary?.cpcv_pbo ?? '--'}
            </div>
            <div className="text-text-primary mt-2">
              DSR {swing?.summary?.deflated_sharpe_ratio ?? '--'} (p={swing?.summary?.dsr_probability ?? '--'}) · CPCV Med SR {swing?.summary?.cpcv_median_sharpe ?? '--'}
            </div>
          </div>
          <div className={`border rounded p-4 ${killRule?.triggered ? 'border-fin-neg/50 bg-fin-neg/5' : 'border-blue-200 bg-blue-50/40'}`}>
            <div className={killRule?.triggered ? 'text-fin-neg font-bold' : 'text-text-primary font-bold'}>3. Live Kill Rule &amp; Champion/Challenger</div>
            <div className="text-text-muted mt-1">
              Kill Rule: {killRule?.status || 'MONITORING'} ({killRule?.evaluated_trades ?? 0}/{killRule?.min_trades_required ?? 8} trades)
            </div>
            <div className="text-text-primary mt-2">
              Champion: {cc?.champion?.version_tag || 'unset'} · Challenger: {cc?.challenger?.version_tag || 'none'} ({cc?.shadow_trades ?? 0}/{cc?.min_shadow_trades ?? 20} shadow)
            </div>
          </div>
        </div>
      </div>

      {targetPort && (
        <div className="card p-5 font-mono text-xs space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary">
            Decoupled Signal Service — Daily Target Portfolio ({targetPort.as_of?.slice(0, 10) || '--'})
          </h4>
          <div className="text-text-muted">
            Source: {targetPort.data_source || '--'} · Vol-Targeted Cap: {targetPort.vol_targeted_allocation_pct ?? '--'}% · Sizing: {targetPort.sizing_mode || 'hrp'} · Fallback: {targetPort.fallback_instrument || 'CASH'}
          </div>
          <div className="text-text-primary">
            Targets: {targetPort.target_count ?? 0} · Invested Target ₹{Number(targetPort.invested_target_inr ?? 0).toLocaleString('en-IN')} · Idle Fallback ₹{Number(targetPort.idle_fallback_inr ?? 0).toLocaleString('en-IN')} · Skipped Cost/Risk: {targetPort.skipped_cost_hurdle ?? 0}/{targetPort.skipped_risk_veto ?? 0}
          </div>
        </div>
      )}
    </div>
  )
}

export function ModelLabView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 15000 })
  const { data: stressRep } = useSWR(`${API_BASE}/api/v1/bot/stress-test`, fetcher, { refreshInterval: 30000 })
  const { data: metaAudit } = useSWR(`${API_BASE}/api/v1/bot/meta-audit`, fetcher, { refreshInterval: 30000 })
  const { data: feedStatus } = useSWR(`${API_BASE}/api/v1/bot/feed-status`, fetcher, { refreshInterval: 15000 })
  const swing = readiness?.swing_15d_model
  const deepq = readiness?.deep_quant_model
  const coefs = Object.entries(swing?.top_ridge_coefficients || {})
  const fullStress = stressRep?.full_oos_1y_stress || {}
  const hoStress = stressRep?.blind_holdout_1y_stress || {}
  const drift = metaAudit?.drift_audit || {}
  const versions: any[] = metaAudit?.version_history || []

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="glow-card glow-card-emerald rounded-2xl p-4 font-mono text-xs space-y-1.5">
          <div className="text-accent-primary font-bold">Swing CNC Ensemble (Schema v{swing?.schema_version ?? 5})</div>
          <div className="text-text-muted">Features: {swing?.model_configuration?.feature_count ?? 33} (Cross-Sectional Z) · Sizing: {swing?.model_configuration?.sizing_mode ?? 'hrp'} · PIT: {swing?.pit_constituency_audit?.pit_applied ? 'ON' : 'OFF'}</div>
          <div className="text-text-primary">Symbols: {swing?.symbols_count ?? '--'} · Data through: {swing?.data_through?.slice(0, 10) || '--'}</div>
          <div className="text-fin-pos">Mean Spearman IC: {swing?.summary?.mean_daily_spearman_ic ?? '--'} · DSR: {swing?.summary?.deflated_sharpe_ratio ?? '--'} (MinCap ₹{swing?.summary?.minimum_viable_capital_inr?.toLocaleString('en-IN') ?? '--'})</div>
        </div>
        <div className="glow-card glow-card-blue rounded-2xl p-4 font-mono text-xs space-y-1.5">
          <div className="text-text-primary font-bold">PyTorch TemporalAlphaPatchNet &amp; Meta-Labeler (Advisory)</div>
          <div className="text-text-muted">Holdout: {deepq?.state || readiness?.deep_quant_status?.state || 'ready'} · Adds OOS Value: {readiness?.deep_quant_adds_oos_value ? 'YES' : 'NO (ADVISORY)'}</div>
          <div className="text-text-primary">Holdout IC: {deepq?.holdout_mean_daily_ic ?? '--'} · Conformal 90%: ±{deepq?.conformal_calibration?.q90_radius_pct ?? '--'}%</div>
          <div className="text-text-muted">PSI Drift Max: {drift?.psi_feature_drift?.max_psi ?? swing?.summary?.psi_max_drift ?? '--'} · Forward Hit Rate: {drift?.forward_ledger_hit_rate_pct ?? '--'}% ({drift?.forward_ledger_resolved_trades ?? 0} trades)</div>
        </div>
      </div>

      {swing?.model_comparison && Object.keys(swing.model_comparison).length > 0 && (
        <div className="card p-5 font-mono text-xs">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-3">
            Locked Holdout Model &amp; Benchmark Shootout (After-Cost + 20% STCG)
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead>
                <tr className="border-b border-terminal-border text-text-muted">
                  <th className="py-1.5">Candidate / Benchmark</th>
                  <th className="py-1.5 text-right">Post-Tax ₹</th>
                  <th className="py-1.5 text-right">Return %</th>
                  <th className="py-1.5 text-right">Max DD %</th>
                  <th className="py-1.5 text-right">Sharpe</th>
                  <th className="py-1.5 text-right">Mean IC</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['Primary Ensemble + HRP', { net_profit_inr: swing?.blind_holdout?.mean_net_profit, return_pct: swing?.blind_holdout?.return_pct, max_drawdown_pct: swing?.blind_holdout?.daily_mtm_max_drawdown_pct ?? swing?.blind_holdout?.worst_offset_max_drawdown_pct, sharpe_ratio: swing?.blind_holdout?.sharpe_ratio, mean_daily_ic: swing?.blind_holdout?.mean_daily_spearman_ic }],
                  ['Simple 12-1m + Quality Baseline', swing.model_comparison.simple_baseline_12_1_quality],
                  ['Pure Per-Date CS-Z Ridge', swing.model_comparison.pure_cs_z_ridge],
                  ['Monotonic Simple GBDT', swing.model_comparison.monotonic_simple_gbdt],
                  ['LightGBM LambdaRank', swing.model_comparison.lambdarank_cross_sectional],
                  ['Primary + OOF Meta-Labeler', swing.model_comparison.primary_with_oof_meta_labeler],
                  ['Primary + Nifty ETF Fallback', swing.model_comparison.primary_with_nifty_etf_fallback],
                  ['Nifty 50 Buy & Hold', swing.model_comparison.nifty50_buy_hold],
                  ['PIT Equal-Weight Benchmark', swing.model_comparison.equal_weight_pit],
                ].filter(([, v]) => Boolean(v)).map(([label, v]: any) => (
                  <tr key={label} className="border-b border-terminal-border/40">
                    <td className="py-1.5 font-bold text-text-primary">{label}</td>
                    <td className={clsx('py-1.5 text-right font-semibold', pnlColor(v.net_profit_inr))}>{formatSignedInr(v.net_profit_inr ?? 0)}</td>
                    <td className="py-1.5 text-right">{v.return_pct ?? '--'}%</td>
                    <td className="py-1.5 text-right">{v.max_drawdown_pct ?? '--'}%</td>
                    <td className="py-1.5 text-right">{v.sharpe_ratio ?? '--'}</td>
                    <td className="py-1.5 text-right">{v.mean_daily_ic ?? '--'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card p-5 font-mono text-xs space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-text-primary font-bold">Market Feed &amp; Telemetry</span>
            <span className={readiness?.swing_oos_ready ? 'text-fin-pos font-bold' : 'text-fin-warn font-bold'}>
              {readiness?.swing_oos_ready ? 'OOS VALIDATED' : 'PENDING GATE'}
            </span>
          </div>
          <div className="text-text-muted">
            Intraday 30m &amp; Daily Direction Models: Frozen/Removed
          </div>
          <div className="text-text-primary">
            LiveFeed Redis: {feedStatus?.redis_backend ?? 'FakeRedis'} · Queue Topics: {JSON.stringify(feedStatus?.queue?.total_offsets || {})}
          </div>
        </div>
        <div className="card p-5 font-mono text-xs space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-text-primary font-bold">Pipeline Execution &amp; Tear-Sheet Export</span>
            <a
              href={`${API_BASE}/api/v1/signals/backtest-report`}
              target="_blank"
              rel="noreferrer"
              className="text-blue-600 hover:underline font-bold"
            >
              View Backtest HTML ↗
            </a>
          </div>
          <div className="text-text-muted">
            Ingestion Mode: {feedStatus?.mode ?? 'upstox_live'} · Ticks: {feedStatus?.ticks_ingested ?? 0} · Tracked Symbols: {(feedStatus?.tracked_symbols || []).length}
          </div>
          <div className="text-text-primary">
            ExecutionAlgo: VWAP Slicer (&gt;500 qty) + logs/trades.log JSON Audit
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card p-5 font-mono text-xs space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-text-primary font-bold">Block Monte Carlo (10,000 Paths · 1Y Horizon)</span>
            <span className={stressRep?.stress_gate_passed ? 'text-fin-pos font-bold' : 'text-fin-warn font-bold'}>
              {stressRep?.stress_gate_passed ? 'APPROVED' : 'PENDING'}
            </span>
          </div>
          <div className="text-text-muted">
            Full OOS (6-Fold): P(&gt;20% DD) {fullStress.fail_rate_pct ?? '--'}% · Med Return {fullStress.median_terminal_return_pct ?? '--'}% · p95 DD {fullStress.p95_max_drawdown_pct ?? '--'}%
          </div>
          <div className="text-fin-pos">
            Blind Holdout (250d): P(&gt;20% DD) {hoStress.fail_rate_pct ?? '--'}% · Med Return {hoStress.median_terminal_return_pct ?? '--'}% · Win Horizon {hoStress.prob_profitable_horizon_pct ?? '--'}%
          </div>
        </div>
        <div className="card p-5 font-mono text-xs space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-text-primary font-bold">MetaAgent Drift &amp; Backup Registry (18:00 IST)</span>
            <span className={drift?.needs_retrain ? 'text-fin-warn font-bold' : 'text-fin-pos font-bold'}>
              {drift?.needs_retrain ? 'RETRAIN FLAGGED' : 'HEALTHY'}
            </span>
          </div>
          <div className="text-text-muted">
            Latest Backup: {versions[0]?.version_tag || '--'} ({versions[0]?.files_backed_up ?? 0} files) · Checkpoints: {versions.length}
          </div>
          <div className="text-text-primary">
            Live 7d Trades: {drift?.live_7d_performance?.trades_count ?? 0} · Rolling Sharpe: {drift?.live_7d_performance?.rolling_sharpe ?? '--'}
          </div>
        </div>
      </div>

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-3">
          {coefs.length || swing?.model_configuration?.feature_count || 33} Orthogonal Standardized Feature Coefficients
        </h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 font-mono text-xs">
          {coefs.map(([feat, w]) => (
            <div key={feat} className="flex justify-between px-3 py-2 rounded-xl border border-blue-100/80 bg-white/75 backdrop-blur-sm">
              <span className="text-text-secondary">{feat}</span>
              <span className={clsx('font-bold', pnlColor(Number(w)))}>{Number(w) >= 0 ? '+' : ''}{Number(w).toFixed(4)}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. Trade Journal (Real Executed Paper Orders + Prospective Ledger + Bot Journal)
// ─────────────────────────────────────────────────────────────────────────────

export function TradeJournalView() {
  const { data: ordData } = useSWR(`${API_BASE}/api/v1/orders`, fetcher, { refreshInterval: 5000 })
  const { data: ledgerData } = useSWR(`${API_BASE}/api/v1/bot/swing/ledger`, fetcher, { refreshInterval: 10000 })
  const { data: fwdData } = useSWR(`${API_BASE}/api/v1/bot/forward-ledger`, fetcher, { refreshInterval: 15000 })
  const { data: eventsData } = useSWR(`${API_BASE}/api/v1/bot/events?limit=12`, fetcher, { refreshInterval: 15000 })
  const { data: botJournal } = useSWR(`${API_BASE}/api/v1/bot/journal`, fetcher, { refreshInterval: 10000 })

  const orders: any[] = ordData?.orders || []
  const tranches: any[] = ledgerData?.ledger?.tranches || []
  const agg = ledgerData?.aggregate || {}
  const fwdAgg = fwdData?.aggregate || {}
  const fwdEntries: any[] = fwdData?.entries || []
  const replayEvents: any[] = eventsData?.events || []
  const decisions: any[] = botJournal?.journal || []

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard label="Executed Paper Orders" value={`${orders.length}`} sub={`MODE: ${ordData?.mode || 'Paper'}`} />
        <StatCard label="Open Swing Tranches" value={`${agg.open_tranches ?? 0}`} sub="15-SESSION PROSPECTIVE" />
        <StatCard label="Resolved Tranches" value={`${agg.resolved_tranches ?? 0}`} sub={`Win Rate: ${agg.win_rate_pct ?? 0}%`} />
        <StatCard label="Ledger Net PnL" value={`₹${agg.net_pnl_inr ?? 0}`} sub={`Profit Factor: ${agg.profit_factor ?? 0}`} trend={agg.net_pnl_inr ?? 0} />
      </div>

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-text-primary mb-3 flex items-center gap-2">
          <FileText size={16} className="text-accent-primary" /> Prospective 15-Day Swing Tranche Ledger
        </h3>
        {tranches.length === 0 ? (
          <p className="text-xs font-mono text-text-muted">No recorded swing tranches yet.</p>
        ) : tranches.map((t) => (
          <div key={t.tranche_id} className="glow-card glow-card-blue rounded-2xl p-4 mb-3 font-mono text-xs">
            <div className="flex justify-between items-center mb-2">
              <span className="font-bold text-text-primary">{t.tranche_id} · Entry {t.entry_date?.slice(0, 10)}</span>
              <span className={clsx('px-2 py-0.5 rounded text-[10px] font-bold uppercase', t.status === 'resolved' ? 'bg-fin-pos/15 text-fin-pos' : 'bg-accent-primary/15 text-accent-primary')}>
                {t.status}
              </span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-5 gap-2">
              {(t.positions || []).map((p: any) => (
                <div key={p.symbol} className="border border-terminal-border/60 rounded p-2 bg-terminal-surface/30">
                  <div className="font-bold text-text-primary">{p.symbol} ({p.suggested_qty} sh)</div>
                  <div className="text-text-muted">Entry: ₹{p.entry_close}</div>
                  <div className={Number(p.predicted_15d_pct ?? 0) >= 0 ? 'text-fin-pos' : 'text-fin-neg'}>
                    Est 15d: {Number(p.predicted_15d_pct ?? 0) >= 0 ? '+' : ''}{p.predicted_15d_pct}%
                  </div>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>

      {decisions.length > 0 && (
        <div className="card p-5">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Autonomous Bot Evaluations ({decisions.length})</h4>
          <div className="space-y-2 text-xs font-mono">
            {decisions.slice(0, 10).map((d, idx) => (
              <div key={idx} className="flex justify-between border-b border-terminal-border/40 pb-1.5">
                <span>{d.symbol} · {d.final_decision}</span>
                <span className="text-text-muted">{d.timestamp?.slice(0, 19)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="card p-5 font-mono text-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary flex items-center gap-2">
            <ShieldAlert size={14} className="text-accent-primary" /> SHA-256 Pre-Outcome Forward Paper Ledger
          </h4>
          <span className={clsx('px-2 py-0.5 rounded font-bold text-[10px]', fwdData?.integrity?.valid !== false ? 'bg-fin-pos/15 text-fin-pos' : 'bg-fin-neg/15 text-fin-neg')}>
            {fwdData?.integrity?.valid !== false ? 'SHA-256 CHAIN VERIFIED' : 'INTEGRITY ALERT'} · {fwdAgg.days_tracked ?? 0}/{fwdAgg.target_forward_window_days ?? 90}d WINDOW
          </span>
        </div>
        <div className="text-text-muted">
          Entries: {fwdAgg.total_entries ?? 0} ({fwdAgg.open_positions ?? 0} open · {fwdAgg.resolved_trades ?? 0} resolved) · WR {fwdAgg.win_rate_pct ?? 0}% · PF {fwdAgg.profit_factor ?? 0} · Post-Tax Net {formatSignedInr(fwdAgg.net_after_tax_pnl_inr ?? 0)}
        </div>
        {fwdEntries.length > 0 && (
          <div className="space-y-1.5">
            {fwdEntries.slice(-8).reverse().map((e: any) => (
              <div key={e.entry_id} className="flex flex-wrap justify-between gap-2 border-b border-terminal-border/40 pb-1.5">
                <span className="font-bold text-text-primary">{e.symbol} ({e.qty} sh · {e.sector})</span>
                <span className="text-text-muted">Pre-SHA: {String(e.pre_outcome_sha256 || '').slice(0, 10)}… · {e.status}</span>
                <span className={pnlColor(e.realized_after_tax_pnl_inr ?? 0)}>
                  {e.status === 'resolved' ? formatSignedInr(e.realized_after_tax_pnl_inr) : `Est +${e.predicted_gross_pct}%`}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {replayEvents.length > 0 && (
        <div className="card p-5 font-mono text-xs space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary">
            Replayable Event Log (MongoDB / JSONL · Latest {replayEvents.length})
          </h4>
          <div className="space-y-1">
            {replayEvents.slice().reverse().map((ev: any) => (
              <div key={ev.event_id} className="flex flex-wrap justify-between gap-2 border-b border-terminal-border/40 pb-1">
                <span className="font-bold text-text-primary">{ev.event_type}{ev.symbol ? ` · ${ev.symbol}` : ''}</span>
                <span className="text-text-muted">{ev.source} · {String(ev.timestamp_utc || '').slice(0, 19)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// 11, 12, 13. Data Quality, System Health & Live Alerts
// ─────────────────────────────────────────────────────────────────────────────

export function DataQualityView() {
  const { data: tok } = useSWR(`${API_BASE}/api/v1/token/status`, fetcher, { refreshInterval: 5000 })
  const { data: swing } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 10000 })
  const { data: dqAudit } = useSWR(`${API_BASE}/api/v1/signals/data-quality`, fetcher, { refreshInterval: 30000 })
  const [probeSym, setProbeSym] = useState('')
  const [probeResult, setProbeResult] = useState<any>(null)
  const [factorResult, setFactorResult] = useState<any>(null)
  const [probing, setProbing] = useState(false)

  useEffect(() => {
    if (!probeSym) {
      const firstSym = swing?.all_ranked?.[0]?.symbol || swing?.universe_symbols?.[0]
      if (firstSym) setProbeSym(String(firstSym).toUpperCase())
    }
  }, [probeSym, swing])

  const runLiveProbe = async () => {
    setProbing(true)
    try {
      const [qRes, fRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/signals/quote/${encodeURIComponent(probeSym)}`),
        fetch(`${API_BASE}/api/v1/signals/factors/${encodeURIComponent(probeSym)}?refresh=true`),
      ])
      setProbeResult(await qRes.json())
      if (fRes.ok) setFactorResult(await fRes.json())
    } catch {
      setProbeResult({ detail: 'Network error contacting backend' })
    }
    setProbing(false)
  }

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="Trading Access JWT"
          value={tok?.token_valid ? 'ACTIVE' : 'EXPIRED/MISSING'}
          sub={tok?.expires_at ? formatTokenExpiry(tok.expires_at) : 'Set in API Token tab'}
          trend={tok?.token_valid ? 1 : -1}
        />
        <StatCard
          label="1-Year Analytics JWT"
          value={tok?.analytics_token_valid ? 'ACTIVE' : 'MISSING'}
          sub={tok?.analytics_expires_at ? formatTokenExpiry(tok.analytics_expires_at) : 'Set UPSTOX_ANALYTICS_TOKEN'}
          trend={tok?.analytics_token_valid ? 1 : -1}
        />
        <StatCard label="Candle Cache Date" value={swing?.as_of?.slice(0, 10) || '--'} sub={`Stale days: ${swing?.stale_days ?? '--'} · Source: ${swing?.data_source || '--'}`} />
        <StatCard
          label="OHLCV Quality Gate"
          value={dqAudit?.passed ? 'PASS' : (dqAudit ? 'FLAGGED' : `${swing?.universe_symbols?.length ?? 67} ISINs`)}
          sub={dqAudit ? `Flagged splits: ${(dqAudit.flagged_splits || []).length} · Stale: ${(dqAudit.stale_symbols || []).length}` : 'Verified NSE_EQ keys'}
          trend={dqAudit ? (dqAudit.passed ? 1 : -1) : 1}
        />
      </div>

      <div className="card p-5 space-y-3">
        <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
          <RefreshCw size={15} className="text-accent-primary" /> Live Upstox Quote &amp; Institutional Factor Probe
        </h3>
        <div className="flex gap-2">
          <input
            type="text"
            value={probeSym}
            onChange={(e) => setProbeSym(e.target.value.toUpperCase())}
            className="bg-terminal-bg border border-terminal-border rounded px-3 py-2 text-xs font-mono text-text-primary w-40"
          />
          <button
            type="button"
            onClick={runLiveProbe}
            disabled={probing}
            className="px-4 py-2 rounded text-xs font-semibold bg-accent-primary/20 text-accent-primary border border-accent-primary/40 hover:bg-accent-primary/30"
          >
            {probing ? 'Probing...' : 'Probe Quote & Factors'}
          </button>
        </div>
        {probeResult && (
          <pre className="p-3 rounded bg-terminal-bg border border-terminal-border text-[11px] font-mono text-text-primary overflow-x-auto">
            {JSON.stringify(probeResult, null, 2)}
          </pre>
        )}
        {factorResult && (
          <pre className="p-3 rounded bg-terminal-bg border border-terminal-border text-[11px] font-mono text-text-primary overflow-x-auto">
            {JSON.stringify(factorResult, null, 2)}
          </pre>
        )}
      </div>
    </div>
  )
}

export function SystemHealthView() {
  const { data: health } = useSWR(`${API_BASE}/health/detail`, fetcher, { refreshInterval: 5000 })
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const checks: Record<string, boolean> = readiness?.checks || {}
  const limits: Record<string, any> = health?.risk_limits || {}
  const features: Record<string, any> = health?.features || {}

  return (
    <div className="space-y-4 animate-fade-in">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard label="API Status" value={String(health?.status || 'UNKNOWN').toUpperCase()} sub={`Env: ${health?.env || '--'} · v${health?.version || '1.0'}`} trend={1} />
        <StatCard label="Uptime" value={`${health?.uptime_seconds ?? '--'}s`} sub="LIVE SERVER PROCESS" />
        <StatCard label="Live Trading" value={health?.safety_flags?.live_trading_enabled ? 'ENABLED' : 'LOCKED (PAPER)'} sub={`Env Default Base: ₹${(health?.safety_flags?.paper_trading_initial_capital ?? 50000).toLocaleString('en-IN')}`} />
        <StatCard label="B2B Auth Mode" value={features.api_auth_enabled ? 'ENFORCED' : 'OPEN (DEV)'} sub={`SME Finance: ${features.sme_finance ? 'ON' : 'HIDDEN'}`} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card p-5 space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Hard Non-Overridable Risk Limits</h4>
          {Object.entries(limits).map(([k, v]) => (
            <div key={k} className="flex justify-between font-mono text-xs border-b border-terminal-border/40 pb-1.5">
              <span className="text-text-muted">{k}</span>
              <span className="text-text-primary font-bold">{String(v)}</span>
            </div>
          ))}
        </div>
        <div className="card p-5 space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Readiness Safety Gates</h4>
          {Object.entries(checks).map(([k, ok]) => (
            <div key={k} className="flex justify-between font-mono text-xs border-b border-terminal-border/40 pb-1.5">
              <span className="text-text-muted">{k}</span>
              <span className={ok ? 'text-fin-pos font-bold' : 'text-fin-neg font-bold'}>{ok ? 'PASS' : 'BLOCKED'}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export function AlertsView() {
  const { data: readiness, error: readinessError } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const { data: tok } = useSWR(`${API_BASE}/api/v1/token/status`, fetcher, { refreshInterval: 10000 })
  const { data: health } = useSWR(`${API_BASE}/health/detail`, fetcher, { refreshInterval: 10000 })
  const { data: feed } = useSWR(`${API_BASE}/api/v1/bot/feed-status`, fetcher, { refreshInterval: 15000 })
  const liveEnabled = Boolean(health?.safety_flags?.live_trading_enabled)
  const quoteAgeMs = feed?.last_quote_updated_at ? Date.now() - Date.parse(feed.last_quote_updated_at) : Number.POSITIVE_INFINITY
  const lastFeedTime = feed?.last_quote_updated_at
    ? new Date(feed.last_quote_updated_at).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    : 'no successful quote poll yet'

  // Keep this panel actionable: don't warn about a daily order token while live
  // orders are disabled, and never describe a paper-readiness blocker as safe.
  const alerts: Array<{ level: 'critical' | 'warn' | 'ok' | 'info'; title: string; detail: string }> = []
  if (health?.safety_flags?.emergency_kill_switch_active) {
    alerts.push({
      level: 'critical',
      title: 'Emergency Kill Switch ACTIVE',
      detail: 'Capital protection is halting execution. Manual review is required before reset.',
    })
  }
  if (feed) {
    if (!feed.market_open_ist) {
      alerts.push({
        level: 'info',
        title: 'NSE market closed',
        detail: `Live polling is paused outside the equity session. Last feed update: ${lastFeedTime} IST.`,
      })
    } else if (quoteAgeMs <= 20000) {
      alerts.push({
        level: 'ok',
        title: 'Upstox quote feed updating',
        detail: `Backend quote polling is active (~6 seconds). Last upstream quote update: ${lastFeedTime} IST.`,
      })
    } else {
      alerts.push({
        level: 'warn',
        title: 'Upstox quote feed is stale',
        detail: `No fresh upstream quote update in ${Number.isFinite(quoteAgeMs) ? Math.round(quoteAgeMs / 1000) : 'an unknown number of'} seconds. Check the token and feed status.`,
      })
    }
  }
  if (feed?.market_open_ist && tok && !tok.market_data_token_valid) {
    alerts.push({
      level: 'warn',
      title: 'Market-data access missing or expired',
      detail: 'Refresh the Upstox market-data credential before expecting live quotes.',
    })
  }
  if (liveEnabled && tok && !tok.token_valid) {
    alerts.push({
      level: 'critical',
      title: 'Live order access token missing or expired',
      detail: tok.expires_at ? formatTokenExpiry(tok.expires_at) : 'Live execution must remain disabled until authenticated.',
    })
  }
  const gate = readinessView(readinessError ? undefined : readiness)
  if (!gate.paperReady) {
    const blockers = gate.paper
    alerts.push({
      level: 'warn',
      title: gate.label === 'READINESS UNAVAILABLE' ? 'Readiness unavailable' : 'Paper strategy not validated',
      detail: blockers.length
        ? `Paper blockers · ${blockers.join(', ')}`
        : 'Check the readiness report before starting paper validation.',
    })
  }
  if (alerts.length === 0 && health && feed) {
    alerts.push({
      level: 'ok',
      title: 'No active system alerts',
      detail: 'Safety checks are clear and the current market-feed state is healthy.',
    })
  }

  return (
    <div className="card p-5 space-y-3 animate-fade-in">
      <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
        <AlertTriangle size={16} className="text-fin-warn" />
        Actionable Alerts &amp; Live Feed Status ({alerts.length})
      </h3>
      <div className="space-y-2.5">
        {alerts.map((a, idx) => (
          <div
            key={idx}
            className={clsx(
              'p-3.5 rounded border flex items-start gap-3 text-xs font-mono',
              a.level === 'critical' ? 'bg-fin-neg/10 border-fin-neg/30'
                : a.level === 'warn' ? 'bg-fin-warn/10 border-fin-warn/30'
                  : a.level === 'info' ? 'bg-blue-50 border-blue-200'
                    : 'bg-fin-pos/10 border-fin-pos/30'
            )}
          >
            {a.level === 'ok'
              ? <CheckCircle size={15} className="text-fin-pos shrink-0 mt-0.5" />
              : a.level === 'critical'
                ? <XCircle size={15} className="text-fin-neg shrink-0 mt-0.5" />
                : a.level === 'info'
                  ? <Activity size={15} className="text-blue-600 shrink-0 mt-0.5" />
                  : <ShieldAlert size={15} className="text-fin-warn shrink-0 mt-0.5" />}
            <div>
              <div className="font-bold text-text-primary">{a.title}</div>
              <div className="text-text-muted mt-0.5">{a.detail}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
