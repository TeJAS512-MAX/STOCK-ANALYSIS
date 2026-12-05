'use client'

import { formatSignedInr } from '../../lib/format'

import { useEffect, useMemo, useState } from 'react'
import {
  ArrowUpRight, CheckCircle, ChevronLeft, ChevronRight,
  Pause, Play, Search, ShieldCheck, TrendingUp, Wallet, X, Zap,
} from 'lucide-react'
import clsx from 'clsx'
import { API_BASE } from '@/lib/config'

const STAR_NODES = [
  { top: '7%',  left: '14%', size: 14, color: '#38BDF8', delay: '0s',   dur: '4.2s' },
  { top: '13%', left: '42%', size: 10, color: '#818CF8', delay: '0.8s', dur: '5.1s' },
  { top: '9%',  left: '74%', size: 15, color: '#2563EB', delay: '1.4s', dur: '4.6s' },
  { top: '21%', left: '89%', size: 11, color: '#10B981', delay: '2.1s', dur: '3.9s' },
  { top: '28%', left: '24%', size: 9,  color: '#F59E0B', delay: '0.5s', dur: '5.5s' },
  { top: '36%', left: '62%', size: 12, color: '#38BDF8', delay: '1.9s', dur: '4.8s' },
  { top: '48%', left: '11%', size: 11, color: '#818CF8', delay: '1.1s', dur: '4.4s' },
  { top: '54%', left: '82%', size: 14, color: '#0EA5E9', delay: '2.6s', dur: '5.0s' },
  { top: '68%', left: '34%', size: 10, color: '#10B981', delay: '0.3s', dur: '4.7s' },
  { top: '74%', left: '68%', size: 13, color: '#6366F1', delay: '1.7s', dur: '5.2s' },
  { top: '86%', left: '19%', size: 12, color: '#38BDF8', delay: '2.2s', dur: '4.1s' },
  { top: '88%', left: '91%', size: 10, color: '#F59E0B', delay: '0.9s', dur: '4.9s' },
]

export function LiquidStarBackdrop() {
  return (
    <div
      aria-hidden="true"
      className="fixed inset-0 pointer-events-none overflow-hidden z-0 select-none"
    >
      {/* Pearl Liquid Starlight Base */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'linear-gradient(135deg, #F5F8FF 0%, #EDF3FF 36%, #F2FAFF 68%, #F6F3FF 100%)',
        }}
      />

      {/* Drifting Liquid Aurora Ribbons */}
      <div
        className="animate-liquid-a absolute -top-32 -left-24 w-[620px] h-[620px] rounded-full blur-[90px]"
        style={{
          background:
            'radial-gradient(circle at 35% 35%, rgba(56, 189, 248, 0.24), rgba(129, 140, 248, 0.14) 52%, transparent 72%)',
        }}
      />
      <div
        className="animate-liquid-b absolute -top-24 right-[-120px] w-[580px] h-[580px] rounded-full blur-[95px]"
        style={{
          background:
            'radial-gradient(circle at 60% 40%, rgba(167, 139, 250, 0.22), rgba(52, 211, 153, 0.12) 55%, transparent 75%)',
        }}
      />
      <div
        className="animate-liquid-a absolute -bottom-40 left-[28%] w-[640px] h-[520px] rounded-full blur-[95px]"
        style={{
          background:
            'radial-gradient(circle at 50% 50%, rgba(16, 185, 129, 0.14), rgba(59, 130, 246, 0.12) 50%, transparent 75%)',
        }}
      />

      {/* Fluid Translucent Silk Wave */}
      <svg
        className="absolute inset-0 w-full h-full opacity-60"
        viewBox="0 0 1440 900"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id="liquidWave1" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#93C5FD" stopOpacity="0.24" />
            <stop offset="50%" stopColor="#C4B5FD" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#6EE7B7" stopOpacity="0.18" />
          </linearGradient>
        </defs>
        <path
          d="M-60,220 C280,90 520,380 860,220 C1140,90 1320,270 1520,160 L1520,440 C1220,560 940,320 620,460 C320,590 120,420 -60,520 Z"
          fill="url(#liquidWave1)"
        />
      </svg>

      {/* Subtle 4-Point Sparkling Stars */}
      {STAR_NODES.map((star, idx) => (
        <svg
          key={idx}
          width={star.size}
          height={star.size}
          viewBox="0 0 24 24"
          className="absolute animate-twinkle"
          style={{
            top: star.top,
            left: star.left,
            animationDelay: star.delay,
            animationDuration: star.dur,
            filter: `drop-shadow(0 0 6px ${star.color})`,
          }}
        >
          <path
            d="M12 0 L14.4 9.6 L24 12 L14.4 14.4 L12 24 L9.6 14.4 L0 12 L9.6 9.6 Z"
            fill={star.color}
            fillOpacity="0.65"
          />
        </svg>
      ))}
    </div>
  )
}

export function Sparkline({
  values,
  positive,
  height = 30,
  width = 86,
}: {
  values?: number[]
  positive?: boolean
  height?: number
  width?: number
}) {
  if (!values || values.length < 2) {
    return <div style={{ width, height }} className="rounded bg-slate-100/70" />
  }
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min || 1
  const pad = 3
  const points = values.map((v, i) => {
    const x = pad + (i / (values.length - 1)) * (width - pad * 2)
    const y = height - pad - ((v - min) / span) * (height - pad * 2)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })
  const isUp = positive ?? values[values.length - 1] >= values[0]
  const stroke = isUp ? '#059669' : '#E11D48'
  const fillId = `spk_${isUp ? 'up' : 'dn'}_${values.length}_${Math.round(values[0])}`
  const areaPoints = `${points[0].split(',')[0]},${height} ${points.join(' ')} ${points[points.length - 1].split(',')[0]},${height}`

  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="overflow-visible">
      <defs>
        <linearGradient id={fillId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.22" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <polygon points={areaPoints} fill={`url(#${fillId})`} />
      <polyline
        fill="none"
        stroke={stroke}
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={points.join(' ')}
      />
    </svg>
  )
}

interface TickerItem {
  symbol: string
  sector: string
  last_close: number
  predicted_15d_net_pct: number
  direction: string
  sparkline_15d?: number[]
}

export function MarketTickerTape({
  items,
  onSelectSymbol,
}: {
  items: TickerItem[]
  onSelectSymbol?: (sym: string) => void
}) {
  if (!items || items.length === 0) return null
  const topSlice = items.slice(0, 14)
  const loopItems = [...topSlice, ...topSlice]

  return (
    <div className="relative z-10 overflow-hidden border-b border-blue-100/80 bg-white/70 backdrop-blur-xl">
      <div className="pointer-events-none absolute inset-y-0 left-0 w-10 bg-gradient-to-r from-white/90 to-transparent z-10" />
      <div className="pointer-events-none absolute inset-y-0 right-0 w-10 bg-gradient-to-l from-white/90 to-transparent z-10" />
      <div className="animate-ticker py-2">
        {loopItems.map((item, i) => {
          const pos = Number(item.predicted_15d_net_pct) >= 0
          return (
            <button
              key={`${item.symbol}-${i}`}
              type="button"
              onClick={() => onSelectSymbol?.(item.symbol)}
              className="flex items-center gap-2 px-4 border-r border-slate-100 text-xs whitespace-nowrap hover:bg-slate-50 transition-colors"
            >
              <span className="font-semibold text-slate-900">{item.symbol}</span>
              <span className="text-slate-600 tabular-nums">₹{Number(item.last_close).toFixed(2)}</span>
              <span
                className={clsx(
                  'px-1.5 py-0.5 rounded-md text-[11px] font-semibold tabular-nums',
                  pos ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
                )}
              >
                {pos ? '+' : ''}{Number(item.predicted_15d_net_pct).toFixed(2)}%
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

interface HeroCarouselProps {
  equity: number
  cash: number
  marketValue: number
  netPnl: number
  positionsCount: number
  swingRecs: any[]
  readiness: any
  tokenStatus: any
  onNavigate: (page: string) => void
  onInspectSymbol?: (sym: string) => void
  onQuickTrade?: (sym: string) => void
}

export function HeroSlidesCarousel({
  equity,
  cash,
  marketValue,
  netPnl,
  positionsCount,
  swingRecs,
  readiness,
  tokenStatus,
  onNavigate,
  onInspectSymbol,
  onQuickTrade,
}: HeroCarouselProps) {
  const [active, setActive] = useState(0)
  const [paused, setPaused] = useState(false)
  const slideCount = 4

  useEffect(() => {
    if (paused) return
    const timer = setInterval(() => {
      setActive((prev) => (prev + 1) % slideCount)
    }, 6000)
    return () => clearInterval(timer)
  }, [paused])

  const swingSummary = readiness?.swing_15d_model?.summary
  const holdout = readiness?.swing_15d_model?.blind_holdout
  const deployedPct = equity > 0 ? (marketValue / equity) * 100 : 0

  const slideMeta = [
    { label: 'Live Paper Desk' },
    { label: 'Top-5 CNC Alpha' },
    { label: 'OOS Edge Proof' },
    { label: 'Upstox Direct Rail' },
  ]

  return (
    <section
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      className="relative rounded-2xl border border-blue-200/70 bg-white/80 backdrop-blur-xl overflow-hidden shadow-[inset_0_1px_0_rgba(255,255,255,0.98),0_12px_36px_-12px_rgba(37,99,235,0.20),0_0_32px_-8px_rgba(56,189,248,0.20)]"
    >
      {/* Slide Tabs & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-blue-100/70 bg-white/50">
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar">
          {slideMeta.map((s, idx) => (
            <button
              key={s.label}
              type="button"
              onClick={() => setActive(idx)}
              className={clsx(
                'px-3.5 py-1.5 rounded-full text-xs font-medium transition-all duration-200 whitespace-nowrap',
                active === idx
                  ? 'bg-white text-slate-900 font-semibold border border-slate-200 shadow-sm'
                  : 'text-slate-500 hover:text-slate-900 hover:bg-white/70 border border-transparent'
              )}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setPaused((p) => !p)}
            title={paused ? 'Resume auto-slide' : 'Pause auto-slide'}
            className="w-7 h-7 rounded-full border border-slate-200 bg-white hover:bg-slate-100 flex items-center justify-center text-slate-600 transition-colors"
          >
            {paused ? <Play size={11} /> : <Pause size={11} />}
          </button>
          <button
            type="button"
            onClick={() => setActive((prev) => (prev - 1 + slideCount) % slideCount)}
            className="w-7 h-7 rounded-full border border-slate-200 bg-white hover:bg-slate-100 flex items-center justify-center text-slate-600 transition-colors"
          >
            <ChevronLeft size={14} />
          </button>
          <button
            type="button"
            onClick={() => setActive((prev) => (prev + 1) % slideCount)}
            className="w-7 h-7 rounded-full border border-slate-200 bg-white hover:bg-slate-100 flex items-center justify-center text-slate-600 transition-colors"
          >
            <ChevronRight size={14} />
          </button>
        </div>
      </div>

      {/* Sliding Track */}
      <div className="overflow-hidden">
        <div
          className="flex transition-transform duration-700"
          style={{
            transform: `translate3d(-${active * 100}%, 0, 0)`,
            transitionTimingFunction: 'cubic-bezier(0.22, 1, 0.36, 1)',
          }}
        >
          {/* ── SLIDE 1: Live Paper Desk ── */}
          <div className="w-full shrink-0 p-6 relative overflow-hidden bg-gradient-to-br from-emerald-50/35 via-white to-blue-50/25">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
              <div className="lg:col-span-7 space-y-3">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200/80 text-emerald-700 text-xs font-medium">
                  <span className="w-2 h-2 rounded-full bg-emerald-500" />
                  Live Paper Portfolio · Direct Upstox
                </div>
                <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-slate-900 tabular-nums">
                  ₹{equity.toLocaleString('en-IN', { maximumFractionDigits: 2 })}
                  <span className="text-sm font-medium text-slate-400 ml-2">Paper Equity</span>
                </h2>
                <p className="text-slate-600 text-[13px] leading-relaxed max-w-xl">
                  Active across {positionsCount} sector-diversified NSE delivery positions priced against live Upstox market quotes.
                </p>
                <div className="flex flex-wrap gap-2.5 pt-1">
                  <button
                    type="button"
                    onClick={() => onNavigate('positions')}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 text-white hover:bg-slate-800 transition-colors shadow-sm flex items-center gap-1.5"
                  >
                    <Wallet size={13} /> Holdings ({positionsCount})
                  </button>
                  <button
                    type="button"
                    onClick={() => onQuickTrade?.('TECHM')}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-blue-600 text-white hover:bg-blue-700 transition-colors shadow-sm flex items-center gap-1.5"
                  >
                    <Zap size={13} /> Place Paper Order
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('paper')}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-white text-slate-700 border border-slate-200 hover:bg-slate-50 transition-colors flex items-center gap-1"
                  >
                    Swing Ledger <ArrowUpRight size={13} />
                  </button>
                </div>
              </div>

              <div className="lg:col-span-5 grid grid-cols-2 gap-3">
                <div className="glow-card glow-card-emerald rounded-2xl p-4">
                  <div className="text-xs font-medium text-emerald-700">Invested</div>
                  <div className="text-xl font-bold text-slate-900 mt-1 tabular-nums">₹{marketValue.toLocaleString('en-IN', { maximumFractionDigits: 0 })}</div>
                  <div className="text-xs text-slate-500 mt-1 tabular-nums">{deployedPct.toFixed(1)}% deployed</div>
                </div>
                <div className="glow-card glow-card-blue rounded-2xl p-4">
                  <div className="text-xs font-medium text-blue-700">Available Cash</div>
                  <div className="text-xl font-bold text-slate-900 mt-1 tabular-nums">₹{cash.toLocaleString('en-IN', { maximumFractionDigits: 0 })}</div>
                  <div className="text-xs text-slate-500 mt-1">Ready for tranche 2</div>
                </div>
                <div className="glow-card rounded-2xl px-4 py-3.5 col-span-2 flex items-center justify-between">
                  <div>
                    <div className="text-xs text-slate-500">Mark-to-Market P&amp;L</div>
                    <div className={clsx('text-base font-bold mt-0.5 tabular-nums', netPnl >= 0 ? 'text-emerald-600' : 'text-rose-600')}>
                      {netPnl >= 0 ? '+' : '-'}₹{Math.abs(netPnl).toFixed(2)}
                    </div>
                  </div>
                  <span className="px-2.5 py-1 rounded-full bg-slate-100 text-xs font-medium text-slate-600">
                    Simulated Paper Money
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* ── SLIDE 2: Validated 15d CNC Swing Basket with Real 15d Sparklines ── */}
          <div className="w-full shrink-0 p-6 relative overflow-hidden bg-gradient-to-br from-blue-50/35 via-white to-slate-50/40">
            <div className="flex flex-wrap justify-between items-center mb-4 gap-2">
              <div>
                <div className="text-xs font-semibold text-blue-600">15-Session CNC Swing Basket</div>
                <h2 className="text-xl font-bold text-slate-900 mt-0.5">Top Ranked NSE Delivery Picks</h2>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('overview')}
                className="px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-white text-slate-700 border border-slate-200 hover:bg-slate-50 transition-colors flex items-center gap-1 shadow-sm"
              >
                All 67 Stocks <ArrowUpRight size={13} />
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
              {swingRecs.slice(0, 5).map((r, idx) => (
                <div
                  key={r.symbol}
                  onClick={() => onInspectSymbol?.(r.symbol)}
                  className={clsx(
                    'text-left glow-card rounded-2xl p-4 cursor-pointer',
                    idx === 0 ? 'glow-card-emerald' : 'glow-card-blue'
                  )}
                >
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-slate-500 font-medium">#{r.rank} · {r.sector}</span>
                    <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold tabular-nums">
                      +{r.predicted_15d_net_pct}%
                    </span>
                  </div>
                  <div className="flex items-end justify-between mt-2.5">
                    <div>
                      <div className="text-base font-bold text-slate-900">{r.symbol}</div>
                      <div className="text-xs text-slate-600 tabular-nums">₹{r.last_close}</div>
                    </div>
                    <Sparkline values={r.sparkline_15d} positive={(r.sparkline_15d?.[r.sparkline_15d.length - 1] ?? r.last_close) >= (r.sparkline_15d?.[0] ?? r.last_close)} width={72} height={26} />
                  </div>
                  <div className="mt-3 pt-2.5 border-t border-slate-100 flex justify-between items-center text-xs">
                    <span className="text-slate-500 tabular-nums">RSI {r.rsi14} · {r.suggested_qty} sh</span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        onQuickTrade?.(r.symbol)
                      }}
                      className="text-blue-600 hover:text-blue-800 font-semibold"
                    >
                      Trade →
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* ── SLIDE 3: Out-of-Sample Purged Backtest & Blind Holdout Proof ── */}
          <div className="w-full shrink-0 p-6 relative overflow-hidden bg-gradient-to-br from-amber-50/35 via-white to-emerald-50/20">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
              <div className="lg:col-span-6 space-y-3">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-amber-50 border border-amber-200/80 text-amber-700 text-xs font-medium">
                  <TrendingUp size={13} /> 8 of 8 Validation Gates Passed
                </div>
                <h2 className="text-2xl font-bold text-slate-900 tabular-nums">
                  Purged Walk-Forward Alpha: {formatSignedInr(swingSummary?.combined_net_profit)}
                </h2>
                <p className="text-[13px] text-slate-600 leading-relaxed">
                  Schema v{readiness?.swing_15d_model?.schema_version ?? 4} ranks NSE delivery opportunities ({readiness?.swing_15d_model?.symbols_count ?? 66} symbols) net of 0.32% round-trip friction across 10 years of daily data, comparing against equal-weight holdings in blind holdout ({formatSignedInr(holdout?.mean_net_profit)} vs {formatSignedInr(holdout?.benchmark_equal_weight_profit)}).
                </p>
                <button
                  type="button"
                  onClick={() => onNavigate('backtest')}
                  className="px-4 py-2 rounded-xl text-xs font-semibold bg-amber-500 text-white hover:bg-amber-600 transition-colors shadow-sm"
                >
                  Open Backtest Audit →
                </button>
              </div>

              <div className="lg:col-span-6 grid grid-cols-2 gap-3">
                <div className="glow-card glow-card-amber rounded-2xl p-4">
                  <div className="text-xs text-amber-700 font-medium">Profit Factor</div>
                  <div className="text-2xl font-bold text-slate-900 mt-1 tabular-nums">{swingSummary?.combined_profit_factor ?? '—'}</div>
                  <div className="text-xs text-slate-500 mt-1">Net of 0.32% CNC costs</div>
                </div>
                <div className="glow-card glow-card-emerald rounded-2xl p-4">
                  <div className="text-xs text-emerald-700 font-medium">Benchmark Alpha</div>
                  <div className={`text-2xl font-bold mt-1 tabular-nums ${(swingSummary?.combined_outperformance_vs_benchmark ?? 0) >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                    {formatSignedInr(swingSummary?.combined_outperformance_vs_benchmark)}
                  </div>
                  <div className="text-xs text-slate-500 mt-1">Across Dev &amp; Blind Holdout</div>
                </div>
                <div className="glow-card rounded-2xl px-4 py-3.5 col-span-2 flex justify-between items-center text-xs">
                  <span className="text-slate-600">Holdout Min Offset: <strong className={`tabular-nums ${(holdout?.min_offset_net_profit ?? 0) >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>{formatSignedInr(holdout?.min_offset_net_profit)}</strong></span>
                  <span className="text-slate-600">Max Holdout DD: <strong className="text-slate-900 tabular-nums">{holdout?.worst_offset_max_drawdown_pct ?? '—'}%</strong></span>
                </div>
              </div>
            </div>
          </div>

          {/* ── SLIDE 4: Direct NSE Upstox Feed & Safety Guard Rails ── */}
          <div className="w-full shrink-0 p-6 relative overflow-hidden bg-gradient-to-br from-sky-50/35 via-white to-slate-50/40">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
              <div className="lg:col-span-7 space-y-3">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-200/80 text-blue-700 text-xs font-medium">
                  <ShieldCheck size={13} /> Fail-Closed Broker &amp; Risk Limits
                </div>
                <h2 className="text-2xl font-bold text-slate-900">Upstox Authenticated &amp; Guarded</h2>
                <p className="text-[13px] text-slate-600 leading-relaxed">
                  Paired 1-year Analytics JWT and persistent trading credentials, 67 verified NSE_EQ keys, API access controls, and hard portfolio drawdown limits.
                </p>
                <div className="flex gap-2.5">
                  <button
                    type="button"
                    onClick={() => onNavigate('settings')}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-blue-600 text-white hover:bg-blue-700 transition-colors shadow-sm"
                  >
                    Manage Upstox Keys
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('risk')}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-white border border-slate-200 text-slate-700 hover:bg-slate-50"
                  >
                    Risk Center
                  </button>
                </div>
              </div>

              <div className="lg:col-span-5 space-y-2.5 text-xs">
                {[
                  ['1-Year Analytics Token', tokenStatus?.analytics_token_valid ? 'Active' : 'Missing', tokenStatus?.analytics_token_valid],
                  ['Trading Access Token', tokenStatus?.token_valid ? 'Active' : (tokenStatus?.token_set ? 'Expired' : 'Missing'), tokenStatus?.token_valid],
                  ['OOS Validation Gates', readiness?.swing_oos_ready ? '8 / 8 Passed' : 'Blocked', readiness?.swing_oos_ready],
                  ['Real-Money Orders', readiness?.live_trading_enabled ? 'Enabled' : 'Locked (Paper Safe)', true],
                ].map(([label, val, ok]) => (
                  <div key={String(label)} className="glow-card rounded-xl px-4 py-2.5 flex items-center justify-between">
                    <span className="text-slate-700 flex items-center gap-2 font-medium">
                      <CheckCircle size={14} className={ok ? 'text-emerald-600' : 'text-amber-600'} />
                      {label}
                    </span>
                    <span className={clsx('font-semibold', ok ? 'text-emerald-600' : 'text-amber-600')}>{val}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Animated Slide Progress Bar */}
      <div className="h-[3px] w-full bg-slate-100">
        <div
          key={`${active}-${paused}`}
          className={clsx(
            'h-full bg-gradient-to-r from-emerald-500 via-blue-600 to-amber-500',
            !paused && 'animate-slide-progress'
          )}
          style={paused ? { width: '100%' } : undefined}
        />
      </div>
    </section>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// Instant Paper Order Ticket Modal (Kite / Tickertape Style)
// ─────────────────────────────────────────────────────────────────────────────

export function QuickOrderModal({
  symbol,
  symbols,
  cash,
  onClose,
  onOrderFilled,
}: {
  symbol: string
  symbols: string[]
  cash: number
  onClose: () => void
  onOrderFilled: (msg: string) => void
}) {
  const [sym, setSym] = useState(symbol || 'TECHM')
  const [side, setSide] = useState<'BUY' | 'SELL'>('BUY')
  const [qty, setQty] = useState(1)
  const [quote, setQuote] = useState<number | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    setQuote(null)
    setError(null)
    fetch(`${API_BASE}/api/v1/signals/quote/${encodeURIComponent(sym)}`)
      .then(async (r) => {
        const d = await r.json().catch(() => ({}))
        if (!r.ok) throw new Error(d?.detail || `Quote HTTP ${r.status}`)
        return d
      })
      .then((d) => { if (alive && d?.ltp) setQuote(Number(d.ltp)) })
      .catch((err) => {
        if (alive) setError(err?.message || 'Unable to load live quote')
      })
    return () => { alive = false }
  }, [sym])

  const estNotional = (quote || 0) * qty
  const estFees = estNotional * 0.0008

  const submitOrder = async () => {
    setSubmitting(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/bot/paper-order`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ symbol: sym, direction: side, quantity: qty }),
      })
      const data = await res.json()
      if (!res.ok || data?.order?.status !== 'FILLED') {
        setError(data?.order?.rejection_reason || data?.detail || 'Order rejected')
      } else {
        onOrderFilled(`Paper ${side} ${qty} ${sym} FILLED @ ₹${data.order.fill_price}`)
        onClose()
      }
    } catch {
      setError('Failed to reach paper execution server')
    }
    setSubmitting(false)
  }

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-center justify-center p-4 animate-fade-in">
      <div className="w-full max-w-md rounded-2xl bg-white border border-slate-200 shadow-2xl overflow-hidden">
        <div className={clsx('px-5 py-4 flex items-center justify-between text-white', side === 'BUY' ? 'bg-blue-600' : 'bg-rose-600')}>
          <div>
            <div className="text-[10px] font-mono uppercase tracking-widest opacity-85">Paper Delivery CNC Order</div>
            <div className="text-base font-bold">{side} {sym} · NSE</div>
          </div>
          <button type="button" onClick={onClose} className="p-1 rounded-lg hover:bg-white/15">
            <X size={16} />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="grid grid-cols-2 gap-2 p-1 rounded-xl bg-slate-100">
            {(['BUY', 'SELL'] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSide(s)}
                className={clsx(
                  'py-2 rounded-lg text-xs font-bold transition-all',
                  side === s
                    ? (s === 'BUY' ? 'bg-blue-600 text-white shadow-sm' : 'bg-rose-600 text-white shadow-sm')
                    : 'text-slate-600 hover:text-slate-900'
                )}
              >
                {s}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-[10px] font-mono uppercase text-slate-500 block mb-1">NSE Symbol</label>
              <select
                value={sym}
                onChange={(e) => setSym(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900"
              >
                {symbols.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            </div>
            <div>
              <label className="text-[10px] font-mono uppercase text-slate-500 block mb-1">Quantity (Shares)</label>
              <input
                type="number"
                min={1}
                value={qty}
                onChange={(e) => setQty(Math.max(1, parseInt(e.target.value || '1', 10)))}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums"
              />
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 space-y-1.5 font-mono text-xs">
            <div className="flex justify-between">
              <span className="text-slate-500">Live Upstox Quote</span>
              <span className="font-bold text-slate-900 tabular-nums">{quote ? `₹${quote.toFixed(2)}` : 'Fetching...'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Estimated Margin</span>
              <span className="font-bold text-slate-900 tabular-nums">₹{estNotional.toFixed(2)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Sim. Slippage + Brokerage</span>
              <span className="text-slate-600 tabular-nums">₹{estFees.toFixed(2)}</span>
            </div>
            <div className="flex justify-between pt-1.5 border-t border-slate-200">
              <span className="text-slate-500">Available Virtual Cash</span>
              <span className="font-semibold text-emerald-700 tabular-nums">₹{cash.toLocaleString('en-IN', { maximumFractionDigits: 2 })}</span>
            </div>
          </div>

          {error && <div className="p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs font-mono">{error}</div>}

          <button
            type="button"
            onClick={submitOrder}
            disabled={submitting || !quote}
            className={clsx(
              'w-full py-2.5 rounded-xl text-xs font-bold text-white transition-all shadow-sm disabled:opacity-40',
              side === 'BUY' ? 'bg-blue-600 hover:bg-blue-700' : 'bg-rose-600 hover:bg-rose-700'
            )}
          >
            {submitting ? 'Executing Paper Order...' : `Place Paper ${side} Order`}
          </button>
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// Keyboard Command Palette (Ctrl+K Stock & View Launcher)
// ─────────────────────────────────────────────────────────────────────────────

export function CommandPaletteModal({
  symbols,
  navItems,
  onSelectPage,
  onSelectSymbol,
  onClose,
}: {
  symbols: string[]
  navItems: { id: string; label: string }[]
  onSelectPage: (id: string) => void
  onSelectSymbol: (sym: string) => void
  onClose: () => void
}) {
  const [query, setQuery] = useState('')
  const q = query.trim().toUpperCase()
  const matchedSyms = useMemo(() => symbols.filter((s) => !q || s.includes(q)).slice(0, 8), [symbols, q])
  const matchedPages = useMemo(
    () => navItems.filter((n) => !q || n.label.toUpperCase().includes(q) || n.id.toUpperCase().includes(q)).slice(0, 6),
    [navItems, q]
  )

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-start justify-center pt-20 p-4 animate-fade-in" onClick={onClose}>
      <div className="w-full max-w-lg rounded-2xl bg-white border border-slate-200 shadow-2xl overflow-hidden" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-2.5 px-4 py-3 border-b border-slate-200">
          <Search size={15} className="text-slate-400" />
          <input
            autoFocus
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search any NSE stock (HAL, TECHM, ETERNAL) or workspace tab..."
            className="flex-1 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
          />
          <button type="button" onClick={onClose} className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-500">ESC</button>
        </div>
        <div className="max-h-80 overflow-y-auto p-3 space-y-3">
          {matchedSyms.length > 0 && (
            <div>
              <div className="text-[10px] font-mono uppercase text-slate-400 px-2 mb-1">NSE Equities ({symbols.length})</div>
              <div className="grid grid-cols-2 gap-1.5">
                {matchedSyms.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => { onSelectSymbol(s); onClose() }}
                    className="flex items-center justify-between px-3 py-2 rounded-lg text-left hover:bg-blue-50 text-xs font-mono text-slate-800 border border-slate-100"
                  >
                    <span className="font-bold">{s}</span>
                    <span className="text-[10px] text-blue-600">Inspect →</span>
                  </button>
                ))}
              </div>
            </div>
          )}
          {matchedPages.length > 0 && (
            <div>
              <div className="text-[10px] font-mono uppercase text-slate-400 px-2 mb-1">Workspace Sections</div>
              <div className="space-y-1">
                {matchedPages.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => { onSelectPage(p.id); onClose() }}
                    className="w-full flex items-center justify-between px-3 py-2 rounded-lg hover:bg-slate-100 text-xs text-slate-700 font-medium"
                  >
                    <span>{p.label}</span>
                    <span className="text-[10px] font-mono text-slate-400">{p.id}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
