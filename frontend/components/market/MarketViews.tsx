'use client'

import { useEffect, useState } from 'react'
import { formatSignedInr } from '../../lib/format'
import {
  Activity, AlertTriangle, BookOpen, BrainCircuit,
  ChevronRight, Clock, FileText, Info,
  LayoutDashboard, Newspaper, Shield, ShieldAlert,
  TrendingUp, Wallet, Zap, Briefcase, ListOrdered,
  Key, CheckCircle, XCircle, RefreshCw, Lock, Unlock
} from 'lucide-react'
import clsx from 'clsx'
import useSWR, { mutate as globalMutate } from 'swr'
import { API_BASE } from '@/lib/config'

export const fetcher = async (url: string) => {
  const res = await fetch(url, { cache: 'no-store' })
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}))
    throw new Error(errBody?.detail || errBody?.message || `HTTP ${res.status}`)
  }
  return res.json()
}

/** Format an ISO token expiration timestamp dynamically by remaining days or hours. */
export function formatTokenExpiry(iso?: string | null): string {
  if (!iso) return 'Expiry not encoded in JWT'
  const ts = Date.parse(iso)
  if (!Number.isFinite(ts)) return `Expires: ${iso}`
  const diffMs = ts - Date.now()
  if (diffMs <= 0) return `Expired (${iso.slice(0, 16).replace('T', ' ')} UTC)`
  const diffHours = diffMs / 3600000
  const dateLabel = iso.slice(0, 10)
  if (diffHours >= 48) {
    const days = Math.round(diffHours / 24)
    return `${days}d remaining (until ${dateLabel})`
  }
  return `${diffHours.toFixed(1)}h remaining (until ${iso.slice(0, 16).replace('T', ' ')} UTC)`
}

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

export interface SystemStatus {
  live_trading_enabled: boolean
  emergency_kill_switch_active: boolean
  version: string
  env: string
}

export interface PortfolioMetrics {
  mode: 'paper' | 'live'
  equity: number
  cash: number
  unrealisedPnl: number
  realisedPnl: number
  dailyReturn: number
  drawdown: number
  sharpe: number
  sortino: number
}

export interface Signal {
  id: string
  symbol: string
  direction: 'LONG' | 'SHORT' | 'NO_TRADE'
  confidence: number
  timeHorizon: string
  eventType: string
  verificationStatus: string
  informationType: string
  generatedAt: string
  nextSessionPrediction?: {
    decision: 'TRADE' | 'NO_TRADE'
    expected_net_return_pct: number
    return_estimate_is_calibrated: false
    as_of: string
    trained_through: string
    model: string
    mode: 'research_only'
  } | null
  nextSessionPredictionStatus?: 'available' | 'unavailable' | 'symbol_not_qualified' | 'model_not_trained'
}

export interface NewsItem {
  id: string
  headline: string
  publisher: string
  publishedAt: string
  eventType: string
  verificationStatus: string
  informationType: string
  credibilityScore: number
  sentimentLabel: string
  impactScore: number
}

// ─────────────────────────────────────────────────────────────────────────────
// All data is fetched live from the backend — no mock data

// ─────────────────────────────────────────────────────────────────────────────
// Color & UI helpers
// ─────────────────────────────────────────────────────────────────────────────

export function pnlColor(v: number) { return v > 0 ? 'text-fin-pos' : v < 0 ? 'text-fin-neg' : 'text-fin-neut' }
export function pnlBg(v: number)    { return v > 0 ? '#059669'      : v < 0 ? '#E11D48'      : '#64748B' }

export function StatusDot({ status }: { status: 'positive' | 'negative' | 'neutral' | 'warning' | 'active' }) {
  const colorMap = {
    positive: 'bg-fin-pos',
    negative: 'bg-fin-neg',
    neutral: 'bg-fin-neut',
    warning: 'bg-fin-warn',
    active: 'bg-accent-primary'
  }
  return <span className={clsx('status-dot', colorMap[status])} />
}

// ─────────────────────────────────────────────────────────────────────────────
// Sub-components
// ─────────────────────────────────────────────────────────────────────────────

export function KillSwitchBanner({ active }: { active: boolean }) {
  if (!active) return null
  return (
    <div className="bg-rose-50 border-b border-rose-200 px-5 py-2 flex items-center gap-3 text-rose-700 text-xs font-medium">
      <ShieldAlert size={14} />
      <span>EMERGENCY KILL SWITCH ACTIVE — All new orders halted. Manual review required.</span>
    </div>
  )
}

export function StatCard({ label, value, sub, trend }: { label: string; value: string; sub?: string; trend?: number }) {
  const glowClass =
    trend !== undefined
      ? trend > 0
        ? 'glow-card-emerald'
        : trend < 0
          ? 'glow-card-rose'
          : 'glow-card-blue'
      : 'glow-card-blue'

  return (
    <div className={clsx('glow-card rounded-xl p-4 flex flex-col gap-1', glowClass)}>
      <div className="text-xs text-slate-500 font-medium">{label}</div>
      <div className="text-xl font-bold text-slate-900 tracking-tight tabular-nums">{value}</div>
      {sub && (
        <div className={clsx('text-[11px] font-medium tabular-nums', trend !== undefined ? pnlColor(trend) : 'text-slate-500')}>
          {sub}
        </div>
      )}
    </div>
  )
}

export function Sidebar({ active, onNavigate }: { active: string; onNavigate: (id: string) => void }) {
  const { data: tokenData } = useSWR(`${API_BASE}/api/v1/token/status`, fetcher, { refreshInterval: 5000 })
  const { data: healthDetail } = useSWR(`${API_BASE}/health/detail`, fetcher, { refreshInterval: 15000 })
  const [showResearch, setShowResearch] = useState(false)
  const tokenOk = tokenData?.token_valid === true
  const tokenExpired = tokenData?.token_expired === true
  const analyticsOk = tokenData?.analytics_token_valid === true
  const showSmeFinance = healthDetail?.features?.sme_finance !== false

  const primaryGroups = [
    {
      title: 'AI Agents',
      items: [
        { id: 'bot',     label: 'Stock & Trading AI', icon: Zap },
        { id: 'ai_chat', label: 'AI Chatbot Agent',   icon: BrainCircuit },
      ],
    },
    {
      title: 'Markets & Portfolio',
      items: [
        { id: 'dashboard',  label: 'Overview',        icon: LayoutDashboard },
        { id: 'overview',   label: 'Market Screener', icon: Activity },
        { id: 'positions',  label: 'Holdings',        icon: Briefcase },
        { id: 'orders',     label: 'Orders',          icon: ListOrdered },
        { id: 'paper',      label: 'Swing Ledger',    icon: TrendingUp },
        { id: 'risk',       label: 'Risk & Guard',    icon: Shield },
        { id: 'settings',   label: 'Upstox Keys',     icon: Key },
      ],
    },
    ...(showSmeFinance ? [{
      title: 'Business Hub',
      items: [
        { id: 'finance', label: 'SME Finance Hub', icon: Wallet },
      ],
    }] : []),
  ]

  const extraItems = [
    { id: 'company',     label: 'Company Intel',   icon: FileText },
    { id: 'backtest',    label: 'Backtest Audit',  icon: Activity },
    { id: 'performance', label: 'OOS Validation',  icon: TrendingUp },
    { id: 'journal',     label: 'Trade Journal',   icon: BookOpen },
    { id: 'news_intel',  label: 'Market News',     icon: Newspaper },
    { id: 'health',      label: 'System Health',   icon: Shield },
  ]

  const isExtraActive = extraItems.some((item) => item.id === active)

  return (
    <aside className="w-[228px] shrink-0 bg-white border-r border-slate-200 flex flex-col h-full z-10">
      <div className="px-5 h-14 border-b border-slate-200 flex items-center gap-3 shrink-0">
        <div className="w-8 h-8 flex items-center justify-center rounded-lg bg-slate-900 text-white">
          <TrendingUp size={15} />
        </div>
        <div className="min-w-0">
          <div className="text-slate-900 font-semibold text-sm tracking-tight leading-tight">AECE Markets</div>
          <div className="text-[11px] text-slate-400 font-medium">NSE Quant Desk</div>
        </div>
      </div>

      <nav className="flex-1 px-3 py-4 space-y-5 overflow-y-auto custom-scrollbar">
        {primaryGroups.map((group) => (
          <div key={group.title}>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-2.5 mb-1.5">
              {group.title}
            </div>
            <div className="space-y-0.5">
              {group.items.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onNavigate(id)}
                  className={clsx(
                    'w-full text-left flex items-center gap-2.5 px-2.5 py-2 rounded-lg cursor-pointer text-[13px] transition-colors',
                    active === id
                      ? 'bg-blue-50 text-blue-700 font-semibold'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50 font-medium'
                  )}
                >
                  <Icon size={15} className={active === id ? 'text-blue-600 shrink-0' : 'text-slate-400 shrink-0'} />
                  <span className="flex-1 truncate">{label}</span>
                  {id === 'settings' && (
                    tokenOk
                      ? <CheckCircle size={12} className="text-emerald-600 shrink-0" />
                      : <XCircle size={12} className="text-rose-500 shrink-0" />
                  )}
                </button>
              ))}
            </div>
          </div>
        ))}

        <div>
          <button
            type="button"
            onClick={() => setShowResearch((v) => !v)}
            className="w-full flex items-center justify-between px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-700 transition-colors"
          >
            <span>Research &amp; Logs</span>
            <ChevronRight size={13} className={clsx('transition-transform duration-200', (showResearch || isExtraActive) && 'rotate-90')} />
          </button>
          {(showResearch || isExtraActive) && (
            <div className="mt-1 space-y-0.5">
              {extraItems.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onNavigate(id)}
                  className={clsx(
                    'w-full text-left flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg cursor-pointer text-xs transition-colors',
                    active === id
                      ? 'bg-blue-50 text-blue-700 font-semibold'
                      : 'text-slate-500 hover:text-slate-900 hover:bg-slate-50'
                  )}
                >
                  <Icon size={13} className={active === id ? 'text-blue-600 shrink-0' : 'text-slate-400 shrink-0'} />
                  <span className="truncate">{label}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      </nav>

      <div className="p-3.5 border-t border-slate-200 bg-slate-50/60">
        <div className="text-xs space-y-1.5">
          <div className="flex items-center justify-between text-slate-500">
            <span>Market Feed</span>
            {analyticsOk || tokenOk
              ? <span className="text-emerald-600 font-semibold flex items-center gap-1.5"><StatusDot status="positive" />Live</span>
              : <span className="text-rose-600 font-semibold flex items-center gap-1.5"><StatusDot status="negative" />Offline</span>
            }
          </div>
          <div className="flex items-center justify-between text-slate-500">
            <span>Trading Token</span>
            {tokenOk
              ? <span className="text-emerald-600 font-semibold flex items-center gap-1.5"><StatusDot status="positive" />Active</span>
              : tokenExpired
                ? <span className="text-amber-600 font-semibold flex items-center gap-1.5"><StatusDot status="warning" />Expired</span>
                : <span className="text-rose-600 font-semibold flex items-center gap-1.5"><StatusDot status="negative" />Not Set</span>
            }
          </div>
        </div>
      </div>
    </aside>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// Custom recharts tooltips
// ─────────────────────────────────────────────────────────────────────────────

export function EquityTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-terminal-card border border-terminal-border rounded px-3 py-2 text-xs shadow-card">
      <div className="text-text-muted mb-1">{label}</div>
      <div className="text-text-primary font-mono font-medium">
        ₹{payload[0].value.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
      </div>
    </div>
  )
}

export function PnlTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null
  const v = payload[0].value
  return (
    <div className="bg-terminal-card border border-terminal-border rounded px-3 py-2 text-xs shadow-card">
      <div className="text-text-muted mb-1">{label}</div>
      <div className={clsx('font-mono font-medium', pnlColor(v))}>
        {v > 0 ? '+' : ''}₹{Math.abs(v).toLocaleString('en-IN', { maximumFractionDigits: 0 })}
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// Detailed Views
// ─────────────────────────────────────────────────────────────────────────────

export function TradeSignalsView() {
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/signals`, fetcher, { refreshInterval: 15000 })
  const liveSignals: Signal[] = data?.signals || []
  const directionModel = data?.direction_model
  const scannedAt = data?.scanned_at ? new Date(data.scanned_at).toLocaleTimeString('en-IN') : null
  
  return (
    <div className="card p-0 overflow-hidden animate-fade-in flex flex-col h-full">
      <div className="px-5 py-4 border-b border-terminal-border bg-terminal-surface/30 flex justify-between items-center">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <BrainCircuit size={16} className="text-accent-primary" />
            Algorithmic Trade Signals
          </h3>
          <p className="text-xs text-text-muted mt-1">
            Live RSI + SMA analysis on NSE 5-min candles
            {scannedAt && <span className="ml-2 text-text-muted">• Last scan: {scannedAt}</span>}
          </p>
        </div>
        {isValidating && <span className="text-[10px] text-accent-primary animate-pulse border border-accent-primary/30 px-2 py-1 rounded bg-accent-primary/10">● SCANNING NSE</span>}
      </div>
      <div className="p-5 flex-1 overflow-y-auto">
        {directionModel?.state === 'withheld' && (
          <div className="mb-4 rounded-lg border border-fin-warn/30 bg-fin-warn/5 px-4 py-3 text-[11px] text-text-secondary">
            Next-session estimates are withheld: the latest out-of-sample evaluation did not show a statistically reliable reduction in net-return error over the zero-return baseline.
            {directionModel.test_mae_pct !== undefined && (
              <span className="block mt-1 font-mono">
                Test MAE {Number(directionModel.test_mae_pct).toFixed(3)}% • zero-return baseline {Number(directionModel.baseline_mae_pct).toFixed(3)}%
              </span>
            )}
            {Array.isArray(directionModel?.mae_improvement_95pct_ci) && (
              <span className="block mt-1 font-mono">
                Baseline-minus-model MAE 95% interval: [{Number(directionModel.mae_improvement_95pct_ci[0]).toFixed(3)}, {Number(directionModel.mae_improvement_95pct_ci[1]).toFixed(3)}] percentage points
              </span>
            )}
          </div>
        )}
        {directionModel?.state === 'not_trained' && (
          <div className="mb-4 rounded-lg border border-fin-warn/30 bg-fin-warn/5 px-4 py-3 text-[11px] text-text-secondary">
            No evaluated net-return model is installed. Train and evaluate a candidate before showing estimates.
          </div>
        )}
        {directionModel?.state === 'needs_retraining' && (
          <div className="mb-4 rounded-lg border border-fin-warn/30 bg-fin-warn/5 px-4 py-3 text-[11px] text-text-secondary">
            No current Upstox-trained model is installed. Retrain with the Upstox-only pipeline before displaying forecasts.
          </div>
        )}
        {liveSignals.length === 0 && !isValidating ? (
          <div className="flex flex-col items-center justify-center h-full py-16 text-text-muted">
            <BrainCircuit size={36} className="mb-4 opacity-30" />
            <p className="text-sm">Fetching live market data from NSE...</p>
            <p className="text-xs mt-1">This may take 10-15 seconds on first load.</p>
          </div>
        ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {liveSignals.map((s: Signal) => (
            <div key={s.id} className="border border-terminal-border bg-terminal-bg rounded-lg p-4 hover:border-accent-primary/50 transition-colors cursor-pointer group shadow-sm hover:shadow-card">
              <div className="flex justify-between items-start mb-3">
                <div className="flex items-center gap-2">
                  <span className="font-bold text-lg text-text-primary tracking-tight">{s.symbol}</span>
                  <span className={clsx("text-[10px] px-1.5 py-0.5 rounded font-mono font-bold", 
                    s.direction === 'LONG' ? "bg-fin-pos/20 text-fin-pos" : s.direction === 'SHORT' ? "bg-fin-neg/20 text-fin-neg" : "bg-fin-neut/20 text-text-muted")}>
                    {s.direction}
                  </span>
                </div>
                <div className="text-right">
                  <div className="text-xs font-mono font-bold text-text-secondary">{s.confidence}% CONF</div>
                  <div className="text-[10px] text-text-muted mt-0.5">{s.timeHorizon}</div>
                </div>
              </div>
              <div className="bg-terminal-surface/50 rounded px-2 py-1.5 mb-3 font-mono text-[11px] text-text-muted space-y-0.5">
                {(s as any).ltp && <div>LTP: <span className="text-text-primary">₹{(s as any).ltp}</span></div>}
                {(s as any).rsi && <div>RSI: <span className={clsx((s as any).rsi < 35 ? 'text-fin-pos' : (s as any).rsi > 65 ? 'text-fin-neg' : 'text-text-primary')}>{(s as any).rsi}</span></div>}
                {(s as any).sma20 && <div>SMA20: <span className="text-text-primary">₹{(s as any).sma20}</span></div>}
              </div>
              {s.nextSessionPrediction && (
                <div className="border border-accent-primary/20 rounded px-2 py-2 mb-3 bg-accent-primary/5">
                  <div className="text-[10px] uppercase tracking-wide text-accent-primary font-semibold">
                    Next-session net return • Research only
                  </div>
                  <div className="text-[11px] font-mono text-text-primary mt-1">
                    <span className={s.nextSessionPrediction.decision === 'TRADE' ? 'text-fin-pos' : 'text-text-muted'}>
                      {s.nextSessionPrediction.decision}
                    </span>
                    {' • '}
                    {s.nextSessionPrediction.expected_net_return_pct > 0 ? '+' : ''}
                    {s.nextSessionPrediction.expected_net_return_pct.toFixed(3)}% estimated after-cost return
                  </div>
                  <div className="text-[9px] text-text-muted mt-0.5">
                    Model estimate only; not a probability or trading instruction. Taxes and exchange fees are excluded.
                  </div>
                  <div className="text-[9px] text-text-muted mt-0.5">
                    Training history through {new Date(s.nextSessionPrediction.trained_through).toLocaleDateString('en-IN')}
                  </div>
                  <div className="text-[9px] text-text-muted mt-0.5">
                    As of {new Date(s.nextSessionPrediction.as_of).toLocaleDateString('en-IN')}
                  </div>
                </div>
              )}
              {!s.nextSessionPrediction && s.nextSessionPredictionStatus === 'unavailable' && (
                <div className="text-[9px] text-fin-warn mb-3">
                  Next-session estimate withheld: model or daily-data freshness check failed.
                </div>
              )}
              {!s.nextSessionPrediction && s.nextSessionPredictionStatus === 'symbol_not_qualified' && directionModel?.state === 'qualified_research' && (
                <div className="text-[9px] text-text-muted mb-3">
                  No net-return model qualified for this symbol.
                </div>
              )}
              <p className="text-[11px] font-medium text-text-secondary mb-3 leading-relaxed">{s.eventType} • {s.informationType}</p>
              <div className="flex justify-between items-center text-[11px]">
                <span className="text-text-muted flex items-center gap-1"><Shield size={10}/> {s.verificationStatus}</span>
                <span className="text-text-muted font-mono"><Clock size={10} className="inline mr-1 mb-0.5"/>{s.generatedAt}</span>
              </div>
            </div>
          ))}
        </div>
        )}
      </div>
    </div>
  )
}

export function OrderBookView() {
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/orders`, fetcher, { refreshInterval: 2000 })
  const orders = data?.orders || []

  return (
    <div className="card p-0 overflow-hidden animate-fade-in flex flex-col h-full shadow-card border-terminal-border">
      <div className="px-5 py-4 border-b border-terminal-border bg-terminal-surface/30 flex justify-between items-center">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <ListOrdered size={16} className="text-accent-primary" />
            Order Book
          </h3>
          <p className="text-xs text-text-muted mt-1">Real orders placed by the AI Trading Engine</p>
        </div>
        {isValidating && <span className="text-[10px] text-accent-primary animate-pulse">● LIVE</span>}
      </div>
      {orders.length === 0 ? (
        <div className="flex flex-col items-center justify-center h-[250px] text-text-muted text-xs font-mono gap-2">
          <ListOrdered size={28} className="opacity-30" />
          <span>No orders yet. Start the Trading Engine to see real orders.</span>
        </div>
      ) : (
      <div className="overflow-x-auto">
        <table className="w-full text-left whitespace-nowrap">
          <thead>
            <tr>
              {['Order ID', 'Time', 'Symbol', 'Side', 'Type', 'Qty', 'Price', 'Notional', 'Status'].map(h => (
                <th key={h} className="table-header px-5 py-3 text-[10px]">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono text-[13px]">
            {orders.map((o: any, i: number) => (
              <tr key={i} className="table-row hover:bg-terminal-cardHover border-b border-terminal-border/30 last:border-0">
                <td className="px-5 py-3 text-text-muted">{o.id}</td>
                <td className="px-5 py-3 text-text-secondary">{o.time}</td>
                <td className="px-5 py-3 font-bold text-text-primary">{o.symbol}</td>
                <td className={clsx("px-5 py-3 font-bold", o.side === 'BUY' ? "text-fin-pos" : "text-fin-neg")}>{o.side}</td>
                <td className="px-5 py-3 text-text-muted">{o.type}</td>
                <td className="px-5 py-3 text-text-primary">{o.qty}</td>
                <td className="px-5 py-3 text-text-primary">₹{Number(o.price).toFixed(2)}</td>
                <td className="px-5 py-3 text-text-secondary">₹{Number(o.notional).toFixed(2)}</td>
                <td className="px-5 py-3">
                  <span className={clsx("px-2 py-0.5 rounded text-[10px] font-bold tracking-wide", 
                    o.status === 'FILLED' ? "bg-fin-pos/10 text-fin-pos border border-fin-pos/20" : 
                    o.status === 'PENDING' ? "bg-fin-warn/10 text-fin-warn border border-fin-warn/20" : 
                    "bg-fin-neg/10 text-fin-neg border border-fin-neg/20"
                  )}>
                    {o.status}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      )}
    </div>
  )
}

export function PortfolioView() {
  const { data } = useSWR(`${API_BASE}/api/v1/portfolio`, fetcher, { refreshInterval: 2000 })
  const cash = data?.cash ?? 0
  const equity = data?.total_equity ?? 0
  const marketValue = data?.total_market_value ?? 0
  const initialCapital = data?.initial_capital ?? 1000
  const totalPnl = data?.total_pnl ?? 0
  const exposurePct = equity > 0 ? (marketValue / equity) * 100 : 0

  return (
    <div className="animate-fade-in flex flex-col h-full space-y-4">
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <StatCard label="Initial Capital" value={`₹${initialCapital.toLocaleString('en-IN')}`} sub="STARTING BALANCE" />
        <StatCard label="Available Cash" value={`₹${cash.toLocaleString('en-IN', {maximumFractionDigits: 2})}`} sub="FREE MARGIN" />
        <StatCard label="Market Value" value={`₹${marketValue.toLocaleString('en-IN', {maximumFractionDigits: 2})}`} sub={`${exposurePct.toFixed(1)}% DEPLOYED`} />
        <StatCard label="Net P&L" value={`${totalPnl >= 0 ? '+' : ''}₹${totalPnl.toLocaleString('en-IN', {maximumFractionDigits: 2})}`} sub="ALL TRADES" trend={totalPnl} />
      </div>
      {data ? (
        <div className="card p-5 flex-1">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-4 flex items-center gap-2">
            <Wallet size={14} className="text-accent-primary" /> Account Summary
          </h3>
          <div className="grid grid-cols-2 gap-x-8 gap-y-3 font-mono text-sm">
            {[
              ['Total Equity', `₹${equity.toLocaleString('en-IN', {maximumFractionDigits: 2})}`],
              ['Cash Balance', `₹${cash.toLocaleString('en-IN', {maximumFractionDigits: 2})}`],
              ['Market Value', `₹${marketValue.toLocaleString('en-IN', {maximumFractionDigits: 2})}`],
              ['Total P&L (Net)', `${totalPnl >= 0 ? '+' : '-'}₹${Math.abs(totalPnl).toLocaleString('en-IN', {maximumFractionDigits: 2})}`],
              ['Total Fees (Brk+DP+Tax)', `₹${(data.total_commission ?? 0).toLocaleString('en-IN', {maximumFractionDigits: 2})}`],
              ['Brokerage / DP / Taxes', `₹${(data.total_brokerage ?? 0).toFixed(2)} / ₹${(data.total_dp_charges ?? 0).toFixed(2)} / ₹${(data.total_taxes_and_levies ?? 0).toFixed(2)}`],
              ['Mode', data.is_paper ? 'PAPER TRADING (SWING SAFE)' : 'LIVE TRADING'],
            ].map(([label, value]) => (
              <div key={label} className="flex justify-between border-b border-terminal-border/30 pb-2">
                <span className="text-text-muted text-xs">{label}</span>
                <span className="text-text-primary font-bold text-xs">{value}</span>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="card flex-1 flex items-center justify-center text-text-muted text-xs">
          Start the Trading Engine to populate portfolio data.
        </div>
      )}
    </div>
  )
}

export function RiskMonitorView() {
  const { data: health } = useSWR(`${API_BASE}/health/detail`, fetcher, { refreshInterval: 10000 })
  const { data: portfolio } = useSWR(`${API_BASE}/api/v1/portfolio`, fetcher, { refreshInterval: 5000 })
  const { data: posData } = useSWR(`${API_BASE}/api/v1/portfolio/positions`, fetcher, { refreshInterval: 5000 })
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const { data: specialists } = useSWR(`${API_BASE}/api/v1/agents/specialists`, fetcher, { refreshInterval: 15000 })

  const equity = Number(portfolio?.total_equity ?? 50000)
  const initialCap = Number(portfolio?.initial_capital ?? 50000)
  const deployed = Number(portfolio?.total_market_value ?? 0)
  const deployedPct = equity > 0 ? (deployed / equity) * 100 : 0
  const liveDdPct = initialCap > 0 && equity < initialCap ? ((initialCap - equity) / initialCap) * 100 : 0
  const positions: any[] = posData?.positions || []
  const maxPosPct = equity > 0 && positions.length > 0
    ? Math.max(...positions.map((p) => (Number(p.quantity || 0) * Number(p.current_price || p.avg_price || 0)) / equity * 100))
    : 0

  const limits = health?.risk_limits || {}
  const maxDdLimit = Number(limits.max_drawdown_pct ?? 20.0)
  const maxSectorLimit = Number(limits.max_sector_exposure_pct ?? 30.0)
  const maxPosLimit = Number(limits.max_position_size_pct ?? 10.0)
  const holdoutDd = Number(readiness?.swing_15d_model?.blind_holdout?.worst_offset_max_drawdown_pct ?? 0)
  const blockers: string[] = readiness?.blocking_reasons || []
  const riskTelemetry = specialists?.risk_telemetry || {}
  const regime = specialists?.market_regime || {}
  const stress = specialists?.monte_carlo_stress?.blind_holdout_1y_stress || specialists?.monte_carlo_stress?.full_oos_1y_stress || {}

  return (
    <div className="animate-fade-in flex flex-col h-full space-y-4">
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glow-card glow-card-rose rounded-2xl p-5">
          <h4 className="text-[11px] uppercase tracking-wider font-semibold text-fin-neg mb-3 flex items-center gap-2"><ShieldAlert size={14}/> Live Equity Drawdown</h4>
          <div className="text-2xl font-mono font-bold text-text-primary">{liveDdPct.toFixed(2)}%</div>
          <div className="text-[10px] text-text-muted mt-2 font-mono flex justify-between">
            <span>HOLDOUT MAX: {holdoutDd.toFixed(2)}%</span>
            <span>LIMIT: {maxDdLimit.toFixed(1)}%</span>
          </div>
          <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2.5 overflow-hidden border border-rose-200">
            <div className="bg-fin-neg h-full rounded-full" style={{ width: `${Math.min(100, (liveDdPct / maxDdLimit) * 100)}%` }}></div>
          </div>
        </div>
        <div className="glow-card glow-card-blue rounded-2xl p-5">
          <h4 className="text-[11px] uppercase tracking-wider font-semibold text-text-secondary mb-3 flex items-center gap-2"><Activity size={14}/> Deployed Exposure</h4>
          <div className="text-2xl font-mono font-bold text-text-primary">{deployedPct.toFixed(1)}%</div>
          <div className="text-[10px] text-text-muted mt-2 font-mono">₹{deployed.toLocaleString('en-IN', { maximumFractionDigits: 2 })} across {positions.length} positions</div>
        </div>
        <div className="glow-card glow-card-emerald rounded-2xl p-5">
          <h4 className="text-[11px] uppercase tracking-wider font-semibold text-text-secondary mb-3 flex items-center gap-2"><BrainCircuit size={14}/> Max Single Position</h4>
          <div className="text-2xl font-mono font-bold text-text-primary">{maxPosPct.toFixed(2)}%</div>
          <div className="text-[10px] text-text-muted mt-2 font-mono">HARD CAP: {maxPosLimit.toFixed(1)}% per stock</div>
        </div>
        <div className="glow-card glow-card-amber rounded-2xl p-5">
          <h4 className="text-[11px] uppercase tracking-wider font-semibold text-text-secondary mb-3 flex items-center gap-2"><Shield size={14}/> Sector &amp; Velocity Caps</h4>
          <div className="text-2xl font-mono font-bold text-text-primary">{maxSectorLimit.toFixed(0)}% / {limits.max_orders_per_minute ?? 10}</div>
          <div className="text-[10px] text-text-muted mt-2 font-mono flex justify-between"><span>SECTOR CAP</span><span>ORDERS / MIN</span></div>
          <div className="w-full bg-terminal-bg h-1.5 rounded-full mt-2.5 overflow-hidden border border-terminal-border">
            <div className="bg-accent-primary h-full rounded-full" style={{ width: `${Math.min(100, (deployedPct / 50) * 100)}%` }}></div>
          </div>
        </div>
      </div>

      <div className="card flex-1 p-5 shadow-card">
        <h3 className="text-sm font-semibold tracking-wide text-text-primary mb-4 flex items-center gap-2">
          <AlertTriangle size={16} className="text-fin-warn" />
          Live Risk Rails &amp; Automated Gate State
        </h3>
        <div className="space-y-3">
          <div className="flex items-start gap-3 p-4 rounded-lg bg-terminal-surface/30 border border-terminal-border/50">
            <div className="mt-1"><div className={clsx("w-2.5 h-2.5 rounded-full", health?.safety_flags?.emergency_kill_switch_active ? "bg-fin-neg" : "bg-fin-pos")}></div></div>
            <div>
              <div className="text-[13px] font-semibold text-text-primary">
                {health?.safety_flags?.emergency_kill_switch_active ? 'Emergency Kill Switch Triggered' : 'Hard Risk Manager & Kill-Switch Clear'}
              </div>
              <div className="text-[11px] text-text-muted mt-1 font-mono">
                Live execution: {health?.safety_flags?.live_trading_enabled ? 'ENABLED' : 'LOCKED (PAPER)'} • Daily loss limit: {limits.max_daily_loss_pct ?? 5}% • Order cap: {limits.max_orders_per_minute ?? 10}/min • Loss streak: {riskTelemetry.consecutive_losses ?? 0}/{riskTelemetry.limits?.max_consecutive_losses ?? 3} • 1m Drop Kill: {riskTelemetry.limits?.rapid_1m_drawdown_pct ?? 1}% • ATR&gt;2x / VIX≥{riskTelemetry.limits?.vix_high_stress_threshold ?? 24}: 0.5x
              </div>
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="p-4 rounded-lg bg-terminal-surface/30 border border-terminal-border/50">
              <div className="text-[12px] font-semibold text-text-primary">Live Options &amp; India VIX Regime ({regime.vix_regime || 'CHECKING'})</div>
              <div className="text-[11px] text-text-muted mt-1 font-mono">
                India VIX: {regime.india_vix ?? '--'} • NIFTY PCR: {regime.pcr ?? '--'} • Max Pain: {regime.max_pain_strike ?? '--'} • Expiry: {regime.expiry ?? '--'}
              </div>
            </div>
            <div className="p-4 rounded-lg bg-terminal-surface/30 border border-terminal-border/50">
              <div className="text-[12px] font-semibold text-text-primary">
                10k Block Monte Carlo Stress ({specialists?.monte_carlo_stress?.stress_gate_passed ? 'APPROVED' : 'CHECKING'})
              </div>
              <div className="text-[11px] text-text-muted mt-1 font-mono">
                P(&gt;20% DD): {stress.fail_rate_pct ?? '--'}% • 1Y Med Return: {stress.median_terminal_return_pct ?? '--'}% • CVaR(95%): {stress.cvar_95_period_pct ?? '--'}%
              </div>
            </div>
          </div>
          {blockers.length > 0 && (
            <div className="flex items-start gap-3 p-4 rounded-lg bg-fin-warn/5 border border-fin-warn/30">
              <div className="mt-1"><div className="w-2.5 h-2.5 rounded-full bg-fin-warn"></div></div>
              <div>
                <div className="text-[13px] font-semibold text-text-primary">Live Auto-Trading Gate Blockers ({blockers.length})</div>
                <div className="text-[11px] text-text-muted mt-1 font-mono">{blockers.join(', ')}</div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export function TokenSettingsView() {
  const [apiKey, setApiKey] = useState('')
  const [apiSecret, setApiSecret] = useState('')
  const [redirectUri, setRedirectUri] = useState('')
  const [oauthCode, setOauthCode] = useState('')
  const [unlockPermanent, setUnlockPermanent] = useState(false)
  const [result, setResult] = useState<{success: boolean; message?: string; error?: string} | null>(null)
  const [saving, setSaving] = useState(false)

  const { data: statusData, error: statusError, isLoading: statusLoading, mutate: mutateStatus } = useSWR(`${API_BASE}/api/v1/token/status`, fetcher, { refreshInterval: 3000 })
  const oauthQueryParams = new URLSearchParams()
  if (apiKey.trim()) oauthQueryParams.set('api_key', apiKey.trim())
  if (redirectUri.trim()) oauthQueryParams.set('redirect_uri', redirectUri.trim())
  const oauthQs = oauthQueryParams.toString()
  const oauthUrlKey = `${API_BASE}/api/v1/token/oauth-url${oauthQs ? `?${oauthQs}` : ''}`
  const { data: oauthData, mutate: mutateOauth } = useSWR(oauthUrlKey, fetcher, { refreshInterval: 10000 })
  const { data: readinessData, mutate: mutateReadiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const [token, setToken] = useState('')
  const [analyticsToken, setAnalyticsToken] = useState('')
  const activeRedirectUri = redirectUri.trim() || oauthData?.redirect_uri || 'https://127.0.0.1'

  const handleExchangeCode = async () => {
    if (!oauthCode.trim()) return
    setSaving(true)
    setResult(null)
    try {
      const exchangePayload: Record<string, string> = {
        code: oauthCode.trim(),
        redirect_uri: activeRedirectUri,
      }
      if (unlockPermanent && apiKey.trim()) exchangePayload.api_key = apiKey.trim()
      if (unlockPermanent && apiSecret.trim()) exchangePayload.api_secret = apiSecret.trim()
      const res = await fetch(`${API_BASE}/api/v1/token/exchange`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(exchangePayload),
      })
      const data = await res.json()
      setResult(data)
      if (data.success) {
        setOauthCode('')
        mutateStatus()
        mutateReadiness()
      }
    } catch {
      setResult({ success: false, message: 'Could not reach backend for OAuth exchange.' })
    }
    setSaving(false)
  }

  const handleSaveDailyAccess = async () => {
    if (!token.trim()) return
    setSaving(true)
    setResult(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/token/update`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ access_token: token.trim() }),
      })
      const data = await res.json()
      setResult(data)
      if (data.success) {
        setToken('')
        mutateStatus()
        mutateOauth()
        mutateReadiness()
      }
    } catch {
      setResult({ success: false, message: 'Could not reach backend. Is the server running?' })
    }
    setSaving(false)
  }

  const handleSavePermanent = async () => {
    if (!analyticsToken.trim() && !apiKey.trim() && !apiSecret.trim() && !redirectUri.trim()) return
    setSaving(true)
    setResult(null)
    try {
      const payload: Record<string, string> = {}
      if (analyticsToken.trim()) payload.analytics_token = analyticsToken.trim()
      if (apiKey.trim()) payload.api_key = apiKey.trim()
      if (apiSecret.trim()) payload.api_secret = apiSecret.trim()
      if (redirectUri.trim()) payload.redirect_uri = redirectUri.trim()
      const res = await fetch(`${API_BASE}/api/v1/token/update`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      setResult(data)
      if (data.success) {
        if (analyticsToken.trim()) setAnalyticsToken('')
        if (apiKey.trim()) setApiKey('')
        if (apiSecret.trim()) setApiSecret('')
        if (redirectUri.trim()) setRedirectUri('')
        setUnlockPermanent(false)
        mutateStatus()
        mutateOauth()
        mutateReadiness()
      }
    } catch {
      setResult({ success: false, message: 'Could not reach backend. Is the server running?' })
    }
    setSaving(false)
  }

  const handleSetRedirectUri = async (nextUri: string) => {
    setSaving(true)
    setResult(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/token/update`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ redirect_uri: nextUri }),
      })
      const data = await res.json()
      setResult(data)
      if (data.success) {
        setRedirectUri('')
        mutateStatus()
        mutateOauth()
        mutateReadiness()
      }
    } catch {
      setResult({ success: false, message: 'Could not reach backend while updating Redirect URL.' })
    }
    setSaving(false)
  }

  const statusUnavailable = !statusData
  const tokenIsActive = statusData?.token_valid === true
  const tokenExpired = statusData?.token_expired === true
  const analyticsActive = statusData?.analytics_token_valid === true
  const analyticsExpired = statusData?.analytics_expired === true
  const permanentConfigured = Boolean(statusData?.permanent_credentials_ready ?? (statusData?.api_key_set && statusData?.api_secret_set && analyticsActive))
  const showPermanentEditor = unlockPermanent || (statusData !== undefined && !permanentConfigured)
  const blockingReasons: string[] = readinessData?.blocking_reasons || []

  return (
    <div className="animate-fade-in flex flex-col gap-6 max-w-2xl mx-auto">
      {/* Daily Trading Access Token Status Banner */}
      <div className={clsx(
        "rounded-xl border p-4 flex items-center justify-between gap-4",
        tokenIsActive
          ? "bg-fin-pos/10 border-fin-pos/30"
          : statusUnavailable || tokenExpired
            ? "bg-fin-warn/10 border-fin-warn/30"
            : "bg-fin-neg/10 border-fin-neg/30"
      )}>
        <div className="flex items-center gap-4">
          {tokenIsActive
            ? <CheckCircle size={24} className="text-fin-pos shrink-0" />
            : statusUnavailable && !statusError
              ? <RefreshCw size={24} className="text-fin-warn shrink-0 animate-spin" />
              : <XCircle size={24} className={clsx("shrink-0", (statusError || tokenExpired) ? "text-fin-warn" : "text-fin-neg")} />
          }
          <div>
            <div className={clsx("font-semibold text-sm", tokenIsActive ? "text-fin-pos" : (statusUnavailable || tokenExpired) ? "text-fin-warn" : "text-fin-neg")}>
              {statusError && !statusData
                ? "Cannot Reach Backend API — Checking Connection"
                : statusLoading && !statusData
                  ? "Checking Live Upstox Token Status..."
                  : tokenIsActive
                    ? "Daily Upstox Trading Access Token Active"
                    : tokenExpired
                      ? "Daily Upstox Access Token Expired — Refresh Required"
                      : "No Daily Trading Access Token — Refresh Below"}
            </div>
            <div className="text-xs text-text-muted mt-0.5 font-mono">
              {statusError && !statusData
                ? `Unable to fetch ${API_BASE}/api/v1/token/status (${statusError.message || 'backend restarting or offline'}). Retry in a moment.`
                : statusLoading && !statusData
                  ? `Fetching live token state from ${API_BASE}/api/v1/token/status...`
                  : statusData?.token_set
                    ? `Daily UPSTOX_ACCESS_TOKEN ${statusData?.masked_token} · ${formatTokenExpiry(statusData?.expires_at)}`
                    : "Only UPSTOX_ACCESS_TOKEN updates daily; API Key, Secret & Analytics Token stay permanent in .env."
              }
            </div>
          </div>
        </div>
        {statusUnavailable && (
          <button
            type="button"
            onClick={() => { mutateStatus(); mutateOauth(); mutateReadiness() }}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-terminal-surface border border-terminal-border text-text-primary hover:bg-terminal-bg shrink-0"
          >
            Retry
          </button>
        )}
      </div>

      {/* Permanent Credentials Status Strip */}
      <div className="rounded-xl border border-terminal-border bg-terminal-surface p-4 text-xs text-text-muted space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold text-text-primary">
            <Lock size={14} className={permanentConfigured ? "text-fin-pos" : "text-fin-warn"} />
            Permanent Vault (.env): API Key, Secret &amp; 1-Year Analytics Token
          </div>
          <span className={clsx("font-mono text-[10px] px-2 py-0.5 rounded font-semibold", permanentConfigured ? "bg-fin-pos/15 text-fin-pos" : "bg-fin-warn/15 text-fin-warn")}>
            {statusUnavailable ? (statusError ? "OFFLINE" : "LOADING") : permanentConfigured ? "PERMANENT · LOCKED" : "ACTION NEEDED"}
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono text-[11px]">
          <div className="rounded-lg border border-terminal-border bg-terminal-bg/60 px-3 py-2">
            <div className="text-[10px] text-text-muted">UPSTOX_API_KEY</div>
            <div className={statusData?.api_key_set ? "text-fin-pos font-semibold" : "text-fin-neg"}>
              {statusData?.api_key_set ? `Saved (${statusData?.masked_api_key || 'Set'})` : 'Missing'}
            </div>
          </div>
          <div className="rounded-lg border border-terminal-border bg-terminal-bg/60 px-3 py-2">
            <div className="text-[10px] text-text-muted">UPSTOX_API_SECRET</div>
            <div className={statusData?.api_secret_set ? "text-fin-pos font-semibold" : "text-fin-neg"}>
              {statusData?.api_secret_set ? 'Saved Permanently' : 'Missing'}
            </div>
          </div>
          <div className="rounded-lg border border-terminal-border bg-terminal-bg/60 px-3 py-2">
            <div className="text-[10px] text-text-muted">UPSTOX_ANALYTICS_TOKEN</div>
            <div className={analyticsActive ? "text-fin-pos font-semibold" : analyticsExpired ? "text-fin-warn" : "text-fin-neg"}>
              {analyticsActive ? `Valid (${statusData?.analytics_valid_remaining_days ?? '—'}d)` : analyticsExpired ? 'Expired' : 'Missing'}
            </div>
          </div>
        </div>
      </div>

      {/* Primary Section: Daily Access Token Refresh (Only Step Needed Daily) */}
      <div className="card p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-accent-primary/10 border border-accent-primary/20 flex items-center justify-center">
              <Key size={18} className="text-accent-primary" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-text-primary">Daily Access Token Refresh (Only Step Needed Daily)</h3>
              <p className="text-xs text-text-muted">
                Permanent API Key, Secret &amp; Analytics Token remain untouched in .env — refresh only UPSTOX_ACCESS_TOKEN below.
              </p>
            </div>
          </div>
          {oauthData?.oauth_url && (
            <a
              href={oauthData.oauth_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-accent-primary text-white text-xs font-semibold hover:opacity-90 transition-opacity shrink-0"
            >
              Open Upstox Login →
            </a>
          )}
        </div>

        {/* Option A: Daily OAuth Code Exchange */}
        <div className="rounded-xl border border-terminal-border bg-terminal-bg/50 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
            <span className="font-semibold text-text-primary uppercase tracking-wider">Option A: OAuth Login Code Exchange</span>
            <div className="flex flex-wrap items-center gap-2">
              {activeRedirectUri === 'http://localhost:3002' ? (
                <>
                  <span className="px-2 py-0.5 rounded bg-fin-pos/15 text-fin-pos font-semibold">
                    Auto-Capture ON (http://localhost:3002)
                  </span>
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => handleSetRedirectUri('https://127.0.0.1')}
                    className="px-2 py-0.5 rounded border border-terminal-border text-[10px] text-text-muted hover:text-text-primary disabled:opacity-40"
                  >
                    Use https://127.0.0.1
                  </button>
                </>
              ) : (
                <>
                  <span className="text-text-muted">Redirect: {activeRedirectUri}</span>
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => handleSetRedirectUri('http://localhost:3002')}
                    className="px-2.5 py-0.5 rounded border border-accent-primary/40 bg-accent-primary/15 hover:bg-accent-primary/25 text-[10px] font-semibold text-accent-primary disabled:opacity-40"
                  >
                    Switch to http://localhost:3002 (Auto-Capture)
                  </button>
                </>
              )}
            </div>
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={oauthCode}
              onChange={(e) => setOauthCode(e.target.value)}
              placeholder={`Paste redirected URL (${activeRedirectUri}/?code=...) or code only`}
              className="flex-1 bg-terminal-bg border border-terminal-border rounded-lg px-3 py-2 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50"
            />
            <button
              type="button"
              onClick={handleExchangeCode}
              disabled={saving || !oauthCode.trim()}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-accent-primary text-white hover:bg-accent-primary/90 disabled:opacity-40"
            >
              Exchange Code
            </button>
          </div>
        </div>

        {/* Option B: Direct Daily JWT Paste */}
        <div className="space-y-3">
          <div>
            <label className="text-[11px] font-mono text-text-muted uppercase tracking-widest mb-2 block">
              Option B: Direct Daily Trading Access Token (UPSTOX_ACCESS_TOKEN)
            </label>
            <textarea
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Paste today's Upstox access JWT here... (eyJ...)"
              rows={3}
              className="w-full bg-terminal-bg border border-terminal-border rounded-lg px-4 py-3 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50 focus:ring-1 focus:ring-accent-primary/20 resize-none transition-colors"
            />
          </div>

          <button
            type="button"
            onClick={handleSaveDailyAccess}
            disabled={saving || !token.trim()}
            className={clsx(
              "w-full py-2.5 rounded-lg text-sm font-semibold transition-all duration-200 flex items-center justify-center gap-2",
              token.trim() && !saving
                ? "bg-accent-primary text-white hover:bg-accent-primary/90 shadow-lg shadow-accent-primary/20"
                : "bg-terminal-surface text-text-muted cursor-not-allowed"
            )}
          >
            {saving ? (
              <><span className="animate-spin">⟳</span> Saving Daily Token...</>
            ) : (
              <><Key size={15} /> Save Daily Access Token</>
            )}
          </button>

          {result && (
            <div className={clsx(
              "p-3 rounded-lg text-xs font-mono border",
              result.success
                ? "bg-fin-pos/10 border-fin-pos/30 text-fin-pos"
                : "bg-fin-neg/10 border-fin-neg/30 text-fin-neg"
            )}>
              {result.message || result.error}
            </div>
          )}
        </div>
      </div>

      {/* Live Capital Readiness Summary */}
      {readinessData && (
        <div className="rounded-xl border border-terminal-border bg-terminal-surface p-4 text-xs space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-text-primary">Automated Readiness Gate</span>
            <span className={clsx("font-mono text-[11px] font-bold", readinessData.live_capital_ready ? "text-fin-pos" : "text-fin-warn")}>
              {readinessData.live_capital_ready ? "LIVE READY" : `PAPER READY (${blockingReasons.length} blockers)`}
            </span>
          </div>
          <div className="flex flex-wrap gap-2 font-mono text-[10px]">
            <span className={clsx("px-2 py-0.5 rounded border", readinessData.paper_ready ? "border-fin-pos/40 text-fin-pos" : "border-fin-neg/40 text-fin-neg")}>
              Paper Engine: {readinessData.paper_ready ? "PASS" : "FAIL"}
            </span>
            <span className={clsx("px-2 py-0.5 rounded border", readinessData.swing_oos_ready ? "border-fin-pos/40 text-fin-pos" : "border-fin-neg/40 text-fin-neg")}>
              15d Swing CNC OOS: {readinessData.swing_oos_ready ? "PASS" : "FAIL"}
            </span>
            <span className={clsx("px-2 py-0.5 rounded border", readinessData.intraday_oos_ready ? "border-fin-pos/40 text-fin-pos" : "border-fin-neg/40 text-fin-neg")}>
              30m Intraday OOS: {readinessData.intraday_oos_ready ? "PASS" : "RESEARCH ONLY"}
            </span>
          </div>
          {blockingReasons.length > 0 && (
            <div className="text-[11px] font-mono text-text-muted pt-1">
              Remaining blockers: {blockingReasons.join(', ')}
            </div>
          )}
        </div>
      )}

      {/* Locked Permanent Vault: API Key, API Secret, 1-Year Analytics Token, Redirect URL */}
      <div className="card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-secondary flex items-center gap-2">
              {showPermanentEditor ? <Unlock size={13} className="text-fin-warn" /> : <Lock size={13} className="text-fin-pos" />}
              Permanent Upstox Credentials (No Daily Updates Needed)
            </h3>
            <p className="text-[11px] font-mono text-text-muted mt-0.5">
              Saved permanently in root .env · Analytics Token: {analyticsActive ? formatTokenExpiry(statusData?.analytics_expires_at) : 'Set once per year'}
            </p>
          </div>
          {permanentConfigured && (
            <button
              type="button"
              onClick={() => setUnlockPermanent((prev) => !prev)}
              className="px-3 py-1.5 rounded-lg border border-terminal-border bg-terminal-bg hover:border-accent-primary/40 text-[11px] font-mono text-text-primary flex items-center gap-1.5"
            >
              {unlockPermanent ? <><Lock size={12} /> Lock Vault</> : <><Unlock size={12} /> Unlock to Edit / Rotate</>}
            </button>
          )}
        </div>

        {showPermanentEditor && (
          <div className="space-y-4 pt-2 border-t border-terminal-border">
            <div>
              <label className="text-[11px] font-mono text-text-muted uppercase tracking-widest mb-2 block">
                Annual Read-Only Analytics Token (UPSTOX_ANALYTICS_TOKEN)
              </label>
              <textarea
                value={analyticsToken}
                onChange={(e) => setAnalyticsToken(e.target.value)}
                placeholder="Paste 1-year analytics JWT here only when rotating..."
                rows={2}
                className="w-full bg-terminal-bg border border-terminal-border rounded-lg px-4 py-3 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50 resize-none"
              />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div>
                <label className="text-[11px] font-mono text-text-muted uppercase tracking-widest mb-1.5 block">
                  Upstox API Key
                </label>
                <input
                  type="text"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={statusData?.api_key_set ? "Saved permanently in .env (enter to rotate)" : "Paste UPSTOX_API_KEY"}
                  className="w-full bg-terminal-bg border border-terminal-border rounded-lg px-3 py-2 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50"
                />
              </div>
              <div>
                <label className="text-[11px] font-mono text-text-muted uppercase tracking-widest mb-1.5 block">
                  Upstox API Secret
                </label>
                <input
                  type="password"
                  value={apiSecret}
                  onChange={(e) => setApiSecret(e.target.value)}
                  placeholder={statusData?.api_secret_set ? "Saved permanently in .env (enter to rotate)" : "Paste UPSTOX_API_SECRET"}
                  className="w-full bg-terminal-bg border border-terminal-border rounded-lg px-3 py-2 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50"
                />
              </div>
            </div>

            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                <label className="text-[11px] font-mono text-text-muted uppercase tracking-widest">
                  Redirect URL (Must Match Upstox My Apps)
                </label>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setRedirectUri('http://localhost:3002')}
                    className="px-2 py-0.5 rounded border border-accent-primary/30 bg-accent-primary/10 hover:bg-accent-primary/20 text-[10px] font-mono text-accent-primary transition-colors"
                  >
                    Use http://localhost:3002 (auto-capture)
                  </button>
                  <button
                    type="button"
                    onClick={() => setRedirectUri('https://127.0.0.1')}
                    className="px-2 py-0.5 rounded border border-terminal-border bg-terminal-bg hover:border-text-muted/40 text-[10px] font-mono text-text-secondary transition-colors"
                  >
                    Use https://127.0.0.1
                  </button>
                </div>
              </div>
              <input
                type="text"
                value={redirectUri}
                onChange={(e) => setRedirectUri(e.target.value)}
                placeholder={`Current: ${oauthData?.redirect_uri || 'https://127.0.0.1'}`}
                className="w-full bg-terminal-bg border border-terminal-border rounded-lg px-3 py-2 font-mono text-xs text-text-primary placeholder:text-text-muted/40 focus:outline-none focus:border-accent-primary/50"
              />
            </div>

            <button
              type="button"
              onClick={handleSavePermanent}
              disabled={saving || (!analyticsToken.trim() && !apiKey.trim() && !apiSecret.trim() && !redirectUri.trim())}
              className="w-full py-2.5 rounded-lg text-xs font-semibold bg-terminal-surface border border-terminal-border text-text-primary hover:border-accent-primary/50 disabled:opacity-40"
            >
              Save Permanent Credentials to .env
            </button>
          </div>
        )}
      </div>

      {/* How to get token instructions */}
      <div className="card p-5">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-4 flex items-center gap-2">
          <Info size={14} /> Daily Routine vs One-Time Permanent Setup
        </h3>
        <ol className="space-y-3 text-xs text-text-muted font-mono">
          {[
            ['Permanent Setup', 'UPSTOX_API_KEY, UPSTOX_API_SECRET, and your 1-year UPSTOX_ANALYTICS_TOKEN stay locked in root .env and persist across restarts.'],
            ['Daily Trading Auth', 'Only UPSTOX_ACCESS_TOKEN expires daily per Upstox security policy — click "Open Upstox Login →", sign in, and click "Exchange Code".'],
            ['Optional Auto-Capture', 'Set Redirect URL to http://localhost:3002 in both Upstox Developer Portal and Permanent Vault to exchange OAuth codes without copy-pasting.'],
          ].map(([step, desc], i) => (
            <li key={i} className="flex items-start gap-3">
              <span className="w-5 h-5 rounded bg-accent-primary/10 border border-accent-primary/20 text-accent-primary text-[10px] flex items-center justify-center shrink-0 font-bold">{i+1}</span>
              <div><span className="text-text-primary font-bold">{step}:</span> {desc}</div>
            </li>
          ))}
        </ol>
      </div>
    </div>
  )
}

export function NewsSection({
  compact = false,
  onViewAll,
}: {
  compact?: boolean
  onViewAll?: () => void
} = {}) {
  const { data } = useSWR(`${API_BASE}/api/v1/news?limit=${compact ? 6 : 12}`, fetcher, { refreshInterval: 30000 })
  const items = (data?.items || []).slice(0, compact ? 4 : 12)

  return (
    <section className="card p-0 overflow-hidden">
      <div className="px-5 py-3.5 flex items-center justify-between border-b border-blue-100/70 bg-white/50">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <Newspaper size={15} className="text-blue-600" />
          Market Brief
        </h3>
        {onViewAll ? (
          <button
            type="button"
            onClick={onViewAll}
            className="text-xs font-medium text-blue-600 hover:text-blue-700 transition-colors"
          >
            All news →
          </button>
        ) : (
          <span className="text-xs font-medium text-emerald-600">Updated</span>
        )}
      </div>
      <div className="divide-y divide-slate-100">
        {items.length === 0 ? (
          <div className="p-6 text-center text-slate-500 text-xs">
            No market headlines available yet.
          </div>
        ) : (
          items.map((n: any) => {
            const sentiment = n.sentiment_label === 'POSITIVE'
              ? { label: 'Positive', cls: 'bg-emerald-50 text-emerald-700 border-emerald-200' }
              : n.sentiment_label === 'NEGATIVE'
                ? { label: 'Negative', cls: 'bg-rose-50 text-rose-700 border-rose-200' }
                : { label: 'Filing', cls: 'bg-slate-100 text-slate-600 border-slate-200' }

            const dateStr = n.published_at
              ? new Date(n.published_at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })
              : ''

            return (
              <div key={n.id} className="px-5 py-3.5 hover:bg-slate-50/70 transition-colors flex gap-3 items-start">
                <div className="flex-1 min-w-0">
                  <p className="text-[13px] font-medium text-slate-800 leading-snug line-clamp-2">
                    {n.headline}
                  </p>
                  <div className="flex items-center gap-2 mt-2 flex-wrap text-xs text-slate-500">
                    <span className={clsx('px-2 py-0.5 rounded-full text-[11px] font-medium border', sentiment.cls)}>
                      {sentiment.label}
                    </span>
                    <span className="truncate">{String(n.publisher || 'Market Feed').replace(' RSS', '')}</span>
                    {dateStr && <span>· {dateStr}</span>}
                  </div>
                </div>
              </div>
            )
          })
        )}
      </div>
    </section>
  )
}

export function TradingBotView() {
  const { data, mutate } = useSWR(`${API_BASE}/api/v1/bot/status`, fetcher, { refreshInterval: 1000 })
  const isRunning = data?.is_running || false
  const logs = data?.logs || []
  const [starting, setStarting] = useState(false)
  const [runningCycle, setRunningCycle] = useState(false)
  const [cycleNote, setCycleNote] = useState<string | null>(null)
  const [autoStrategy, setAutoStrategy] = useState<'swing_cnc' | 'hybrid' | 'intraday'>(data?.auto_strategy || 'swing_cnc')
  const protectedCount = (data?.protected_swing_symbols || []).length
  const backendStrategy = data?.auto_strategy

  useEffect(() => {
    if (
      !isRunning &&
      (backendStrategy === 'swing_cnc' || backendStrategy === 'hybrid' || backendStrategy === 'intraday')
    ) {
      setAutoStrategy(backendStrategy)
    }
  }, [isRunning, backendStrategy])

  const toggleBot = async () => {
    setStarting(true)
    setCycleNote(null)
    const endpoint = isRunning ? 'stop' : 'start'
    try {
      const res = await fetch(`${API_BASE}/api/v1/bot/${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: endpoint === 'start' ? JSON.stringify({ market_mode: 'stocks', auto_strategy: autoStrategy }) : undefined,
      })
      if (!res.ok) {
        const errPayload = await res.json().catch(() => ({}))
        setCycleNote(`Bot ${endpoint} failed (${res.status}): ${errPayload?.detail || res.statusText}`)
      }
      await mutate()
    } catch (err) {
      setCycleNote(`Bot ${endpoint} request failed: ${err instanceof Error ? err.message : 'Network error'}`)
    } finally {
      setStarting(false)
    }
  }

  const runSingleCycle = async () => {
    setRunningCycle(true)
    setCycleNote(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/bot/run-cycle`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ auto_strategy: autoStrategy }),
      })
      const body = await res.json().catch(() => ({}))
      if (res.ok) {
        const entered = body?.swing_summary?.entered?.length ?? 0
        const exited = body?.swing_summary?.exited?.length ?? 0
        const note = `Cycle #${body.cycle} (${body.auto_strategy}): ${body.quotes_refreshed} live quotes synced · ${entered} entered, ${exited} exited`
        setCycleNote(note)
        await mutate()
        globalMutate(`${API_BASE}/api/v1/portfolio`)
        globalMutate(`${API_BASE}/api/v1/portfolio/positions`)
        globalMutate(`${API_BASE}/api/v1/orders`)
        globalMutate(`${API_BASE}/api/v1/bot/swing/ledger`)
      } else {
        setCycleNote(body?.detail || 'AI cycle request failed')
      }
    } catch {
      setCycleNote('Unable to reach backend AI cycle endpoint')
    }
    setRunningCycle(false)
  }

  return (
    <div className="card p-0 overflow-hidden animate-fade-in flex flex-col h-full">
      <div className="px-5 py-4 border-b border-slate-200 bg-slate-50/60 flex flex-wrap gap-3 justify-between items-center">
        <div>
          <h3 className="text-sm font-semibold tracking-tight text-slate-900 flex items-center gap-2">
            <Zap size={15} className={isRunning ? "text-emerald-600" : "text-blue-600"} />
            Autonomous AI Auto-Mode Engine
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            Cycles: {data?.cycle_count ?? 0} · Protected Swing Holdings: {protectedCount} · Tranches: {data?.active_swing_tranches ?? 0}/3 · {data?.market_open_ist ? 'NSE Intraday Open' : 'NSE Off-Hours (Swing CNC Ready)'}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={runSingleCycle}
            disabled={runningCycle}
            className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 transition-colors disabled:opacity-50"
          >
            {runningCycle ? 'Running AI...' : 'Run 1 AI Cycle Now'}
          </button>
          <button 
            onClick={toggleBot}
            disabled={starting}
            className={clsx(
              "px-4 py-2 rounded-lg text-xs font-semibold transition-colors flex items-center gap-2 border",
              starting ? "opacity-50 cursor-not-allowed" : "",
              isRunning 
                ? "bg-rose-50 text-rose-700 border-rose-200 hover:bg-rose-100" 
                : "bg-emerald-600 text-white border-emerald-600 hover:bg-emerald-700"
            )}
          >
            {starting ? "Processing..." : isRunning ? <><ShieldAlert size={14}/> Stop Auto Mode</> : <><Zap size={14}/> Start Auto Mode</>}
          </button>
        </div>
      </div>

      <div className="px-5 py-3 border-b border-slate-200 bg-white flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold text-blue-700 bg-blue-50 border border-blue-200 px-2.5 py-1 rounded-md">
            Agent 1 · Stock &amp; Trading AI
          </span>
          <button
            type="button"
            onClick={() => !isRunning && setAutoStrategy('swing_cnc')}
            disabled={isRunning}
            className={clsx(
              'px-3 py-1.5 text-xs font-medium border rounded-lg transition-colors',
              autoStrategy === 'swing_cnc'
                ? 'border-blue-300 text-blue-700 bg-blue-50 font-semibold'
                : 'border-slate-200 text-slate-600 bg-white hover:bg-slate-50',
              isRunning && 'opacity-60 cursor-not-allowed'
            )}
          >
            15d Swing CNC AI (Validated 8/8)
          </button>
          <details className="inline-block">
            <summary className="list-none cursor-pointer text-[11px] text-slate-500 hover:text-slate-700 px-2.5 py-1.5 rounded-lg border border-dashed border-slate-200">
              Research modes
            </summary>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {[
                { id: 'hybrid',    label: 'Hybrid (Swing + Intraday)' },
                { id: 'intraday',  label: 'Intraday Research (Paper Only)' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => !isRunning && setAutoStrategy(opt.id as any)}
                  disabled={isRunning}
                  className={clsx(
                    'px-3 py-1.5 text-xs font-medium border rounded-lg transition-colors',
                    autoStrategy === opt.id
                      ? 'border-amber-300 text-amber-700 bg-amber-50 font-semibold'
                      : 'border-slate-200 text-slate-600 bg-white hover:bg-slate-50',
                    isRunning && 'opacity-60 cursor-not-allowed'
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </details>
        </div>

        <span className="px-2.5 py-1 text-[11px] font-medium border border-emerald-200 text-emerald-700 bg-emerald-50 rounded-md">
          NSE · Upstox
        </span>
      </div>

      {cycleNote && (
        <div className="px-5 py-2.5 border-b border-emerald-200 bg-emerald-50/70 text-xs font-medium text-emerald-800">
          {cycleNote}
        </div>
      )}
      
      <div className="flex-1 bg-slate-50 border-t border-slate-200 p-5 overflow-y-auto font-mono text-[13px] flex flex-col-reverse">
        <div className="space-y-1">
          {!isRunning && logs.length === 0 && (
            <div className="text-text-muted italic opacity-50 flex flex-col items-center justify-center h-full py-10">
              <Zap size={32} className="mb-4 text-text-muted/30" />
              Engine is currently offline. Press Start to begin autonomous trading.
            </div>
          )}
          {logs.map((log: any, i: number) => (
            <div key={i} className="flex gap-4 group hover:bg-white px-2.5 py-1.5 rounded-lg transition-colors">
              <span className="text-slate-400 shrink-0 w-20">{log.time}</span>
              <span className={clsx(
                "shrink-0 w-16 font-bold",
                log.level === 'INFO' ? 'text-accent-primary' : 
                log.level === 'WARN' ? 'text-fin-warn' : 
                log.level === 'ERROR' ? 'text-fin-neg' : 'text-slate-500'
              )}>{log.level}</span>
              <span className="text-slate-800 whitespace-pre-wrap">{log.message}</span>
            </div>
          ))}
          {isRunning && (
            <div className="flex gap-4 px-2 py-1 items-center">
              <span className="w-2.5 h-2.5 rounded-full bg-fin-pos animate-pulse"></span>
              <span className="text-slate-400 animate-pulse">Waiting for next AI signal tick...</span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page
// ─────────────────────────────────────────────────────────────────────────────

export function LivePositions() {
  const { data, error, isLoading, mutate } = useSWR(`${API_BASE}/api/v1/portfolio/positions`, fetcher, { refreshInterval: 5000 })
  const [syncingMtm, setSyncingMtm] = useState(false)
  const positions = data?.positions || []

  const syncLiveQuotes = async () => {
    setSyncingMtm(true)
    try {
      const res = await fetch(`${API_BASE}/api/v1/bot/swing/mark-to-market`, { method: 'POST' })
      if (res.ok) {
        await mutate()
        globalMutate(`${API_BASE}/api/v1/portfolio`)
        globalMutate(`${API_BASE}/api/v1/bot/swing/ledger`)
      }
    } catch {
      // keep silent error handling
    }
    setSyncingMtm(false)
  }

  return (
    <div className="card p-0 overflow-hidden animate-fade-in">
      <div className="px-4 py-3 flex items-center justify-between border-b border-terminal-border bg-terminal-surface/30">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-text-secondary flex items-center gap-2">
          <Briefcase size={14} className="text-accent-primary" />
          Live Active Positions ({positions.length})
        </h3>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={syncLiveQuotes}
            disabled={syncingMtm}
            className="text-[10px] font-mono px-2.5 py-1 rounded border border-accent-primary/40 text-accent-primary bg-accent-primary/10 hover:bg-accent-primary/20 flex items-center gap-1"
          >
            <RefreshCw size={10} className={syncingMtm ? 'animate-spin' : ''} />
            {syncingMtm ? 'Syncing...' : 'Mark-to-Market Live'}
          </button>
          {isLoading ? (
            <span className="text-text-muted text-[10px] uppercase font-mono bg-terminal-surface px-2 py-0.5 rounded animate-pulse">Syncing...</span>
          ) : (
            <span className="text-fin-pos text-[10px] uppercase font-mono bg-fin-pos/10 px-2 py-0.5 rounded flex items-center gap-1">
              LIVE <Zap size={10}/>
            </span>
          )}
        </div>
      </div>
      <div className="overflow-x-auto min-h-[300px]">
        {error ? (
          <div className="flex items-center justify-center h-[200px] text-fin-neg text-xs font-mono">
            Failed to fetch from broker: {error.message || 'Unknown error'}
          </div>
        ) : positions.length === 0 && !isLoading ? (
          <div className="flex flex-col items-center justify-center h-[200px] text-text-muted text-xs font-mono">
            <Briefcase size={24} className="mb-2 opacity-50" />
            No open positions
          </div>
        ) : (
          <table className="w-full text-left whitespace-nowrap">
            <thead>
              <tr>
                {['Symbol', 'Side', 'Qty', 'Avg Price', 'LTP', 'Current P&L', 'P&L %'].map(h => (
                  <th key={h} className="table-header px-4 py-2">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono text-[13px]">
              {positions.map((pos: any, i: number) => {
                const isPos = pos.pnl >= 0
                return (
                  <tr key={i} className="table-row">
                    <td className="px-4 py-3 font-medium">{pos.symbol}</td>
                    <td className={clsx("px-4 py-3 font-semibold", pos.side === 'LONG' ? "text-fin-pos" : pos.side === 'SHORT' ? "text-fin-neg" : "")}>{pos.side}</td>
                    <td className="px-4 py-3">{pos.quantity}</td>
                    <td className="px-4 py-3">₹{pos.avg_price?.toFixed(2)}</td>
                    <td className={clsx("px-4 py-3", pos.current_price >= pos.avg_price ? "text-fin-pos" : "text-fin-neg")}>
                      ₹{pos.current_price?.toFixed(2)}
                    </td>
                    <td className={clsx("px-4 py-3", isPos ? "text-fin-pos" : "text-fin-neg")}>
                      {isPos ? "+" : "-"}₹{Math.abs(pos.pnl).toFixed(2)}
                    </td>
                    <td className={clsx("px-4 py-3", isPos ? "text-fin-pos" : "text-fin-neg")}>
                      {isPos ? "+" : ""}{pos.pnl_pct?.toFixed(2)}%
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

export function PlaceholderView({ title, desc }: { title: string, desc?: string }) {
  return (
    <div className="card p-8 flex flex-col items-center justify-center h-[500px] text-text-muted gap-3">
      <Activity size={36} className="opacity-40 text-blue-500" />
      <p className="text-sm font-semibold tracking-wide text-text-primary uppercase">{title}</p>
      {desc && <p className="text-xs">{desc}</p>}
      <div className="mt-4 px-3 py-1 border border-terminal-border rounded text-[10px] font-mono">Module in Development</div>
    </div>
  )
}

export function AITerminalView() {
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/bot/journal`, fetcher, { refreshInterval: 5000 })
  const journal = data?.journal || []

  return (
    <div className="card p-0 overflow-hidden animate-fade-in flex flex-col h-full shadow-card border-terminal-border">
      <div className="px-5 py-4 border-b border-terminal-border bg-terminal-surface/30 flex justify-between items-center">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <BookOpen size={16} className="text-accent-primary" />
            AI Debate Journal
          </h3>
          <p className="text-xs text-text-muted mt-1">Live auditing of the ML + Fundamental analysis pipeline</p>
        </div>
        {isValidating && <span className="text-[10px] text-accent-primary animate-pulse border border-accent-primary/30 px-2 py-1 rounded bg-accent-primary/10">● POLLING</span>}
      </div>
      <div className="p-5 flex-1 overflow-y-auto">
        {journal.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full py-16 text-text-muted">
            <BookOpen size={36} className="mb-4 opacity-30" />
            <p className="text-sm">No AI analysis events yet.</p>
            <p className="text-xs mt-1">Start the bot and wait for technical candidates.</p>
          </div>
        ) : (
          <div className="space-y-6">
            {journal.map((entry: any, i: number) => {
              const analysis = entry.analysis || {}
              return (
                <div key={i} className="border border-terminal-border bg-terminal-bg rounded-lg p-5">
                  
                  {/* Header Row */}
                  <div className="flex justify-between items-start mb-4 border-b border-terminal-border pb-3">
                    <div>
                      <div className="flex items-center gap-3">
                        <span className="font-bold text-xl tracking-tight text-text-primary">{entry.symbol}</span>
                        <span className="text-[10px] px-2 py-1 rounded font-mono font-bold tracking-widest border border-terminal-border text-text-muted">
                          {entry.market_mode === 'crypto' ? 'CRYPTO' : 'STOCKS'}
                        </span>
                        <span className={clsx("text-[10px] px-2 py-1 rounded font-mono font-bold tracking-widest", 
                          entry.final_decision === 'TRADE' ? "bg-fin-pos/20 text-fin-pos" : entry.final_decision === 'NO_TRADE' ? "bg-fin-neg/20 text-fin-neg" : "bg-fin-neut/20 text-text-muted")}>
                          {entry.final_decision}
                        </span>
                      </div>
                      <div className="text-xs text-text-muted font-mono mt-1">{new Date(entry.timestamp).toLocaleString()}</div>
                    </div>
                    
                    {/* Pipeline Stats */}
                    <div className="flex gap-4 text-right bg-terminal-surface/30 px-3 py-2 rounded border border-terminal-border">
                      <div>
                        <div className="text-[9px] text-text-muted uppercase tracking-widest">Tech Score</div>
                        <div className="font-mono text-sm text-text-primary">{entry.technical_score.toFixed(1)}</div>
                      </div>
                      <div className="border-l border-terminal-border pl-4">
                        <div className="text-[9px] text-text-muted uppercase tracking-widest">ML Prob</div>
                        <div className={clsx("font-mono text-sm", entry.ml_probability >= 0.6 ? 'text-fin-pos' : 'text-fin-neg')}>
                          {(entry.ml_probability * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Body Content */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    {/* Left: Catalyst & Reasoning */}
                    <div className="space-y-4">
                      <div>
                        <div className="text-[10px] font-semibold text-text-secondary uppercase tracking-widest mb-1.5 flex items-center gap-1.5">
                          <Newspaper size={12} className="text-accent-secondary" /> Catalyst
                        </div>
                        <div className="text-sm font-medium text-text-primary bg-terminal-surface/30 p-2.5 rounded border border-terminal-border">
                          {entry.event_headline}
                        </div>
                        <div className="text-[10px] text-text-muted mt-1.5 font-mono ml-1">Source: {entry.event_source}</div>
                      </div>
                      
                      <div>
                        <div className="text-[10px] font-semibold text-text-secondary uppercase tracking-widest mb-1.5 flex items-center gap-1.5">
                          <BrainCircuit size={12} className="text-accent-primary" /> AI Arbiter Thesis
                        </div>
                        <p className="text-sm text-text-primary leading-relaxed bg-terminal-surface/30 p-2.5 rounded border border-terminal-border">
                          {analysis.what_changed}
                        </p>
                      </div>
                    </div>
                    
                    {/* Right: Expectation & Debate Matrix */}
                    <div className="space-y-4">
                      <div className="grid grid-cols-2 gap-3">
                        <div className="bg-terminal-surface/50 border border-terminal-border rounded p-2.5">
                          <div className="text-[9px] uppercase tracking-widest text-text-muted mb-1">Expectation Gap</div>
                          <div className="font-mono text-xs font-semibold text-text-primary">{analysis.expectation_gap}</div>
                        </div>
                        <div className="bg-terminal-surface/50 border border-terminal-border rounded p-2.5">
                          <div className="text-[9px] uppercase tracking-widest text-text-muted mb-1">Priced In?</div>
                          <div className="font-mono text-xs font-semibold text-text-primary">{analysis.priced_in}</div>
                        </div>
                      </div>

                      <div className="space-y-2">
                         <div className="text-[10px] font-semibold text-text-secondary uppercase tracking-widest flex items-center gap-1.5 mb-1">
                           <ShieldAlert size={12} className="text-fin-warn" /> AI Risk Debate
                         </div>
                         <div className="bg-fin-pos/10 border border-fin-pos/20 rounded p-2.5 text-xs text-text-primary">
                           <span className="font-bold text-fin-pos block mb-0.5">BULL CASE:</span>
                           {analysis.bull_case}
                         </div>
                         <div className="bg-fin-neg/10 border border-fin-neg/20 rounded p-2.5 text-xs text-text-primary">
                           <span className="font-bold text-fin-neg block mb-0.5">BEAR CASE:</span>
                           {analysis.bear_case}
                         </div>
                      </div>
                    </div>
                  </div>

                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

export function OpportunitiesView() {
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/bot/journal`, fetcher, { refreshInterval: 5000 })
  const journal = data?.journal || []

  return (
    <div className="card p-0 overflow-hidden animate-fade-in flex flex-col h-full shadow-card">
      <div className="px-5 py-4 border-b border-slate-200 flex justify-between items-center bg-slate-50/60">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <Zap size={16} className="text-blue-600" />
            Live Opportunities
          </h3>
          <p className="text-xs text-text-muted mt-1">Real-time multi-model evaluation table</p>
        </div>
        {isValidating && <span className="text-[10px] text-blue-700 animate-pulse border border-blue-200 px-2 py-1 rounded bg-blue-50 font-semibold">● POLLING</span>}
      </div>
      <div className="flex-1 overflow-x-auto">
        <table className="w-full text-left whitespace-nowrap">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50/70">
              {['Symbol', 'Technical', 'ML', 'Event', 'Expectation', 'Risk', 'Decision'].map(h => (
                <th key={h} className="text-[10px] font-semibold text-text-secondary uppercase tracking-widest px-5 py-3">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono text-xs">
            {journal.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-5 py-16 text-center text-text-muted font-sans">
                  No scanned opportunities yet. Start the Trading Engine.
                </td>
              </tr>
            ) : journal.map((entry: any, i: number) => {
              const analysis = entry.analysis || {}
              return (
                <tr key={i} className="border-b border-slate-100 hover:bg-slate-50/80 transition-colors">
                  <td className="px-5 py-3 font-semibold text-text-primary">{entry.symbol}</td>
                  <td className="px-5 py-3">{entry.technical_score.toFixed(0)}</td>
                  <td className={clsx("px-5 py-3", entry.ml_probability >= 0.6 ? 'text-fin-pos' : 'text-text-muted')}>
                    {(entry.ml_probability * 100).toFixed(0)}
                  </td>
                  <td className="px-5 py-3 text-text-secondary text-[11px] truncate max-w-[200px]" title={entry.event_headline}>
                    {entry.event_headline === "NO_CATALYST" ? "None" : entry.event_headline}
                  </td>
                  <td className="px-5 py-3 text-text-secondary capitalize text-[11px]">{analysis.expectation_gap?.toLowerCase() || 'Unknown'}</td>
                  <td className="px-5 py-3">
                    <span className={clsx("px-2 py-1 rounded text-[10px]", 
                      analysis.edge_exceeds_costs ? "bg-fin-pos/10 text-fin-pos border border-fin-pos/20" : "bg-fin-warn/10 text-fin-warn border border-fin-warn/20"
                    )}>
                      {analysis.edge_exceeds_costs ? 'Low' : 'High'}
                    </span>
                  </td>
                  <td className="px-5 py-3">
                    <span className={clsx("font-bold tracking-wider", 
                      entry.final_decision === 'TRADE' ? "text-fin-pos" : entry.final_decision === 'NO_TRADE' ? "text-fin-neg" : "text-text-muted")}>
                      {entry.final_decision}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function PaperValidationView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const { data: swing, mutate: mutateSwing } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 15000 })
  const { data: ledgerData, mutate: mutateLedger } = useSWR(`${API_BASE}/api/v1/bot/swing/ledger`, fetcher, { refreshInterval: 15000 })
  const { data: portfolio, mutate: mutatePortfolio } = useSWR(`${API_BASE}/api/v1/portfolio`, fetcher, { refreshInterval: 5000 })
  const [scanMsg, setScanMsg] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  const swingSummary = readiness?.swing_15d_model?.summary
  const holdout = readiness?.swing_15d_model?.blind_holdout
  const recs: any[] = swing?.recommendations || []
  const paperEq = Number(portfolio?.total_equity ?? 50000)
  const paperPnl = Number(portfolio?.total_pnl ?? 0)
  const ledgerAgg = ledgerData?.aggregate

  const runSwingPaperScan = async (execute: boolean) => {
    setRunning(true)
    setScanMsg(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/bot/swing/paper-scan?execute=${execute}&record=${execute}`, { method: 'POST' })
      const body = await res.json()
      const cnt = body.orders?.length ?? body.recommendations?.length ?? 0
      setScanMsg(execute ? `Executed ${cnt} paper CNC order(s) & logged ledger tranche (as of ${body.as_of?.slice(0, 10) || 'latest'})` : `Scanned ${cnt} swing candidates`)
      mutateSwing()
      mutatePortfolio()
      mutateLedger()
    } catch {
      setScanMsg('Failed to reach backend paper scanner')
    }
    setRunning(false)
  }

  return (
    <div className="card p-0 overflow-y-auto animate-fade-in flex flex-col h-full">
      <div className="px-5 py-4 border-b border-terminal-border flex justify-between items-center sticky top-0 bg-terminal-surface/90 backdrop-blur z-10">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <ShieldAlert size={16} className="text-fin-warn" />
            PAPER VALIDATION &amp; 15D SWING CNC
          </h3>
          <p className="text-xs text-text-muted mt-1">
            Live Paper Account + Ranked 15-Day Delivery Candidates
            {swing?.stale_days > 0 ? ` · cached data (${swing.stale_days}d old — refresh Upstox tokens)` : ''}
          </p>
        </div>
        <div className="flex gap-2 items-center">
          <button
            onClick={() => runSwingPaperScan(true)}
            disabled={running}
            className="text-[11px] bg-accent-primary/20 hover:bg-accent-primary/30 text-accent-primary px-3 py-1.5 rounded font-mono border border-accent-primary/40"
          >
            {running ? 'Running...' : 'Allocate Paper Swing Tranche'}
          </button>
          <div className="text-[10px] text-text-secondary bg-slate-100 px-2.5 py-1 rounded-md font-mono border border-slate-200">
            {readiness?.live_trading_enabled ? 'LIVE ENABLED' : 'LIVE DISABLED'}
          </div>
        </div>
      </div>

      <div className="p-6 space-y-6">
        {scanMsg && (
          <div className="p-3 rounded border border-accent-primary/30 bg-accent-primary/10 text-xs font-mono text-text-primary">
            {scanMsg}
          </div>
        )}

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="glow-card glow-card-blue rounded-xl p-4">
            <p className="text-[10px] text-text-secondary uppercase tracking-widest">Paper Equity</p>
            <p className="text-xl font-mono font-bold mt-1 text-text-primary">₹{paperEq.toLocaleString('en-IN', { maximumFractionDigits: 0 })}</p>
          </div>
          <div className={clsx('glow-card rounded-xl p-4', paperPnl >= 0 ? 'glow-card-emerald' : 'glow-card-rose')}>
            <p className="text-[10px] text-text-secondary uppercase tracking-widest">Paper P&amp;L</p>
            <p className={clsx("text-xl font-mono font-bold mt-1", pnlColor(paperPnl))}>
              {paperPnl >= 0 ? '+' : '-'}₹{Math.abs(paperPnl).toFixed(2)}
            </p>
          </div>
          <div className="glow-card glow-card-emerald rounded-xl p-4">
            <p className="text-[10px] text-text-secondary uppercase tracking-widest">Swing 15d OOS PF</p>
            <p className="text-xl font-mono font-bold mt-1 text-fin-pos">{swingSummary?.combined_profit_factor ?? '—'}</p>
          </div>
          <div className="glow-card glow-card-amber rounded-xl p-4">
            <p className="text-[10px] text-text-secondary uppercase tracking-widest">Blind Holdout (250d)</p>
            <p className={clsx("text-xl font-mono font-bold mt-1", (holdout?.mean_net_profit ?? 0) >= 0 ? 'text-fin-pos' : 'text-fin-neg')}>
              {holdout ? formatSignedInr(holdout.mean_net_profit, 2, 2) : '—'}
            </p>
          </div>
        </div>

        <section>
          <h4 className="text-xs font-semibold text-text-secondary uppercase tracking-widest mb-3">
            Top-5 Weekly 15-Day CNC Swing Candidates ({swing?.as_of ? swing.as_of.slice(0, 10) : 'Awaiting Data'})
          </h4>
          <div className="overflow-x-auto border border-slate-200 rounded-xl bg-white">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 text-text-muted bg-slate-50">
                  <th className="py-2 px-3">Symbol</th>
                  <th className="py-2 px-3">Sector</th>
                  <th className="py-2 px-3 text-right">Last Close</th>
                  <th className="py-2 px-3 text-right">Est 15d Net%</th>
                  <th className="py-2 px-3 text-right">Tranche Qty</th>
                </tr>
              </thead>
              <tbody>
                {recs.length > 0 ? recs.map((r) => (
                  <tr key={r.symbol} className="border-b border-slate-100 hover:bg-slate-50/60">
                    <td className="py-2 px-3 font-semibold text-text-primary">{r.symbol}</td>
                    <td className="py-2 px-3 text-text-muted">{r.sector}</td>
                    <td className="py-2 px-3 text-right">₹{r.last_close}</td>
                    <td className="py-2 px-3 text-right text-fin-pos">+{r.predicted_15d_net_pct}%</td>
                    <td className="py-2 px-3 text-right">{r.suggested_qty}</td>
                  </tr>
                )) : (
                  <tr><td colSpan={5} className="py-4 text-center text-text-muted">No swing picks passed hurdle</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {ledgerAgg && (
          <section className="border border-slate-200 rounded-xl p-4 bg-slate-50/70">
            <h4 className="text-xs font-semibold text-text-secondary uppercase tracking-widest mb-2">
              Prospective 15-Day CNC Paper Ledger
            </h4>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
              <div><span className="text-text-muted">Open Tranches:</span> {ledgerAgg.open_tranches}</div>
              <div><span className="text-text-muted">Resolved:</span> {ledgerAgg.resolved_tranches}</div>
              <div><span className="text-text-muted">Win Rate:</span> {ledgerAgg.win_rate_pct}%</div>
              <div><span className="text-text-muted">Realized Net:</span> ₹{ledgerAgg.net_pnl_inr}</div>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}

export function RobustnessView() {
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 10000 })
  const swing = readiness?.swing_15d_model
  const intra = readiness?.walk_forward_oos
  const devFolds: any[] = []
  const intraFolds: any[] = intra?.folds || []
  const swingSummary = swing?.summary
  const holdout = swing?.blind_holdout
  const checks: Record<string, boolean> = readiness?.checks || {}

  return (
    <div className="card p-0 overflow-y-auto animate-fade-in flex flex-col h-full">
      <div className="px-5 py-4 border-b border-terminal-border flex justify-between items-center sticky top-0 bg-terminal-surface/90 backdrop-blur z-10">
        <div>
          <h3 className="text-sm font-semibold tracking-wide text-text-primary flex items-center gap-2">
            <Activity size={16} className="text-accent-primary" />
            Verified Walk-Forward Audit (Real OOS Results)
          </h3>
          <p className="text-xs text-text-muted mt-1">Zero Synthetic Data · Sourced live from /api/v1/bot/readiness</p>
        </div>
        <div className={clsx(
          "text-[10px] px-2 py-1 rounded font-mono border",
          readiness?.live_capital_ready ? "bg-fin-pos/10 border-fin-pos/30 text-fin-pos" : "bg-fin-warn/10 border-fin-warn/30 text-fin-warn"
        )}>
          {readiness?.live_capital_ready ? "LIVE CAPITAL READY" : "LIVE CAPITAL BLOCKED"}
        </div>
      </div>

      <div className="p-6 space-y-8">
        <section>
          <h4 className="text-xs font-semibold text-text-secondary uppercase tracking-widest mb-3">
            1. Track A: 15-Day Long-Only CNC Delivery Swing (Purged 8-Year Dev + 250d Blind Holdout, 0.32% RT Cost)
          </h4>
          {swingSummary ? (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
              <div className="glow-card glow-card-emerald rounded-xl p-3.5">
                <p className="text-[10px] text-text-muted uppercase">Combined OOS PnL</p>
                <p className="text-sm font-bold text-fin-pos mt-1">+₹{swingSummary.combined_net_profit?.toLocaleString('en-IN')}</p>
              </div>
              <div className="glow-card glow-card-blue rounded-xl p-3.5">
                <p className="text-[10px] text-text-muted uppercase">vs Equal-Wt NIFTY50</p>
                <p className={clsx("text-sm font-bold mt-1", pnlColor(swingSummary?.combined_outperformance_vs_benchmark ?? 0))}>
                  {formatSignedInr(swingSummary?.combined_outperformance_vs_benchmark)}
                </p>
              </div>
              <div className="glow-card glow-card-amber rounded-xl p-3.5">
                <p className="text-[10px] text-text-muted uppercase">Holdout Excess Alpha CI</p>
                <p className="text-sm font-bold text-fin-pos mt-1">
                  {holdout?.excess_alpha_95pct_ci_pct ? `[${holdout.excess_alpha_95pct_ci_pct.join(', ')}]%` : '—'}
                </p>
              </div>
              <div className="glow-card glow-card-emerald rounded-xl p-3.5">
                <p className="text-[10px] text-text-muted uppercase">Holdout Min Offset PnL</p>
                <p className="text-sm font-bold text-fin-pos mt-1">
                  {holdout ? `+₹${holdout.min_offset_net_profit?.toFixed(2)}` : '—'}
                </p>
              </div>
            </div>
          ) : (
            <p className="text-xs text-text-muted font-mono">Swing report not generated yet.</p>
          )}
        </section>

        <section>
          <h4 className="text-xs font-semibold text-text-secondary uppercase tracking-widest mb-3">
            2. Track B: 30m Intraday Auto-Bot (Gap-Aware 3-Fold Walk-Forward OOS)
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 text-text-muted bg-slate-50/70">
                  <th className="py-2">Fold</th>
                  <th className="py-2 text-right">Phase-1 PnL</th>
                  <th className="py-2 text-right">Trades</th>
                  <th className="py-2 text-right">Win Rate</th>
                  <th className="py-2 text-right">Phase-2A PnL</th>
                  <th className="py-2 text-right">PF</th>
                </tr>
              </thead>
              <tbody>
                {intraFolds.map((f) => (
                  <tr key={f.fold} className="border-b border-slate-100 hover:bg-slate-50/60">
                    <td className="py-2 text-text-primary">{f.fold}</td>
                    <td className="py-2 text-right text-fin-neg">₹{f.phase1_net_profit}</td>
                    <td className="py-2 text-right">{f.phase2a_trades}</td>
                    <td className="py-2 text-right">{f.phase2a_win_rate_pct}%</td>
                    <td className={clsx("py-2 text-right", f.phase2a_net_profit >= 0 ? "text-fin-pos" : "text-fin-neg")}>
                      ₹{f.phase2a_net_profit}
                    </td>
                    <td className="py-2 text-right">{f.phase2a_profit_factor}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {devFolds.length === 0 && intra && (
            <p className="text-[11px] font-mono text-text-muted mt-2">
              Combined Intraday OOS: ₹{intra.combined_net_profit} · PF {intra.combined_profit_factor} · Capital preserved vs Phase-1: +₹{intra.capital_preserved_vs_phase1}
            </p>
          )}
        </section>

        <section>
          <h4 className="text-xs font-semibold text-text-secondary uppercase tracking-widest mb-3">3. Gate Checklist</h4>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs font-mono">
            {Object.entries(checks).map(([k, ok]) => (
              <div key={k} className="flex justify-between border border-slate-200 rounded-lg px-3 py-2 bg-slate-50/80">
                <span className="text-text-secondary">{k}</span>
                <span className={ok ? 'text-fin-pos font-semibold' : 'text-fin-neg font-semibold'}>{ok ? 'PASS' : 'BLOCKED'}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  )
}

function renderCodeSpans(text: string, isDark = false) {
  const parts: React.ReactNode[] = []
  const codeRegex = /(`[^`]+`)/g
  let last = 0
  let match: RegExpExecArray | null
  let key = 0
  while ((match = codeRegex.exec(text)) !== null) {
    if (match.index > last) {
      parts.push(text.slice(last, match.index))
    }
    const tok = match[0]
    parts.push(
      <code
        key={`c-${key++}`}
        className={clsx(
          'px-1 py-0.5 rounded font-mono text-[11px]',
          isDark ? 'bg-white/15 text-white' : 'bg-slate-100 text-slate-800 border border-slate-200/80'
        )}
      >
        {tok.slice(1, -1)}
      </code>
    )
    last = codeRegex.lastIndex
  }
  if (last < text.length) {
    parts.push(text.slice(last))
  }
  return parts
}

function renderInlineMarkdown(text: string, isDark = false) {
  const parts: React.ReactNode[] = []
  const tokenRegex = /(\*\*[^*]+\*\*|\*[^\s*](?:[^*]*[^\s*])?\*|`[^`]+`)/g
  let lastIndex = 0
  let match: RegExpExecArray | null
  let key = 0
  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index))
    }
    const token = match[0]
    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={`b-${key++}`} className="font-semibold">
          {renderCodeSpans(token.slice(2, -2), isDark)}
        </strong>
      )
    } else if (token.startsWith('*') && token.endsWith('*')) {
      parts.push(
        <em key={`i-${key++}`} className="italic">
          {renderCodeSpans(token.slice(1, -1), isDark)}
        </em>
      )
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code
          key={`c-${key++}`}
          className={clsx(
            'px-1 py-0.5 rounded font-mono text-[11px]',
            isDark ? 'bg-white/15 text-white' : 'bg-slate-100 text-slate-800 border border-slate-200/80'
          )}
        >
          {token.slice(1, -1)}
        </code>
      )
    }
    lastIndex = tokenRegex.lastIndex
  }
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex))
  }
  return parts
}

function FormattedChatText({ text, isDark = false }: { text: string; isDark?: boolean }) {
  const lines = String(text || '').split('\n')
  return (
    <div className="text-xs leading-relaxed space-y-1">
      {lines.map((line, idx) => {
        const trimmed = line.trim()
        if (!trimmed) return <div key={idx} className="h-1" />
        if (/^([-*_])\1{2,}$/.test(trimmed)) {
          return <div key={idx} className={clsx('border-t my-1.5', isDark ? 'border-white/20' : 'border-slate-200')} />
        }
        const headingMatch = trimmed.match(/^(#{1,3})\s+(.*)$/)
        if (headingMatch) {
          const level = headingMatch[1].length
          return (
            <div
              key={idx}
              className={clsx(
                'font-semibold tracking-tight pt-1',
                level === 1 ? 'text-sm' : level === 2 ? 'text-[13px]' : 'text-xs',
                isDark ? 'text-white' : 'text-slate-900'
              )}
            >
              {renderInlineMarkdown(headingMatch[2], isDark)}
            </div>
          )
        }
        const bulletMatch = trimmed.match(/^([•\-*]|\d+\.)\s+(.*)$/)
        if (bulletMatch) {
          return (
            <div key={idx} className="flex items-start gap-1.5 pl-1">
              <span className={clsx('shrink-0 font-mono', isDark ? 'text-blue-100' : 'text-slate-400')}>
                {bulletMatch[1] === '-' || bulletMatch[1] === '*' ? '•' : bulletMatch[1]}
              </span>
              <span>{renderInlineMarkdown(bulletMatch[2], isDark)}</span>
            </div>
          )
        }
        return <p key={idx}>{renderInlineMarkdown(line, isDark)}</p>
      })}
    </div>
  )
}

export function AskAiOraclePanel({ onQuickTrade }: { onQuickTrade?: (symbol: string) => void }) {
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [answer, setAnswer] = useState<any | null>(null)

  const handleAsk = async (preset?: string) => {
    const q = (preset ?? question).trim()
    if (!q) return
    if (preset) setQuestion(preset)
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/api/v1/signals/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err?.detail || `HTTP ${res.status}`)
      }
      setAnswer(await res.json())
    } catch (e: any) {
      setError(e?.message || 'Failed to query AI Oracle')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="card p-5 border border-blue-200/70 bg-gradient-to-br from-white via-blue-50/30 to-indigo-50/20">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <BrainCircuit size={16} className="text-blue-600" />
            Quick Ask · Stock &amp; Trading AI Agent
          </h3>
          <p className="text-xs text-slate-500">
            Instant lookup from Agent 1 across 66 NSE equities (Entry, Stop-Loss, Target, Qty &amp; 4-Pillar Verdict)
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {['Best stocks to buy now?', 'Should I buy RELIANCE?', 'TCS exact target & SL', 'HAL swing analysis'].map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => handleAsk(p)}
              className="text-[11px] font-medium px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-slate-600 hover:border-blue-300 hover:text-blue-700 transition-colors"
            >
              {p}
            </button>
          ))}
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault()
          handleAsk()
        }}
        className="flex flex-col sm:flex-row gap-2"
      >
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask e.g. Should I buy INFY? / Exact entry & stop loss for HDFCBANK / Top pick today"
          className="flex-1 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/30 focus:border-blue-400"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors shadow-sm"
        >
          {loading ? <RefreshCw size={13} className="animate-spin" /> : <Zap size={13} />}
          {loading ? 'Analyzing...' : 'Ask AI'}
        </button>
      </form>

      {error && <p className="mt-2 text-xs text-rose-600 font-medium">{error}</p>}

      {answer && (
        <div className="mt-4 rounded-xl border border-slate-200/80 bg-white/90 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold text-slate-900">{answer.symbol}</span>
              <span className="text-[11px] px-2 py-0.5 rounded bg-slate-100 text-slate-600 font-mono">{answer.exchange}</span>
              <span
                className={clsx(
                  'text-[11px] font-bold px-2.5 py-0.5 rounded-full',
                  answer.verdict === 'BUY'
                    ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                    : answer.verdict === 'SELL'
                      ? 'bg-rose-50 text-rose-700 border border-rose-200'
                      : 'bg-slate-100 text-slate-700 border border-slate-200'
                )}
              >
                {answer.verdict}
              </span>
              <span className="text-xs text-slate-500">{answer.strategy}</span>
            </div>
            {onQuickTrade && (
              <button
                type="button"
                onClick={() => onQuickTrade(answer.symbol)}
                className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-slate-900 text-white hover:bg-slate-800 transition-colors"
              >
                Quick Paper Order →
              </button>
            )}
          </div>

          <FormattedChatText text={answer.exact_answer} />

          <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 pt-1 text-xs">
            <div className="rounded-lg bg-slate-50 px-2.5 py-1.5 border border-slate-100">
              <div className="text-[10px] text-slate-500">Entry</div>
              <div className="font-mono font-semibold text-slate-900">₹{answer.levels?.entry_price_inr ?? '--'}</div>
            </div>
            <div className="rounded-lg bg-rose-50/60 px-2.5 py-1.5 border border-rose-100">
              <div className="text-[10px] text-rose-600">Stop-Loss</div>
              <div className="font-mono font-semibold text-rose-700">₹{answer.levels?.stop_loss_inr ?? '--'}</div>
            </div>
            <div className="rounded-lg bg-emerald-50/60 px-2.5 py-1.5 border border-emerald-100">
              <div className="text-[10px] text-emerald-600">Target</div>
              <div className="font-mono font-semibold text-emerald-700">₹{answer.levels?.target_price_inr ?? '--'}</div>
            </div>
            <div className="rounded-lg bg-slate-50 px-2.5 py-1.5 border border-slate-100">
              <div className="text-[10px] text-slate-500">Suggested Qty</div>
              <div className="font-mono font-semibold text-slate-900">{answer.levels?.suggested_qty ?? 0}</div>
            </div>
            <div className="rounded-lg bg-slate-50 px-2.5 py-1.5 border border-slate-100">
              <div className="text-[10px] text-slate-500">15D Est Net</div>
              <div className="font-mono font-semibold text-slate-900">
                {answer.models?.swing_15d?.predicted_15d_net_pct != null ? `${answer.models.swing_15d.predicted_15d_net_pct > 0 ? '+' : ''}${answer.models.swing_15d.predicted_15d_net_pct}%` : '--'}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 px-2.5 py-1.5 border border-slate-100">
              <div className="text-[10px] text-slate-500">ML Tribunal</div>
              <div className="font-mono font-semibold text-slate-900">
                {answer.models?.intraday_ml?.raw_probability != null ? `${(answer.models.intraday_ml.raw_probability * 100).toFixed(1)}%` : '--'}
              </div>
            </div>
          </div>

          {answer.ensemble?.pillar_votes && (
            <div className="flex flex-wrap gap-1.5 text-[11px] font-mono pt-1">
              {Object.entries(answer.ensemble.pillar_votes).map(([pillar, vote]) => (
                <span key={pillar} className="px-2 py-0.5 rounded bg-slate-100 text-slate-700">
                  {pillar}: {String(vote)}
                </span>
              ))}
              <span className="px-2 py-0.5 rounded bg-blue-50 text-blue-700">
                RSI {answer.technicals?.rsi} · MACD {answer.technicals?.macd_hist} · BB% {answer.technicals?.bb_pct_b}
              </span>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

export function AIQuantChatView({ onQuickTrade }: { onQuickTrade?: (symbol: string) => void }) {
  const [sessionId] = useState(() => `sess_${Date.now()}`)
  const [messages, setMessages] = useState<any[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { data: deepQuant } = useSWR(`${API_BASE}/api/v1/signals/deep-quant`, fetcher, { refreshInterval: 30000 })

  const sendMessage = async (preset?: string) => {
    const text = (preset ?? input).trim()
    if (!text || loading) return
    if (!preset) setInput('')
    setError(null)
    const userMsg = { role: 'user', text, timestamp: new Date().toISOString() }
    setMessages((prev) => [...prev, userMsg])
    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/api/v1/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err?.detail || `HTTP ${res.status}`)
      }
      const data = await res.json()
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: data.reply,
          nlp: data.nlp,
          tools_run: data.tools_run || [],
          tool_calls_trace: data.tool_calls_trace || [],
          agent_mode: data.agent_mode,
          agent_id: data.agent_id,
          agent_name: data.agent_name,
          delegated_to_agent: data.delegated_to_agent,
          delegated_to_agent_name: data.delegated_to_agent_name,
          cards: data.cards || {},
          answer_source: data.answer_source,
          timestamp: data.timestamp,
        },
      ])
    } catch (e: any) {
      setError(e?.message || 'Chat request failed')
    } finally {
      setLoading(false)
    }
  }

  const dqStatus = deepQuant?.status || {}
  const confCal = dqStatus?.conformal_calibration || {}

  return (
    <div className="space-y-4">
      <div className="card p-5 border border-blue-200/70 bg-gradient-to-r from-white via-blue-50/40 to-indigo-50/30">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <BrainCircuit size={18} className="text-blue-600" />
              Agent 2 · Financial Chatbot AI Agent
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Conversational multi-turn AI chatbot for financial Q&amp;A, comparisons &amp; portfolio guidance · Delegates live quotes, 15d Swing CNC ranking, PyTorch Conformal 90% &amp; paper execution to Agent 1 (Stock &amp; Trading AI Agent)
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-[11px] font-mono">
            <span className="px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-slate-700">
              PyTorch: {dqStatus?.torch_version || 'installed'} · {dqStatus?.state === 'ready' ? 'ACTIVE' : 'WARMING'}
            </span>
            {confCal?.blind_holdout_empirical_coverage_pct != null && (
              <span className="px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700">
                90% Conformal Cov: {confCal.blind_holdout_empirical_coverage_pct}%
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap gap-2 mt-3">
          {[
            'Compare RELIANCE vs COFORGE vs TCS for 15 days',
            'Should I buy RELIANCE with 50k capital?',
            'What is its PyTorch conformal 90% range and counterfactual?',
            'Audit my portfolio, Profit Factor, and intraday readiness gates',
          ].map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => sendMessage(prompt)}
              className="text-xs px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-slate-700 hover:border-blue-400 hover:text-blue-700 transition-colors shadow-sm"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>

      <div className="card p-5 space-y-4 min-h-[420px] flex flex-col justify-between">
        <div className="space-y-4 overflow-y-auto max-h-[560px] pr-1">
          {messages.length === 0 ? (
            <div className="text-center py-14 text-slate-500 space-y-2">
              <BrainCircuit size={36} className="mx-auto text-blue-500/60" />
              <p className="text-sm font-medium text-slate-700">Ask any multi-turn NSE/BSE trading, PyTorch Conformal uncertainty, comparison, or portfolio question.</p>
              <p className="text-xs text-slate-500">Session memory keeps context across follow-up questions like &quot;What about its stop loss?&quot; or &quot;Why NO TRADE?&quot;.</p>
            </div>
          ) : (
            messages.map((m, idx) => (
              <div key={idx} className={clsx('rounded-2xl p-4 border', m.role === 'user' ? 'bg-blue-600 text-white border-blue-600 ml-8' : 'bg-slate-50/90 text-slate-800 border-slate-200 mr-4 space-y-3')}>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] opacity-85 mb-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-semibold uppercase tracking-wider">{m.role === 'user' ? 'You' : 'Chatbot AI Agent'}</span>
                    {m.role === 'assistant' && (
                      <>
                        <span className={clsx(
                          'font-mono text-[10px] px-1.5 py-0.5 rounded border',
                          m.agent_mode === 'autonomous_tool_calling'
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-slate-100 text-slate-600 border-slate-200'
                        )}>
                          {m.agent_mode === 'autonomous_tool_calling' ? 'LIVE REACT AGENT' : 'OFFLINE FALLBACK'}
                        </span>
                        {m.delegated_to_agent && (
                          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded border bg-indigo-50 text-indigo-700 border-indigo-200">
                            Delegated → Stock &amp; Trading AI
                          </span>
                        )}
                      </>
                    )}
                  </div>
                  {(m.tool_calls_trace?.length > 0 || m.tools_run?.length > 0) && (
                    <span className="font-mono text-[10px]">
                      {m.tool_calls_trace?.length > 0
                        ? `Executed: ${m.tool_calls_trace.map((t: any) => `${t.tool}(${Object.values(t.args || {}).join(',')})`).join(' → ')}`
                        : `Tools: ${m.tools_run.join(' · ')}`}
                    </span>
                  )}
                </div>
                <FormattedChatText text={m.text} isDark={m.role === 'user'} />

                {m.cards?.comparison_table?.length > 0 && (
                  <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          {['Symbol', 'Verdict', 'LTP', '15d Swing', 'PyTorch Deep', '90% Conformal Range', 'SL / Target', 'ML %'].map((h) => (
                            <th key={h} className="px-3 py-2 font-semibold">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {m.cards.comparison_table.map((r: any) => (
                          <tr key={r.symbol} className="border-t border-slate-100">
                            <td className="px-3 py-2 font-bold text-slate-900">{r.symbol}</td>
                            <td className="px-3 py-2 font-mono">{r.verdict}</td>
                            <td className="px-3 py-2 font-mono">₹{r.ltp}</td>
                            <td className="px-3 py-2 font-mono">{r.swing_15d_net_pct != null ? `${r.swing_15d_net_pct > 0 ? '+' : ''}${r.swing_15d_net_pct}%` : '--'}</td>
                            <td className="px-3 py-2 font-mono">{r.deep_pred_15d_pct != null ? `${r.deep_pred_15d_pct > 0 ? '+' : ''}${r.deep_pred_15d_pct}%` : '--'}</td>
                            <td className="px-3 py-2 font-mono">
                              {r.conformal_low_90_pct != null ? `[${r.conformal_low_90_pct > 0 ? '+' : ''}${r.conformal_low_90_pct}%, ${r.conformal_high_90_pct > 0 ? '+' : ''}${r.conformal_high_90_pct}%]` : '--'}
                            </td>
                            <td className="px-3 py-2 font-mono">₹{r.stop_loss} / ₹{r.target}</td>
                            <td className="px-3 py-2 font-mono">{r.ml_prob_pct != null ? `${r.ml_prob_pct}%` : '--'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {m.cards?.trade_plan && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-white border border-slate-200 px-3.5 py-2.5 text-xs">
                    <div className="flex flex-wrap gap-3 font-mono">
                      <span><strong>{m.cards.trade_plan.symbol}</strong> ({m.cards.trade_plan.verdict})</span>
                      <span>Entry ₹{m.cards.trade_plan.levels?.entry_price_inr}</span>
                      <span className="text-rose-600">SL ₹{m.cards.trade_plan.levels?.stop_loss_inr}</span>
                      <span className="text-emerald-600">Target ₹{m.cards.trade_plan.levels?.target_price_inr}</span>
                      <span>Qty {m.cards.trade_plan.levels?.suggested_qty}</span>
                    </div>
                    {onQuickTrade && (
                      <button
                        type="button"
                        onClick={() => onQuickTrade(m.cards.trade_plan.symbol)}
                        className="px-2.5 py-1 rounded-lg bg-slate-900 text-white text-[11px] font-semibold hover:bg-slate-800"
                      >
                        Quick Order →
                      </button>
                    )}
                  </div>
                )}

                {m.cards?.deep_quant_conformal && (
                  <div className="rounded-xl bg-indigo-50/70 border border-indigo-200 px-3.5 py-2 text-[11px] font-mono text-indigo-900">
                    PyTorch TemporalAlphaPatchNet ({m.cards.deep_quant_conformal.symbol}): Point {m.cards.deep_quant_conformal.deep_pred_15d_pct > 0 ? '+' : ''}{m.cards.deep_quant_conformal.deep_pred_15d_pct}% · 90% Conformal Interval [{m.cards.deep_quant_conformal.conformal_low_90_pct > 0 ? '+' : ''}{m.cards.deep_quant_conformal.conformal_low_90_pct}%, {m.cards.deep_quant_conformal.conformal_high_90_pct > 0 ? '+' : ''}{m.cards.deep_quant_conformal.conformal_high_90_pct}%] · Abstain={String(m.cards.deep_quant_conformal.uncertainty_abstain)}
                  </div>
                )}

                {m.cards?.counterfactual && (
                  <div className="rounded-xl bg-amber-50/70 border border-amber-200 px-3.5 py-2 text-[11px] text-amber-900">
                    <strong>Counterfactual Flip Conditions:</strong> {(m.cards.counterfactual.flip_conditions || []).join(' · ')}
                  </div>
                )}

                {m.cards?.training_report && (
                  <div className="rounded-xl bg-emerald-50/70 border border-emerald-200 px-3.5 py-2 text-[11px] font-mono text-emerald-900 space-y-0.5">
                    <div>
                      <strong>Live Retrain ({m.cards.training_report.status}):</strong>{' '}
                      Swing OOS={String(m.cards.training_report.swing_model?.swing_oos_ready)} · Holdout Net=₹{m.cards.training_report.swing_model?.blind_holdout_net_profit_inr ?? '—'} · PyTorch Holdout=₹{m.cards.training_report.pytorch_model?.blind_holdout_net_profit_inr ?? '—'} ({m.cards.training_report.duration_seconds}s)
                    </div>
                    {(m.cards.training_report.repaired_split_symbols || []).length > 0 && (
                      <div>Repaired Split Seams: {m.cards.training_report.repaired_split_symbols.join(', ')}</div>
                    )}
                  </div>
                )}

                {m.cards?.paper_cycle && (
                  <div className="rounded-xl bg-sky-50/70 border border-sky-200 px-3.5 py-2 text-[11px] font-mono text-sky-900">
                    <strong>Paper Cycle #{m.cards.paper_cycle.cycle ?? '—'} ({m.cards.paper_cycle.auto_strategy}):</strong>{' '}
                    Equity=₹{m.cards.paper_cycle.total_equity_inr ?? '—'} · Total PnL={Number(m.cards.paper_cycle.total_pnl_inr || 0) >= 0 ? '+' : ''}₹{m.cards.paper_cycle.total_pnl_inr ?? '—'} · Target Gap=₹{m.cards.paper_cycle.remaining_to_target_inr ?? '—'} (Target ₹{m.cards.paper_cycle.target_profit_inr ?? 1000})
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        {error && <p className="text-xs text-rose-600 font-medium">{error}</p>}

        <form
          onSubmit={(e) => {
            e.preventDefault()
            sendMessage()
          }}
          className="flex gap-2 pt-2 border-t border-slate-100"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask multi-turn questions: Compare stocks, Conformal intervals, Stop-Loss, Counterfactuals, Portfolio..."
            className="flex-1 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-xs font-semibold flex items-center gap-1.5"
          >
            {loading ? <RefreshCw size={13} className="animate-spin" /> : <Zap size={13} />}
            {loading ? 'Thinking...' : 'Send'}
          </button>
        </form>
      </div>
    </div>
  )
}

