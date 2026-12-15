'use client'

import { useEffect, useMemo, useState } from 'react'
import { Search, X } from 'lucide-react'
import clsx from 'clsx'
import { API_BASE } from '@/lib/config'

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

// ─────────────────────────────────────────────────────────────────────────────
// Instant Paper Order Ticket Modal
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
  const [sym, setSym] = useState(symbol || symbols[0] || '')
  const [side, setSide] = useState<'BUY' | 'SELL'>('BUY')
  const [qty, setQty] = useState(1)
  const [quote, setQuote] = useState<number | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!sym && symbols.length > 0) {
      setSym(symbols[0])
    }
  }, [sym, symbols])

  useEffect(() => {
    if (!sym) return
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
      <div className="w-full max-w-md rounded-xl bg-white border border-slate-200 shadow-lg overflow-hidden">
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
          <div className="grid grid-cols-2 gap-2 p-1 rounded-lg bg-slate-100">
            {(['BUY', 'SELL'] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSide(s)}
                className={clsx(
                  'py-2 rounded-md text-xs font-bold transition-all',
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

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5 font-mono text-xs">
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
              'w-full py-2.5 rounded-lg text-xs font-bold text-white transition-all shadow-sm disabled:opacity-40',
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
      <div className="w-full max-w-lg rounded-xl bg-white border border-slate-200 shadow-lg overflow-hidden" onClick={(e) => e.stopPropagation()}>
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
