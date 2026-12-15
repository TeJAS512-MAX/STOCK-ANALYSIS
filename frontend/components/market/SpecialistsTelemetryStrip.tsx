'use client'

import React, { useEffect, useMemo, useState } from 'react'
import useSWR from 'swr'
import { Activity, BrainCircuit, Gauge, ShieldAlert } from 'lucide-react'
import { API_BASE } from '@/lib/config'
import { fetcher } from '@/components/market/MarketViews'

export default function SpecialistsTelemetryStrip({
  selectedSymbol = '',
  onQuickTrade,
}: {
  selectedSymbol?: string
  onQuickTrade?: (symbol: string) => void
}) {
  const { data: specialists } = useSWR(`${API_BASE}/api/v1/agents/specialists`, fetcher, {
    refreshInterval: 15000,
    revalidateOnFocus: false,
  })
  const { data: swingData } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, {
    refreshInterval: 15000,
    revalidateOnFocus: false,
  })
  const { data: posData } = useSWR(`${API_BASE}/api/v1/portfolio/positions`, fetcher, {
    refreshInterval: 8000,
    revalidateOnFocus: false,
  })

  const chipSymbols = useMemo(() => {
    const dynamicPool = [
      selectedSymbol,
      ...((posData?.positions || []).map((p: any) => p?.symbol) as string[]),
      ...((swingData?.all_ranked || []).slice(0, 6).map((r: any) => r?.symbol) as string[]),
    ]
      .filter(Boolean)
      .map((s) => String(s).trim().toUpperCase())
    return Array.from(new Set(dynamicPool)).slice(0, 5)
  }, [selectedSymbol, posData, swingData])

  const [bossSymbol, setBossSymbol] = useState<string>(selectedSymbol || '')
  useEffect(() => {
    if (!bossSymbol && chipSymbols.length > 0) {
      setBossSymbol(chipSymbols[0])
    }
  }, [bossSymbol, chipSymbols])

  const { data: bossData, isValidating: bossLoading } = useSWR(
    bossSymbol ? `${API_BASE}/api/v1/agents/boss/${encodeURIComponent(bossSymbol)}` : null,
    fetcher,
    { refreshInterval: 20000, revalidateOnFocus: false }
  )

  const regime = specialists?.market_regime || {}
  const stress =
    specialists?.monte_carlo_stress?.blind_holdout_1y_stress ||
    specialists?.monte_carlo_stress?.full_oos_1y_stress ||
    {}
  const metaAudit = specialists?.meta_agent_audit || {}
  const risk = specialists?.risk_telemetry || {}

  const fusion = bossData?.fusion || {}
  const sp = bossData?.specialists || {}
  const micro = sp?.microstructure || {}
  const trend = sp?.trend_composite || {}
  const decision = String(fusion?.decision || 'HOLD').toUpperCase()
  const decisionTone =
    decision === 'BUY'
      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
      : decision === 'SELL'
        ? 'bg-rose-50 text-rose-700 border-rose-200'
        : 'bg-slate-100 text-slate-700 border-slate-200'

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BrainCircuit className="w-4 h-4 text-blue-600" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
            Apex Multi-Agent Intelligence &amp; Risk Gate
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {chipSymbols.map((sym) => (
            <button
              key={sym}
              type="button"
              onClick={() => setBossSymbol(sym)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium border transition ${
                bossSymbol === sym
                  ? 'bg-blue-50 text-blue-700 border-blue-300'
                  : 'bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100'
              }`}
            >
              {sym}
            </button>
          ))}
          {onQuickTrade && bossSymbol && (
            <button
              type="button"
              onClick={() => onQuickTrade(bossSymbol)}
              className="ml-1 px-2.5 py-0.5 rounded-md text-[11px] font-semibold bg-emerald-600 text-white hover:bg-emerald-700 transition"
            >
              Trade {bossSymbol}
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        {/* Card 1: Options & VIX Regime */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span className="flex items-center gap-1 font-medium text-slate-600">
              <Gauge className="w-3.5 h-3.5 text-amber-600" />
              Market &amp; Options Regime
            </span>
            <span className="text-slate-700 font-semibold">
              {regime?.vix_regime || 'LOADING'}
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline gap-3">
            <span className="text-lg font-bold text-slate-900">
              VIX {regime?.india_vix != null ? Number(regime.india_vix).toFixed(2) : '—'}
            </span>
            <span className="text-xs text-slate-500 font-medium">
              PCR {regime?.pcr != null ? Number(regime.pcr).toFixed(3) : '—'}
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            NIFTY Max Pain:{' '}
            <span className="text-slate-700 font-medium">
              {regime?.max_pain_strike != null ? Number(regime.max_pain_strike).toLocaleString('en-IN') : '—'}
            </span>{' '}
            • Score {regime?.options_score != null ? Number(regime.options_score).toFixed(2) : '0.00'}
          </div>
        </div>

        {/* Card 2: 10k Monte Carlo Stress */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span className="flex items-center gap-1 font-medium text-slate-600">
              <Activity className="w-3.5 h-3.5 text-emerald-600" />
              10k Block Monte Carlo
            </span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                specialists?.monte_carlo_stress?.stress_gate_passed
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                  : 'bg-amber-50 text-amber-700 border-amber-200'
              }`}
            >
              {specialists?.monte_carlo_stress?.stress_gate_passed ? 'APPROVED' : 'CHECKING'}
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline gap-3">
            <span className="text-lg font-bold text-slate-900">
              {stress?.fail_rate_pct != null ? `${Number(stress.fail_rate_pct).toFixed(2)}%` : '—'}
            </span>
            <span className="text-xs text-slate-500">P(Max DD &gt; 20%)</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Meta Drift:{' '}
            <span className={metaAudit?.needs_retrain ? 'text-amber-700 font-medium' : 'text-emerald-700 font-medium'}>
              {metaAudit?.needs_retrain ? 'RETRAIN DUE' : 'HEALTHY'}
            </span>{' '}
            • Live Trades {metaAudit?.live_7d_performance?.trades_count ?? 0}
          </div>
        </div>

        {/* Card 3: RiskManager Telemetry */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span className="flex items-center gap-1 font-medium text-slate-600">
              <ShieldAlert className="w-3.5 h-3.5 text-blue-600" />
              SEBI RiskManager Gate
            </span>
            <span
              className={`text-[10px] font-semibold ${
                risk?.trading_halted ? 'text-rose-600' : 'text-emerald-600'
              }`}
            >
              {risk?.trading_halted ? 'HALTED' : 'ARMED'}
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline gap-3">
            <span className="text-lg font-bold text-slate-900">
              {risk?.volatility_scale != null ? `${Number(risk.volatility_scale).toFixed(2)}x` : '1.00x'}
            </span>
            <span className="text-xs text-slate-500">Vol Position Scale</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Loss Streak: {risk?.consecutive_losses ?? 0}/3 • 1m DD Halt Limit: 1.0%
          </div>
        </div>

        {/* Card 4: Live BossAgent Consensus */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span className="font-semibold text-slate-700">
              BossAgent ({bossSymbol})
            </span>
            <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${decisionTone}`}>
              {bossLoading && !bossData ? 'SCANNING...' : decision}
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline gap-3">
            <span className="text-lg font-bold text-slate-900">
              {fusion?.final_score != null ? Number(fusion.final_score).toFixed(3) : '—'}
            </span>
            <span className="text-xs text-slate-500">
              Conf {fusion?.confidence != null ? `${Math.round(Number(fusion.confidence) * 100)}%` : '—'}
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500 truncate">
            Micro {micro?.score != null ? Number(micro.score).toFixed(2) : '0.00'} • Swing{' '}
            {trend?.swing_pred_15d_net_pct != null ? `${Number(trend.swing_pred_15d_net_pct).toFixed(1)}%` : '—'}
            {fusion?.disagreement_detected ? ' • CONFLICT (-50%)' : ''}
          </div>
        </div>
      </div>
    </section>
  )
}
