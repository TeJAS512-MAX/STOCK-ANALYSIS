'use client'

import { useEffect, useState } from 'react'
import {
  AreaChart, Area, BarChart, Bar, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts'
import {
  Activity, CheckCircle, Clock, Power, Search, ShieldAlert, Sparkles, TrendingDown, TrendingUp, Minus
} from 'lucide-react'
import clsx from 'clsx'
import useSWR, { mutate } from 'swr'
import ExecutiveDeck from '@/components/finance/ExecutiveDeck'
import { API_BASE } from '@/lib/config'
import {
  fetcher, pnlColor, pnlBg,
  SystemStatus, Signal,
  StatusDot, KillSwitchBanner, StatCard, Sidebar,
  EquityTooltip, PnlTooltip,
  TradeSignalsView, OrderBookView, PortfolioView, RiskMonitorView,
  TokenSettingsView, NewsSection, TradingBotView, LivePositions,
  AITerminalView, OpportunitiesView,
  PaperValidationView, RobustnessView, AskAiOraclePanel, AIQuantChatView,
} from '@/components/market/MarketViews'
import {
  MarketOverviewView, EventRadarView, CompanyIntelView, CausalMapView,
  ExpectationsView, PricedInView, BacktestingView, StrategyLabView,
  ModelLabView, TradeJournalView, DataQualityView, SystemHealthView,
  AlertsView,
} from '@/components/market/ExtendedViews'
import {
  LiquidStarBackdrop, HeroSlidesCarousel, MarketTickerTape, Sparkline, QuickOrderModal, CommandPaletteModal
} from '@/components/market/HeroSlidesCarousel'
import SpecialistsTelemetryStrip from '@/components/market/SpecialistsTelemetryStrip'

const QUICK_NAV_ITEMS = [
  { id: 'bot', label: 'Agent 1 · Financial Stock & Trading AI' },
  { id: 'ai_chat', label: 'Agent 2 · Financial Chatbot AI' },
  { id: 'dashboard', label: 'Dual-Agent Overview' },
  { id: 'overview', label: 'NSE Market Screener (67 Stocks)' },
  { id: 'opportunities', label: 'AI Swing Opportunities' },
  { id: 'signals', label: 'Trade Signals Feed' },
  { id: 'positions', label: 'Live Paper Positions' },
  { id: 'orders', label: 'Order Book & Paper Fills' },
  { id: 'portfolio', label: 'Portfolio & Allocations' },
  { id: 'company', label: 'Company Deep Intel' },
  { id: 'paper', label: 'Paper Swing Validation' },
  { id: 'backtest', label: 'Walk-Forward Backtest' },
  { id: 'strategy', label: 'Strategy Gate Matrix' },
  { id: 'risk', label: 'Risk & Drawdown Limits' },
  { id: 'settings', label: 'Upstox Token & API Keys' },
]

export default function DashboardPage() {
  const [activePage, setActivePage] = useState('dashboard')
  const [isMounted, setIsMounted] = useState(false)
  const [selectedSymbol, setSelectedSymbol] = useState('TECHM')
  const [quickTradeSymbol, setQuickTradeSymbol] = useState<string | null>(null)
  const [cmdOpen, setCmdOpen] = useState(false)
  const [toastMsg, setToastMsg] = useState<string | null>(null)
  
  // Poll live signals every 12s (aligned with backend cache so polls never overlap)
  const { data, isValidating } = useSWR(`${API_BASE}/api/v1/signals`, fetcher, { refreshInterval: 12000 })
  const liveSignals = data?.signals || []
  
  useEffect(() => {
    setIsMounted(true)
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((v) => !v)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  useEffect(() => {
    if (!toastMsg) return
    const timer = setTimeout(() => setToastMsg(null), 4000)
    return () => clearTimeout(timer)
  }, [toastMsg])

  const { data: healthDetail } = useSWR(`${API_BASE}/health/detail`, fetcher, { refreshInterval: 10000 })
  const systemStatus: SystemStatus = {
    live_trading_enabled: Boolean(healthDetail?.safety_flags?.live_trading_enabled ?? false),
    emergency_kill_switch_active: Boolean(healthDetail?.safety_flags?.emergency_kill_switch_active ?? false),
    version: healthDetail?.version || '1.0.0',
    env: healthDetail?.env || 'development',
  }

  // Fetch real portfolio data from the backend
  const { data: portfolioData, mutate: mutatePortfolio } = useSWR(`${API_BASE}/api/v1/portfolio`, fetcher, { refreshInterval: 2000 })
  
  // Fetch real equity history for the chart
  const [historyMode, setHistoryMode] = useState<'stocks' | 'crypto'>('stocks')
  const { data: historyData } = useSWR(`${API_BASE}/api/v1/portfolio/history?market_mode=${historyMode}`, fetcher, { refreshInterval: 5000 })
  const equityCurve = historyData?.history || []
  const pnlBars = historyData?.trades || []
  
  // Fetch Engine Status, Positions, Token Status & Verified Readiness / Swing Top-5
  const { data: engineStatus, mutate: mutateEngineStatus } = useSWR(`${API_BASE}/api/v1/bot/status`, fetcher, { refreshInterval: 2000 })
  const { data: agentsData, mutate: mutateAgents } = useSWR(`${API_BASE}/api/v1/agents`, fetcher, { refreshInterval: 5000 })
  const { data: readiness } = useSWR(`${API_BASE}/api/v1/bot/readiness`, fetcher, { refreshInterval: 15000 })
  const { data: swingData } = useSWR(`${API_BASE}/api/v1/signals/swing`, fetcher, { refreshInterval: 15000 })
  const { data: posData, mutate: mutatePositions } = useSWR(`${API_BASE}/api/v1/portfolio/positions`, fetcher, { refreshInterval: 5000 })
  const { data: tokenStatus, mutate: mutateTokenStatus } = useSWR(`${API_BASE}/api/v1/token/status`, fetcher, { refreshInterval: 10000 })

  // Auto-capture Upstox OAuth ?code=... callback when redirected back to this app
  useEffect(() => {
    if (typeof window === 'undefined') return
    const params = new URLSearchParams(window.location.search)
    const code = params.get('code')?.trim()
    if (!code) return

    const dedupKey = `upstox_oauth_code:${code}`
    if (window.sessionStorage.getItem(dedupKey)) return
    window.sessionStorage.setItem(dedupKey, '1')

    params.delete('code')
    params.delete('state')
    const remaining = params.toString()
    const cleanUrl = `${window.location.pathname}${remaining ? `?${remaining}` : ''}${window.location.hash}`
    window.history.replaceState({}, '', cleanUrl)

    setActivePage('settings')
    setToastMsg('Capturing Upstox login code and refreshing token...')

    ;(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/v1/token/exchange`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ code }),
        })
        const payload = await res.json()
        await Promise.all([
          mutateTokenStatus(),
          mutate((key) => typeof key === 'string' && (key.includes('/api/v1/token/') || key.includes('/api/v1/bot/readiness'))),
        ])
        if (res.ok && payload?.success) {
          setToastMsg(payload.message || 'Upstox Access Token refreshed and saved!')
        } else {
          setToastMsg(payload?.detail || payload?.message || 'Upstox OAuth exchange failed — check Upstox Keys.')
        }
      } catch {
        setToastMsg('Could not reach backend while exchanging Upstox OAuth code.')
      }
    })()
  }, [mutateTokenStatus])

  const handleInspectSymbol = (sym: string) => {
    setSelectedSymbol(sym)
    setActivePage('company')
  }

  const handleOrderFilled = (msg: string) => {
    setToastMsg(msg)
    mutatePortfolio()
    mutatePositions()
    mutate((key) => typeof key === 'string' && key.includes('/api/v1/orders'))
  }

  const swingSummary = readiness?.swing_15d_model?.summary
  const holdout = readiness?.swing_15d_model?.blind_holdout
  const swingRecs = swingData?.recommendations || []
  const swingRanked = swingData?.all_ranked || []
  const positionsList = posData?.positions || []
  const deployedPct = portfolioData?.total_equity ? ((portfolioData.total_market_value || 0) / portfolioData.total_equity) * 100 : 0

  const portfolio = {
    mode: portfolioData?.is_paper ? 'paper' : 'live',
    equity: portfolioData?.total_equity || 0,
    cash: portfolioData?.cash || 0,
    marketValue: portfolioData?.total_market_value || 0,
    unrealisedPnl: portfolioData?.total_pnl || 0,
    realisedPnl: 0,
    dailyReturn: portfolioData?.initial_capital ? ((portfolioData.total_equity - portfolioData.initial_capital) / portfolioData.initial_capital) * 100 : 0,
    drawdown: holdout?.worst_offset_max_drawdown_pct ?? 0.0,
    pf: swingSummary?.combined_profit_factor ?? 0.0,
    holdoutNet: holdout?.mean_net_profit ?? 0.0,
  }

  return (
    <div className="relative flex flex-col h-screen bg-transparent overflow-hidden text-slate-900">
      <LiquidStarBackdrop />
      <KillSwitchBanner active={systemStatus.emergency_kill_switch_active} />

      <MarketTickerTape items={swingRanked} onSelectSymbol={handleInspectSymbol} />

      <div className="relative z-10 flex flex-1 min-h-0 overflow-hidden">
        <Sidebar active={activePage} onNavigate={setActivePage} />

        {activePage === 'finance' ? (
          <main className="flex-1 min-w-0 flex flex-col overflow-hidden bg-[#070b14]">
            <ExecutiveDeck onBackToMarket={() => setActivePage('dashboard')} />
          </main>
        ) : (
        <main className="flex-1 min-w-0 overflow-y-auto px-5 py-5 lg:px-8 lg:py-6">
          <div className="max-w-[1440px] mx-auto space-y-6">
          {/* ── Top Bar ── */}
          <header className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-blue-100/80">
            <div className="min-w-0">
              <div className="flex items-center gap-2.5">
                <h1 className="text-xl font-bold tracking-tight capitalize text-slate-900">
                  {activePage === 'dashboard'
                    ? 'Dual-Agent Overview'
                    : activePage === 'bot'
                      ? 'Agent 1 · Financial Stock & Trading AI'
                      : activePage === 'ai_chat'
                        ? 'Agent 2 · Financial Chatbot AI'
                        : activePage === 'news_intel'
                          ? 'Market News'
                          : activePage.replace(/_/g, ' ')}
                </h1>
                <span className={clsx(
                  'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium border',
                  systemStatus.live_trading_enabled
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                    : 'bg-slate-100 border-slate-200 text-slate-600'
                )}>
                  <span className={clsx('w-1.5 h-1.5 rounded-full', systemStatus.live_trading_enabled ? 'bg-emerald-500' : 'bg-blue-500')} />
                  {systemStatus.live_trading_enabled ? 'Live Execution' : 'Paper Mode · NSE'}
                </span>
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                Direct Upstox NSE quotes · Updated {isMounted ? new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' }) : '--:--'} IST
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setCmdOpen(true)}
                className="flex items-center gap-2 px-3 py-2 rounded-xl bg-white/80 backdrop-blur-md border border-blue-100/90 hover:border-blue-300 text-xs text-slate-500 hover:text-slate-900 shadow-[0_4px_16px_-6px_rgba(37,99,235,0.12)] transition-all"
              >
                <Search size={13} className="text-slate-400" />
                <span>Search stocks...</span>
                <kbd className="px-1.5 py-0.5 text-[10px] font-medium rounded bg-slate-100/80 text-slate-500">
                  Ctrl K
                </kbd>
              </button>

              <div className="hidden sm:flex items-center gap-3 bg-white/80 backdrop-blur-md border border-blue-100/90 rounded-xl px-3.5 py-1.5 shadow-[0_4px_16px_-6px_rgba(37,99,235,0.12)]">
                <div>
                  <span className="text-[11px] text-slate-400 mr-1.5">Equity</span>
                  <span className="text-xs font-bold text-slate-900 tabular-nums">
                    ₹{(portfolio.equity ?? 0).toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                  </span>
                </div>
                <div className="h-3.5 w-px bg-slate-200" />
                <div>
                  <span className="text-[11px] text-slate-400 mr-1.5">P&amp;L</span>
                  <span className={clsx('text-xs font-bold tabular-nums', portfolio.unrealisedPnl >= 0 ? 'text-emerald-600' : 'text-rose-600')}>
                    {portfolio.unrealisedPnl >= 0 ? '+' : '-'}₹{Math.abs(portfolio.unrealisedPnl ?? 0).toFixed(2)}
                  </span>
                </div>
              </div>

              <button
                type="button"
                onClick={() => setQuickTradeSymbol(selectedSymbol)}
                className="px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-1.5 bg-blue-600 hover:bg-blue-700 text-white shadow-sm transition-colors"
              >
                <Sparkles size={13} />
                Quick Order
              </button>

              <button 
                onClick={async () => {
                  try {
                    const nextState = !engineStatus?.is_running
                    const res = await fetch(`${API_BASE}/api/v1/bot/${engineStatus?.is_running ? 'stop' : 'start'}`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: nextState ? JSON.stringify({ market_mode: 'stocks' }) : undefined,
                    })
                    if (!res.ok) throw new Error(`HTTP ${res.status}`)
                    await mutateEngineStatus()
                    await mutateAgents()
                    setToastMsg(nextState ? 'AI Stock & Trading Agent started (Stocks · Paper)' : 'AI Stock & Trading Agent stopped')
                  } catch {
                    setToastMsg('Failed to toggle AI Trading Engine')
                  }
                }}
                className={clsx(
                  'px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-colors border shadow-sm', 
                  engineStatus?.is_running 
                    ? 'bg-amber-50 text-amber-700 hover:bg-amber-100 border-amber-200' 
                    : 'bg-white text-slate-700 hover:bg-slate-50 border-slate-200'
                )}
              >
                <Power size={13} className={engineStatus?.is_running ? 'text-amber-600' : 'text-emerald-600'} />
                {engineStatus?.is_running ? 'Stop Engine' : 'Start Engine'}
              </button>
            </div>
          </header>

          <div key={activePage} className="animate-page-slide space-y-6">
          {tokenStatus && (!tokenStatus.token_set || tokenStatus.expired) && (
            <div className="rounded-xl border border-amber-200 bg-amber-50/90 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs text-amber-900">
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                <span>
                  {tokenStatus.expired
                    ? 'Daily Upstox Trading Token expired — Paper trading & live NSE quotes remain active; refresh token for live execution.'
                    : 'No Upstox Trading Token configured — Paper trading active; add token in Token Settings for live order execution.'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setActivePage('settings')}
                className="px-3 py-1 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-semibold transition-colors shrink-0"
              >
                Open Token Settings →
              </button>
            </div>
          )}
          {activePage === 'dashboard' && (
            <>
              {/* ── Two Unified Platform AI Agents ── */}
              <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="card p-4 border border-blue-200/80 bg-white/85 flex flex-col justify-between gap-3">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200">
                          Agent 1 · Stock &amp; Trading AI
                        </span>
                        <span className={clsx(
                          'text-[11px] font-semibold px-2 py-0.5 rounded-full border',
                          engineStatus?.is_running
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-slate-100 text-slate-600 border-slate-200'
                        )}>
                          {engineStatus?.is_running ? 'Running · 15d Swing CNC' : 'Standby · 15d Swing CNC'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600 mt-1.5">
                        One unified engine for NSE stock screening, 8/8 validated Swing CNC trading, realistic Upstox CNC paper execution &amp; online learning.
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-100 text-xs">
                    <span className="font-mono text-slate-500">
                      Cycles: {agentsData?.agents?.stock_trading_agent?.cycle_count ?? engineStatus?.cycle_count ?? 0} · Trades: {positionsList.length} open
                    </span>
                    <button
                      type="button"
                      onClick={() => setActivePage('bot')}
                      className="px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition-colors"
                    >
                      Open Stock &amp; Trading AI →
                    </button>
                  </div>
                </div>

                <div className="card p-4 border border-indigo-200/80 bg-white/85 flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200">
                        Agent 2 · AI Chatbot Agent
                      </span>
                      <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                        {agentsData?.agents?.chatbot_agent?.tool_count ?? 13} Tools · Ready
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 mt-1.5">
                      Multi-turn financial Q&amp;A, portfolio audits, conformal risk explanations &amp; clean command delegation to Agent 1.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-100 text-xs">
                    <span className="font-mono text-slate-500">
                      Active Sessions: {agentsData?.agents?.chatbot_agent?.active_sessions ?? 0} · Multi-Turn ReAct
                    </span>
                    <button
                      type="button"
                      onClick={() => setActivePage('ai_chat')}
                      className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition-colors"
                    >
                      Open AI Chatbot →
                    </button>
                  </div>
                </div>
              </section>

              <SpecialistsTelemetryStrip
                selectedSymbol={selectedSymbol}
                onQuickTrade={(sym) => setQuickTradeSymbol(sym)}
              />

              <HeroSlidesCarousel
                equity={portfolio.equity}
                cash={portfolio.cash}
                marketValue={portfolio.marketValue}
                netPnl={portfolio.unrealisedPnl}
                positionsCount={positionsList.length}
                swingRecs={swingRecs}
                readiness={readiness}
                tokenStatus={tokenStatus}
                onNavigate={setActivePage}
                onInspectSymbol={handleInspectSymbol}
                onQuickTrade={(sym) => setQuickTradeSymbol(sym || selectedSymbol)}
              />

              <AskAiOraclePanel onQuickTrade={(sym) => setQuickTradeSymbol(sym || selectedSymbol)} />

              {/* ── Main Bento Grid ── */}
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
                {/* Left 8 columns: Top-5 Swing Picks + Holdings & Equity Curve */}
                <div className="xl:col-span-8 min-w-0 space-y-6">
                  {swingRecs.length > 0 && (
                    <section className="card p-0 overflow-hidden">
                      <div className="px-5 py-3.5 flex items-center justify-between border-b border-blue-100/70 bg-white/50">
                        <div>
                          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                            <TrendingUp size={15} className="text-emerald-600" />
                            15-Day Swing Leaders
                          </h3>
                          <p className="text-xs text-slate-500 mt-0.5">
                            Ranked NSE delivery candidates · {swingData?.as_of?.slice(0, 10) || '--'}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActivePage('paper')}
                          className="text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200 text-slate-700 bg-white hover:bg-slate-50 transition-colors"
                        >
                          Swing Ledger →
                        </button>
                      </div>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left whitespace-nowrap">
                          <thead>
                            <tr>
                              {['Rank', 'Symbol', '15D Trend', 'Price', 'Est 15d', 'RSI', 'Action'].map(h => (
                                <th key={h} className="table-header px-5 py-2.5">{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {swingRecs.map((r: any) => (
                              <tr
                                key={r.symbol}
                                onClick={() => handleInspectSymbol(r.symbol)}
                                className="table-row cursor-pointer"
                              >
                                <td className="px-5 py-3 text-slate-400 font-medium tabular-nums">#{r.rank}</td>
                                <td className="px-5 py-3">
                                  <div className="font-bold text-slate-900 text-[13px]">{r.symbol}</div>
                                  <div className="text-[11px] text-slate-500">{r.sector}</div>
                                </td>
                                <td className="px-5 py-2">
                                  <Sparkline
                                    values={r.sparkline_15d}
                                    positive={Number(r.predicted_15d_net_pct ?? 0) >= 0}
                                    height={24}
                                    width={76}
                                  />
                                </td>
                                <td className="px-5 py-3 font-medium text-slate-900 tabular-nums">₹{Number(r.last_close).toFixed(2)}</td>
                                <td className="px-5 py-3">
                                  <span className="inline-flex px-2 py-0.5 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200/80 tabular-nums">
                                    +{r.predicted_15d_net_pct}%
                                  </span>
                                </td>
                                <td className="px-5 py-3 text-slate-600 tabular-nums">{r.rsi14}</td>
                                <td className="px-5 py-3">
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      setQuickTradeSymbol(r.symbol)
                                    }}
                                    className="px-3 py-1 rounded-lg bg-blue-50 text-blue-700 hover:bg-blue-100 text-xs font-semibold transition-colors"
                                  >
                                    Order
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  )}

                  {/* Open Paper Holdings + Portfolio Value Chart */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    {/* Open Holdings Summary */}
                    <div className="card p-0 overflow-hidden flex flex-col">
                      <div className="px-5 py-3.5 border-b border-slate-100 flex items-center justify-between">
                        <div>
                          <h3 className="text-sm font-semibold text-slate-900">Active Paper Holdings</h3>
                          <p className="text-xs text-slate-500">{positionsList.length} NSE positions held</p>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActivePage('positions')}
                          className="text-xs font-medium text-blue-600 hover:text-blue-700"
                        >
                          Manage →
                        </button>
                      </div>
                      <div className="divide-y divide-slate-100 flex-1">
                        {positionsList.length === 0 ? (
                          <div className="p-6 text-center text-xs text-slate-500">
                            No open holdings yet. Use Quick Order to place a paper trade.
                          </div>
                        ) : positionsList.slice(0, 5).map((pos: any) => {
                          const up = Number(pos.pnl ?? 0) >= 0
                          return (
                            <div
                              key={pos.symbol}
                              onClick={() => handleInspectSymbol(pos.symbol)}
                              className="px-5 py-3 flex items-center justify-between hover:bg-slate-50/80 cursor-pointer transition-colors"
                            >
                              <div>
                                <div className="font-semibold text-slate-900 text-[13px]">{pos.symbol}</div>
                                <div className="text-xs text-slate-500 tabular-nums">
                                  {pos.quantity} sh · Avg ₹{Number(pos.avg_price).toFixed(2)}
                                </div>
                              </div>
                              <div className="text-right tabular-nums">
                                <div className="text-[13px] font-semibold text-slate-900">₹{Number(pos.current_price).toFixed(2)}</div>
                                <div className={clsx('text-xs font-medium', up ? 'text-emerald-600' : 'text-rose-600')}>
                                  {up ? '+' : '-'}₹{Math.abs(Number(pos.pnl ?? 0)).toFixed(2)} ({up ? '+' : ''}{Number(pos.pnl_pct ?? 0).toFixed(2)}%)
                                </div>
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </div>

                    {/* Equity curve */}
                    <div className="card flex flex-col">
                      <div className="flex items-center justify-between mb-3">
                        <div>
                          <h3 className="text-sm font-semibold text-slate-900">Portfolio Equity</h3>
                          <p className="text-xs text-slate-500">Simulated execution curve</p>
                        </div>
                        <div className="flex gap-1 bg-slate-100 p-0.5 rounded-lg">
                          {(['stocks', 'crypto'] as const).map((mode) => (
                            <button
                              key={mode}
                              type="button"
                              onClick={() => setHistoryMode(mode)}
                              className={clsx(
                                'px-2.5 py-1 text-[11px] font-medium rounded-md transition-colors',
                                historyMode === mode ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-900'
                              )}
                            >
                              {mode === 'stocks' ? 'Stocks' : 'Crypto'}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="flex-1 min-h-[220px]">
                        {isMounted && equityCurve.length > 1 ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <AreaChart data={equityCurve} margin={{ top: 5, right: 5, bottom: 0, left: 0 }}>
                              <CartesianGrid strokeDasharray="3 3" vertical={false} />
                              <XAxis dataKey="time" tick={{ fill: '#64748B', fontSize: 10 }} tickLine={false} axisLine={false} interval={Math.max(0, Math.floor(equityCurve.length / 5))} />
                              <YAxis tick={{ fill: '#64748B', fontSize: 10 }} tickLine={false} axisLine={false} tickFormatter={(v) => `₹${v.toLocaleString('en-IN', { maximumFractionDigits: 0 })}`} width={62} domain={['auto', 'auto']} />
                              <Tooltip content={<EquityTooltip />} />
                              <Area type="monotone" dataKey="equity" stroke="#2563EB" strokeWidth={2} fill="url(#equityGrad)" />
                              <defs>
                                <linearGradient id="equityGrad" x1="0" y1="0" x2="0" y2="1">
                                  <stop offset="5%" stopColor="#2563EB" stopOpacity={0.16} />
                                  <stop offset="95%" stopColor="#2563EB" stopOpacity={0} />
                                </linearGradient>
                              </defs>
                            </AreaChart>
                          </ResponsiveContainer>
                        ) : (
                          <div className="w-full h-full flex flex-col items-center justify-center text-slate-400 text-xs gap-2">
                            <Activity size={24} className="opacity-40" />
                            <span>Start the Engine or place an order to chart equity</span>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>

                  {pnlBars.length > 0 && isMounted && (
                    <div className="card flex flex-col">
                      <div className="flex items-center justify-between mb-3">
                        <div>
                          <h3 className="text-sm font-semibold text-slate-900">Closed Trade P&amp;L</h3>
                          <p className="text-xs text-slate-500">Realized return per completed trade</p>
                        </div>
                      </div>
                      <div className="h-[180px]">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={pnlBars} margin={{ top: 5, right: 5, bottom: 0, left: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" vertical={false} />
                            <XAxis dataKey="label" tick={{ fill: '#64748B', fontSize: 10 }} tickLine={false} axisLine={false} />
                            <YAxis tick={{ fill: '#64748B', fontSize: 10 }} tickLine={false} axisLine={false} tickFormatter={(v) => `₹${v.toFixed(0)}`} width={48} />
                            <Tooltip content={<PnlTooltip />} />
                            <ReferenceLine y={0} stroke="#CBD5E1" />
                            <Bar dataKey="pnl" radius={[4, 4, 0, 0]} maxBarSize={22}>
                              {pnlBars.map((entry: any, index: number) => (
                                <Cell key={`cell-${index}`} fill={pnlBg(entry.pnl)} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}
                </div>

                {/* Right 4 columns: Watchlist Scanner Pulse + Clean Market Brief */}
                <div className="xl:col-span-4 min-w-0 space-y-6">
                  <section className="card p-0 overflow-hidden">
                    <div className="px-5 py-3.5 flex items-center justify-between border-b border-slate-100">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">Intraday Watchlist</h3>
                        <p className="text-xs text-slate-500">{liveSignals.filter((s: Signal) => s.direction !== 'NO_TRADE').length} active setups · {liveSignals.length} scanned</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setActivePage('signals')}
                        className="text-xs font-medium text-blue-600 hover:text-blue-700"
                      >
                        Details →
                      </button>
                    </div>
                    <div className="divide-y divide-slate-100">
                      {liveSignals.length === 0 ? (
                        <div className="p-6 text-center text-xs text-slate-400">
                          {isValidating ? 'Scanning NSE watchlist...' : 'Awaiting watchlist quotes'}
                        </div>
                      ) : liveSignals.slice(0, 6).map((s: any) => (
                        <div
                          key={s.id}
                          onClick={() => setQuickTradeSymbol(s.symbol)}
                          className="px-5 py-3 flex items-center justify-between hover:bg-slate-50/70 cursor-pointer transition-colors"
                        >
                          <div>
                            <div className="flex items-center gap-2">
                              <span className="font-semibold text-slate-900 text-[13px]">{s.symbol}</span>
                              {s.ltp && <span className="text-xs text-slate-500 tabular-nums">₹{s.ltp}</span>}
                            </div>
                            <div className="text-xs text-slate-500 tabular-nums">
                              RSI {s.rsi ?? '--'} · SMA20 ₹{s.sma20 ?? '--'}
                            </div>
                          </div>
                          <span className={clsx(
                            'px-2.5 py-1 rounded-full text-[11px] font-semibold border',
                            s.direction === 'LONG'
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : s.direction === 'SHORT'
                                ? 'bg-rose-50 text-rose-700 border-rose-200'
                                : 'bg-slate-100 text-slate-600 border-slate-200'
                          )}>
                            {s.direction === 'NO_TRADE' ? 'Standby' : `${s.direction} · ${s.confidence}%`}
                          </span>
                        </div>
                      ))}
                    </div>
                  </section>

                  <NewsSection compact onViewAll={() => setActivePage('news_intel')} />
                </div>
              </div>
            </>
          )}

          {activePage === 'positions' && <LivePositions />}
          {activePage === 'ai_chat' && <AIQuantChatView onQuickTrade={(sym) => setQuickTradeSymbol(sym)} />}
          {activePage === 'signals' && <TradeSignalsView />}
          {activePage === 'ai_terminal' && <AITerminalView />}
          {activePage === 'opportunities' && <OpportunitiesView />}
          {activePage === 'event_radar' && <EventRadarView />}
          {activePage === 'ai_debate' && <AITerminalView />}
          {activePage === 'paper' && <PaperValidationView />}
          {activePage === 'overview' && (
            <MarketOverviewView
              onInspectSymbol={handleInspectSymbol}
              onQuickTrade={(sym) => setQuickTradeSymbol(sym)}
            />
          )}
          {activePage === 'news_intel' && <NewsSection />}
          {activePage === 'company' && (
            <CompanyIntelView
              selectedSymbol={selectedSymbol}
              onQuickTrade={(sym) => setQuickTradeSymbol(sym)}
            />
          )}
          {activePage === 'causal_map' && <CausalMapView />}
          {activePage === 'expectations' && <ExpectationsView />}
          {activePage === 'priced_in' && <PricedInView />}
          {activePage === 'strategy' && <StrategyLabView />}
          {activePage === 'model_lab' && <ModelLabView />}
          {activePage === 'journal' && <TradeJournalView />}
          {activePage === 'performance' && <RobustnessView />}
          {activePage === 'data_quality' && <DataQualityView />}
          {activePage === 'health' && <SystemHealthView />}
          {activePage === 'alerts' && <AlertsView />}
          
          {activePage === 'orders' && <OrderBookView />}
          {activePage === 'portfolio' && <PortfolioView />}
          {activePage === 'risk' && <RiskMonitorView />}
          {activePage === 'bot' && <TradingBotView />}
          {activePage === 'settings' && <TokenSettingsView />}
          {activePage === 'backtest' && <BacktestingView />}
          </div>
          </div>
        </main>
        )}
      </div>

      {toastMsg && (
        <div className="fixed top-5 right-5 z-50 flex items-center gap-2.5 bg-white border border-emerald-200 text-emerald-800 px-4 py-3 rounded-xl shadow-[0_14px_32px_-8px_rgba(5,150,105,0.28)] animate-page-slide">
          <CheckCircle size={16} className="text-emerald-600 shrink-0" />
          <span className="text-xs font-semibold">{toastMsg}</span>
        </div>
      )}

      {quickTradeSymbol && (
        <QuickOrderModal
          symbol={quickTradeSymbol}
          symbols={swingData?.universe_symbols || ['TECHM', 'RELIANCE', 'TCS', 'COALINDIA', 'WIPRO', 'ADANIPORTS', 'NESTLEIND']}
          cash={portfolio.cash}
          onClose={() => setQuickTradeSymbol(null)}
          onOrderFilled={handleOrderFilled}
        />
      )}

      {cmdOpen && (
        <CommandPaletteModal
          symbols={swingData?.universe_symbols || ['TECHM', 'RELIANCE', 'TCS', 'COALINDIA', 'WIPRO', 'ADANIPORTS', 'NESTLEIND']}
          navItems={QUICK_NAV_ITEMS}
          onSelectPage={setActivePage}
          onSelectSymbol={handleInspectSymbol}
          onClose={() => setCmdOpen(false)}
        />
      )}
    </div>
  )
}
