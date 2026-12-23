// Keep broker credentials out of the paper strategy assessment.
const paperChecks = [
  'emergency_kill_switch_clear', 'live_kill_rule_clear', 'swing_15d_oos_validated',
  'deflated_sharpe_non_negative', 'monte_carlo_stress_passed',
]
const brokerChecks = ['live_broker_transport_ready', 'analytics_token_valid', 'trading_access_token_valid']

export function readinessView(data) {
  const reported = Array.isArray(data?.blocking_reasons)
    ? data.blocking_reasons.filter(key => typeof key === 'string') : []
  const checks = data?.checks
  const complete = keys => keys.every(key => typeof checks?.[key] === 'boolean')
  const failed = keys => keys.filter(key => reported.includes(key) || checks?.[key] === false)
  const paper = failed(paperChecks)
  const live = [...new Set([...failed(brokerChecks), ...reported.filter(key => !paperChecks.includes(key))])]
  const swing = data?.swing_oos_ready === true && checks?.swing_15d_oos_validated === true
    && !paper.includes('swing_15d_oos_validated')
  const available = typeof data?.paper_ready === 'boolean' && typeof data?.swing_oos_ready === 'boolean'
    && complete(paperChecks)
  const paperReady = available && data.paper_ready === true && swing && !paper.length
  const liveReady = paperReady && data.live_capital_ready === true && complete(brokerChecks)
    && Array.isArray(data.blocking_reasons) && !live.length
  const label = liveReady ? 'LIVE READY' : paperReady ? 'PAPER READY'
    : data?.paper_ready === false || paper.length || data?.swing_oos_ready === false
      ? 'PAPER BLOCKED' : 'READINESS UNAVAILABLE'
  return { label, paperReady, liveReady, swing, paper, live }
}
