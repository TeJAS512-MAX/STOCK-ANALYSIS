import test from 'node:test'
import assert from 'node:assert/strict'
import { readinessView } from '../lib/readiness.mjs'

const checks = {
  emergency_kill_switch_clear: true, live_kill_rule_clear: true, swing_15d_oos_validated: true,
  deflated_sharpe_non_negative: true, monte_carlo_stress_passed: true,
  analytics_token_valid: true, trading_access_token_valid: true, live_broker_transport_ready: true,
}
const ok = { checks, blocking_reasons: [], paper_ready: true, swing_oos_ready: true, live_capital_ready: true }

test('both reported paper failures override readiness', () => {
  const reasons = ['swing_15d_oos_validated', 'deflated_sharpe_non_negative']
  const state = readinessView({ ...ok, paper_ready: false, swing_oos_ready: false,
    live_capital_ready: false, blocking_reasons: reasons,
    checks: { ...checks, swing_15d_oos_validated: false, deflated_sharpe_non_negative: false } })
  assert.equal(state.label, 'PAPER BLOCKED')
  assert.deepEqual(state.paper, reasons)
  assert.deepEqual(state.live, [])
  assert.equal(state.liveReady, false)
})

test('broker failure alone allows paper readiness', () => {
  const state = readinessView({ ...ok, live_capital_ready: false,
    checks: { ...checks, live_broker_transport_ready: false } })
  assert.equal(state.label, 'PAPER READY')
  assert.deepEqual(state.paper, [])
  assert.deepEqual(state.live, ['live_broker_transport_ready'])
})

test('inconsistent or incomplete data cannot authorize a ready badge', () => {
  assert.equal(readinessView(undefined).label, 'READINESS UNAVAILABLE')
  assert.equal(readinessView({ ...ok, checks: {} }).paperReady, false)
  assert.equal(readinessView({ ...ok, paper_ready: 'false' }).paperReady, false)
  assert.equal(readinessView({ ...ok, swing_oos_ready: false }).label, 'PAPER BLOCKED')
  assert.equal(readinessView({ ...ok, blocking_reasons: ['deflated_sharpe_non_negative'] }).paperReady, false)
  assert.equal(readinessView({ ...ok, live_capital_ready: 'true' }).liveReady, false)
  assert.equal(readinessView(ok).label, 'LIVE READY')
})
