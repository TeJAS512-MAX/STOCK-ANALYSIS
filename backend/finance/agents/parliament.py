from __future__ import annotations
from typing import Dict, Any, List
from pydantic import BaseModel
from schemas.finance import LiquidityWormhole, MoneyPhysicsState
from finance.physics.singularity import SingularityPrediction

class DebateArgument(BaseModel):
    agent_name: str
    stance: str  # SUPPORT, CAUTION, OPPOSE, CONDITIONAL
    argument: str
    evidence_metric: str

class DebateTranscript(BaseModel):
    round_number: int
    arguments: List[DebateArgument]
    consensus_verdict: str
    confidence_score: float

class AdversarialDebateParliament:
    """
    Tier 2: Adversarial Debate Parliament
    5 distinct agents debate proposed actions to guarantee multi-perspective rigor.
    """

    @classmethod
    def deliberate(
        cls,
        wormhole: LiquidityWormhole,
        singularity: SingularityPrediction,
        physics: MoneyPhysicsState
    ) -> DebateTranscript:
        projected_runway = round(physics.estimated_runway_days + wormhole.runway_days_restored, 1)
        apr = float(wormhole.effective_apr_annualized or 0.0)
        default_prob = float(singularity.probability_of_default or 0.0)
        cost_ratio = (wormhole.total_net_cost / max(1.0, wormhole.gross_liquidity_created)) * 100.0

        opt_stance = "SUPPORT" if projected_runway >= 21.0 else "CONDITIONAL"
        pess_stance = "OPPOSE" if apr > 36.0 or cost_ratio > 6.0 else ("CAUTION" if wormhole.total_net_cost > 0 else "SUPPORT")
        risk_stance = "SUPPORT" if default_prob >= 0.35 or singularity.singularity_depth > 0 else "CONDITIONAL"
        causal_stance = "SUPPORT" if wormhole.runway_days_restored > 0 else "CAUTION"
        behav_stance = "SUPPORT" if apr <= 24.0 else "CAUTION"

        args = [
            DebateArgument(
                agent_name="Optimist (Growth & Relationships)",
                stance=opt_stance,
                argument=(
                    f"Wormhole injects ₹{wormhole.gross_liquidity_created:,.2f} into operations, "
                    f"restoring +{wormhole.runway_days_restored:.1f} days of runway (projected {projected_runway:.1f}d) "
                    f"while avoiding hostile collection friction."
                ),
                evidence_metric=f"Runway shifts {physics.estimated_runway_days:.1f}d -> {projected_runway:.1f}d",
            ),
            DebateArgument(
                agent_name="Pessimist (Stress Tester)",
                stance=pess_stance,
                argument=(
                    f"Total financing/rebate cost is ₹{wormhole.total_net_cost:,.2f} "
                    f"({cost_ratio:.2f}% of gross inflow; {apr:.1f}% annualized APR)."
                ),
                evidence_metric=f"Cost ₹{wormhole.total_net_cost:,.2f} ({apr:.1f}% APR)",
            ),
            DebateArgument(
                agent_name="RiskOfficer (Insolvency Guardian)",
                stance=risk_stance,
                argument=(
                    f"Singularity default risk is {default_prob * 100:.0f}% with ₹{singularity.singularity_depth:,.2f} deficit. "
                    f"Securing tax compliance before {singularity.event_horizon_date.strftime('%d %b')} protects operations."
                ),
                evidence_metric=f"GST Singularity Depth: ₹{singularity.singularity_depth:,.2f}",
            ),
            DebateArgument(
                agent_name="CausalPurist (do-calculus Auditor)",
                stance=causal_stance,
                argument=(
                    f"Causal intervention reduces working-capital viscosity ({physics.viscosity_index:.2f}) "
                    f"by accelerating settlement across {len(wormhole.steps)} liquidity step(s)."
                ),
                evidence_metric=f"{len(wormhole.steps)} causal intervention step(s)",
            ),
            DebateArgument(
                agent_name="BehavioralEconomist (Incentive Architect)",
                stance=behav_stance,
                argument=(
                    f"Structured rebate/factoring framing with {cost_ratio:.2f}% cost keeps buyer/lender "
                    f"incentives aligned for near-term clearing."
                ),
                evidence_metric=f"Effective rebate/cost share: {cost_ratio:.2f}%",
            ),
        ]

        supports = sum(1 for a in args if a.stance == "SUPPORT")
        cautions = sum(1 for a in args if a.stance in ("CAUTION", "CONDITIONAL"))
        opposes = sum(1 for a in args if a.stance == "OPPOSE")
        approved = supports >= 3 and opposes == 0 and projected_runway >= 21.0
        status_label = "APPROVED" if approved else ("CONDITIONAL" if opposes == 0 else "REJECTED")
        confidence = round(max(0.50, min(0.96, 0.55 + (supports - opposes) * 0.08)), 2)

        verdict = (
            f"Parliament Consensus: {status_label} ({supports} Support, {cautions} Caution/Conditional, {opposes} Oppose). "
            f"Target GST deficit ₹{singularity.singularity_depth:,.2f} ahead of {singularity.event_horizon_date.strftime('%d %b')}."
        )

        return DebateTranscript(
            round_number=1,
            arguments=args,
            consensus_verdict=verdict,
            confidence_score=confidence,
        )
