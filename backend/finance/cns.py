from __future__ import annotations
from datetime import date, timedelta, datetime
from typing import Dict, Any, List, Optional
import uuid
import re

from schemas.finance import (
    AetherPravahState, Invoice, Customer, Supplier, Obligation,
    GSTLiabilitySnapshot, GSTHorizonAssessment, MoneyPhysicsState, MoneyHealthGenome,
    CashBridgePlan, RupeePacket, BusinessProfile
)
from finance.physics.engine import MoneyPhysicsEngine
from finance.gst_plan import build_cash_bridge, evaluate_gst_horizon
from finance.causal.graph import CausalSpacetimeGraph
from finance.causal.simulator import CounterfactualSimulator
from finance.agents.sensors import ActiveSensorSwarm, SensorExtractionResult
from finance.agents.specialists import (
    InvoiceForgeSpecialist, GSTAccrualGuardian,
    CollectionPsychologist, TaxVaultKeeper
)
from finance.agents.meta_evolution import MetaEvolutionChamber
from finance.assistant import FinanceAssistant
from data.finance_archetypes import (
    create_user_custom_business,
    generate_bharat_steel_data,
    generate_vastrakala_data,
    generate_nexus_pulse_data
)

class CentralNervousSystem:
    """
    AetherPravah Central Nervous System:
    Coordinates the dynamic user financial twin, routing all sensory inputs
    through the Causal Spacetime Substrate and AI Finance Assistant.
    """

    def __init__(self):
        self.current_date = date(2026, 11, 16)
        self.state: AetherPravahState = generate_bharat_steel_data(self.current_date)
        self.graph = CausalSpacetimeGraph()
        self.meta_evolution = MetaEvolutionChamber()
        self.assistant = FinanceAssistant(self)
        self.sync_graph()

    def set_user_profile(
        self,
        company_name: str,
        owner_name: str = "Business Owner",
        business_type: str = "General Business",
        city: str = "Mumbai, Maharashtra",
        gstin: str = "27AAACU1234M1Z5",
        bank_cash: Optional[float] = None,
        tax_vault: Optional[float] = None,
        monthly_burn: Optional[float] = None
    ) -> AetherPravahState:
        """Sets or updates the user's custom business profile."""
        self.state.business.name = company_name
        self.state.business.owner_name = owner_name
        self.state.business.archetype = business_type
        self.state.business.city = city
        self.state.business.gstin = gstin
        
        if bank_cash is not None:
            old_cash = self.state.physics_state.bank_cash
            diff = float(bank_cash) - old_cash
            self.state.physics_state.bank_cash = float(bank_cash)
            self.state.physics_state.total_rupees_conserved += diff
            for p in self.state.rupee_packets:
                if p.current_location == "BANK_AVAILABLE":
                    p.amount = float(bank_cash)
                    break
        if tax_vault is not None:
            self.state.physics_state.tax_vault_balance = float(tax_vault)
            self.state.gst_snapshot.tax_vault_reserved = float(tax_vault)
            self.state.gst_snapshot.tax_deficit = max(0.0, self.state.gst_snapshot.net_gst_cash_payable - float(tax_vault))
            for p in self.state.rupee_packets:
                if p.current_location == "TAX_VAULT":
                    p.amount = float(tax_vault)
                    break
        if monthly_burn is not None:
            self.state.business.monthly_burn_rate = float(monthly_burn)

        self.recompute_physics_and_genome()
        self.sync_graph()
        return self.state

    def reset_user_business(
        self,
        company_name: str = "Apex Solutions Enterprise",
        owner_name: str = "Business Owner",
        business_type: str = "Trading & Services",
        city: str = "Mumbai, Maharashtra",
        gstin: str = "27AAACU1234M1Z5",
        bank_cash: float = 350000.0,
        tax_vault: float = 25000.0,
        monthly_burn: float = 80000.0,
        use_live_date: bool = True,
    ) -> AetherPravahState:
        """Resets the state to a clean user-defined business ledger with zero mock invoices."""
        from data.finance_archetypes import create_user_custom_business
        if use_live_date:
            self.current_date = date.today()
        self.state = create_user_custom_business(
            company_name=company_name,
            owner_name=owner_name,
            business_type=business_type,
            city=city,
            gstin=gstin,
            bank_cash=bank_cash,
            tax_vault=tax_vault,
            monthly_burn=monthly_burn,
            today=self.current_date
        )
        self.recompute_physics_and_genome()
        self.sync_graph()
        return self.state

    def add_custom_invoice(self, customer_name: str, base_amount: float, gst_rate: float = 0.18, due_days: int = 30) -> Invoice:
        """Adds a real customer invoice, accruing GST and adding to receivables."""
        cust = next((c for c in self.state.customers if customer_name.lower() in c.name.lower()), None)
        if not cust:
            cust = Customer(
                name=customer_name,
                gstin=f"27AAAC{abs(hash(customer_name)) % 9000 + 1000}M1Z",
                industry="Commercial Client",
                payment_behavior_score=75.0,
                psychological_profile="PROMPT_PAYER",
                typical_delay_days=15,
                optimal_chasing_channel="WHATSAPP_GENTLE"
            )
            self.state.customers.append(cust)

        inv_count = len(self.state.invoices) + 1
        inv_num = f"INV-2026-{inv_count:03d}"
        gst_amt = round(base_amount * gst_rate, 2)
        total_amt = round(base_amount + gst_amt, 2)
        due = self.current_date + timedelta(days=due_days)

        new_inv = Invoice(
            invoice_number=inv_num,
            customer_id=cust.id,
            customer_name=cust.name,
            issue_date=self.current_date,
            due_date=due,
            base_amount=base_amount,
            gst_rate=gst_rate,
            gst_amount=gst_amt,
            total_amount=total_amt,
            amount_paid=0.0,
            status="ISSUED",
            gst_filing_period=self.current_date.strftime("%Y-%m"),
            itc_eligible=True,
            delay_prediction_days=float(cust.typical_delay_days)
        )

        self.state.invoices.append(new_inv)
        cust.total_outstanding += total_amt

        # Statutory GST Accrual: Output GST increases immediately on billing!
        self.state.gst_snapshot.output_gst_gross += gst_amt
        self.state.gst_snapshot.gst_on_unpaid_invoices += gst_amt
        self.state.gst_snapshot.net_gst_cash_payable = max(0.0, self.state.gst_snapshot.output_gst_gross - self.state.gst_snapshot.input_tax_credit_booked)
        self.state.gst_snapshot.tax_deficit = max(0.0, self.state.gst_snapshot.net_gst_cash_payable - self.state.physics_state.tax_vault_balance)

        self.recompute_physics_and_genome()
        self.sync_graph()
        return new_inv

    def add_custom_obligation(self, name: str, amount: float, due_days: int = 15, category: str = "OPERATIONAL_EXPENSE") -> Obligation:
        """Adds a real operational expense, loan EMI, or vendor payable."""
        due = self.current_date + timedelta(days=due_days)
        obl_type = "BANK_EMI" if "emi" in name.lower() or "loan" in name.lower() else ("OFFICE_RENT" if "rent" in name.lower() else "VENDOR_PAYABLE")

        obl = Obligation(
            name=name,
            obligation_type=obl_type,
            amount=amount,
            due_date=due,
            priority=1 if obl_type in ("BANK_EMI", "OFFICE_RENT") else 2,
            is_negotiable=False
        )
        self.state.obligations.append(obl)
        self.recompute_physics_and_genome()
        self.sync_graph()
        return obl

    def record_customer_payment(self, customer_name: str, amount: float) -> Dict[str, Any]:
        """Records payment received from customer, depositing liquid bank cash."""
        self.state.physics_state.bank_cash += amount

        matched_inv = None
        for inv in self.state.invoices:
            if inv.status != "PAID" and (not customer_name or customer_name.lower() in inv.customer_name.lower()):
                unpaid = inv.unpaid_cash
                paid_now = min(unpaid, amount)
                inv.amount_paid += paid_now
                if inv.unpaid_cash <= 0:
                    inv.status = "PAID"
                else:
                    inv.status = "PARTIALLY_PAID"
                matched_inv = inv
                break

        cust = next((c for c in self.state.customers if customer_name.lower() in c.name.lower()), None)
        if cust:
            cust.total_outstanding = max(0.0, cust.total_outstanding - amount)

        self.recompute_physics_and_genome()
        self.sync_graph()
        return {
            "amount": amount,
            "customer": customer_name,
            "new_bank_cash": self.state.physics_state.bank_cash,
            "invoice": matched_inv.invoice_number if matched_inv else None
        }

    def update_bank_cash(self, amount: float) -> float:
        """Updates bank cash reserves directly."""
        self.state.physics_state.bank_cash = float(amount)
        self.recompute_physics_and_genome()
        self.sync_graph()
        return self.state.physics_state.bank_cash

    def set_archetype(self, archetype_id: str) -> AetherPravahState:
        if archetype_id == "VASTRAKALA":
            self.current_date = date(2026, 11, 16)
            self.state = generate_vastrakala_data(self.current_date)
        elif archetype_id == "NEXUS_PULSE":
            self.current_date = date(2026, 11, 16)
            self.state = generate_nexus_pulse_data(self.current_date)
        elif archetype_id == "STEEL_TRADER":
            self.current_date = date(2026, 11, 16)
            self.state = generate_bharat_steel_data(self.current_date)
        else:
            self.current_date = date.today()
            self.state = create_user_custom_business(
                company_name=archetype_id,
                today=self.current_date
            )

        self.sync_graph()
        return self.state

    def sync_graph(self):
        """Re-synchronizes the Causal Spacetime Graph with current physical state."""
        self.graph.build_from_state(
            bank_cash=self.state.physics_state.bank_cash,
            tax_vault=self.state.physics_state.tax_vault_balance,
            invoices=self.state.invoices,
            customers=self.state.customers,
            suppliers=self.state.suppliers,
            obligations=self.state.obligations,
            gst_snapshot=self.state.gst_snapshot
        )
        viz = self.graph.export_graph_visualization()
        self.state.causal_nodes = [n for n in self.graph.nodes_data.values()]
        self.state.causal_edges = self.graph.edges_data

    def assess_gst_horizon(self) -> GSTHorizonAssessment:
        return evaluate_gst_horizon(
            current_date=self.current_date,
            bank_cash=self.state.physics_state.bank_cash,
            tax_vault_balance=self.state.physics_state.tax_vault_balance,
            invoices=self.state.invoices,
            obligations=self.state.obligations,
            gst_snapshot=self.state.gst_snapshot,
        )

    def recompute_physics_and_genome(self):
        horizon = self.assess_gst_horizon()

        # Calculate new physics
        burn = getattr(self.state.business, "monthly_burn_rate", None)
        if not burn or burn <= 0:
            burn = 240000.0 if self.state.business.archetype == "STEEL_TRADER" else (180000.0 if self.state.business.archetype == "GARMENT_MANUFACTURER" else 100000.0)
        self.state.physics_state = MoneyPhysicsEngine.calculate_state(
            current_date=self.current_date,
            bank_cash=self.state.physics_state.bank_cash,
            tax_vault=self.state.physics_state.tax_vault_balance,
            invoices=self.state.invoices,
            obligations=self.state.obligations,
            gst_snapshot=self.state.gst_snapshot,
            rupee_packets=self.state.rupee_packets,
            monthly_burn_rate=burn
        )

        # Update Genome score
        if horizon.is_shortfall_imminent:
            score = max(20, int(75 - (horizon.cash_shortfall_depth / 8000.0)))
            trajectory = "CRITICAL_SHORTFALL" if horizon.severity == "CRITICAL" else "DECAYING_WARNING"
        else:
            score = min(96, int(60 + (self.state.physics_state.bank_cash / 15000.0)))
            trajectory = "EVOLVING_THRIVING" if score > 80 else "STABLE_BALANCED"

        self.state.genome.overall_score = score
        self.state.genome.trajectory = trajectory
        self.state.gst_snapshot.shortfall_risk_score = horizon.probability_of_default
        self.sync_graph()

    def process_user_message(
        self,
        message: str,
        attached_image_filename: Optional[str] = None,
        attached_image_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """
        Processes any user message or multimodal upload and returns the
        strict 5-part protective response format.
        """
        # Tier 0: Sensing
        if attached_image_filename:
            sensor_res = ActiveSensorSwarm.parse_invoice_image_ocr(
                attached_image_filename, image_bytes=attached_image_bytes
            )
        else:
            sensor_res = ActiveSensorSwarm.parse_natural_language_or_voice(message)

        horizon = self.assess_gst_horizon()
        q_raw = message.strip()

        # Check AI Finance Assistant first for text prompts (never override OCR uploads)
        if not attached_image_filename:
            routed = self.assistant.try_answer(message)
            if routed is not None:
                return routed

        # Handle Invoice Creation
        if sensor_res.intent == "CREATE_INVOICE":
            data = sensor_res.extracted_data
            cust_name = data.get("customer_name", "Reliance Infra Projects Ltd")
            
            # Find or create customer
            cust = next((c for c in self.state.customers if cust_name.lower() in c.name.lower()), None)
            if not cust:
                cust = Customer(
                    name=cust_name,
                    gstin="27AAACR9999M1Z1",
                    industry="B2B Commercial",
                    payment_behavior_score=65.0,
                    psychological_profile="BUREAUCRATIC_ENTERPRISE",
                    typical_delay_days=30,
                    optimal_chasing_channel="WHATSAPP_GENTLE"
                )
                self.state.customers.append(cust)

            base = float(data.get("base_amount", 250000.0))
            gst_rate = float(data.get("gst_rate", 0.18))
            new_inv, new_packets = InvoiceForgeSpecialist.create_invoice(
                customer=cust,
                base_amount=base,
                gst_rate=gst_rate,
                due_days=30,
                current_date=self.current_date
            )

            self.state.invoices.append(new_inv)
            self.state.rupee_packets.extend(new_packets)

            # Update GST snapshot: invoice instantly adds to accrued output GST!
            self.state.gst_snapshot.output_gst_gross += new_inv.gst_amount
            self.state.gst_snapshot.gst_on_unpaid_invoices += new_inv.gst_amount
            self.state.gst_snapshot.net_gst_cash_payable += new_inv.gst_amount
            self.state.gst_snapshot.tax_deficit += new_inv.gst_amount

            self.recompute_physics_and_genome()
            updated_horizon = self.assess_gst_horizon()

            bridge = build_cash_bridge(
                current_date=self.current_date,
                horizon=updated_horizon,
                bank_cash=self.state.physics_state.bank_cash,
                tax_vault_balance=self.state.physics_state.tax_vault_balance,
                invoices=self.state.invoices,
                customers=self.state.customers,
                obligations=self.state.obligations,
                gst_snapshot=self.state.gst_snapshot
            )
            if bridge:
                self.state.active_cash_bridges = [bridge]

            # 5-Part Response
            summary = (
                f"**Invoice #{new_inv.invoice_number} created successfully for {new_inv.customer_name}** (₹{new_inv.total_amount:,.2f} total, ₹{new_inv.gst_amount:,.2f} GST). "
                f"Statutory note: Under Indian GST accrual rules, this ₹{new_inv.gst_amount:,.2f} tax liability accrues immediately and must be settled by the 20th."
            )
            numbers = (
                f"- Base: ₹{new_inv.base_amount:,.2f} | GST (18%): ₹{new_inv.gst_amount:,.2f}\n"
                f"- New Net GST Payable on 20th: ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
                f"- Available Bank Cash: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                f"- Immediate Statutory Deficit: ₹{self.state.gst_snapshot.tax_deficit:,.2f}\n"
                f"- Shortfall Risk: {updated_horizon.probability_of_default * 100:.0f}%"
            )
            causal = (
                f"Because GST is levied on accrual (bill creation date) rather than cash collection, "
                f"issuing this invoice added ₹{new_inv.gst_amount:,.2f} to your GSTR-3B obligation while {cust.name} takes ~{cust.typical_delay_days} days to pay."
            )
            actions = [
                "Activate Cash Bridge (2% prompt discount + Tax Vault allocation)",
                f"Auto-reserve 18% (₹{new_inv.gst_amount:,.2f}) into Tax Vault upon receipt",
                f"Send scheduled reminder to {cust.name}"
            ]
            counterfactual = (
                f"If unaddressed: On the 20th of the month, net GST due is ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} with Section 50 interest risk at 18% p.a."
            )

            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": updated_horizon.model_dump(),
                "cash_bridge": bridge.model_dump() if bridge else None,
                "state": self.state.model_dump()
            }

        # Handle Cash Bridge Execution
        if sensor_res.intent == "ACTIVATE_CASH_BRIDGE":
            if not self.state.active_cash_bridges:
                b = build_cash_bridge(
                    current_date=self.current_date,
                    horizon=horizon,
                    bank_cash=self.state.physics_state.bank_cash,
                    tax_vault_balance=self.state.physics_state.tax_vault_balance,
                    invoices=self.state.invoices,
                    customers=self.state.customers,
                    obligations=self.state.obligations,
                    gst_snapshot=self.state.gst_snapshot
                )
                if b:
                    self.state.active_cash_bridges = [b]

            if self.state.active_cash_bridges:
                active_b = self.state.active_cash_bridges[0]
                active_b.status = "EXECUTED"
                net_inflow = active_b.gross_liquidity_created - active_b.total_net_cost

                needed_tax = max(0.0, self.state.gst_snapshot.net_gst_cash_payable - self.state.physics_state.tax_vault_balance)
                tax_fill = min(needed_tax, net_inflow * 0.45)
                bank_add = net_inflow - tax_fill

                self.state.physics_state.tax_vault_balance += tax_fill
                self.state.physics_state.bank_cash += bank_add
                self.state.gst_snapshot.tax_vault_reserved += tax_fill
                self.state.gst_snapshot.tax_deficit = max(0.0, self.state.gst_snapshot.net_gst_cash_payable - self.state.gst_snapshot.tax_vault_reserved)

                self.state.rupee_packets.append(RupeePacket(
                    amount=net_inflow,
                    source_entity=active_b.title,
                    current_location="BANK_AVAILABLE",
                    causal_history=["Settled via Receivables Cash Bridge"]
                ))

                for inv in self.state.invoices:
                    if inv.status in ("ISSUED", "OVERDUE"):
                        inv.status = "PAID"
                        inv.amount_paid = inv.total_amount
                        break

                self.recompute_physics_and_genome()
                post_horizon = self.assess_gst_horizon()

                summary = (
                    f"**Cash Bridge Executed.** Unlocked ₹{active_b.gross_liquidity_created:,.2f} "
                    f"(net ₹{net_inflow:,.2f} after discount costs of ₹{active_b.total_net_cost:,.2f}) ahead of GSTR-3B."
                )
                numbers = (
                    f"- Cash Unlocked: ₹{active_b.gross_liquidity_created:,.2f} (Effective APR: {active_b.effective_apr_annualized}%)\n"
                    f"- Tax Vault Secured: ₹{self.state.physics_state.tax_vault_balance:,.2f} / ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
                    f"- New Bank Balance: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                    f"- Operating Runway: {self.state.physics_state.estimated_runway_days:.1f} Days (+{active_b.runway_days_restored:.1f}d restored)\n"
                    f"- Health Score: {self.state.genome.overall_score}/100 ({self.state.genome.trajectory})"
                )
                due_label = post_horizon.event_horizon_date.strftime("%d %b")
                causal = (
                    f"Executing {len(active_b.steps)} bridge step(s) compressed receivable collection timing and "
                    f"restored cash ahead of {due_label}, protecting statutory GST settlement."
                )
                first_payer = next((inv.customer_name for inv in self.state.invoices if inv.status == "PAID"), self.state.business.name)
                actions = [
                    f"Monitor incoming settlement confirmation from {first_payer}",
                    f"Tax Vault reserved: ₹{self.state.physics_state.tax_vault_balance:,.2f} toward ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} GSTR-3B due {due_label}",
                    f"Monitor {self.state.physics_state.estimated_runway_days:.1f}-day cash runway across upcoming obligations",
                ]
                counterfactual = (
                    "Without early settlement, statutory GSTR-3B shortfall exposes the business to 18% p.a. GST interest."
                )

                return {
                    "plain_language_summary": summary,
                    "exact_numbers": numbers,
                    "causal_explanation": causal,
                    "top_recommended_actions": actions,
                    "what_if_ignore": counterfactual,
                    "gst_horizon": post_horizon.model_dump(),
                    "cash_bridge": active_b.model_dump(),
                    "state": self.state.model_dump()
                }

        # Simulate Delay
        if sensor_res.intent == "SIMULATE_DELAY":
            for inv in self.state.invoices:
                if inv.status in ("ISSUED", "OVERDUE"):
                    inv.delay_prediction_days += 30.0
                    inv.status = "CRITICAL_TRAP"
            self.recompute_physics_and_genome()
            post_horizon = self.assess_gst_horizon()
            b = build_cash_bridge(
                current_date=self.current_date,
                horizon=post_horizon,
                bank_cash=self.state.physics_state.bank_cash,
                tax_vault_balance=self.state.physics_state.tax_vault_balance,
                invoices=self.state.invoices,
                customers=self.state.customers,
                obligations=self.state.obligations,
                gst_snapshot=self.state.gst_snapshot
            )
            self.state.active_cash_bridges = [b] if b else []

            summary = (
                f"**Customer Delay Simulated (+30 Days).** "
                f"Liquidity friction rose to {self.state.physics_state.viscosity_index:.2f} with ₹{self.state.physics_state.pending_receivables:,.2f} pending."
            )
            numbers = (
                f"- Friction Index: {self.state.physics_state.viscosity_index:.2f}\n"
                f"- Horizon Cash Shortfall: ₹{post_horizon.cash_shortfall_depth:,.2f}\n"
                f"- Current Bank Cash: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                f"- Health Score: {self.state.genome.overall_score}/100"
            )
            due_label = post_horizon.event_horizon_date.strftime("%d %b")
            causal = (
                f"Delays extended past the statutory {due_label} tax deadline widened the gap between tax outflow and cash inflow."
            )
            actions = [
                "Activate Cash Bridge immediately",
                "Trigger phone outreach with 2% prompt-payment discount",
                "Evaluate invoice factoring on TReDS portal"
            ]
            counterfactual = (
                f"If ignored, cash balance dips to shortfall on {post_horizon.event_horizon_date.strftime('%d %b')}."
            )
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": post_horizon.model_dump(),
                "cash_bridge": b.model_dump() if b else None,
                "state": self.state.model_dump()
            }

        # Query: Receivables / Debtors ("who owes me money?")
        if sensor_res.intent == "QUERY_RECEIVABLES":
            unpaid_invoices = sorted(
                [inv for inv in self.state.invoices if inv.status != "PAID"],
                key=lambda inv: inv.unpaid_cash,
                reverse=True,
            )
            total_unpaid = sum(inv.unpaid_cash for inv in unpaid_invoices)
            due_label = horizon.event_horizon_date.strftime("%d %b")
            top_bullets = "\n".join(
                f"• **{inv.customer_name}**: ₹{inv.unpaid_cash:,.2f} (Est. delay: {inv.delay_prediction_days:.0f}d, Due: {inv.due_date.strftime('%d %b')}, {inv.status})"
                for inv in unpaid_invoices[:5]
            ) or "• No unpaid invoices on ledger."
            summary = (
                f"📊 **You have ₹{total_unpaid:,.2f} in outstanding receivables** across {len(unpaid_invoices)} unpaid invoice(s).\n\n"
                f"{top_bullets}\n\n"
                f"₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f} in statutory GST has accrued on unpaid bills toward the {due_label} deadline."
            )
            top_risk_str = (
                ", ".join(f"{inv.customer_name} (₹{inv.unpaid_cash:,.0f})" for inv in unpaid_invoices[:2])
                if unpaid_invoices
                else "None"
            )
            numbers = (
                f"- Total Unpaid Receivables: ₹{total_unpaid:,.2f}\n"
                f"- GST Accrued on Unpaid Invoices: ₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f}\n"
                f"- Primary Risk Receivables: {top_risk_str}"
            )
            causal = (
                "Customer payment delays increase working-capital viscosity to "
                f"{self.state.physics_state.viscosity_index:.2f}, while statutory GST accrues upon invoice issuance."
            )
            top_name = unpaid_invoices[0].customer_name if unpaid_invoices else "customers"
            actions = [
                f"Offer targeted early-settlement incentive to {top_name}" if unpaid_invoices else "Keep invoices synced on ledger",
                "Issue structured statutory payment follow-ups on overdue bills",
                "Reserve incoming receipts into the Tax Vault ahead of GSTR-3B",
            ]
            counterfactual = (
                f"If collections lag past {due_label}, working capital must cover ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} GST directly from bank reserves."
            )
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Query: Payables / Suppliers / Creditors ("who do I owe money to?")
        if sensor_res.intent == "QUERY_PAYABLES":
            total_supp = sum(s.total_payable for s in self.state.suppliers)
            total_obls = sum(o.amount for o in self.state.obligations)
            due_label = horizon.event_horizon_date.strftime("%d %b")
            supp_lines = "; ".join(
                f"{s.name}: ₹{s.total_payable:,.2f}" for s in self.state.suppliers[:3] if s.total_payable > 0
            ) or "None recorded"
            obl_lines = "; ".join(
                f"{o.name}: ₹{o.amount:,.2f} (Due {o.due_date.strftime('%d %b')})"
                for o in sorted(self.state.obligations, key=lambda x: x.due_date)[:3]
            ) or "None scheduled"

            summary = (
                f"💼 **Your upcoming liabilities total ₹{total_supp + total_obls:,.2f} (plus ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} net GST).**\n\n"
                f"1. **Suppliers ({len(self.state.suppliers)})**: {supp_lines}\n"
                f"2. **Obligations & EMIs ({len(self.state.obligations)})**: {obl_lines}\n"
                f"3. **Statutory GST**: ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} due {due_label}."
            )
            numbers = (
                f"- Supplier Payables: ₹{total_supp:,.2f}\n"
                f"- Scheduled Obligations: ₹{total_obls:,.2f}\n"
                f"- Net GST Cash Due ({due_label}): ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
                f"- Current Bank Cash: ₹{self.state.physics_state.bank_cash:,.2f}"
            )
            causal = "Prioritizing priority-1 EMIs and statutory tax liabilities preserves credit limits and filing standing."
            actions = [
                f"Prioritize priority-1 obligations ahead of {due_label}",
                "Reconcile supplier GSTR-2B credits before remittance",
                "Evaluate liquidity bridging if net deficit remains",
            ]
            counterfactual = "Missing priority-1 debt or statutory tax obligations incurs compounding interest and credit penalties."
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Query: Affordability / Capex ("can I afford a new machine / 5 lakh expense?")
        if sensor_res.intent == "QUERY_AFFORDABILITY":
            due_label = horizon.event_horizon_date.strftime("%d %b")
            deficit = float(horizon.cash_shortfall_depth)
            verdict_head = "PAUSE DISCRETIONARY CAPEX & EXPENSES." if deficit > 0 or self.state.physics_state.estimated_runway_days < 21 else "AFFORDABILITY WITHIN CURRENT CUSHION (MONITOR RUNWAY)."
            summary = (
                f"🛑 **Recommendation: {verdict_head}**\n\n"
                f"Your operational bank account holds ₹{self.state.physics_state.bank_cash:,.2f}, "
                f"while upcoming GSTR-3B tax due on {due_label} requires ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}. "
                f"Projected deficit at horizon is **₹{deficit:,.2f}** with {self.state.physics_state.estimated_runway_days:.1f}d runway."
            )
            numbers = (
                f"- Current Bank Cash: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                f"- Mandatory Tax Due ({due_label}): ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
                f"- Current Runway: {self.state.physics_state.estimated_runway_days:.1f} Days\n"
                f"- Liquidity Deficit: ₹{deficit:,.2f}"
            )
            causal = "Discretionary capex reduces cash available for statutory GST and priority debt commitments."
            actions = [
                f"Protect tax and obligation reserves ahead of {due_label}",
                "Accelerate overdue customer collections before committing capex",
                "Keep minimum 21-day operating buffer untouched",
            ]
            counterfactual = f"Unfunded capex while deficit is ₹{deficit:,.2f} risks payment bounce on {due_label}."
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Query: Explanation / Concept
        if sensor_res.intent == "QUERY_EXPLANATION":
            due_label = horizon.event_horizon_date.strftime("%d %b")
            summary = (
                f"**GST Accrual & Receivables Cash Bridge Explained:**\n\n"
                f"• **GST Accrual Rule**: Under Indian GST law, tax liability accrues on invoice issuance date, not cash receipt. "
                f"Currently ₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f} of GST on unpaid bills is due toward the {due_label} filing.\n\n"
                f"• **Cash Bridge Strategy**: Prompt-payment discounts, invoice factoring, and Tax Vault sweeps accelerate cash inflow."
            )
            numbers = (
                f"- GST Accrual on Unpaid Bills: ₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f}\n"
                f"- Money Health Score: {self.state.genome.overall_score}/100\n"
                f"- Next Statutory Horizon: {due_label} (GSTR-3B)"
            )
            causal = "The timing gap between invoice tax accrual and commercial buyer delays drives SME working-capital strain."
            actions = [
                "Use the Tax Vault to reserve GST share from incoming collections",
                "Monitor horizon deficits dynamically before the 20th filing date",
            ]
            counterfactual = "Tracking accrual vs cash collection avoids surprise GSTR-3B shortfalls."
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Query: Greeting ("Hi, hello, hey")
        if sensor_res.intent == "GREETING":
            summary = (
                f"Hello! Tracking live ledger and cash metrics for **{self.state.business.name}** "
                f"({len(self.state.invoices)} invoices, ₹{self.state.physics_state.bank_cash:,.2f} bank cash). "
                "Ask about receivables, payables, GST compliance, EMI affordability, or cash runway."
            )
            numbers = (
                f"- Business: {self.state.business.name} ({self.state.business.city})\n"
                f"- Bank Cash: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                f"- Unpaid Receivables: ₹{self.state.physics_state.pending_receivables:,.2f}\n"
                f"- Health Score: {self.state.genome.overall_score}/100"
            )
            causal = "Cashflow tracking monitors receivables, obligations, and tax liabilities."
            actions = [
                "Ask 'Who owes me money?'",
                "Type 'Create invoice for [Customer] [Amount]'",
                "Check 'How is my money?' for a live liquidity audit",
            ]
            counterfactual = "Regular ledger monitoring highlights cash bottlenecks early."
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Arbitrary Free-form Conversational Inquiry
        if sensor_res.intent == "CONVERSATIONAL_INQUIRY":
            due_label = horizon.event_horizon_date.strftime("%d %b")
            summary = (
                f"Financial snapshot for **{self.state.business.name}** (query: *\"{q_raw}\"*): "
                f"Bank cash is ₹{self.state.physics_state.bank_cash:,.2f}, pending receivables are ₹{self.state.physics_state.pending_receivables:,.2f}, "
                f"net GSTR-3B tax due on {due_label} is ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}, "
                f"and estimated runway is {self.state.physics_state.estimated_runway_days:.1f} days."
            )
            numbers = (
                f"- Query Evaluated: \"{q_raw}\"\n"
                f"- Bank Available Cash: ₹{self.state.physics_state.bank_cash:,.2f}\n"
                f"- Tax Liability ({due_label}): ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
                f"- Operating Runway: {self.state.physics_state.estimated_runway_days:.1f} Days\n"
                f"- Health Score: {self.state.genome.overall_score}/100 ({self.state.genome.trajectory})"
            )
            causal = (
                f"Liquidity velocity across your {len(self.state.invoices)} ledger invoice(s) and "
                f"{len(self.state.obligations)} obligation(s) determines coverage ahead of {due_label}."
            )
            actions = [
                "Review Cash Bridge options if horizon deficit > ₹0",
                "Review unpaid invoices by due date",
                "Ask specific cash, GST, EMI, or affordability questions",
            ]
            counterfactual = f"Unresolved cash deficits at {due_label} increase statutory GST interest exposure."
            return {
                "plain_language_summary": summary,
                "exact_numbers": numbers,
                "causal_explanation": causal,
                "top_recommended_actions": actions,
                "what_if_ignore": counterfactual,
                "gst_horizon": horizon.model_dump(),
                "cash_bridge": self.state.active_cash_bridges[0].model_dump() if self.state.active_cash_bridges else None,
                "state": self.state.model_dump()
            }

        # Default / Health Query
        if not self.state.active_cash_bridges and horizon.is_shortfall_imminent:
            b = build_cash_bridge(
                current_date=self.current_date,
                horizon=horizon,
                bank_cash=self.state.physics_state.bank_cash,
                tax_vault_balance=self.state.physics_state.tax_vault_balance,
                invoices=self.state.invoices,
                customers=self.state.customers,
                obligations=self.state.obligations,
                gst_snapshot=self.state.gst_snapshot
            )
            if b:
                self.state.active_cash_bridges = [b]

        b_active = self.state.active_cash_bridges[0] if self.state.active_cash_bridges else None
        due_label = horizon.event_horizon_date.strftime("%d %b")
        unpaid_list = [inv for inv in self.state.invoices if inv.status != "PAID"]
        delayed_names = ", ".join(inv.customer_name for inv in unpaid_list[:2]) or self.state.business.name

        summary = (
            f"**{self.state.business.name}** currently holds a **Money Health score of {self.state.genome.overall_score}/100** ({self.state.genome.trajectory}), "
            f"with a projected GST horizon on **{due_label}** (deficit: ₹{horizon.cash_shortfall_depth:,.2f})."
        )
        numbers = (
            f"- Liquid Bank Balance: ₹{self.state.physics_state.bank_cash:,.2f}\n"
            f"- Pending Receivables: ₹{self.state.physics_state.pending_receivables:,.2f}\n"
            f"- Statutory GST Due ({due_label}): ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f}\n"
            f"- GST Accrual on Unpaid Bills: ₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f}\n"
            f"- Immediate Cash Deficit at Horizon: ₹{horizon.cash_shortfall_depth:,.2f}\n"
            f"- Estimated Runway: {self.state.physics_state.estimated_runway_days:.1f} Days (90% Conf: {self.state.physics_state.confidence_interval_runway[0]} - {self.state.physics_state.confidence_interval_runway[1]} days)"
        )
        causal = (
            f"Unpaid invoices ({delayed_names}) generated ₹{self.state.gst_snapshot.gst_on_unpaid_invoices:,.2f} in statutory GST accrual "
            f"while cash remains in receivables; ₹{self.state.gst_snapshot.net_gst_cash_payable:,.2f} is due {due_label} vs ₹{self.state.physics_state.bank_cash:,.2f} liquid bank cash."
        )
        actions = [
            f"Authorize Cash Bridge: Unlocks ₹{b_active.gross_liquidity_created:,.2f}" if b_active else "Monitor Tax Vault auto-reserve",
            f"Follow up on {len(unpaid_list)} unpaid invoice(s) ahead of {due_label}",
            "Maintain 21-day runway minimum above tax obligations",
        ]
        counterfactual = (
            f"With no change by {due_label} ({horizon.days_to_event_horizon}d), projected tax/liquidity deficit is ₹{horizon.cash_shortfall_depth:,.2f}."
        )

        return {
            "plain_language_summary": summary,
            "exact_numbers": numbers,
            "causal_explanation": causal,
            "top_recommended_actions": actions,
            "what_if_ignore": counterfactual,
            "gst_horizon": horizon.model_dump(),
            "cash_bridge": b_active.model_dump() if b_active else None,
            "state": self.state.model_dump()
        }
