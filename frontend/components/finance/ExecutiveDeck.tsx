"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import confetti from "canvas-confetti";
import {
  Send,
  Camera,
  Mic,
  Activity,
  AlertTriangle,
  Sparkles,
  TrendingUp,
  CheckCircle2,
  Copy,
  Check,
  Sliders,
  Calendar,
  ArrowUpRight,
  ArrowDownRight,
  RefreshCw,
  Calculator,
  FileText,
  Building2,
  PieChart,
  Users,
  AlertCircle,
  Edit3,
  X,
  Plus,
  LogOut,
} from "lucide-react";
import { UserAuthData } from "./LoginPage";
import { useAetherStore } from "@/lib/finance/store";
import {
  fetchForecastApi,
  fetchGstPlanApi,
  fetchLedgerApi,
  fetchEmiApi,
  fetchGstCalcApi,
  fetchProfitModelApi,
  resetProfileApi,
  fetchReminderApi,
} from "@/lib/finance/api";
import {
  ForecastResponse,
  GstPlanResponse,
  LedgerResponse,
  EmiResponse,
  GstCalcResponse,
  ProfitModelResponse,
  ForecastDayItem,
  ForecastEventItem,
  GstStepItem,
  LedgerDebtorItem,
  LedgerCreditorItem,
} from "@/lib/finance/types";
import { playUiSound } from "./AudioController";

function renderBoldMarkdown(text: string): React.ReactNode {
  return String(text || "")
    .split(/(\*\*[^*]+\*\*)/g)
    .map((part, idx) =>
      part.startsWith("**") && part.endsWith("**") ? (
        <strong key={idx} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      ) : (
        <React.Fragment key={idx}>{part}</React.Fragment>
      )
    );
}

// Helper for Indian Currency formatting
function fmtInr(num: number | undefined | null): string {
  if (num === undefined || num === null || isNaN(num)) return "₹0.00";
  return "₹" + Number(num).toLocaleString("en-IN", {
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
  });
}

function fmtCompact(num: number | undefined | null): string {
  if (num === undefined || num === null || isNaN(num)) return "₹0";
  const abs = Math.abs(num);
  const sign = num < 0 ? "-" : "";
  if (abs >= 10000000) return `${sign}₹${(abs / 10000000).toFixed(2)} Cr`;
  if (abs >= 100000) return `${sign}₹${(abs / 100000).toFixed(2)} L`;
  if (abs >= 1000) return `${sign}₹${(abs / 1000).toFixed(0)}k`;
  return `${sign}₹${abs.toFixed(0)}`;
}

interface ExecutiveDeckProps {
  user?: UserAuthData | null;
  onLogout?: () => void;
  onBackToMarket?: () => void;
}

export default function ExecutiveDeck({ user, onLogout, onBackToMarket }: ExecutiveDeckProps) {
  const init = useAetherStore((s) => s.init);
  const currentDate = useAetherStore((s) => s.currentDate);
  const state = useAetherStore((s) => s.state);
  const singularity = useAetherStore((s) => s.singularity);
  const candidates = useAetherStore((s) => s.candidates);
  const nodes = useAetherStore((s) => s.nodes);
  const edges = useAetherStore((s) => s.edges);
  const messages = useAetherStore((s) => s.messages);
  const isThinking = useAetherStore((s) => s.isThinking);

  const sendMessage = useAetherStore((s) => s.sendMessage);
  const activateWormhole = useAetherStore((s) => s.activateWormhole);
  const uploadInvoice = useAetherStore((s) => s.uploadInvoice);
  const saveUserProfile = useAetherStore((s) => s.saveUserProfile);

  // Profile Modal State
  const [showProfileModal, setShowProfileModal] = useState(false);
  const [profCompany, setProfCompany] = useState("");
  const [profOwner, setProfOwner] = useState("");
  const [profType, setProfType] = useState("Trading & Services");
  const [profCity, setProfCity] = useState("Mumbai, Maharashtra");
  const [profGstin, setProfGstin] = useState("27AAACU1234M1Z5");
  const [profCash, setProfCash] = useState(350000);
  const [profVault, setProfVault] = useState(35000);
  const [profBurn, setProfBurn] = useState(80000);

  // Mobile view toggle (between Chat and Tools on small screens)
  const [mobileTab, setMobileTab] = useState<"chat" | "tools">("chat");
  const [activeTab, setActiveTab] = useState<"forecast" | "gst" | "ledger" | "profit" | "genome">("forecast");

  // Chat input
  const [inputText, setInputText] = useState("");
  const [isVoiceRecording, setIsVoiceRecording] = useState(false);
  const [copiedDraftId, setCopiedDraftId] = useState<string | null>(null);

  // Tab 1: Forecast State
  const [delayDays, setDelayDays] = useState(0);
  const [discountPct, setDiscountPct] = useState(0);
  const [expenseCutPct, setExpenseCutPct] = useState(0);
  const [plannedSpend, setPlannedSpend] = useState(0);
  const [forecastData, setForecastData] = useState<ForecastResponse | null>(null);
  const [isForecastLoading, setIsForecastLoading] = useState(false);

  // Tab 2: GST Plan State
  const [gstPlanData, setGstPlanData] = useState<GstPlanResponse | null>(null);
  const [calcAmount, setCalcAmount] = useState(118000);
  const [calcRate, setCalcRate] = useState(18);
  const [calcMode, setCalcMode] = useState<"gross" | "net">("gross");
  const [calcResult, setCalcResult] = useState<GstCalcResponse | null>(null);

  // Tab 3: Ledger State
  const [ledgerSubTab, setLedgerSubTab] = useState<"debtors" | "creditors">("debtors");
  const [ledgerData, setLedgerData] = useState<LedgerResponse | null>(null);

  // Tab 4: Profit & Loan State
  const [monthlySalesInput, setMonthlySalesInput] = useState(1800000);
  const [cogsPctInput, setCogsPctInput] = useState(70);
  const [fixedCostInput, setFixedCostInput] = useState(80000);
  const [existingEmiInput, setExistingEmiInput] = useState(25000);
  const [loanPrincipal, setLoanPrincipal] = useState(1000000);
  const [loanRate, setLoanRate] = useState(11.0);
  const [loanTenure, setLoanTenure] = useState(36);
  const [emiResult, setEmiResult] = useState<EmiResponse | null>(null);
  const [profitData, setProfitData] = useState<ProfitModelResponse | null>(null);

  const chatEndRef = useRef<HTMLDivElement>(null);

  // Initial load
  useEffect(() => {
    init();
  }, [init]);

  // Sync profile fields from state when state updates
  useEffect(() => {
    if (state?.business) {
      setProfCompany(state.business.name || "");
      setProfOwner((state.business as any).owner_name || "Business Owner");
      setProfType(state.business.archetype || "Trading & Services");
      setProfCity(state.business.city || "Mumbai, Maharashtra");
      setProfGstin(state.business.gstin || "27AAACU1234M1Z5");
      setProfCash(state.physics_state?.bank_cash || 350000);
      setProfVault(state.physics_state?.tax_vault_balance || 35000);
      if (state.business.monthly_burn_rate > 0) {
        setProfBurn(state.business.monthly_burn_rate);
        setFixedCostInput(state.business.monthly_burn_rate);
      }
      setMonthlySalesInput(Math.max(500000, Math.round((state.physics_state?.bank_cash || 300000) * 6)));
    }
  }, [state]);

  // --- API LOADERS ---
  const loadForecast = useCallback(async () => {
    setIsForecastLoading(true);
    try {
      const data = await fetchForecastApi({
        delay_days: delayDays,
        discount_pct: discountPct,
        expense_cut_pct: expenseCutPct,
        planned_spend: plannedSpend,
      });
      setForecastData(data);
    } catch {
      // Graceful fallback
    } finally {
      setIsForecastLoading(false);
    }
  }, [delayDays, discountPct, expenseCutPct, plannedSpend]);

  const loadGstPlan = useCallback(async () => {
    try {
      const data = await fetchGstPlanApi();
      setGstPlanData(data);
    } catch {
      // Graceful fallback
    }
  }, []);

  const loadLedger = useCallback(async () => {
    try {
      const data = await fetchLedgerApi();
      setLedgerData(data);
    } catch {
      // Graceful fallback
    }
  }, []);

  const loadProfitModel = useCallback(async () => {
    try {
      const data = await fetchProfitModelApi(
        monthlySalesInput,
        cogsPctInput,
        fixedCostInput,
        existingEmiInput
      );
      setProfitData(data);
    } catch {
      // Graceful fallback
    }
  }, [monthlySalesInput, cogsPctInput, fixedCostInput, existingEmiInput]);

  const loadEmi = useCallback(async () => {
    try {
      const data = await fetchEmiApi(loanPrincipal, loanRate, loanTenure);
      setEmiResult(data);
    } catch {
      const monthlyRate = loanRate / 1200.0;
      const emi = (loanPrincipal * monthlyRate * Math.pow(1 + monthlyRate, loanTenure)) / (Math.pow(1 + monthlyRate, loanTenure) - 1);
      const totalPay = emi * loanTenure;
      setEmiResult({
        principal: loanPrincipal,
        rate_annual: loanRate,
        tenure_months: loanTenure,
        monthly_emi: Math.round(emi),
        total_interest: Math.round(totalPay - loanPrincipal),
        total_payment: Math.round(totalPay),
        verdict: {
          verdict: emi < 50000 ? "comfortable" : "stretched",
          text: `Monthly EMI is ${fmtInr(emi)}.`,
        },
      });
    }
  }, [loanPrincipal, loanRate, loanTenure]);

  const loadGstCalc = useCallback(async () => {
    try {
      const data = await fetchGstCalcApi(calcAmount, calcRate, calcMode);
      setCalcResult(data);
    } catch {
      let base: number;
      let gst: number;
      if (calcMode === "gross") {
        base = calcAmount / (1 + calcRate / 100.0);
        gst = calcAmount - base;
      } else {
        base = calcAmount;
        gst = calcAmount * (calcRate / 100.0);
      }
      setCalcResult({
        base: Math.round(base),
        gst: Math.round(gst),
        cgst: Math.round(gst / 2),
        sgst: Math.round(gst / 2),
        total: Math.round(base + gst),
      });
    }
  }, [calcAmount, calcRate, calcMode]);

  useEffect(() => {
    loadForecast();
    loadGstPlan();
    loadLedger();
    loadProfitModel();
    loadEmi();
    loadGstCalc();
  }, [state, loadForecast, loadGstPlan, loadLedger, loadProfitModel, loadEmi, loadGstCalc]);

  useEffect(() => {
    const t = setTimeout(() => {
      loadForecast();
    }, 250);
    return () => clearTimeout(t);
  }, [delayDays, discountPct, expenseCutPct, plannedSpend, loadForecast]);

  useEffect(() => {
    loadEmi();
  }, [loanPrincipal, loanRate, loanTenure, loadEmi]);

  useEffect(() => {
    loadGstCalc();
  }, [calcAmount, calcRate, calcMode, loadGstCalc]);

  useEffect(() => {
    if (chatEndRef.current) {
      chatEndRef.current.scrollTop = chatEndRef.current.scrollHeight;
    }
  }, [messages, isThinking]);

  // --- ACTIONS ---
  const handleSendMessage = async (textToSend?: string) => {
    const q = (textToSend || inputText).trim();
    if (!q) return;
    if (!textToSend) setInputText("");
    playUiSound("click");
    await sendMessage(q);
    loadForecast();
    loadGstPlan();
    loadLedger();
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!profCompany.trim()) return;
    playUiSound("click");
    await saveUserProfile({
      company_name: profCompany.trim(),
      owner_name: profOwner.trim() || "Business Owner",
      business_type: profType.trim() || "Trading & Services",
      city: profCity.trim() || "Mumbai, Maharashtra",
      gstin: profGstin.trim() || "27AAACU1234M1Z5",
      bank_cash: Number(profCash) || 300000,
      tax_vault: Number(profVault) || 30000,
      monthly_burn: Number(profBurn) || 80000,
    });
    setShowProfileModal(false);
    loadForecast();
    loadGstPlan();
    loadLedger();
  };

  const handleVoiceSimulation = () => {
    playUiSound("click");
    setIsVoiceRecording(true);
    setTimeout(() => {
      setIsVoiceRecording(false);
      handleSendMessage("How is my cash runway and what GST do I owe this month?");
    }, 2400);
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    playUiSound("click");
    uploadInvoice(file);
  };

  const handleLiquidityBridge = async () => {
    playUiSound("wormhole");
    confetti({
      particleCount: 120,
      spread: 70,
      origin: { y: 0.6 },
      colors: ["#10b981", "#22d3ee", "#f59e0b"],
    });
    await activateWormhole();
    loadForecast();
    loadGstPlan();
  };

  const handleResetBusiness = async () => {
    if (!confirm("Are you sure you want to reset to a clean slate? This will clear all sample transactions.")) return;
    try {
      await resetProfileApi();
      await init();
      loadForecast();
      loadGstPlan();
      loadLedger();
      loadProfitModel();
    } catch (err) {
      console.error(err);
    }
  };

  const copyToClipboard = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedDraftId(id);
    setTimeout(() => setCopiedDraftId(null), 2500);
  };

  const handleCopyInvoiceReminder = async (inv: LedgerDebtorItem) => {
    try {
      const res = await fetchReminderApi(inv.id);
      copyToClipboard(`ledger-${inv.id}`, res.reminder.message);
    } catch {
      const fallback = `Hi ${inv.customer_name} Team, gentle reminder regarding Invoice #${inv.invoice_number} for ${fmtInr(inv.amount)} due on ${inv.due_label}.`;
      copyToClipboard(`ledger-${inv.id}`, fallback);
    }
  };

  const displayDate = currentDate
    ? new Date(currentDate + "T00:00:00").toLocaleDateString("en-IN", {
        day: "2-digit",
        month: "short",
        year: "numeric",
      })
    : "Live Ledger";

  // Financial aggregates
  const invoiceReceivables = state?.invoices?.reduce(
    (sum, i) => sum + (i.unpaid_cash ?? Math.max(0, (i.total_amount || 0) - (i.cash_collected || 0))),
    0
  );
  const totalReceivables = state?.physics_state?.pending_receivables ?? invoiceReceivables ?? 0;
  const totalPayables = state?.obligations?.reduce((sum, o) => sum + (o.amount || 0), 0) || 0;
  const bankCash = state?.physics_state?.bank_cash || 0;
  const taxDue = state?.gst_snapshot?.net_gst_cash_payable || 0;
  const runwayDays = state?.physics_state?.estimated_runway_days || 0;

  const hasDeficit = singularity && singularity.severity !== "LOW" && singularity.days_to_event_horizon <= 10;
  const deficitAmount = singularity?.tax_vault_deficit || 0;

  return (
    <div className="h-full bg-[#070b14] text-slate-100 flex flex-col font-sans selection:bg-brand-500/30 overflow-hidden">
      
      {/* 1. TOP COMMAND BAR */}
      <header className="h-16 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md px-4 sm:px-6 flex items-center justify-between shrink-0 z-30">
        
        {/* Brand & User Company Profile */}
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-brand-500 to-accentcyan flex items-center justify-center font-bold text-white text-sm shadow-lg shadow-brand-500/20">
            AP
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-white text-base tracking-tight">
                {state?.business?.name || "My Business Enterprise"}
              </span>
              <button
                onClick={() => setShowProfileModal(true)}
                className="px-2 py-0.5 rounded-md text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 flex items-center gap-1 transition"
                title="Edit Company Profile"
              >
                <Edit3 className="w-3 h-3 text-accentcyan" />
                <span>Edit Profile</span>
              </button>
              <button
                onClick={handleResetBusiness}
                className="px-2 py-0.5 rounded-md text-[11px] font-medium bg-slate-900 hover:bg-rose-950/40 text-slate-400 hover:text-rose-300 border border-slate-800 hover:border-rose-800/40 flex items-center gap-1 transition"
                title="Reset to Clean Slate"
              >
                <RefreshCw className="w-3 h-3" />
                <span className="hidden sm:inline">Reset</span>
              </button>
            </div>
            <span className="text-[11px] text-slate-400 font-mono hidden sm:block">
              {(state?.business as any)?.owner_name || "Owner"} • {state?.business?.city || "India"} • GST: {state?.business?.gstin || "Active"}
            </span>
          </div>
        </div>

        {/* Live Business KPI Badges */}
        <div className="flex items-center gap-3">
          <div className="hidden md:flex items-center gap-3 text-xs font-mono">
            <div className="px-3 py-1 rounded-lg bg-black/40 border border-slate-800">
              <span className="text-slate-400 text-[10px] block uppercase">Bank Cash</span>
              <span className="text-white font-bold">{fmtCompact(bankCash)}</span>
            </div>
            <div className="px-3 py-1 rounded-lg bg-black/40 border border-slate-800">
              <span className="text-slate-400 text-[10px] block uppercase">Receivables</span>
              <span className="text-accentcyan font-bold">{fmtCompact(totalReceivables)}</span>
            </div>
            <div className="px-3 py-1 rounded-lg bg-black/40 border border-slate-800">
              <span className="text-slate-400 text-[10px] block uppercase">Payables</span>
              <span className="text-purple-400 font-bold">{fmtCompact(totalPayables)}</span>
            </div>
            <div className="px-3 py-1 rounded-lg bg-black/40 border border-slate-800">
              <span className="text-slate-400 text-[10px] block uppercase">GST Due (20th)</span>
              <span className="text-warningamber font-bold">{fmtCompact(taxDue)}</span>
            </div>
            <div className="px-3 py-1 rounded-lg bg-black/40 border border-slate-800">
              <span className="text-slate-400 text-[10px] block uppercase">Runway</span>
              <span className="text-brand-400 font-bold">{runwayDays.toFixed(1)}d</span>
            </div>
            <button
              type="button"
              onClick={() => setActiveTab("genome")}
              className="px-3 py-1 rounded-lg bg-black/40 hover:bg-slate-800/80 border border-brand-500/40 text-left transition"
              title="Inspect Money Health Genome & Causal Graph"
            >
              <span className="text-slate-400 text-[10px] block uppercase">Genome</span>
              <span className="text-brand-400 font-bold">{state?.genome?.overall_score ?? 0}/100</span>
            </button>
          </div>

          {/* Mobile Screen Toggle (Chat vs Tools) */}
          <div className="lg:hidden flex items-center bg-black/60 rounded-xl p-0.5 border border-slate-800 text-xs">
            <button
              onClick={() => {
                playUiSound("click");
                setMobileTab("chat");
              }}
              className={`px-3 py-1 rounded-lg font-medium transition ${
                mobileTab === "chat" ? "bg-brand-600 text-white font-semibold" : "text-slate-400"
              }`}
            >
              Chat
            </button>
            <button
              onClick={() => {
                playUiSound("click");
                setMobileTab("tools");
              }}
              className={`px-3 py-1 rounded-lg font-medium transition ${
                mobileTab === "tools" ? "bg-brand-600 text-white font-semibold" : "text-slate-400"
              }`}
            >
              Tools
            </button>
          </div>

          {/* User Badge & Logout */}
          <div className="flex items-center gap-2 pl-2 sm:border-l border-slate-800">
            {onBackToMarket && (
              <button
                type="button"
                onClick={onBackToMarket}
                className="px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-cyan-950/40 text-slate-300 hover:text-accentcyan text-xs font-medium border border-slate-800 hover:border-cyan-800/40 transition flex items-center gap-1.5"
                title="Back to Market Intelligence Dashboard"
              >
                <span className="hidden sm:inline">Market Intelligence</span>
              </button>
            )}
            <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-xl bg-slate-800/80 border border-slate-700/80 text-xs">
              <div className="w-5 h-5 rounded-full bg-brand-500/20 text-brand-400 font-bold flex items-center justify-center text-[10px]">
                {(user?.name || (state?.business as any)?.owner_name || "BO").slice(0, 2).toUpperCase()}
              </div>
              <span className="text-slate-200 font-medium">
                {user?.name || (state?.business as any)?.owner_name || "Business Owner"}
              </span>
            </div>
            {onLogout && (
              <button
                onClick={onLogout}
                className="px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-rose-950/40 text-slate-400 hover:text-rose-400 text-xs font-medium border border-slate-800 hover:border-rose-800/40 transition flex items-center gap-1.5"
                title="Sign Out of Account"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span className="hidden md:inline">Sign Out</span>
              </button>
            )}
          </div>
        </div>

      </header>

      {/* 2. PROMINENT GST ALERT STRIP (Only if tax deficit exists) */}
      {hasDeficit && deficitAmount > 0 && (
        <div className="bg-gradient-to-r from-dangerrose/20 via-warningamber/15 to-transparent border-b border-dangerrose/30 px-4 sm:px-6 py-2 flex items-center justify-between text-xs sm:text-sm">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-dangerrose animate-ping" />
            <AlertTriangle className="w-4 h-4 text-dangerrose shrink-0" />
            <span className="text-slate-200">
              <strong className="text-white font-semibold">GST Alert:</strong>{" "}
              {fmtInr(deficitAmount)} cash shortfall due on {gstPlanData?.due_label || "20th"}. Unpaid customer bills hold GST liability that must be paid in cash.
            </span>
          </div>
          <button
            onClick={handleLiquidityBridge}
            className="px-3 py-1 rounded-lg bg-brand-600 hover:bg-brand-500 text-white text-xs font-semibold transition shrink-0"
          >
            Bridge Cash
          </button>
        </div>
      )}

      {/* 3. MAIN WORKSPACE: DUAL-PANE (LEFT: AI CHAT ASSISTANT, RIGHT: ADVANCED FINANCE TOOLS) */}
      <div className="flex-1 flex min-h-0 overflow-hidden relative">
        
        {/* ============================================================== */}
        {/* PRIMARY CHAT EXPERIENCE: USER & AI FINANCE ASSISTANT (PLAIN)   */}
        {/* ============================================================== */}
        <main className={`w-full lg:w-[48%] xl:w-[45%] flex flex-col bg-slate-950/80 border-r border-slate-800/80 h-full overflow-hidden shrink-0 ${
          mobileTab === "tools" ? "hidden lg:flex" : "flex"
        }`}>
          
          {/* Top Quick Actions Bar: User enters information directly into chat */}
          <div className="p-3 border-b border-slate-800/80 bg-slate-900/60 flex items-center gap-2 overflow-x-auto no-scrollbar shrink-0 text-xs">
            <button
              onClick={() => setInputText("Add invoice for Reliance Infra ₹2,50,000 with 18% GST due in 30 days")}
              className="px-3 py-1.5 rounded-lg bg-brand-500/15 hover:bg-brand-500/25 text-brand-300 border border-brand-500/30 whitespace-nowrap transition flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>Add Invoice</span>
            </button>
            <button
              onClick={() => setInputText("Add expense monthly office rent ₹35,000 due in 10 days")}
              className="px-3 py-1.5 rounded-lg bg-purple-500/15 hover:bg-purple-500/25 text-purple-300 border border-purple-500/30 whitespace-nowrap transition flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>Add Expense</span>
            </button>
            <button
              onClick={() => setInputText("Received payment of ₹1,50,000 from Reliance")}
              className="px-3 py-1.5 rounded-lg bg-accentcyan/15 hover:bg-accentcyan/25 text-accentcyan border border-accentcyan/30 whitespace-nowrap transition flex items-center gap-1.5"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>Record Payment</span>
            </button>
            <button
              onClick={() => setInputText("My bank balance is ₹5,00,000")}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 whitespace-nowrap transition"
            >
              Update Bank Balance
            </button>
            <button
              type="button"
              onClick={() => handleSendMessage("How is my money?")}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 whitespace-nowrap transition"
            >
              How is my money?
            </button>
            <button
              type="button"
              onClick={() => handleSendMessage("Who owes me money?")}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 whitespace-nowrap transition"
            >
              Who owes me?
            </button>
            <button
              type="button"
              onClick={() => handleSendMessage("What GST do I owe this month?")}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 whitespace-nowrap transition"
            >
              What GST do I owe?
            </button>
            <button
              onClick={() => setInputText("Can I afford to buy new equipment for ₹2,00,000?")}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 whitespace-nowrap transition"
            >
              Can I afford spend?
            </button>
          </div>

          {/* Chat Message Scroll */}
          <div
            ref={chatEndRef}
            className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4 scroll-smooth"
          >
            {/* Welcome banner if no messages */}
            {messages.length === 0 && (
              <div className="p-5 rounded-2xl glass-card border border-slate-800 space-y-3">
                <div className="flex items-center gap-2 text-brand-400 font-semibold text-sm">
                  <Sparkles className="w-5 h-5" />
                  <span>Welcome to your Dedicated Finance AI Assistant</span>
                </div>
                <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                  I track all money movements for <strong>{state?.business?.name || "your company"}</strong>. Tell me in plain words whenever you:
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs font-mono">
                  <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-slate-300">
                    <strong className="text-brand-400 block mb-0.5">1. Issue an Invoice:</strong>
                    &quot;Add invoice for Tata ₹2,50,000 18% GST due in 30 days&quot;
                  </div>
                  <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-slate-300">
                    <strong className="text-purple-400 block mb-0.5">2. Add an Expense / EMI:</strong>
                    &quot;Add monthly rent ₹35,000 due in 10 days&quot;
                  </div>
                  <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-slate-300">
                    <strong className="text-accentcyan block mb-0.5">3. Record Payment Received:</strong>
                    &quot;Client Tata paid ₹1,50,000 today&quot;
                  </div>
                  <div className="p-2.5 rounded-lg bg-black/40 border border-slate-800 text-slate-300">
                    <strong className="text-warningamber block mb-0.5">4. Ask Any Financial Question:</strong>
                    &quot;What is my cash runway?&quot; or &quot;Who owes me?&quot;
                  </div>
                </div>
              </div>
            )}

            {/* Message Stream */}
            {messages.map((m) => {
              const isAi = m.sender === "ai";
              return (
                <div
                  key={m.id}
                  className={`flex flex-col ${isAi ? "items-start" : "items-end"} gap-1`}
                >
                  <div className="flex items-center gap-1.5 text-[10px] text-slate-400 px-1 font-mono">
                    <span>{isAi ? "AetherPravah AI" : (state?.business as any)?.owner_name || "You"}</span>
                    <span>•</span>
                    <span>{m.timestamp}</span>
                  </div>

                  <div
                    className={`max-w-[88%] rounded-2xl p-4 text-xs sm:text-sm leading-relaxed ${
                      isAi
                        ? "bg-slate-900/95 text-slate-200 border border-slate-800/90 shadow-lg"
                        : "bg-brand-600 text-white font-medium shadow-md shadow-brand-600/25"
                    }`}
                  >
                    {/* Main text content */}
                    <div className="whitespace-pre-line space-y-2">
                      {renderBoldMarkdown(m.text)}
                    </div>

                    {/* Rich Structured Cards */}
                    {isAi && m.cards && m.cards.length > 0 && (
                      <div className="mt-3 space-y-2 pt-2 border-t border-slate-800">
                        {m.cards.map((card, cIdx) => {
                          if (card.type === "kpis" && card.items) {
                            return (
                              <div key={cIdx} className="grid grid-cols-2 sm:grid-cols-4 gap-2 my-2">
                                {card.items.map((it, iIdx) => (
                                  <div
                                    key={iIdx}
                                    className="p-2 rounded-lg bg-black/50 border border-slate-800 flex flex-col"
                                  >
                                    <span className="text-[10px] text-slate-400 uppercase tracking-wide">
                                      {it.label}
                                    </span>
                                    <span
                                      className={`text-xs sm:text-sm font-bold font-mono mt-0.5 ${
                                        it.tone === "danger"
                                          ? "text-dangerrose"
                                          : it.tone === "good"
                                          ? "text-brand-400"
                                          : it.tone === "accent"
                                          ? "text-accentcyan"
                                          : "text-white"
                                      }`}
                                    >
                                      {it.value}
                                    </span>
                                  </div>
                                ))}
                              </div>
                            );
                          }

                          if (card.type === "verdict") {
                            const isGood = card.tone === "good";
                            return (
                              <div
                                key={cIdx}
                                className={`p-3.5 rounded-xl border my-2 ${
                                  isGood
                                    ? "bg-brand-500/10 border-brand-500/30 text-slate-200"
                                    : "bg-dangerrose/10 border-dangerrose/30 text-slate-200"
                                }`}
                              >
                                <div className="flex items-center gap-2 font-bold text-xs">
                                  {isGood ? (
                                    <CheckCircle2 className="w-4 h-4 text-brand-400" />
                                  ) : (
                                    <AlertTriangle className="w-4 h-4 text-dangerrose" />
                                  )}
                                  <span className={isGood ? "text-brand-400" : "text-dangerrose"}>
                                    {card.title}
                                  </span>
                                </div>
                                {card.text && (
                                  <p className="mt-1 text-xs text-slate-300">{card.text}</p>
                                )}
                              </div>
                            );
                          }

                          if (card.type === "table" && card.headers && card.rows) {
                            return (
                              <div key={cIdx} className="my-2 overflow-x-auto rounded-lg border border-slate-800">
                                {card.title && (
                                  <div className="bg-slate-800/70 px-3 py-1.5 text-xs font-semibold text-slate-200">
                                    {card.title}
                                  </div>
                                )}
                                <table className="w-full text-left text-xs font-mono">
                                  <thead className="bg-black/60 text-slate-400 border-b border-slate-800">
                                    <tr>
                                      {card.headers.map((h, hIdx) => (
                                        <th key={hIdx} className="p-2.5 font-medium">
                                          {h}
                                        </th>
                                      ))}
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-slate-800/60">
                                    {card.rows.map((row, rIdx) => (
                                      <tr key={rIdx} className="hover:bg-slate-800/30">
                                        {row.map((cell, cellIdx) => (
                                          <td key={cellIdx} className="p-2.5 text-slate-300">
                                            {cell}
                                          </td>
                                        ))}
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            );
                          }

                          if (card.type === "draft") {
                            const draftMsg = card.whatsapp_text || card.message || "";
                            return (
                              <div
                                key={cIdx}
                                className="p-3.5 rounded-xl bg-slate-950/90 border border-slate-800 my-2 space-y-2 text-xs"
                              >
                                <div className="flex items-center justify-between">
                                  <span className="font-semibold text-accentcyan flex items-center gap-1.5">
                                    <FileText className="w-4 h-4" />
                                    <span>Payment Reminder for {card.customer || "Client"}</span>
                                  </span>
                                  {card.amount && (
                                    <span className="font-mono font-bold text-white">
                                      {card.amount}
                                    </span>
                                  )}
                                </div>
                                <div className="p-3 rounded-lg bg-black/70 font-mono text-xs text-slate-300 whitespace-pre-wrap border border-slate-800/60 leading-relaxed">
                                  {draftMsg}
                                </div>
                                <div className="flex items-center justify-end gap-2 pt-1">
                                  <button
                                    onClick={() => copyToClipboard(`draft-${cIdx}`, draftMsg)}
                                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition"
                                  >
                                    {copiedDraftId === `draft-${cIdx}` ? (
                                      <>
                                        <Check className="w-3.5 h-3.5 text-brand-400" />
                                        <span>Copied to Clipboard!</span>
                                      </>
                                    ) : (
                                      <>
                                        <Copy className="w-3.5 h-3.5" />
                                        <span>Copy WhatsApp / Email</span>
                                      </>
                                    )}
                                  </button>
                                </div>
                              </div>
                            );
                          }

                          return null;
                        })}
                      </div>
                    )}

                    {/* Recommendations */}
                    {isAi && m.recommendations && m.recommendations.length > 0 && (
                      <div className="mt-3 pt-2.5 border-t border-slate-800/60 space-y-1.5 text-xs">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-brand-400 block">
                          Next Recommended Steps:
                        </span>
                        {m.recommendations.map((rec, rIdx) => (
                          <div key={rIdx} className="flex items-start gap-1.5 text-slate-300 text-xs">
                            <CheckCircle2 className="w-3.5 h-3.5 text-brand-400 shrink-0 mt-0.5" />
                            <span>{rec}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Follow-up suggestion chips */}
                    {isAi && m.suggestions && m.suggestions.length > 0 && (
                      <div className="mt-3 pt-2 border-t border-slate-800/60 flex flex-wrap gap-1.5">
                        {m.suggestions.map((sug, sIdx) => (
                          <button
                            key={sIdx}
                            onClick={() => handleSendMessage(sug)}
                            className="px-2.5 py-1 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs border border-slate-700 transition"
                          >
                            {sug}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}

            {/* Thinking indicator */}
            {isThinking && (
              <div className="flex items-center gap-2.5 p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs text-slate-400 w-fit">
                <div className="w-4 h-4 rounded-full border-2 border-brand-400 border-t-transparent animate-spin" />
                <span>AI analyzing cash flow & updating financial twin...</span>
              </div>
            )}
          </div>

          {/* Bottom Chat Command Bar */}
          <div className="p-3 sm:p-4 border-t border-slate-800/80 bg-slate-950/95 shrink-0">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSendMessage();
              }}
              className="flex items-center gap-2 bg-slate-900/90 rounded-2xl p-2 border border-slate-800 focus-within:border-brand-500 transition shadow-inner"
            >
              {/* Camera OCR */}
              <label className="p-2 text-slate-400 hover:text-white rounded-xl hover:bg-slate-800 cursor-pointer transition">
                <Camera className="w-4 h-4" />
                <input
                  type="file"
                  accept="image/*,application/pdf"
                  className="hidden"
                  onChange={handleFileUpload}
                />
              </label>

              {/* Voice simulation */}
              <button
                type="button"
                onClick={handleVoiceSimulation}
                className={`p-2 rounded-xl transition ${
                  isVoiceRecording
                    ? "bg-dangerrose text-white animate-pulse"
                    : "text-slate-400 hover:text-white hover:bg-slate-800"
                }`}
                title="Voice Note"
              >
                <Mic className="w-4 h-4" />
              </button>

              {/* Text Input */}
              <input
                type="text"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Tell me about an invoice, expense, payment, or ask any financial question..."
                className="flex-1 bg-transparent border-none text-xs sm:text-sm text-white focus:outline-none placeholder:text-slate-500"
              />

              {/* Send Button */}
              <button
                type="submit"
                disabled={!inputText.trim()}
                className={`px-4 py-2 rounded-xl font-medium text-xs sm:text-sm transition flex items-center gap-1.5 ${
                  inputText.trim()
                    ? "bg-brand-600 hover:bg-brand-500 text-white shadow-md shadow-brand-600/30"
                    : "bg-slate-800 text-slate-500 cursor-not-allowed"
                }`}
              >
                <span>Send</span>
                <Send className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>

        </main>

        {/* ============================================================== */}
        {/* RIGHT PANE: FOUR ADVANCED FINANCIAL FEATURE TABS               */}
        {/* ============================================================== */}
        <aside className={`flex-1 flex flex-col bg-slate-900/40 h-full overflow-hidden ${
          mobileTab === "chat" ? "hidden lg:flex" : "flex"
        }`}>
          {/* Tool Navigation Tabs Bar */}
          <div className="h-12 px-4 border-b border-slate-800 bg-slate-950/70 flex items-center justify-between shrink-0">
            <div className="flex items-center gap-1.5 text-xs overflow-x-auto no-scrollbar">
              <button
                onClick={() => setActiveTab("forecast")}
                className={`px-3 py-1.5 rounded-lg font-medium transition flex items-center gap-1.5 ${
                  activeTab === "forecast" ? "bg-slate-800 text-white font-semibold border border-slate-700" : "text-slate-400 hover:text-white"
                }`}
              >
                <TrendingUp className="w-3.5 h-3.5 text-brand-400" />
                <span>Cash Flow & What-If</span>
              </button>
              <button
                onClick={() => setActiveTab("gst")}
                className={`px-3 py-1.5 rounded-lg font-medium transition flex items-center gap-1.5 ${
                  activeTab === "gst" ? "bg-slate-800 text-white font-semibold border border-slate-700" : "text-slate-400 hover:text-white"
                }`}
              >
                <Building2 className="w-3.5 h-3.5 text-dangerrose" />
                <span>GST & Tax</span>
              </button>
              <button
                onClick={() => setActiveTab("ledger")}
                className={`px-3 py-1.5 rounded-lg font-medium transition flex items-center gap-1.5 ${
                  activeTab === "ledger" ? "bg-slate-800 text-white font-semibold border border-slate-700" : "text-slate-400 hover:text-white"
                }`}
              >
                <Users className="w-3.5 h-3.5 text-accentcyan" />
                <span>Who Owes Me / Who I Owe</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("profit")}
                className={`px-3 py-1.5 rounded-lg font-medium transition flex items-center gap-1.5 ${
                  activeTab === "profit" ? "bg-slate-800 text-white font-semibold border border-slate-700" : "text-slate-400 hover:text-white"
                }`}
              >
                <Calculator className="w-3.5 h-3.5 text-warningamber" />
                <span>Profit & EMI</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("genome")}
                className={`px-3 py-1.5 rounded-lg font-medium transition flex items-center gap-1.5 ${
                  activeTab === "genome" ? "bg-slate-800 text-white font-semibold border border-slate-700" : "text-slate-400 hover:text-white"
                }`}
              >
                <Activity className="w-3.5 h-3.5 text-brand-400" />
                <span>Causal & Genome</span>
              </button>
            </div>
            <div className="text-[11px] text-slate-400 font-mono hidden xl:block">
              Ledger Date: <span className="text-white font-semibold">{displayDate}</span>
            </div>
          </div>

            {/* Drawer Content */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
              {activeTab === "forecast" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    <div className="p-2.5 rounded-xl bg-black/40 border border-slate-800">
                      <span className="text-[10px] text-slate-400 block">Starting Cash</span>
                      <span className="font-mono font-bold text-sm text-white">
                        {fmtCompact(forecastData?.summary?.starting_cash ?? bankCash)}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-xl bg-black/40 border border-slate-800">
                      <span className="text-[10px] text-slate-400 block">Lowest Dip</span>
                      <span className={`font-mono font-bold text-sm ${(forecastData?.summary?.lowest_balance ?? 0) < 0 ? "text-dangerrose" : "text-brand-400"}`}>
                        {fmtCompact(forecastData?.summary?.lowest_balance ?? 0)}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-xl bg-black/40 border border-slate-800">
                      <span className="text-[10px] text-slate-400 block">Ending Cash</span>
                      <span className={`font-mono font-bold text-sm ${(forecastData?.summary?.ending_cash ?? 0) < 0 ? "text-dangerrose" : "text-accentcyan"}`}>
                        {fmtCompact(forecastData?.summary?.ending_cash ?? 0)}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-xl bg-black/40 border border-slate-800">
                      <span className="text-[10px] text-slate-400 block">Runway</span>
                      <span className="font-mono font-bold text-sm text-brand-400">
                        {forecastData?.summary?.estimated_runway_days ?? runwayDays.toFixed(0)} Days
                      </span>
                    </div>
                  </div>

                  {/* Interactive What-If Controls */}
                  <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                        <Sliders className="w-3.5 h-3.5 text-accentcyan" />
                        <span>What-If Cash Flow Simulator</span>
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setDelayDays(0);
                          setDiscountPct(0);
                          setExpenseCutPct(0);
                          setPlannedSpend(0);
                        }}
                        className="text-[10px] text-slate-400 hover:text-white px-2 py-0.5 rounded bg-slate-800"
                      >
                        Reset
                      </button>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-[11px]">
                      <div>
                        <div className="flex justify-between text-slate-300 mb-1">
                          <span>Customer Delay Shift</span>
                          <span className="font-mono text-warningamber">{delayDays >= 0 ? `+${delayDays}` : delayDays}d</span>
                        </div>
                        <input
                          type="range"
                          min="-15"
                          max="45"
                          step="5"
                          value={delayDays}
                          onChange={(e) => setDelayDays(Number(e.target.value))}
                          className="w-full accent-amber-400"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-slate-300 mb-1">
                          <span>Early Settlement Discount</span>
                          <span className="font-mono text-brand-400">{discountPct.toFixed(1)}%</span>
                        </div>
                        <input
                          type="range"
                          min="0"
                          max="5"
                          step="0.5"
                          value={discountPct}
                          onChange={(e) => setDiscountPct(Number(e.target.value))}
                          className="w-full accent-emerald-400"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-slate-300 mb-1">
                          <span>Overhead Cost Cut</span>
                          <span className="font-mono text-accentcyan">{expenseCutPct}%</span>
                        </div>
                        <input
                          type="range"
                          min="0"
                          max="40"
                          step="5"
                          value={expenseCutPct}
                          onChange={(e) => setExpenseCutPct(Number(e.target.value))}
                          className="w-full accent-cyan-400"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-slate-300 mb-1">
                          <span>Planned Capex Spend</span>
                          <span className="font-mono text-purple-300">{fmtCompact(plannedSpend)}</span>
                        </div>
                        <input
                          type="range"
                          min="0"
                          max="1000000"
                          step="50000"
                          value={plannedSpend}
                          onChange={(e) => setPlannedSpend(Number(e.target.value))}
                          className="w-full accent-purple-400"
                        />
                      </div>
                    </div>
                  </div>

                  {/* 45-day Trajectory */}
                  <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200">45-Day Cash Progression</span>
                      {isForecastLoading && <span className="text-[10px] text-accentcyan animate-pulse">Updating...</span>}
                    </div>
                    <div className="h-28 flex items-end gap-1 pt-2">
                      {forecastData?.daily?.slice(0, 30).map((d: ForecastDayItem, idx: number) => {
                        const maxAbs = Math.max(500000, ...(forecastData?.daily?.slice(0, 30).map((x) => Math.abs(x.balance)) || [500000]));
                        const hPct = Math.min(100, Math.max(12, (Math.abs(d.balance) / maxAbs) * 100));
                        return (
                          <div
                            key={idx}
                            style={{ height: `${hPct}%` }}
                            className={`flex-1 rounded-t ${
                              d.balance < 0 ? "bg-dangerrose" : "bg-brand-500"
                            }`}
                            title={`${d.date}: ${fmtInr(d.balance)}`}
                          />
                        );
                      })}
                    </div>
                  </div>

                  {/* Key Cash Events */}
                  {forecastData?.events && forecastData.events.length > 0 && (
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                      <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                        <Calendar className="w-3.5 h-3.5 text-brand-400" />
                        <span>Upcoming Cash Events</span>
                      </span>
                      <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1">
                        {forecastData.events.slice(0, 6).map((ev: ForecastEventItem, i: number) => (
                          <div key={i} className="flex items-center justify-between text-[11px] p-1.5 rounded bg-slate-900/70 border border-slate-800/70">
                            <span className="text-slate-300 truncate pr-2">{ev.date}: {ev.description}</span>
                            <span className={`font-mono shrink-0 ${ev.is_negative ? "text-dangerrose" : "text-brand-400"}`}>
                              {fmtCompact(ev.balance)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Synthesized Liquidity Wormhole Candidates */}
                  {candidates && candidates.length > 0 && (
                    <div className="p-3 rounded-xl bg-brand-500/5 border border-brand-500/20 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-brand-300 flex items-center gap-1.5">
                          <Sparkles className="w-3.5 h-3.5" />
                          <span>Liquidity Wormhole Strategies ({candidates.length})</span>
                        </span>
                        <button
                          type="button"
                          onClick={handleLiquidityBridge}
                          className="px-2.5 py-1 rounded bg-brand-600 hover:bg-brand-500 text-white text-[10px] font-semibold"
                        >
                          Activate Best
                        </button>
                      </div>
                      <div className="space-y-1.5">
                        {candidates.slice(0, 3).map((c) => (
                          <div key={c.id} className="p-2 rounded bg-black/40 border border-slate-800 flex items-center justify-between text-[11px]">
                            <div>
                              <div className="font-medium text-white">{c.title}</div>
                              <div className="text-[10px] text-slate-400">APR {c.effective_apr_annualized}% • +{c.runway_days_restored.toFixed(0)}d runway</div>
                            </div>
                            <span className="font-mono font-bold text-brand-400">+{fmtCompact(c.gross_liquidity_created)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {activeTab === "gst" && (
                <div className="space-y-3">
                  <div className={`p-3 rounded-xl border space-y-2 ${
                    (gstPlanData?.still_to_arrange ?? 0) > 0
                      ? "bg-dangerrose/10 border-dangerrose/30"
                      : "bg-brand-500/10 border-brand-500/30"
                  }`}>
                    <div className="flex items-center justify-between">
                      <span className={`font-bold ${(gstPlanData?.still_to_arrange ?? 0) > 0 ? "text-dangerrose" : "text-brand-400"}`}>
                        GSTR-3B ({gstPlanData?.due_label || "20th"}) • {gstPlanData?.days_left ?? 0} Days Left
                      </span>
                      <span className="font-mono text-[11px] text-slate-300">
                        Vault: {gstPlanData?.vault_coverage_pct ?? 0}%
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                      <div>
                        <span className="text-[10px] text-slate-400 block">Output GST</span>
                        <span className="text-white font-semibold">{fmtCompact(gstPlanData?.output_gst ?? 0)}</span>
                      </div>
                      <div>
                        <span className="text-[10px] text-slate-400 block">ITC Claimed</span>
                        <span className="text-brand-400 font-semibold">{fmtCompact(gstPlanData?.itc_claimed ?? 0)}</span>
                      </div>
                      <div>
                        <span className="text-[10px] text-slate-400 block">To Arrange</span>
                        <span className="text-warningamber font-semibold">{fmtCompact(gstPlanData?.still_to_arrange ?? 0)}</span>
                      </div>
                    </div>
                    <div className="w-full h-1.5 rounded-full bg-slate-900 overflow-hidden">
                      <div
                        className="h-full bg-brand-500 transition-all"
                        style={{ width: `${Math.min(100, gstPlanData?.vault_coverage_pct ?? 0)}%` }}
                      />
                    </div>
                  </div>

                  {gstPlanData?.steps && gstPlanData.steps.length > 0 && (
                    <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                      <span className="font-semibold text-slate-200 block">GST Compliance Action Plan</span>
                      <div className="space-y-1.5">
                        {gstPlanData.steps.map((s: GstStepItem, idx: number) => (
                          <div key={idx} className="p-2 rounded bg-slate-900/60 border border-slate-800/80 space-y-0.5">
                            <div className="font-medium text-white">{s.title}</div>
                            <div className="text-[10px] text-slate-400 leading-relaxed">{s.detail}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200">GST Calculator</span>
                      <div className="flex rounded-lg bg-slate-900 border border-slate-700 p-0.5 text-[10px]">
                        <button
                          type="button"
                          onClick={() => setCalcMode("gross")}
                          className={`px-2 py-0.5 rounded ${calcMode === "gross" ? "bg-brand-600 text-white" : "text-slate-400"}`}
                        >
                          Inclusive
                        </button>
                        <button
                          type="button"
                          onClick={() => setCalcMode("net")}
                          className={`px-2 py-0.5 rounded ${calcMode === "net" ? "bg-brand-600 text-white" : "text-slate-400"}`}
                        >
                          Exclusive
                        </button>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="number"
                        value={calcAmount}
                        onChange={(e) => setCalcAmount(Number(e.target.value))}
                        className="bg-slate-900 border border-slate-700 rounded p-1.5 text-xs text-white font-mono"
                      />
                      <select
                        value={calcRate}
                        onChange={(e) => setCalcRate(Number(e.target.value))}
                        className="bg-slate-900 border border-slate-700 rounded p-1.5 text-xs text-white font-mono"
                      >
                        <option value={18}>18% GST</option>
                        <option value={12}>12% GST</option>
                        <option value={5}>5% GST</option>
                        <option value={28}>28% GST</option>
                      </select>
                    </div>
                    {calcResult && (
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 text-[11px] font-mono">
                        <div><span className="text-[10px] text-slate-400 block">Base</span>{fmtInr(calcResult.base)}</div>
                        <div><span className="text-[10px] text-slate-400 block">CGST</span>{fmtInr(calcResult.cgst)}</div>
                        <div><span className="text-[10px] text-slate-400 block">SGST</span>{fmtInr(calcResult.sgst)}</div>
                        <div className="text-accentcyan"><span className="text-[10px] text-slate-400 block">Total</span>{fmtInr(calcResult.total)}</div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === "ledger" && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <div className="flex gap-2">
                      <button
                        onClick={() => setLedgerSubTab("debtors")}
                        className={`px-3 py-1 rounded text-xs ${
                          ledgerSubTab === "debtors" ? "bg-brand-600 text-white" : "text-slate-400"
                        }`}
                      >
                        Debtors ({ledgerData?.debtors?.summary?.count ?? 0})
                      </button>
                      <button
                        onClick={() => setLedgerSubTab("creditors")}
                        className={`px-3 py-1 rounded text-xs ${
                          ledgerSubTab === "creditors" ? "bg-brand-600 text-white" : "text-slate-400"
                        }`}
                      >
                        Creditors ({ledgerData?.creditors?.summary?.count ?? 0})
                      </button>
                    </div>
                    <span className="font-mono text-[11px] text-slate-300">
                      {ledgerSubTab === "debtors"
                        ? `Overdue: ${fmtCompact(ledgerData?.debtors?.summary?.overdue_amount ?? 0)}`
                        : `Deficit: ${fmtCompact(ledgerData?.creditors?.summary?.coverage_deficit ?? 0)}`}
                    </span>
                  </div>
                  {ledgerSubTab === "debtors" ? (
                    <div className="space-y-2">
                      {(!ledgerData?.debtors?.invoices || ledgerData.debtors.invoices.length === 0) && (
                        <div className="p-4 text-center text-slate-500">No pending customer invoices.</div>
                      )}
                      {ledgerData?.debtors?.invoices?.map((inv: LedgerDebtorItem) => (
                        <div key={inv.id} className="p-2.5 rounded bg-black/40 border border-slate-800 space-y-1.5">
                          <div className="flex justify-between font-semibold">
                            <span>{inv.customer_name}</span>
                            <span className="font-mono">{fmtInr(inv.amount)}</span>
                          </div>
                          <div className="flex items-center justify-between text-[10px] text-slate-400">
                            <span>
                              #{inv.invoice_number} • Due {inv.due_label}
                              {inv.days_overdue > 0 ? ` (${inv.days_overdue}d overdue)` : ` • Exp ${inv.expected_label}`}
                            </span>
                            <button
                              type="button"
                              onClick={() => handleCopyInvoiceReminder(inv)}
                              className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1"
                            >
                              {copiedDraftId === `ledger-${inv.id}` ? (
                                <><Check className="w-3 h-3 text-brand-400" /> Copied</>
                              ) : (
                                <><Copy className="w-3 h-3" /> Reminder</>
                              )}
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {(!ledgerData?.creditors?.liabilities || ledgerData.creditors.liabilities.length === 0) && (
                        <div className="p-4 text-center text-slate-500">No upcoming payables.</div>
                      )}
                      {ledgerData?.creditors?.liabilities?.map((lib: LedgerCreditorItem) => (
                        <div key={lib.id} className="p-2.5 rounded bg-black/40 border border-slate-800 space-y-1">
                          <div className="flex justify-between font-semibold">
                            <span>{lib.name}</span>
                            <span className="font-mono">{fmtInr(lib.amount)}</span>
                          </div>
                          <div className="flex justify-between text-[10px] text-slate-400">
                            <span>{lib.category} • {lib.priority_label}</span>
                            <span>Due: {lib.due_label} ({lib.days_left}d)</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {activeTab === "profit" && (
                <div className="space-y-3">
                  {/* Profit & Break-Even Model */}
                  <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2.5">
                    <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                      <PieChart className="w-3.5 h-3.5 text-brand-400" />
                      <span>Monthly Profit & Break-Even Model</span>
                    </span>
                    <div className="grid grid-cols-2 gap-2 text-[11px]">
                      <div>
                        <label className="text-[10px] text-slate-400 block mb-0.5">Monthly Sales (₹)</label>
                        <input
                          type="number"
                          step="50000"
                          value={monthlySalesInput}
                          onChange={(e) => setMonthlySalesInput(Number(e.target.value))}
                          className="w-full bg-slate-900 border border-slate-700 rounded p-1.5 text-white font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-slate-400 block mb-0.5">COGS %</label>
                        <input
                          type="number"
                          min="0"
                          max="99"
                          value={cogsPctInput}
                          onChange={(e) => setCogsPctInput(Number(e.target.value))}
                          className="w-full bg-slate-900 border border-slate-700 rounded p-1.5 text-white font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-slate-400 block mb-0.5">Fixed Costs (₹)</label>
                        <input
                          type="number"
                          step="10000"
                          value={fixedCostInput}
                          onChange={(e) => setFixedCostInput(Number(e.target.value))}
                          className="w-full bg-slate-900 border border-slate-700 rounded p-1.5 text-white font-mono"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-slate-400 block mb-0.5">Existing EMIs (₹)</label>
                        <input
                          type="number"
                          step="5000"
                          value={existingEmiInput}
                          onChange={(e) => setExistingEmiInput(Number(e.target.value))}
                          className="w-full bg-slate-900 border border-slate-700 rounded p-1.5 text-white font-mono"
                        />
                      </div>
                    </div>
                    {profitData && (
                      <div className="grid grid-cols-2 gap-2 pt-1 font-mono text-[11px]">
                        <div className="p-2 rounded bg-slate-900/70 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Net Profit ({profitData.net_margin_pct}%)</span>
                          <span className={profitData.net_profit >= 0 ? "text-brand-400 font-bold" : "text-dangerrose font-bold"}>
                            {fmtInr(profitData.net_profit)}
                          </span>
                        </div>
                        <div className="p-2 rounded bg-slate-900/70 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Break-Even Sales</span>
                          <span className="text-accentcyan font-bold">{fmtCompact(profitData.break_even_sales)}</span>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Loan EMI Calculator */}
                  <div className="p-3 rounded-xl bg-black/40 border border-slate-800 space-y-2.5">
                    <span className="font-semibold text-slate-200 block">Loan EMI & Debt Service Check</span>
                    <div className="space-y-2">
                      <div>
                        <div className="flex justify-between text-[11px]">
                          <span>Loan Amount</span>
                          <span className="font-mono">{fmtInr(loanPrincipal)}</span>
                        </div>
                        <input
                          type="range"
                          min="100000"
                          max="5000000"
                          step="50000"
                          value={loanPrincipal}
                          onChange={(e) => setLoanPrincipal(Number(e.target.value))}
                          className="w-full accent-purple-400"
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-[11px]">
                        <div>
                          <div className="flex justify-between">
                            <span>Rate % p.a.</span>
                            <span className="font-mono">{loanRate}%</span>
                          </div>
                          <input
                            type="range"
                            min="7"
                            max="24"
                            step="0.5"
                            value={loanRate}
                            onChange={(e) => setLoanRate(Number(e.target.value))}
                            className="w-full accent-purple-400"
                          />
                        </div>
                        <div>
                          <label className="block mb-0.5 text-slate-400 text-[10px]">Tenure</label>
                          <select
                            value={loanTenure}
                            onChange={(e) => setLoanTenure(Number(e.target.value))}
                            className="w-full bg-slate-900 border border-slate-700 rounded p-1 text-xs text-white font-mono"
                          >
                            <option value={12}>12 Months</option>
                            <option value={24}>24 Months</option>
                            <option value={36}>36 Months</option>
                            <option value={60}>60 Months</option>
                          </select>
                        </div>
                      </div>
                    </div>
                    {emiResult && (
                      <div className="p-2.5 rounded bg-purple-500/10 border border-purple-500/30 space-y-1 font-mono">
                        <div className="flex items-center justify-between">
                          <div>
                            <span className="text-[10px] text-purple-300 block">Monthly EMI</span>
                            <span className="text-base font-bold text-white">{fmtInr(emiResult.monthly_emi)}</span>
                          </div>
                          <div className="text-right text-[10px] text-slate-300">
                            <div>Total Int: {fmtCompact(emiResult.total_interest)}</div>
                            <div>Total Pay: {fmtCompact(emiResult.total_payment)}</div>
                          </div>
                        </div>
                        {emiResult.verdict?.text && (
                          <div className="text-[10px] text-slate-300 pt-1 border-t border-purple-500/20 font-sans">
                            {emiResult.verdict.text}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === "genome" && (
                <div className="space-y-4">
                  {/* Money Health Genome */}
                  <div className="p-3.5 rounded-xl bg-black/40 border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <div>
                        <span className="text-[10px] uppercase text-slate-400 block">Money Health Genome</span>
                        <span className="text-base font-bold text-white">Overall Score: {state?.genome?.overall_score ?? 0} / 100</span>
                      </div>
                      <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-brand-500/15 text-brand-300 border border-brand-500/30">
                        {(state?.genome as any)?.trajectory || "STABLE"}
                      </span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {[
                        { label: "Liquidity Vitality", val: state?.genome?.liquidity_vitality ?? 0 },
                        { label: "GST Accrual Shield", val: state?.genome?.gst_accrual_shield ?? state?.genome?.tax_compliance_shield ?? 0 },
                        { label: "Customer Payment Velocity", val: state?.genome?.customer_payment_velocity ?? state?.genome?.customer_delay_resilience ?? 0 },
                        { label: "Debt Gravity Balance", val: state?.genome?.debt_gravity_balance ?? state?.genome?.debt_service_health ?? 0 },
                      ].map((metric) => (
                        <div key={metric.label} className="p-2 rounded-lg bg-slate-950/80 border border-slate-800/80 space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">{metric.label}</span>
                            <span className="font-mono text-accentcyan font-semibold">{Number(metric.val).toFixed(0)}</span>
                          </div>
                          <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full bg-gradient-to-r from-brand-500 to-accentcyan rounded-full"
                              style={{ width: `${Math.max(0, Math.min(100, Number(metric.val)))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* GST Singularity & Liquidity Wormholes */}
                  <div className="p-3.5 rounded-xl bg-black/40 border border-slate-800 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-warningamber" />
                        <span>GST Horizon &amp; Liquidity Wormholes</span>
                      </span>
                      {singularity && (
                        <span className={`px-2 py-0.5 rounded font-mono text-[10px] border ${
                          singularity.severity === "CRITICAL" || singularity.severity === "TERMINAL"
                            ? "bg-rose-500/15 text-rose-300 border-rose-500/30"
                            : "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                        }`}>
                          {singularity.severity} · {singularity.days_to_event_horizon}d to Horizon
                        </span>
                      )}
                    </div>
                    {singularity && (
                      <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                        <div className="p-2 rounded bg-slate-950/70 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Tax Demand</span>
                          <span className="text-white font-bold">{fmtInr(singularity.statutory_tax_demand)}</span>
                        </div>
                        <div className="p-2 rounded bg-slate-950/70 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Vault Deficit</span>
                          <span className="text-warningamber font-bold">{fmtInr(singularity.tax_vault_deficit)}</span>
                        </div>
                        <div className="p-2 rounded bg-slate-950/70 border border-slate-800">
                          <span className="text-[10px] text-slate-400 block">Singularity Depth</span>
                          <span className="text-rose-300 font-bold">{fmtInr(singularity.singularity_depth)}</span>
                        </div>
                      </div>
                    )}
                    {candidates && candidates.length > 0 ? (
                      <div className="space-y-2 pt-1">
                        {candidates.map((w, idx) => (
                          <div key={w.id || idx} className="p-2.5 rounded-lg bg-slate-950/90 border border-slate-800 flex items-center justify-between gap-2">
                            <div className="space-y-0.5">
                              <div className="font-semibold text-white">{w.title}</div>
                              <div className="text-[11px] text-slate-400 font-mono">
                                Liquidity +{fmtCompact(w.gross_liquidity_created)} · Runway +{w.runway_days_restored}d · APR {Number(w.effective_apr_annualized || 0).toFixed(1)}%
                              </div>
                            </div>
                            <button
                              type="button"
                              onClick={handleLiquidityBridge}
                              className="px-2.5 py-1 rounded-lg bg-brand-600 hover:bg-brand-500 text-white text-[11px] font-semibold shrink-0"
                            >
                              Bridge Cash
                            </button>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[11px] text-slate-400">No active tax deficit wormhole needed on the current horizon.</p>
                    )}
                  </div>

                  {/* Causal Spacetime Graph Nodes & Edges */}
                  <div className="p-3.5 rounded-xl bg-black/40 border border-slate-800 space-y-2.5">
                    <span className="font-semibold text-slate-200 block">Causal Spacetime Graph ({nodes.length} nodes · {edges.length} links)</span>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {nodes.map((n) => (
                        <div key={n.id} className="p-2 rounded-lg bg-slate-950/80 border border-slate-800 flex items-center justify-between">
                          <div>
                            <div className="font-semibold text-slate-100">{n.label}</div>
                            <div className="text-[10px] text-slate-400 font-mono">{n.sublabel || n.type}</div>
                          </div>
                          <span className="font-mono text-xs font-bold text-accentcyan">{n.value}</span>
                        </div>
                      ))}
                    </div>
                    {edges.length > 0 && (
                      <div className="space-y-1 pt-1">
                        {edges.map((e) => (
                          <div key={e.id} className="text-[11px] font-mono text-slate-300 flex items-center justify-between px-2 py-1 rounded bg-slate-950/50 border border-slate-800/60">
                            <span>{e.relation}</span>
                            <span className={e.isDrain ? "text-rose-400" : "text-emerald-400"}>{e.isDrain ? "OUTFLOW / TAX DRAIN" : "LIQUIDITY INFLOW"}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

          </aside>

      </div>

      {/* 4. COMPANY PROFILE CREATION & EDIT MODAL */}
      {showProfileModal && (
        <div className="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-lg p-6 space-y-5 shadow-2xl animate-in zoom-in-95 duration-150">
            
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <Building2 className="w-5 h-5 text-brand-400" />
                <h3 className="font-bold text-base text-white">Create / Edit Business Profile</h3>
              </div>
              <button
                onClick={() => setShowProfileModal(false)}
                className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleSaveProfile} className="space-y-4 text-xs">
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Company / Business Name</label>
                  <input
                    type="text"
                    required
                    value={profCompany}
                    onChange={(e) => setProfCompany(e.target.value)}
                    placeholder="e.g. Acme Corp"
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Owner / Founder Name</label>
                  <input
                    type="text"
                    value={profOwner}
                    onChange={(e) => setProfOwner(e.target.value)}
                    placeholder="e.g. Rahul Sharma"
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Business Type / Industry</label>
                  <input
                    type="text"
                    value={profType}
                    onChange={(e) => setProfType(e.target.value)}
                    placeholder="e.g. Trading, Manufacturing, IT Services"
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">City / State</label>
                  <input
                    type="text"
                    value={profCity}
                    onChange={(e) => setProfCity(e.target.value)}
                    placeholder="e.g. Mumbai, Maharashtra"
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white"
                  />
                </div>
              </div>

              <div className="space-y-1">
                <label className="text-slate-300 font-medium block">GSTIN Number (Optional)</label>
                <input
                  type="text"
                  value={profGstin}
                  onChange={(e) => setProfGstin(e.target.value)}
                  placeholder="e.g. 27AAACU1234M1Z5"
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono"
                />
              </div>

              <div className="grid grid-cols-3 gap-3 pt-1">
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Bank Cash (₹)</label>
                  <input
                    type="number"
                    value={profCash}
                    onChange={(e) => setProfCash(Number(e.target.value))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Tax Vault (₹)</label>
                  <input
                    type="number"
                    value={profVault}
                    onChange={(e) => setProfVault(Number(e.target.value))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-slate-300 font-medium block">Monthly Burn (₹)</label>
                  <input
                    type="number"
                    value={profBurn}
                    onChange={(e) => setProfBurn(Number(e.target.value))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono"
                  />
                </div>
              </div>

              <div className="flex items-center justify-end gap-2 pt-3 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => setShowProfileModal(false)}
                  className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 font-medium"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-5 py-2 rounded-xl bg-brand-600 hover:bg-brand-500 text-white font-semibold shadow-lg shadow-brand-600/30"
                >
                  Save Profile & Start Twin
                </button>
              </div>
            </form>

          </div>
        </div>
      )}

    </div>
  );
}
