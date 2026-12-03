import React from "react";
import {
  Activity,
  ArrowUpRight,
  AudioWaveform,
  Clock,
  PhoneCall,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Volume2,
} from "lucide-react";
import { SAMPLE_VOICE_PROMPTS } from "../data/samplePrompts";
import { LanguageBadge } from "../components/common/Badge";
import { VOICE_PROFILES, formatCallDuration } from "../utils/helpers";

export default function DashboardPage({
  onNavigate,
  onRefreshHealth,
  checkingHealth,
  health,
  sessionStats,
  liveTranscripts,
  voiceSettings,
  isCallActive,
  onTestPromptInLiveChat,
}) {
  const isOnline = health?.reachable === true;
  const isConfigured = health?.aiConfigured !== false;
  const isAiReachable =
    (health?.aiServiceReachable ?? health?.colabReachable) !== false;
  const currentVoice =
    VOICE_PROFILES.find((v) => v.id === voiceSettings?.voiceProfile) ||
    VOICE_PROFILES[0];

  const statusText = !isOnline
    ? "Service Offline"
    : !isConfigured || !isAiReachable
      ? "AI Service Offline"
      : isCallActive
        ? "Voice Call Active"
        : "Ready for Voice Calls";

  return (
    <div className="space-y-6">
      {/* Clean Hero Card */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-800/80 bg-gradient-to-br from-[#0E1629] via-[#0B1222] to-[#090F1C] p-6 shadow-sm">
        <div className="flex flex-col justify-between gap-5 md:flex-row md:items-center">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-[11px] font-medium text-cyan-300">
                <AudioWaveform className="h-3.5 w-3.5" />
                REX AI · I-NET Secure Labs
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  !isOnline
                    ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                    : !isConfigured || !isAiReachable
                      ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                      : "border-emerald-500/25 bg-emerald-500/10 text-emerald-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    !isOnline
                      ? "bg-rose-400"
                      : !isConfigured || !isAiReachable
                        ? "bg-amber-400"
                        : isCallActive
                          ? "animate-pulse bg-emerald-400"
                          : "bg-emerald-400"
                  }`}
                />
                {statusText}
              </span>
            </div>

            <h2 className="text-lg font-semibold tracking-tight text-slate-50 sm:text-xl">
              Multilingual Voice Assistant
            </h2>
            <p className="max-w-2xl text-xs leading-relaxed text-slate-400">
              Speak or type naturally in <span className="text-slate-200">English</span>,{" "}
              <span className="text-slate-200">தமிழ் (Tamil)</span>,{" "}
              <span className="text-slate-200">Tanglish</span>, or{" "}
              <span className="text-slate-200">हिंदी (Hindi)</span>. REX answers in the same language you use.
            </p>
          </div>

          <button
            type="button"
            onClick={() => onNavigate("live")}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-5 py-3 text-xs font-semibold text-white shadow-sm transition-opacity hover:opacity-95"
          >
            <PhoneCall className="h-4 w-4" />
            {isCallActive ? "Return to Call" : "Open Voice Agent"}
            <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* 3 Simple User-Friendly Summary Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Assistant Status
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50">
                {!isOnline ? "Offline" : !isAiReachable ? "AI Offline" : "Ready"}
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/20 bg-cyan-500/10 text-cyan-400">
              <ShieldCheck className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400">
            <span>{isOnline && isAiReachable ? "All services connected" : "Check Preferences"}</span>
            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={checkingHealth}
              className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${checkingHealth ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Voice Persona
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50">
                {currentVoice.label} Voice
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-500/20 bg-violet-500/10 text-violet-400">
              <Volume2 className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400">
            <span>{currentVoice.description}</span>
            <button
              type="button"
              onClick={() => onNavigate("settings")}
              className="text-cyan-400 hover:text-cyan-300"
            >
              Change →
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                This Session
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50 tabular-nums">
                {sessionStats.totalCalls} calls · {liveTranscripts.length} replies
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-400">
              <Activity className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400 tabular-nums">
            <span>Last call duration</span>
            <span className="text-slate-200">
              {sessionStats.lastCallDurationSec > 0
                ? formatCallDuration(sessionStats.lastCallDurationSec)
                : "—"}
            </span>
          </div>
        </div>
      </div>

      {/* Starter Prompts or Recent Conversations */}
      <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              {liveTranscripts.length === 0 ? "Try Asking REX" : "Recent Conversations"}
            </h3>
            <p className="mt-0.5 text-xs text-slate-400">
              {liveTranscripts.length === 0
                ? "Click a question below to test REX in any supported language"
                : "Latest exchanges from this session"}
            </p>
          </div>
          {liveTranscripts.length > 0 && (
            <button
              type="button"
              onClick={() => onNavigate("history")}
              className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
            >
              View all →
            </button>
          )}
        </div>

        {liveTranscripts.length === 0 ? (
          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
            {SAMPLE_VOICE_PROMPTS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onTestPromptInLiveChat(item.text, "auto")}
                className="flex w-full items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-[#080D18] px-3.5 py-2.5 text-left transition-colors hover:border-cyan-500/40 hover:bg-[#0D1628]"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                    <span className="text-[11px] font-semibold text-slate-200">
                      {item.label}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate text-xs text-slate-400">{item.text}</p>
                </div>
                <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
              </button>
            ))}
          </div>
        ) : (
          <div className="mt-4 space-y-2.5">
            {liveTranscripts.slice(0, 4).map((turn) => (
              <div
                key={turn.id}
                className="rounded-xl border border-slate-800/80 bg-[#080D18] p-3 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <LanguageBadge language={turn.detectedLanguage} />
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">
                      {turn.mode}
                    </span>
                  </div>
                  <span className="inline-flex items-center gap-1 text-[11px] text-slate-500 tabular-nums">
                    <Clock className="h-3 w-3" />
                    {turn.timestamp}
                  </span>
                </div>
                <p className="mt-2 truncate font-medium text-slate-100">
                  {turn.customerMessage}
                </p>
                <p className="mt-1 line-clamp-2 text-slate-400">{turn.aiResponse}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
