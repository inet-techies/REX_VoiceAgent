import React from "react";
import {
  Activity,
  ArrowUpRight,
  AudioWaveform,
  Clock,
  Globe2,
  Mic,
  PhoneCall,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Volume2,
} from "lucide-react";
import { SAMPLE_VOICE_PROMPTS } from "../data/samplePrompts";
import { LanguageBadge } from "../components/common/Badge";
import {
  formatCallDuration,
  getSpeechRecognitionConstructor,
  isSpeechSynthesisSupported,
} from "../utils/helpers";

export default function DashboardPage({
  onNavigate,
  onRefreshHealth,
  checkingHealth,
  health,
  sessionStats,
  liveTranscripts,
  isCallActive,
  onTestPromptInLiveChat,
}) {
  const isOnline = health?.reachable === true;
  const isConfigured = health?.aiConfigured !== false;
  const sttSupported = Boolean(getSpeechRecognitionConstructor());
  const ttsSupported = isSpeechSynthesisSupported();

  const turnsWithLatency = liveTranscripts.filter(
    (item) => typeof item.latencyMs === "number"
  );
  const avgLatencyMs =
    turnsWithLatency.length > 0
      ? Math.round(
          turnsWithLatency.reduce((sum, item) => sum + item.latencyMs, 0) /
            turnsWithLatency.length
        )
      : null;

  const langCounts = liveTranscripts.reduce(
    (acc, item) => {
      const lang = item.detectedLanguage || "english";
      acc[lang] = (acc[lang] || 0) + 1;
      return acc;
    },
    { english: 0, tamil: 0, tanglish: 0, hindi: 0 }
  );

  const totalLangTurns = Math.max(1, liveTranscripts.length);

  return (
    <div className="space-y-6">
      {/* Voice AI Hero Card */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-800/80 bg-gradient-to-br from-[#0E1629] via-[#0B1222] to-[#090F1C] p-6 shadow-sm">
        <div className="flex flex-col justify-between gap-5 md:flex-row md:items-center">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-[11px] font-medium text-cyan-300">
                <AudioWaveform className="h-3.5 w-3.5" />
                I-NET Secure Labs · REX AI
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  isCallActive
                    ? "border-emerald-500/35 bg-emerald-500/15 text-emerald-300"
                    : isOnline
                    ? "border-emerald-500/25 bg-emerald-500/10 text-emerald-300"
                    : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isCallActive
                      ? "animate-pulse bg-emerald-400"
                      : isOnline
                      ? "bg-emerald-400"
                      : "bg-rose-400"
                  }`}
                />
                {isCallActive
                  ? "Voice Call Active"
                  : isOnline
                  ? "Ready for Voice Calls"
                  : "Service Offline"}
              </span>
            </div>

            <h2 className="text-lg font-semibold tracking-tight text-slate-50 sm:text-xl">
              Multilingual AI Voice Assistant
            </h2>
            <p className="max-w-2xl text-xs leading-relaxed text-slate-400">
              Speak naturally in <span className="text-slate-200">English</span>,{" "}
              <span className="text-slate-200">தமிழ் (Tamil)</span>,{" "}
              <span className="text-slate-200">Tanglish</span>, or{" "}
              <span className="text-slate-200">हिंदी (Hindi)</span> for I-NET company info, services,
              Corpzee citizen portal, projects, careers, and office contacts—with real-time voice interruption.
            </p>
          </div>

          <button
            type="button"
            onClick={() => onNavigate("live")}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-5 py-3 text-xs font-semibold text-white shadow-sm transition-opacity hover:opacity-95"
          >
            <PhoneCall className="h-4 w-4" />
            {isCallActive ? "Return to Call" : "Launch Voice Agent"}
            <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Genuine Session Metrics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                AI Service
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50">
                {isOnline ? (isConfigured ? "Connected" : "Config Needed") : "Offline"}
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/20 bg-cyan-500/10 text-cyan-400">
              <ShieldCheck className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400">
            <span className="truncate font-mono text-[11px]">
              {isOnline ? health.aiModel || health.aiMode : "Disconnected"}
            </span>
            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={checkingHealth}
              className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${checkingHealth ? "animate-spin" : ""}`} />
              Check
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Voice Calls
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50 tabular-nums">
                {sessionStats.totalCalls}
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-400">
              <PhoneCall className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400 tabular-nums">
            <span>Last duration</span>
            <span className="text-slate-200">
              {sessionStats.lastCallDurationSec > 0
                ? formatCallDuration(sessionStats.lastCallDurationSec)
                : "—"}
            </span>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Session Turns
              </p>
              <p className="mt-2 text-lg font-semibold text-slate-50 tabular-nums">
                {liveTranscripts.length}
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-500/20 bg-violet-500/10 text-violet-400">
              <Activity className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-3 text-xs text-slate-400 tabular-nums">
            <span>Avg. response</span>
            <span className="text-slate-200">
              {avgLatencyMs != null ? `${(avgLatencyMs / 1000).toFixed(1)}s` : "—"}
            </span>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Languages Used
              </p>
              <p className="mt-2 text-sm font-semibold text-slate-100 tabular-nums">
                EN {langCounts.english} · TA {langCounts.tamil} · TG {langCounts.tanglish} · HI {langCounts.hindi}
              </p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-blue-500/20 bg-blue-500/10 text-blue-400">
              <Globe2 className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3.5 flex h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            {liveTranscripts.length > 0 && (
              <>
                <div
                  style={{ width: `${(langCounts.english / totalLangTurns) * 100}%` }}
                  className="bg-blue-400"
                />
                <div
                  style={{ width: `${(langCounts.tamil / totalLangTurns) * 100}%` }}
                  className="bg-violet-400"
                />
                <div
                  style={{ width: `${(langCounts.tanglish / totalLangTurns) * 100}%` }}
                  className="bg-cyan-400"
                />
                <div
                  style={{ width: `${(langCounts.hindi / totalLangTurns) * 100}%` }}
                  className="bg-amber-400"
                />
              </>
            )}
          </div>
        </div>
      </div>

      {/* Audio Capabilities + Starter Prompts / Recent Turns */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5 lg:col-span-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Voice Hardware & Capabilities
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Browser audio pipeline status for live calls
          </p>

          <div className="mt-4 space-y-3 text-xs">
            <div className="flex items-center justify-between rounded-xl border border-slate-800/80 bg-[#080D18] p-3">
              <div className="flex items-center gap-2.5">
                <Mic className="h-4 w-4 text-cyan-400" />
                <div>
                  <p className="font-medium text-slate-200">Microphone Speech Input</p>
                  <p className="text-[11px] text-slate-500">Continuous listening & barge-in</p>
                </div>
              </div>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  sttSupported
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
              >
                {sttSupported ? "Ready" : "Text Only"}
              </span>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-slate-800/80 bg-[#080D18] p-3">
              <div className="flex items-center gap-2.5">
                <Volume2 className="h-4 w-4 text-blue-400" />
                <div>
                  <p className="font-medium text-slate-200">Spoken Voice Output</p>
                  <p className="text-[11px] text-slate-500">Auto-matched to reply language</p>
                </div>
              </div>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  ttsSupported
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
              >
                {ttsSupported ? "Ready" : "Unavailable"}
              </span>
            </div>

            {!sttSupported && (
              <p className="rounded-xl border border-amber-500/20 bg-amber-500/10 p-3 text-[11px] leading-relaxed text-amber-200">
                Use Chrome or Microsoft Edge for live microphone voice calling, or type questions directly in Voice Agent.
              </p>
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5 lg:col-span-7">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                {liveTranscripts.length === 0 ? "Try Asking REX" : "Recent Conversations"}
              </h3>
              <p className="mt-0.5 text-xs text-slate-400">
                {liveTranscripts.length === 0
                  ? "Select an I-NET Secure Labs prompt in any supported language"
                  : "Latest voice and chat exchanges from this session"}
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
            <div className="mt-4 space-y-2.5">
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
                      {turn.latencyMs != null ? ` · ${turn.latencyMs}ms` : ""}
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
    </div>
  );
}
