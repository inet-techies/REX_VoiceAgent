import React from "react";
import {
  AudioWaveform,
  History,
  LayoutDashboard,
  PhoneCall,
  RefreshCw,
  SlidersHorizontal,
  X,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "dashboard", label: "Overview", icon: LayoutDashboard },
  { id: "live", label: "Voice Agent", icon: PhoneCall },
  { id: "history", label: "Transcripts", icon: History },
  { id: "settings", label: "Preferences", icon: SlidersHorizontal },
];

export default function Sidebar({
  activePage,
  onNavigate,
  mobileOpen,
  onCloseMobile,
  health,
  checkingHealth,
  onRefreshHealth,
  isCallActive,
}) {
  const isOnline = health?.reachable === true;
  const isConfigured = health?.aiConfigured !== false;

  const statusDotClass = !isOnline
    ? "bg-rose-400"
    : !isConfigured
    ? "bg-amber-400"
    : "bg-emerald-400";

  const statusTitle = !isOnline
    ? "Service Offline"
    : !isConfigured
    ? "Setup Incomplete"
    : "REX Engine Ready";

  const statusSubtitle = !isOnline
    ? "Voice server unavailable"
    : health?.aiModel
    ? health.aiModel
    : `Mode: ${health.aiMode}`;

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-40 bg-black/65 backdrop-blur-xs lg:hidden"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-slate-800/75 bg-[#090E1A] transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Header */}
        <div className="flex h-16 items-center justify-between border-b border-slate-800/75 px-5">
          <button
            type="button"
            onClick={() => {
              onNavigate("dashboard");
              onCloseMobile();
            }}
            className="flex items-center gap-3 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-400/30 bg-gradient-to-br from-cyan-500/20 to-blue-600/20 text-cyan-300 shadow-sm">
              <AudioWaveform className="h-5 w-5" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-slate-50">
                REX AI
              </p>
              <p className="text-[11px] text-slate-400">
                I-NET Voice Assistant
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200 lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 space-y-1.5 overflow-y-auto px-3 py-4" aria-label="Primary navigation">
          <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
            Navigation
          </p>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onNavigate(item.id);
                  onCloseMobile();
                }}
                className={`group flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                  isActive
                    ? "border border-cyan-500/25 bg-gradient-to-r from-cyan-500/12 to-blue-500/10 text-slate-50 shadow-xs"
                    : "border border-transparent text-slate-400 hover:bg-slate-800/50 hover:text-slate-100"
                }`}
              >
                <span className="flex items-center gap-3">
                  <Icon
                    className={`h-4 w-4 transition-colors ${
                      isActive ? "text-cyan-400" : "text-slate-400 group-hover:text-slate-200"
                    }`}
                  />
                  <span>{item.label}</span>
                </span>

                {item.id === "live" && (
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                      isCallActive
                        ? "border-emerald-500/35 bg-emerald-500/15 text-emerald-300"
                        : "border-cyan-500/25 bg-cyan-500/10 text-cyan-300"
                    }`}
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        isCallActive ? "animate-pulse bg-emerald-400" : "bg-cyan-400"
                      }`}
                    />
                    {isCallActive ? "Live" : "Talk"}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom Service Card */}
        <div className="border-t border-slate-800/75 p-3.5">
          <div className="rounded-xl border border-slate-800/80 bg-[#060A13] p-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className={`h-2 w-2 rounded-full ${statusDotClass}`} />
                <span className="text-xs font-semibold text-slate-100">
                  {statusTitle}
                </span>
              </div>
              <button
                type="button"
                onClick={onRefreshHealth}
                disabled={checkingHealth}
                title="Refresh service status"
                className="rounded-md p-1 text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-200 disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? "animate-spin" : ""}`} />
              </button>
            </div>

            <p className="mt-1.5 truncate font-mono text-[11px] text-slate-400">
              {statusSubtitle}
            </p>

            {health?.latencyMs != null && (
              <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                <span>Ping latency</span>
                <span className="text-slate-300">{health.latencyMs} ms</span>
              </div>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}
