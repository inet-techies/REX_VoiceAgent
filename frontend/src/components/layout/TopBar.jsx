import React, { useMemo, useState } from "react";
import {
  Menu,
  PhoneCall,
  Search,
  SlidersHorizontal,
  Wifi,
  WifiOff,
} from "lucide-react";

export default function TopBar({
  pageTitle,
  pageSubtitle,
  onOpenMobileMenu,
  onNavigate,
  health,
  searchQuery,
  onSearchChange,
  liveTranscripts = [],
  isCallActive = false,
}) {
  const [searchFocused, setSearchFocused] = useState(false);

  const quickSearchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];

    return liveTranscripts
      .filter(
        (item) =>
          item.customerMessage.toLowerCase().includes(q) ||
          item.aiResponse.toLowerCase().includes(q) ||
          item.detectedLanguage.toLowerCase().includes(q)
      )
      .slice(0, 5)
      .map((item) => ({
        id: item.id,
        title: item.customerMessage,
        subtitle: `${item.detectedLanguage} · ${item.timestamp}`,
      }));
  }, [liveTranscripts, searchQuery]);

  const isOnline = health?.reachable === true;
  const isConfigured = health?.aiConfigured !== false;
  const isAiReachable =
    (health?.aiServiceReachable ?? health?.colabReachable) !== false;

  const statusPillStyle = !isOnline
    ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
    : !isConfigured || !isAiReachable
      ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
      : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";

  const statusLabel = !isOnline
    ? "Offline"
    : !isConfigured
      ? "Setup Needed"
      : !isAiReachable
        ? "AI Offline"
        : "AI Ready";

  return (
    <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-slate-800/75 bg-[#090E1A]/90 px-4 backdrop-blur-md sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          className="rounded-lg border border-slate-800 bg-slate-900/80 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="min-w-0">
          <h1 className="truncate text-base font-semibold text-slate-50 sm:text-lg">
            {pageTitle}
          </h1>
          {pageSubtitle && (
            <p className="hidden truncate text-xs text-slate-400 sm:block">
              {pageSubtitle}
            </p>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2.5 sm:gap-3">
        {/* Session transcript search (shown only when transcripts exist) */}
        {liveTranscripts.length > 0 && (
          <div className="relative hidden md:block">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              onFocus={() => setSearchFocused(true)}
              onBlur={() => window.setTimeout(() => setSearchFocused(false), 160)}
              placeholder="Search transcripts..."
              className="w-48 rounded-xl border border-slate-800 bg-[#060A13] py-1.5 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/50 focus:outline-none lg:w-60"
            />

            {searchFocused && searchQuery.trim() && (
              <div className="absolute right-0 mt-2 w-72 rounded-xl border border-slate-800 bg-[#0C1322] p-2 shadow-2xl">
                {quickSearchMatches.length === 0 ? (
                  <p className="px-2.5 py-2 text-xs text-slate-400">
                    No matches for "{searchQuery}".
                  </p>
                ) : (
                  <div className="space-y-1">
                    {quickSearchMatches.map((match) => (
                      <button
                        key={match.id}
                        type="button"
                        onMouseDown={() => {
                          onNavigate("history");
                          setSearchFocused(false);
                        }}
                        className="flex w-full flex-col rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-slate-800/80"
                      >
                        <span className="truncate text-xs font-medium text-slate-100">
                          {match.title}
                        </span>
                        <span className="text-[11px] capitalize text-slate-400">
                          {match.subtitle}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Active call shortcut */}
        {isCallActive && (
          <button
            type="button"
            onClick={() => onNavigate("live")}
            className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-3 py-1 text-xs font-medium text-emerald-300"
          >
            <PhoneCall className="h-3 w-3 animate-pulse" />
            <span className="hidden sm:inline">In Voice Call</span>
          </button>
        )}

        {/* Engine status */}
        <button
          type="button"
          onClick={() => onNavigate("settings")}
          title="Connection & voice preferences"
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-opacity hover:opacity-90 ${statusPillStyle}`}
        >
          {isOnline ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
          <span className="hidden sm:inline">{statusLabel}</span>
        </button>

        {/* Preferences icon */}
        <button
          type="button"
          onClick={() => onNavigate("settings")}
          title="Voice & service preferences"
          className="rounded-xl border border-slate-800 bg-[#060A13] p-2 text-slate-300 transition-colors hover:border-slate-700 hover:text-slate-100"
          aria-label="Open preferences"
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
      </div>
    </header>
  );
}
