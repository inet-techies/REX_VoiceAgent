import React, { useMemo, useState } from "react";
import { Filter, History as HistoryIcon, PhoneCall, Search, Sparkles } from "lucide-react";
import { LanguageBadge } from "../components/common/Badge";

export default function HistoryPage({
  liveTranscripts,
  onTestPromptInLiveChat,
  onNavigate,
}) {
  const [query, setQuery] = useState("");
  const [languageFilter, setLanguageFilter] = useState("all");
  const [selectedId, setSelectedId] = useState(null);

  const filtered = useMemo(() => {
    return liveTranscripts.filter((row) => {
      const matchesLang =
        languageFilter === "all" || row.detectedLanguage === languageFilter;
      const q = query.trim().toLowerCase();
      const matchesQuery =
        !q ||
        row.customerMessage.toLowerCase().includes(q) ||
        row.aiResponse.toLowerCase().includes(q) ||
        row.detectedLanguage.toLowerCase().includes(q);
      return matchesLang && matchesQuery;
    });
  }, [languageFilter, liveTranscripts, query]);

  const activeRow =
    filtered.find((item) => item.id === selectedId) || filtered[0] || null;

  return (
    <div className="space-y-5">
      {/* Filter bar */}
      <div className="flex flex-col justify-between gap-3 rounded-2xl border border-slate-800/80 bg-[#0C1322] p-4 sm:flex-row sm:items-center">
        <div className="flex flex-wrap items-center gap-2.5">
          <HistoryIcon className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Session Transcripts
          </h2>
          <span className="rounded-md border border-slate-700/80 bg-slate-900/90 px-2 py-0.5 text-[11px] font-medium text-slate-300 tabular-nums">
            {liveTranscripts.length} {liveTranscripts.length === 1 ? "turn" : "turns"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative flex-1 sm:flex-initial">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search session transcripts..."
              className="w-full rounded-xl border border-slate-800 bg-[#060A13] py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none sm:w-56"
            />
          </div>

          <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-2.5 py-1.5 text-xs">
            <Filter className="h-3.5 w-3.5 text-slate-400" />
            <select
              value={languageFilter}
              onChange={(e) => setLanguageFilter(e.target.value)}
              className="bg-transparent text-xs text-slate-200 focus:outline-none"
            >
              <option value="all" className="bg-[#090E1A]">All Languages</option>
              <option value="english" className="bg-[#090E1A]">English</option>
              <option value="tamil" className="bg-[#090E1A]">Tamil</option>
              <option value="tanglish" className="bg-[#090E1A]">Tanglish</option>
              <option value="hindi" className="bg-[#090E1A]">Hindi</option>
            </select>
          </div>
        </div>
      </div>

      {liveTranscripts.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-[#0C1322] p-10 text-center">
          <PhoneCall className="mx-auto h-8 w-8 text-slate-500" />
          <h3 className="mt-3 text-sm font-semibold text-slate-100">
            No conversations in this session yet
          </h3>
          <p className="mx-auto mt-1.5 max-w-md text-xs text-slate-400">
            Voice calls and messages exchanged with REX during this session will appear here automatically.
          </p>
          <button
            type="button"
            onClick={() => onNavigate("live")}
            className="mt-5 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
          >
            <PhoneCall className="h-3.5 w-3.5" />
            Start Voice Conversation
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-2.5 lg:col-span-7">
            {filtered.length === 0 ? (
              <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-8 text-center text-xs text-slate-400">
                No session transcripts matched "{query}".
              </div>
            ) : (
              filtered.map((item) => {
                const isSelected = activeRow?.id === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelectedId(item.id)}
                    className={`w-full rounded-2xl border p-4 text-left transition-colors ${
                      isSelected
                        ? "border-cyan-500/40 bg-[#111B30]"
                        : "border-slate-800/80 bg-[#0C1322] hover:border-slate-700"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase text-cyan-300">
                          {item.mode === "voice" ? "Voice Call" : "Text"}
                        </span>
                        <LanguageBadge language={item.detectedLanguage} />
                      </div>
                      <span className="text-[11px] text-slate-500 tabular-nums">
                        {item.timestamp}
                        {item.latencyMs != null ? ` · ${item.latencyMs}ms` : ""}
                      </span>
                    </div>

                    <p className="mt-2 line-clamp-2 text-xs font-medium text-slate-100">
                      {item.customerMessage}
                    </p>
                    <p className="mt-1 line-clamp-2 text-xs text-slate-400">
                      {item.aiResponse}
                    </p>
                  </button>
                );
              })
            )}
          </div>

          <div className="lg:col-span-5">
            {activeRow && (
              <div className="sticky top-22 rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5 shadow-sm">
                <div className="flex items-start justify-between gap-3 border-b border-slate-800 pb-4">
                  <div>
                    <p className="text-xs font-medium text-cyan-400">{activeRow.id}</p>
                    <h3 className="mt-1 text-base font-semibold text-slate-100">
                      {activeRow.mode === "voice" ? "Voice Turn" : "Text Turn"}
                    </h3>
                    <p className="mt-0.5 text-xs text-slate-400 tabular-nums">
                      {activeRow.timestamp}
                      {activeRow.latencyMs != null ? ` · ${activeRow.latencyMs} ms` : ""}
                    </p>
                  </div>
                  <LanguageBadge language={activeRow.detectedLanguage} />
                </div>

                <div className="mt-4 space-y-3 text-xs">
                  <div className="rounded-xl border border-blue-500/20 bg-blue-500/10 p-3">
                    <p className="text-[11px] font-semibold text-blue-300">User</p>
                    <p className="mt-1 leading-relaxed text-slate-100">
                      {activeRow.customerMessage}
                    </p>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-[#070B15] p-3">
                    <p className="text-[11px] font-semibold text-cyan-300">REX AI</p>
                    <p className="mt-1 leading-relaxed text-slate-200">
                      {activeRow.aiResponse}
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() =>
                    onTestPromptInLiveChat(activeRow.customerMessage, "auto")
                  }
                  className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2.5 text-xs font-semibold text-white transition-opacity hover:opacity-95"
                >
                  <Sparkles className="h-4 w-4" />
                  Open in Voice Agent
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
