import React, { useCallback, useEffect, useState } from "react";
import Sidebar from "./components/layout/Sidebar";
import TopBar from "./components/layout/TopBar";
import DashboardPage from "./pages/DashboardPage";
import LiveConversationsPage from "./pages/LiveConversationsPage";
import HistoryPage from "./pages/HistoryPage";
import SettingsPage from "./pages/SettingsPage";
import { checkBackendHealth, getSavedBackendUrl } from "./services/api";
import {
  formatTimestamp,
  loadVoiceSettings,
  saveVoiceSettings,
} from "./utils/helpers";

const PAGE_METADATA = {
  dashboard: {
    title: "Overview",
    subtitle: "I-NET Secure Labs · REX AI Voice Agent Control Center",
  },
  live: {
    title: "Voice Agent",
    subtitle: "Live multilingual voice conversation in English, Tamil, Tanglish & Hindi",
  },
  history: {
    title: "Transcripts",
    subtitle: "Voice and chat conversations captured in this session",
  },
  settings: {
    title: "Preferences",
    subtitle: "Voice playback, microphone locale & connection status",
  },
};

function createInitialMessages() {
  return [
    {
      id: "welcome-ai",
      sender: "ai",
      text: "Hey there! I'm Rex from I-NET — hit Start Call and talk to me in English, Tamil, Tanglish, or Hindi, or just type your question below!",
      detectedLanguage: "english",
      latencyMs: null,
      timestamp: "Ready",
    },
  ];
}

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");

  // Live backend /health state
  const [health, setHealth] = useState({
    reachable: false,
    baseUrl: getSavedBackendUrl(),
    aiMode: "checking",
    aiConfigured: true,
    supportedLanguages: ["english", "tamil", "tanglish", "hindi"],
  });
  const [checkingHealth, setCheckingHealth] = useState(false);

  // Voice settings & browser-call session metrics (strictly genuine state)
  const [voiceSettings, setVoiceSettings] = useState(loadVoiceSettings);
  const [isCallActive, setIsCallActive] = useState(false);
  const [sessionStats, setSessionStats] = useState({
    totalCalls: 0,
    lastCallDurationSec: 0,
    totalCallsDurationSec: 0,
  });

  // Live Conversations state
  const [messages, setMessages] = useState(createInitialMessages);
  const [selectedLanguage, setSelectedLanguage] = useState("auto");
  const [draftInput, setDraftInput] = useState("");
  const [liveTranscripts, setLiveTranscripts] = useState([]);

  const refreshHealth = useCallback(async (overrideUrl) => {
    setCheckingHealth(true);
    const status = await checkBackendHealth(overrideUrl);
    setHealth(status);
    setCheckingHealth(false);
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  function handleUpdateVoiceSettings(patch) {
    setVoiceSettings((prev) => saveVoiceSettings({ ...prev, ...patch }));
  }

  function handleAppendMessage(msg) {
    setMessages((prev) => [...prev, msg]);
  }

  function handleUpdateMessage(messageId, patch) {
    if (!messageId) return;
    setMessages((prev) =>
      prev.map((m) => (m.id === messageId ? { ...m, ...patch } : m))
    );
  }

  function handleMarkMessageInterrupted(messageId) {
    if (!messageId) return;
    setMessages((prev) =>
      prev.map((m) => (m.id === messageId ? { ...m, interrupted: true } : m))
    );
  }

  function handleClearChat() {
    setMessages(createInitialMessages());
    setDraftInput("");
  }

  function handleRecordLiveTranscript(entry) {
    setLiveTranscripts((prev) => [
      {
        id: `SESSION-${Date.now()}`,
        customerMessage: entry.customerMessage,
        aiResponse: entry.aiResponse,
        detectedLanguage: entry.detectedLanguage,
        latencyMs: entry.latencyMs,
        mode: entry.mode || "text",
        timestamp: formatTimestamp(new Date()),
      },
      ...prev,
    ]);
  }

  function handleCallStarted() {
    setIsCallActive(true);
    setSessionStats((prev) => ({
      ...prev,
      totalCalls: prev.totalCalls + 1,
    }));
  }

  function handleCallEnded(durationSec) {
    setIsCallActive(false);
    setSessionStats((prev) => ({
      ...prev,
      lastCallDurationSec: durationSec,
      totalCallsDurationSec: prev.totalCallsDurationSec + durationSec,
    }));
  }

  function handleTestPromptInLiveChat(promptText, languageHint = "auto") {
    setSelectedLanguage(languageHint || "auto");
    setDraftInput(promptText);
    setActivePage("live");
  }

  const pageMeta = PAGE_METADATA[activePage] || PAGE_METADATA.dashboard;

  return (
    <div className="flex h-screen overflow-hidden bg-[#070B14] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        health={health}
        checkingHealth={checkingHealth}
        onRefreshHealth={() => refreshHealth()}
        isCallActive={isCallActive}
      />

      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <TopBar
          pageTitle={pageMeta.title}
          pageSubtitle={pageMeta.subtitle}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onNavigate={setActivePage}
          health={health}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          liveTranscripts={liveTranscripts}
          isCallActive={isCallActive}
        />

        <main
          className={
            activePage === "live"
              ? "flex-1 min-h-0 overflow-hidden px-3 py-3 sm:px-5 sm:py-4"
              : "flex-1 min-h-0 overflow-y-auto px-4 py-5 sm:px-6"
          }
        >
          {activePage === "dashboard" && (
            <DashboardPage
              onNavigate={setActivePage}
              onRefreshHealth={() => refreshHealth()}
              checkingHealth={checkingHealth}
              health={health}
              sessionStats={sessionStats}
              liveTranscripts={liveTranscripts}
              voiceSettings={voiceSettings}
              isCallActive={isCallActive}
              onTestPromptInLiveChat={handleTestPromptInLiveChat}
            />
          )}

          {activePage === "live" && (
            <LiveConversationsPage
              messages={messages}
              onAppendMessages={handleAppendMessage}
              onUpdateMessage={handleUpdateMessage}
              onMarkMessageInterrupted={handleMarkMessageInterrupted}
              onClearChat={handleClearChat}
              selectedLanguage={selectedLanguage}
              onLanguageChange={setSelectedLanguage}
              draftInput={draftInput}
              onDraftChange={setDraftInput}
              health={health}
              onNavigate={setActivePage}
              onRecordLiveTranscript={handleRecordLiveTranscript}
              voiceSettings={voiceSettings}
              onUpdateVoiceSettings={handleUpdateVoiceSettings}
              isCallActive={isCallActive}
              onCallStarted={handleCallStarted}
              onCallEnded={handleCallEnded}
            />
          )}

          {activePage === "history" && (
            <HistoryPage
              liveTranscripts={liveTranscripts}
              onTestPromptInLiveChat={handleTestPromptInLiveChat}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "settings" && (
            <SettingsPage
              health={health}
              checkingHealth={checkingHealth}
              onRefreshHealth={refreshHealth}
              defaultLanguage={selectedLanguage}
              onDefaultLanguageChange={setSelectedLanguage}
              voiceSettings={voiceSettings}
              onUpdateVoiceSettings={handleUpdateVoiceSettings}
            />
          )}
        </main>
      </div>
    </div>
  );
}
