import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Mic,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldAlert,
  SlidersHorizontal,
  Volume2,
} from "lucide-react";
import {
  DEFAULT_BACKEND_URL,
  buildTtsAudioUrl,
  getSavedBackendUrl,
  saveBackendUrl,
} from "../services/api";
import {
  VOICE_PROFILES,
  configureUtteranceVoice,
  formatAdapterLabel,
  getSpeechRecognitionConstructor,
  isSpeechSynthesisSupported,
} from "../utils/helpers";

export default function SettingsPage({
  health,
  checkingHealth,
  onRefreshHealth,
  defaultLanguage,
  onDefaultLanguageChange,
  voiceSettings,
  onUpdateVoiceSettings,
}) {
  const [urlInput, setUrlInput] = useState(getSavedBackendUrl());
  const [savedBanner, setSavedBanner] = useState(false);
  const [availableVoices, setAvailableVoices] = useState([]);
  const [voiceTestNote, setVoiceTestNote] = useState(null);
  const testAudioRef = React.useRef(null);

  const sttSupported = Boolean(getSpeechRecognitionConstructor());
  const ttsSupported = isSpeechSynthesisSupported();

  useEffect(() => {
    if (!ttsSupported) return;

    function loadVoices() {
      const list = window.speechSynthesis.getVoices() || [];
      setAvailableVoices(list);
    }

    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    return () => {
      window.speechSynthesis.onvoiceschanged = null;
      if (testAudioRef.current) {
        testAudioRef.current.pause();
        testAudioRef.current.removeAttribute("src");
        testAudioRef.current = null;
      }
    };
  }, [ttsSupported]);

  async function handleSaveAndTest(e) {
    e.preventDefault();
    const cleaned = saveBackendUrl(urlInput);
    setUrlInput(cleaned);
    setSavedBanner(true);
    await onRefreshHealth(cleaned);
    window.setTimeout(() => setSavedBanner(false), 2500);
  }

  async function handleResetDefault() {
    const cleaned = saveBackendUrl(DEFAULT_BACKEND_URL);
    setUrlInput(cleaned);
    await onRefreshHealth(cleaned);
  }

  function handleTestVoice(lang) {
    setVoiceTestNote(null);
    if (testAudioRef.current) {
      testAudioRef.current.pause();
      testAudioRef.current.removeAttribute("src");
      testAudioRef.current = null;
    }
    if (ttsSupported) {
      window.speechSynthesis.cancel();
    }

    const sampleText =
      lang === "tamil"
        ? "ஹாய் வணக்கம்! நான் I-NET-ல இருந்து ரெக்ஸ் பேசுறேன் — சொல்லுங்க, என்ன விஷயம்?"
        : lang === "hindi"
          ? "अरे हेलो! मैं I-NET से रेक्स बोल रहा हूँ — बताओ यार, आज क्या हेल्प चाहिए?"
          : "Hey there! Rex here from I-NET — what's up? How can I help you out today?";

    const playBrowserFallback = () => {
      if (!ttsSupported) {
        setVoiceTestNote("Speech playback is not available in this browser.");
        return;
      }
      const utterance = new window.SpeechSynthesisUtterance(sampleText);
      configureUtteranceVoice(utterance, {
        detectedLanguage: lang,
        voiceSettings,
        availableVoices,
      });
      window.speechSynthesis.speak(utterance);
    };

    const ttsUrl = buildTtsAudioUrl({
      text: sampleText,
      language: lang,
      voiceProfile: voiceSettings?.voiceProfile || "female",
      speechRate: voiceSettings?.speechRate || 1.0,
    });
    if (typeof Audio !== "undefined" && ttsUrl) {
      const audio = new Audio(ttsUrl);
      testAudioRef.current = audio;
      audio.onended = () => {
        if (testAudioRef.current === audio) testAudioRef.current = null;
      };
      audio.onerror = () => {
        if (testAudioRef.current === audio) testAudioRef.current = null;
        playBrowserFallback();
      };
      audio.play().catch(() => {
        if (testAudioRef.current === audio) testAudioRef.current = null;
        playBrowserFallback();
      });
      return;
    }

    playBrowserFallback();
  }

  const englishVoices = availableVoices.filter((v) =>
    v.lang.toLowerCase().startsWith("en")
  );
  const tamilVoices = availableVoices.filter((v) =>
    v.lang.toLowerCase().startsWith("ta")
  );
  const hindiVoices = availableVoices.filter((v) =>
    v.lang.toLowerCase().startsWith("hi")
  );

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      {/* Voice Preferences */}
      <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <Volume2 className="h-4 w-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-slate-100">
              Voice Input & Playback Preferences
            </h2>
          </div>
          <div className="flex items-center gap-2 text-[11px]">
            <span
              className={`rounded-full border px-2.5 py-0.5 ${sttSupported
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
            >
              <Mic className="mr-1 inline h-3 w-3" />
              {sttSupported ? "Mic Ready" : "Text Only"}
            </span>
            <span
              className={`rounded-full border px-2.5 py-0.5 ${ttsSupported
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
            >
              {ttsSupported ? "Audio Ready" : "Audio Unavailable"}
            </span>
          </div>
        </div>

        <div className="mt-5 space-y-4">
          {/* Voice Persona Selector: Female, Male, Baby */}
          <div className="rounded-xl border border-slate-800 bg-[#060A13] p-3.5">
            <p className="text-xs font-medium text-slate-100">
              REX Voice Style
            </p>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Choose Female, Male, or Baby voice for spoken replies across all languages.
            </p>
            <div className="mt-3 grid grid-cols-3 gap-2.5">
              {VOICE_PROFILES.map((profile) => {
                const active = (voiceSettings.voiceProfile || "female") === profile.id;
                return (
                  <button
                    key={profile.id}
                    type="button"
                    onClick={() => onUpdateVoiceSettings({ voiceProfile: profile.id })}
                    className={`rounded-xl border px-3 py-2.5 text-left transition-all ${active
                        ? "border-cyan-500/60 bg-cyan-500/15 text-slate-50 shadow-xs"
                        : "border-slate-800 bg-[#0C1322] text-slate-300 hover:border-slate-700 hover:text-slate-100"
                      }`}
                  >
                    <p className="text-xs font-semibold">{profile.label}</p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      {profile.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <label className="flex items-center justify-between gap-4 rounded-xl border border-slate-800 bg-[#060A13] p-3.5 text-xs">
            <div>
              <p className="font-medium text-slate-100">
                Speak REX replies aloud automatically
              </p>
              <p className="mt-0.5 text-[11px] text-slate-400">
                Automatically matches voice output language to each reply (with instant voice barge-in)
              </p>
            </div>
            <input
              type="checkbox"
              checked={voiceSettings.autoSpeakReplies}
              onChange={(e) =>
                onUpdateVoiceSettings({ autoSpeakReplies: e.target.checked })
              }
              className="h-4 w-4 accent-cyan-500"
            />
          </label>

          <div className="rounded-xl border border-slate-800 bg-[#060A13] p-3.5">
            <label
              htmlFor="default-lang"
              className="block text-xs font-medium text-slate-200"
            >
              Default Microphone Speech Locale
            </label>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Sets initial speech-recognition listening locale. Response language is always detected from what you say.
            </p>
            <select
              id="default-lang"
              value={defaultLanguage}
              onChange={(e) => onDefaultLanguageChange(e.target.value)}
              className="mt-2.5 w-full rounded-xl border border-slate-800 bg-[#0C1322] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none sm:w-72"
            >
              <option value="auto" className="bg-[#090E1A]">Auto / Indian English (en-IN)</option>
              <option value="english" className="bg-[#090E1A]">English (en-IN)</option>
              <option value="tamil" className="bg-[#090E1A]">Tamil (ta-IN)</option>
              <option value="tanglish" className="bg-[#090E1A]">Tanglish (en-IN)</option>
              <option value="hindi" className="bg-[#090E1A]">Hindi (hi-IN)</option>
            </select>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#060A13] p-3.5">
            <label
              htmlFor="speech-rate"
              className="block text-xs font-medium text-slate-300"
            >
              Voice Speed ({voiceSettings.speechRate.toFixed(1)}x)
            </label>
            <input
              id="speech-rate"
              type="range"
              min="0.7"
              max="1.4"
              step="0.1"
              value={voiceSettings.speechRate}
              onChange={(e) =>
                onUpdateVoiceSettings({ speechRate: Number(e.target.value) })
              }
              className="mt-2.5 w-full max-w-xs accent-cyan-400"
            />
          </div>

          <details className="rounded-xl border border-slate-800 bg-[#060A13] p-3.5">
            <summary className="cursor-pointer text-xs font-medium text-slate-300 hover:text-slate-100">
              Advanced system voice overrides (optional)
            </summary>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label
                  htmlFor="english-voice"
                  className="block text-xs font-medium text-slate-300"
                >
                  English / Tanglish Voice
                </label>
                <select
                  id="english-voice"
                  value={voiceSettings.englishVoiceURI}
                  onChange={(e) =>
                    onUpdateVoiceSettings({ englishVoiceURI: e.target.value })
                  }
                  className="mt-1.5 w-full rounded-xl border border-slate-800 bg-[#0C1322] px-3 py-2 text-xs text-slate-100 focus:outline-none"
                >
                  <option value="" className="bg-[#090E1A]">Auto by Voice Style</option>
                  {englishVoices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI} className="bg-[#090E1A]">
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="tamil-voice"
                  className="block text-xs font-medium text-slate-300"
                >
                  Tamil Voice
                </label>
                <select
                  id="tamil-voice"
                  value={voiceSettings.tamilVoiceURI}
                  onChange={(e) =>
                    onUpdateVoiceSettings({ tamilVoiceURI: e.target.value })
                  }
                  className="mt-1.5 w-full rounded-xl border border-slate-800 bg-[#0C1322] px-3 py-2 text-xs text-slate-100 focus:outline-none"
                >
                  <option value="" className="bg-[#090E1A]">
                    {tamilVoices.length > 0 ? "Auto by Voice Style" : "No Tamil OS voice found"}
                  </option>
                  {tamilVoices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI} className="bg-[#090E1A]">
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="hindi-voice"
                  className="block text-xs font-medium text-slate-300"
                >
                  Hindi Voice
                </label>
                <select
                  id="hindi-voice"
                  value={voiceSettings.hindiVoiceURI || ""}
                  onChange={(e) =>
                    onUpdateVoiceSettings({ hindiVoiceURI: e.target.value })
                  }
                  className="mt-1.5 w-full rounded-xl border border-slate-800 bg-[#0C1322] px-3 py-2 text-xs text-slate-100 focus:outline-none"
                >
                  <option value="" className="bg-[#090E1A]">
                    {hindiVoices.length > 0 ? "Auto by Voice Style" : "No Hindi OS voice found"}
                  </option>
                  {hindiVoices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI} className="bg-[#090E1A]">
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </details>

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <button
              type="button"
              onClick={() => handleTestVoice("english")}
              disabled={!ttsSupported}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-700 disabled:opacity-50"
            >
              <Volume2 className="h-3.5 w-3.5 text-blue-400" />
              Test English
            </button>
            <button
              type="button"
              onClick={() => handleTestVoice("tamil")}
              disabled={!ttsSupported}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-700 disabled:opacity-50"
            >
              <Volume2 className="h-3.5 w-3.5 text-violet-400" />
              Test Tamil
            </button>
            <button
              type="button"
              onClick={() => handleTestVoice("hindi")}
              disabled={!ttsSupported}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-700 disabled:opacity-50"
            >
              <Volume2 className="h-3.5 w-3.5 text-amber-400" />
              Test Hindi
            </button>
            {voiceTestNote && (
              <span className="text-xs text-amber-300">{voiceTestNote}</span>
            )}
          </div>
        </div>
      </div>

      {/* Service Connection & Health */}
      <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-5 shadow-sm">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <SlidersHorizontal className="h-4 w-4 text-cyan-400" />
            <h3 className="text-base font-semibold text-slate-100">
              AI Service Endpoint
            </h3>
          </div>
          <span
            className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${health?.reachable
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
              }`}
          >
            {health?.reachable ? "Connected" : "Offline"}
          </span>
        </div>

        <form onSubmit={handleSaveAndTest} className="mt-4 space-y-3">
          <div>
            <label
              htmlFor="backend-url"
              className="block text-xs font-medium text-slate-300"
            >
              Voice Server URL
            </label>
            <div className="mt-1.5 flex flex-col gap-2.5 sm:flex-row">
              <input
                id="backend-url"
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="http://127.0.0.1:8001"
                className="flex-1 rounded-xl border border-slate-800 bg-[#060A13] px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none"
              />
              <button
                type="submit"
                disabled={checkingHealth}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-95 disabled:opacity-60"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? "animate-spin" : ""}`} />
                Test Connection
              </button>
              <button
                type="button"
                onClick={handleResetDefault}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-700 hover:text-slate-100"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
            {savedBanner && (
              <p className="mt-2 inline-flex items-center gap-1.5 text-xs text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Endpoint verified and updated.
              </p>
            )}
          </div>
        </form>

        {health?.reachable ? (
          <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-[#060A13] p-3">
              <p className="text-slate-400">Assistant Status</p>
              <p
                className={`mt-1 font-medium ${!health.aiConfigured
                    ? "text-amber-300"
                    : (health.aiServiceReachable ?? health.colabReachable) === false
                      ? "text-amber-300"
                      : "text-emerald-300"
                  }`}
              >
                {health.aiConfigured
                  ? (health.aiServiceReachable ?? health.colabReachable) === false
                    ? `${formatAdapterLabel(health.aiProvider || health.aiMode)} offline`
                    : `Online (${formatAdapterLabel(health.aiProvider || health.aiMode)})`
                  : "Configuration required"}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-[#060A13] p-3">
              <p className="text-slate-400">Supported Languages</p>
              <p className="mt-1 font-medium capitalize text-slate-100">
                {health.supportedLanguages.join(", ")}
              </p>
            </div>
          </div>
        ) : (
          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-500/25 bg-rose-500/10 p-3.5 text-xs text-rose-200">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <div>
              <p className="font-medium text-rose-100">Voice server unreachable</p>
              <p className="mt-0.5 text-rose-200/85">
                {health?.error || "Ensure the voice server is running and click Test Connection."}
              </p>
            </div>
          </div>
        )}

        <div className="mt-4 flex items-center gap-2 text-[11px] text-slate-500">
          <Server className="h-3.5 w-3.5 text-slate-500" />
          <span>REX Voice Agent · I-NET Secure Labs Knowledge Grounded</span>
        </div>
      </div>
    </div>
  );
}
