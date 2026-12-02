import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Check,
  Copy,
  Globe,
  Loader2,
  Mic,
  MicOff,
  PhoneCall,
  PhoneOff,
  RotateCcw,
  SendHorizontal,
  Sparkles,
  Square,
  Trash2,
  User,
  Volume2,
  VolumeX,
} from "lucide-react";
import { SAMPLE_VOICE_PROMPTS } from "../data/samplePrompts";
import { sendChatMessage } from "../services/api";
import { LanguageBadge } from "../components/common/Badge";
import {
  copyToClipboard,
  detectTranscriptLanguage,
  evaluateBargeIn,
  formatCallDuration,
  formatTimestamp,
  getSpeechRecognitionConstructor,
  isDuplicateVoiceUtterance,
  isLikelySelfEcho,
  isSpeechSynthesisSupported,
} from "../utils/helpers";

const LANGUAGE_OPTIONS = [
  { id: "auto", label: "Auto (Mic: en-IN)" },
  { id: "english", label: "Mic: English (en-IN)" },
  { id: "tamil", label: "Mic: Tamil (ta-IN)" },
  { id: "tanglish", label: "Mic: Tanglish (en-IN)" },
  { id: "hindi", label: "Mic: Hindi (hi-IN)" },
];

const CALL_STATE_BADGES = {
  idle: {
    label: "Standby",
    style: "border-slate-700 bg-slate-800/80 text-slate-300",
    dot: "bg-slate-400",
  },
  listening: {
    label: "Listening...",
    style: "border-emerald-500/35 bg-emerald-500/15 text-emerald-300",
    dot: "bg-emerald-400 animate-pulse",
  },
  muted: {
    label: "Mic Muted",
    style: "border-amber-500/35 bg-amber-500/15 text-amber-300",
    dot: "bg-amber-400",
  },
  thinking: {
    label: "Processing...",
    style: "border-cyan-500/35 bg-cyan-500/15 text-cyan-300",
    dot: "bg-cyan-400 animate-pulse",
  },
  speaking: {
    label: "REX Speaking",
    style: "border-violet-500/35 bg-violet-500/15 text-violet-300",
    dot: "bg-violet-400 animate-pulse",
  },
  interrupted: {
    label: "Interrupted · Listening",
    style: "border-orange-500/40 bg-orange-500/15 text-orange-300",
    dot: "bg-orange-400 animate-pulse",
  },
};

function getRecognitionLang(selectedLanguage) {
  if (selectedLanguage === "tamil") return "ta-IN";
  if (selectedLanguage === "hindi") return "hi-IN";
  // Indian English captures both English and Romanized Tanglish phrasing cleanly
  return "en-IN";
}

export default function LiveConversationsPage({
  messages,
  onAppendMessages,
  onMarkMessageInterrupted,
  onClearChat,
  selectedLanguage,
  onLanguageChange,
  draftInput,
  onDraftChange,
  health,
  onNavigate,
  onRecordLiveTranscript,
  voiceSettings,
  onUpdateVoiceSettings,
  isCallActive,
  onCallStarted,
  onCallEnded,
}) {
  const [callState, setCallState] = useState("idle");
  const [isMuted, setIsMuted] = useState(false);
  const [callSeconds, setCallSeconds] = useState(0);
  const [interimTranscript, setInterimTranscript] = useState("");
  const [voiceBanner, setVoiceBanner] = useState(null);
  const [interruptionCount, setInterruptionCount] = useState(0);

  const [isSending, setIsSending] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);
  const [lastFailedPayload, setLastFailedPayload] = useState(null);
  const [copiedId, setCopiedId] = useState(null);

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);
  const recognitionRef = useRef(null);

  // Refs prevent stale closures inside Web Speech API event handlers
  const callActiveRef = useRef(false);
  const isMutedRef = useRef(false);
  const isSendingRef = useRef(false);
  const isSpeakingRef = useRef(false);
  const callSecondsRef = useRef(0);
  const selectedLangRef = useRef(selectedLanguage);
  const voiceSettingsRef = useRef(voiceSettings);
  const onCallEndedRef = useRef(onCallEnded);
  const onMarkInterruptedRef = useRef(onMarkMessageInterrupted);

  // Concurrency, cancellation, and echo-guard refs for human-like barge-in
  const requestTokenRef = useRef(0);
  const activeAbortControllerRef = useRef(null);
  const speechTokenRef = useRef(0);
  const currentSpokenTextRef = useRef("");
  const currentSpokenMessageIdRef = useRef(null);
  const speechStartedAtRef = useRef(0);
  const lastSpeechEndedAtRef = useRef(0);
  const lastSubmittedRef = useRef({ text: "", time: 0 });
  const recognitionRestartTimerRef = useRef(null);
  const interruptedResetTimerRef = useRef(null);

  useEffect(() => {
    selectedLangRef.current = selectedLanguage;
  }, [selectedLanguage]);

  useEffect(() => {
    voiceSettingsRef.current = voiceSettings;
  }, [voiceSettings]);

  useEffect(() => {
    onCallEndedRef.current = onCallEnded;
  }, [onCallEnded]);

  useEffect(() => {
    onMarkInterruptedRef.current = onMarkMessageInterrupted;
  }, [onMarkMessageInterrupted]);

  const sttSupported = Boolean(getSpeechRecognitionConstructor());
  const ttsSupported = isSpeechSynthesisSupported();

  // Auto-scroll smoothly when messages or call/loading states update
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending, errorMessage, interimTranscript, callState]);

  // Call duration timer
  useEffect(() => {
    if (!isCallActive) return undefined;
    const interval = window.setInterval(() => {
      setCallSeconds((prev) => {
        const next = prev + 1;
        callSecondsRef.current = next;
        return next;
      });
    }, 1000);
    return () => window.clearInterval(interval);
  }, [isCallActive]);

  const clearTimers = useCallback(() => {
    if (recognitionRestartTimerRef.current) {
      window.clearTimeout(recognitionRestartTimerRef.current);
      recognitionRestartTimerRef.current = null;
    }
    if (interruptedResetTimerRef.current) {
      window.clearTimeout(interruptedResetTimerRef.current);
      interruptedResetTimerRef.current = null;
    }
  }, []);

  const stopRecognition = useCallback(() => {
    if (recognitionRestartTimerRef.current) {
      window.clearTimeout(recognitionRestartTimerRef.current);
      recognitionRestartTimerRef.current = null;
    }
    const rec = recognitionRef.current;
    if (!rec) return;
    try {
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      rec.stop();
    } catch {
      // Ignore already-stopped recognition errors
    }
    recognitionRef.current = null;
    setInterimTranscript("");
  }, []);

  const stopSpeechOutput = useCallback(() => {
    speechTokenRef.current += 1;
    if (isSpeechSynthesisSupported()) {
      window.speechSynthesis.cancel();
    }
    if (isSpeakingRef.current) {
      lastSpeechEndedAtRef.current = Date.now();
    }
    isSpeakingRef.current = false;
  }, []);

  const abortPendingRequest = useCallback(() => {
    requestTokenRef.current += 1;
    if (activeAbortControllerRef.current) {
      activeAbortControllerRef.current.abort();
      activeAbortControllerRef.current = null;
    }
    isSendingRef.current = false;
    setIsSending(false);
  }, []);

  const interruptCurrentResponse = useCallback(
    ({ countInterruption = true, nextState = "interrupted" } = {}) => {
      const hadActiveSpeech = isSpeakingRef.current;
      const hadPendingRequest = isSendingRef.current;

      if (!hadActiveSpeech && !hadPendingRequest) {
        return false;
      }

      if (hadActiveSpeech) {
        stopSpeechOutput();
        if (currentSpokenMessageIdRef.current) {
          onMarkInterruptedRef.current?.(currentSpokenMessageIdRef.current);
          currentSpokenMessageIdRef.current = null;
        }
      }

      if (hadPendingRequest) {
        abortPendingRequest();
      }

      if (countInterruption) {
        setInterruptionCount((prev) => prev + 1);
      }

      if (interruptedResetTimerRef.current) {
        window.clearTimeout(interruptedResetTimerRef.current);
        interruptedResetTimerRef.current = null;
      }

      setCallState(nextState);
      if (nextState === "interrupted") {
        interruptedResetTimerRef.current = window.setTimeout(() => {
          interruptedResetTimerRef.current = null;
          if (
            callActiveRef.current &&
            !isMutedRef.current &&
            !isSendingRef.current &&
            !isSpeakingRef.current
          ) {
            setCallState("listening");
          }
        }, 1600);
      }

      return true;
    },
    [abortPendingRequest, stopSpeechOutput]
  );

  // Ensure active call cleans up cleanly if user navigates away or closes page
  useEffect(() => {
    return () => {
      const wasActive = callActiveRef.current;
      callActiveRef.current = false;
      clearTimers();
      abortPendingRequest();
      stopRecognition();
      stopSpeechOutput();
      if (wasActive) {
        onCallEndedRef.current?.(callSecondsRef.current);
      }
    };
  }, [abortPendingRequest, clearTimers, stopRecognition, stopSpeechOutput]);

  const startRecognitionCycleRef = useRef(null);

  const scheduleRecognitionRestart = useCallback((delayMs = 220) => {
    if (recognitionRestartTimerRef.current) {
      window.clearTimeout(recognitionRestartTimerRef.current);
    }
    recognitionRestartTimerRef.current = window.setTimeout(() => {
      recognitionRestartTimerRef.current = null;
      if (callActiveRef.current && !isMutedRef.current && !recognitionRef.current) {
        startRecognitionCycleRef.current?.();
      }
    }, delayMs);
  }, []);

  const startRecognitionCycle = useCallback(() => {
    if (!callActiveRef.current || isMutedRef.current) {
      return;
    }
    if (recognitionRef.current) {
      return;
    }

    const SpeechRecognition = getSpeechRecognitionConstructor();
    if (!SpeechRecognition) {
      setVoiceBanner(
        "Browser SpeechRecognition is not supported in this browser. Use Google Chrome or Microsoft Edge for voice capture, or use text chat below."
      );
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = getRecognitionLang(selectedLangRef.current);
    // Keep mic continuously open during the call so user can barge in while REX speaks
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    let lastProcessedFinalIndex = -1;

    recognition.onresult = (event) => {
      let interimChunk = "";
      let finalChunk = "";

      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const resultItem = event.results[i];
        const piece = resultItem?.[0]?.transcript || "";
        if (!piece.trim()) continue;

        if (resultItem.isFinal) {
          if (i > lastProcessedFinalIndex) {
            lastProcessedFinalIndex = i;
            finalChunk += `${piece} `;
          }
        } else {
          interimChunk += `${piece} `;
        }
      }

      const candidateForBargeIn = (finalChunk || interimChunk).trim();
      if (candidateForBargeIn && (isSpeakingRef.current || isSendingRef.current)) {
        const decision = evaluateBargeIn({
          candidateText: candidateForBargeIn,
          isSpeaking: isSpeakingRef.current,
          isProcessing: isSendingRef.current,
          spokenText: currentSpokenTextRef.current,
          lastSpeechEndedAt: lastSpeechEndedAtRef.current,
          speechStartedAt: speechStartedAtRef.current,
        });

        if (decision.shouldInterrupt) {
          interruptCurrentResponse({ countInterruption: true, nextState: "interrupted" });
        }
      }

      const cleanedInterim = interimChunk.trim();
      if (
        cleanedInterim &&
        !isLikelySelfEcho(cleanedInterim, currentSpokenTextRef.current, {
          isSpeaking: isSpeakingRef.current,
          lastSpeechEndedAt: lastSpeechEndedAtRef.current,
        })
      ) {
        setInterimTranscript(cleanedInterim);
      } else if (!cleanedInterim) {
        setInterimTranscript("");
      }

      const readyUtterance = finalChunk.trim();
      if (!readyUtterance) return;

      setInterimTranscript("");

      // Filter out speaker echo even on final transcript
      if (
        isLikelySelfEcho(readyUtterance, currentSpokenTextRef.current, {
          isSpeaking: isSpeakingRef.current,
          lastSpeechEndedAt: lastSpeechEndedAtRef.current,
        })
      ) {
        return;
      }

      // Guard against duplicate SpeechRecognition final emissions
      if (isDuplicateVoiceUtterance(readyUtterance, lastSubmittedRef.current)) {
        return;
      }

      lastSubmittedRef.current = { text: readyUtterance, time: Date.now() };
      if (interruptedResetTimerRef.current) {
        window.clearTimeout(interruptedResetTimerRef.current);
        interruptedResetTimerRef.current = null;
      }

      handleTurnSubmitRef.current?.(readyUtterance, "auto", {
        inputMode: "voice",
      });
    };

    recognition.onerror = (event) => {
      const code = event?.error;
      if (code === "not-allowed" || code === "service-not-allowed") {
        setVoiceBanner(
          "Microphone access was denied. Allow microphone permission in your browser site settings, or continue with text chat."
        );
        callActiveRef.current = false;
        isMutedRef.current = false;
        setIsMuted(false);
        stopRecognition();
        stopSpeechOutput();
        abortPendingRequest();
        setCallState("idle");
        onCallEndedRef.current?.(callSecondsRef.current);
        return;
      }

      if (code === "audio-capture") {
        setVoiceBanner(
          "No working microphone was detected. Check your audio input device or use text chat fallback."
        );
        isMutedRef.current = true;
        setIsMuted(true);
        stopRecognition();
        if (!isSpeakingRef.current && !isSendingRef.current) {
          setCallState("muted");
        }
        return;
      }

      if (code === "no-speech" || code === "aborted") {
        return;
      }

      setVoiceBanner(`Speech recognition notice: ${code || "capture interrupted"}. Recovering mic...`);
    };

    recognition.onend = () => {
      recognitionRef.current = null;
      setInterimTranscript("");
      if (callActiveRef.current && !isMutedRef.current) {
        scheduleRecognitionRestart(220);
      }
    };

    try {
      recognitionRef.current = recognition;
      if (!isSpeakingRef.current && !isSendingRef.current) {
        setCallState("listening");
      }
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setVoiceBanner("Could not start microphone listening. Retrying or use text chat.");
      if (callActiveRef.current && !isMutedRef.current) {
        scheduleRecognitionRestart(500);
      }
    }
  }, [
    abortPendingRequest,
    interruptCurrentResponse,
    scheduleRecognitionRestart,
    stopRecognition,
    stopSpeechOutput,
  ]);

  useEffect(() => {
    startRecognitionCycleRef.current = startRecognitionCycle;
  }, [startRecognitionCycle]);

  const speakResponse = useCallback(
    (text, detectedLanguage, messageId = null) => {
      const settings = voiceSettingsRef.current;
      if (!settings?.autoSpeakReplies || !isSpeechSynthesisSupported()) {
        if (callActiveRef.current) {
          setCallState(isMutedRef.current ? "muted" : "listening");
          if (!isMutedRef.current) startRecognitionCycle();
        } else {
          setCallState("idle");
        }
        return;
      }

      stopSpeechOutput();

      // Keep STT monitoring active during TTS playback for instant voice interruption
      if (callActiveRef.current && !isMutedRef.current && !recognitionRef.current) {
        startRecognitionCycle();
      }

      const langTag =
        detectedLanguage === "tamil"
          ? "ta-IN"
          : detectedLanguage === "hindi"
          ? "hi-IN"
          : "en-IN";
      const prefix =
        detectedLanguage === "tamil"
          ? "ta"
          : detectedLanguage === "hindi"
          ? "hi"
          : "en";

      const utterance = new window.SpeechSynthesisUtterance(text);
      utterance.rate = settings.speechRate || 1.0;
      utterance.lang = langTag;

      const voices = window.speechSynthesis.getVoices() || [];
      const preferredURI =
        detectedLanguage === "tamil"
          ? settings.tamilVoiceURI
          : detectedLanguage === "hindi"
          ? settings.hindiVoiceURI
          : settings.englishVoiceURI;
      const chosenVoice =
        (preferredURI && voices.find((v) => v.voiceURI === preferredURI)) ||
        voices.find((v) => v.lang.toLowerCase().startsWith(prefix));
      if (chosenVoice) {
        utterance.voice = chosenVoice;
      }

      const mySpeechToken = ++speechTokenRef.current;
      currentSpokenTextRef.current = text;
      currentSpokenMessageIdRef.current = messageId;
      speechStartedAtRef.current = Date.now();
      isSpeakingRef.current = true;
      setCallState("speaking");

      const finishSpeaking = () => {
        if (mySpeechToken !== speechTokenRef.current) {
          return;
        }
        isSpeakingRef.current = false;
        lastSpeechEndedAtRef.current = Date.now();
        currentSpokenMessageIdRef.current = null;

        if (callActiveRef.current) {
          if (isMutedRef.current) {
            setCallState("muted");
          } else {
            setCallState("listening");
            if (!recognitionRef.current) {
              startRecognitionCycle();
            }
          }
        } else {
          setCallState("idle");
        }
      };

      utterance.onend = finishSpeaking;
      utterance.onerror = finishSpeaking;

      window.speechSynthesis.speak(utterance);
    },
    [startRecognitionCycle, stopSpeechOutput]
  );

  const handleTurnSubmit = useCallback(
    async (
      overrideText = null,
      overrideLang = null,
      { skipUserMessage = false, inputMode = "text" } = {}
    ) => {
      const rawText = overrideText !== null ? overrideText : draftInput;
      const cleaned = rawText.trim();
      if (!cleaned) return;

      // Interrupt any active TTS or previous pending request before starting the new turn
      if (isSpeakingRef.current || isSendingRef.current) {
        interruptCurrentResponse({
          countInterruption: inputMode === "voice" || isSpeakingRef.current,
          nextState: "thinking",
        });
      }

      const detectedInputLang = detectTranscriptLanguage(cleaned);
      // Detect language from the actual user message instead of overriding with browser UI locale
      const targetLanguage = "auto";
      setErrorMessage(null);
      setLastFailedPayload(null);

      if (!skipUserMessage) {
        onAppendMessages({
          id: `user-${Date.now()}`,
          sender: "user",
          text: cleaned,
          detectedLanguage: detectedInputLang,
          inputMode,
          timestamp: formatTimestamp(new Date()),
        });
      }

      if (overrideText === null) {
        onDraftChange("");
      }

      const myRequestToken = ++requestTokenRef.current;
      if (activeAbortControllerRef.current) {
        activeAbortControllerRef.current.abort();
      }
      const controller = new AbortController();
      activeAbortControllerRef.current = controller;

      isSendingRef.current = true;
      setIsSending(true);
      setCallState("thinking");

      try {
        const result = await sendChatMessage({
          customerMessage: cleaned,
          language: targetLanguage,
          signal: controller.signal,
        });

        if (myRequestToken !== requestTokenRef.current) {
          return;
        }

        activeAbortControllerRef.current = null;
        isSendingRef.current = false;
        setIsSending(false);

        const aiMsgId = `ai-${Date.now()}`;
        onAppendMessages({
          id: aiMsgId,
          sender: "ai",
          text: result.ai_response,
          detectedLanguage: result.detected_language,
          latencyMs: result.latencyMs,
          timestamp: formatTimestamp(new Date()),
        });

        onRecordLiveTranscript?.({
          customerMessage: cleaned,
          aiResponse: result.ai_response,
          detectedLanguage: result.detected_language,
          latencyMs: result.latencyMs,
          mode: inputMode,
        });

        speakResponse(result.ai_response, result.detected_language, aiMsgId);
      } catch (err) {
        if (err?.cancelled || err?.name === "AbortError" || myRequestToken !== requestTokenRef.current) {
          return;
        }

        activeAbortControllerRef.current = null;
        isSendingRef.current = false;
        setIsSending(false);
        setErrorMessage(err.message || "Failed to reach the AI backend.");
        setLastFailedPayload({
          text: cleaned,
          language: targetLanguage,
          inputMode,
        });
        if (callActiveRef.current) {
          setCallState(isMutedRef.current ? "muted" : "listening");
        } else {
          setCallState("idle");
        }
      } finally {
        if (inputMode === "text") {
          textareaRef.current?.focus();
        }
      }
    },
    [
      draftInput,
      interruptCurrentResponse,
      onAppendMessages,
      onDraftChange,
      onRecordLiveTranscript,
      speakResponse,
    ]
  );

  const handleTurnSubmitRef = useRef(handleTurnSubmit);
  useEffect(() => {
    handleTurnSubmitRef.current = handleTurnSubmit;
  }, [handleTurnSubmit]);

  async function handleStartCall() {
    setVoiceBanner(null);
    setErrorMessage(null);

    if (!sttSupported) {
      setVoiceBanner(
        "SpeechRecognition is not available in this browser (supported in Chrome/Edge). You can still use text chat below."
      );
      return;
    }

    // Request microphone permission cleanly with browser echo cancellation enabled
    if (navigator.mediaDevices?.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
        stream.getTracks().forEach((track) => track.stop());
      } catch (err) {
        const reason =
          err?.name === "NotFoundError"
            ? "No microphone device found. Connect a microphone or use text chat fallback."
            : "Microphone permission was blocked. Allow microphone access in browser settings or use text chat fallback.";
        setVoiceBanner(reason);
        return;
      }
    }

    callSecondsRef.current = 0;
    setCallSeconds(0);
    setInterruptionCount(0);
    setIsMuted(false);
    isMutedRef.current = false;
    callActiveRef.current = true;
    onCallStarted?.();
    startRecognitionCycle();
  }

  function handleEndCall() {
    callActiveRef.current = false;
    isMutedRef.current = false;
    setIsMuted(false);
    clearTimers();
    abortPendingRequest();
    stopRecognition();
    stopSpeechOutput();
    setCallState("idle");
    onCallEnded?.(callSecondsRef.current);
  }

  function handleToggleMute() {
    if (!callActiveRef.current) return;
    if (isMutedRef.current) {
      isMutedRef.current = false;
      setIsMuted(false);
      startRecognitionCycle();
      if (!isSendingRef.current && !isSpeakingRef.current) {
        setCallState("listening");
      }
    } else {
      isMutedRef.current = true;
      setIsMuted(true);
      stopRecognition();
      if (!isSendingRef.current && !isSpeakingRef.current) {
        setCallState("muted");
      }
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleTurnSubmit();
    }
  }

  async function handleCopy(id, text) {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(null), 1500);
    }
  }

  const lastAiTurn = [...messages]
    .reverse()
    .find((m) => m.sender === "ai" && m.id !== "welcome-ai");
  const badgeMeta = CALL_STATE_BADGES[callState] || CALL_STATE_BADGES.idle;
  const backendNeedsSetup = health?.reachable && health?.aiConfigured === false;
  const backendOffline = health && health.reachable === false;

  return (
    <div className="grid h-[calc(100vh-7.25rem)] min-h-[560px] grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Main Voice Console + Conversation Stream */}
      <div className="flex min-h-0 flex-col overflow-hidden rounded-2xl border border-slate-800/80 bg-[#0C1322] shadow-sm lg:col-span-8 xl:col-span-9">
        {/* Call Control Stage Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/75 bg-[#090E1A] px-4 py-3.5 sm:px-5">
          <div className="flex items-center gap-3">
            <div
              className={`flex h-10 w-10 items-center justify-center rounded-xl border transition-colors ${
                callState === "speaking"
                  ? "border-violet-400/40 bg-violet-500/15 text-violet-300"
                  : callState === "interrupted"
                  ? "border-orange-400/40 bg-orange-500/15 text-orange-300"
                  : isCallActive && !isMuted
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                  : "border-cyan-500/25 bg-cyan-500/10 text-cyan-300"
              }`}
            >
              <PhoneCall className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-50">
                  REX AI Voice Agent
                </h2>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${badgeMeta.style}`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${badgeMeta.dot}`} />
                  {badgeMeta.label}
                </span>
                {isCallActive && (
                  <span className="rounded-lg border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-200 tabular-nums">
                    {formatCallDuration(callSeconds)}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-slate-400">
                I-NET Secure Labs · English, Tamil, Tanglish & Hindi
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Mic recognition locale selector */}
            <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#060A13] px-2.5 py-1.5 text-xs">
              <Globe className="h-3.5 w-3.5 text-cyan-400" />
              <select
                value={selectedLanguage}
                onChange={(e) => {
                  const nextLang = e.target.value;
                  selectedLangRef.current = nextLang;
                  onLanguageChange(nextLang);
                  if (callActiveRef.current && !isMutedRef.current) {
                    stopRecognition();
                    scheduleRecognitionRestart(120);
                  }
                }}
                aria-label="Select speech recognition microphone language"
                className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none"
              >
                {LANGUAGE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id} className="bg-[#090E1A] text-slate-100">
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {/* Voice Call Primary Controls */}
            {!isCallActive ? (
              <button
                type="button"
                onClick={handleStartCall}
                disabled={backendOffline}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-600 px-4 py-1.5 text-xs font-semibold text-white shadow-xs transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:from-slate-800 disabled:to-slate-800 disabled:text-slate-500"
              >
                <PhoneCall className="h-3.5 w-3.5" />
                Start Call
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleToggleMute}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors ${
                    isMuted
                      ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                      : "border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-800"
                  }`}
                >
                  {isMuted ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                  {isMuted ? "Unmute" : "Mute"}
                </button>

                <button
                  type="button"
                  onClick={handleEndCall}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-rose-500"
                >
                  <PhoneOff className="h-3.5 w-3.5" />
                  End Call
                </button>
              </>
            )}

            {/* Auto-speak quick toggle */}
            <button
              type="button"
              onClick={() => {
                const next = !voiceSettings.autoSpeakReplies;
                if (!next) stopSpeechOutput();
                onUpdateVoiceSettings({ autoSpeakReplies: next });
              }}
              title={voiceSettings.autoSpeakReplies ? "Mute AI voice output" : "Enable AI voice output"}
              className="rounded-xl border border-slate-800 bg-[#060A13] p-1.5 text-slate-300 hover:border-slate-700 hover:text-slate-100"
            >
              {voiceSettings.autoSpeakReplies ? (
                <Volume2 className="h-4 w-4 text-cyan-400" />
              ) : (
                <VolumeX className="h-4 w-4 text-slate-500" />
              )}
            </button>

            <button
              type="button"
              onClick={() => {
                setErrorMessage(null);
                setVoiceBanner(null);
                abortPendingRequest();
                stopSpeechOutput();
                if (callActiveRef.current) {
                  setCallState(isMutedRef.current ? "muted" : "listening");
                } else {
                  setCallState("idle");
                }
                onClearChat();
              }}
              title="Clear conversation"
              className="inline-flex items-center gap-1 rounded-xl border border-slate-800 bg-[#060A13] px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-700 hover:text-slate-100"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Clear</span>
            </button>
          </div>
        </div>

        {/* Service connectivity / config warning */}
        {(backendOffline || backendNeedsSetup) && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-500/20 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
              <span>
                {backendOffline
                  ? "Voice service is currently offline. Check your connection in Preferences before starting a call."
                  : "AI service setup is incomplete. Open Preferences to review connection status."}
              </span>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("settings")}
              className="font-semibold text-amber-300 underline underline-offset-2 hover:text-amber-100"
            >
              Open Preferences
            </button>
          </div>
        )}

        {/* Microphone status banner */}
        {(voiceBanner || !sttSupported) && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-cyan-500/20 bg-cyan-500/10 px-4 py-2 text-xs text-cyan-100">
            <span>
              {voiceBanner ||
                "Live microphone capture requires Google Chrome or Microsoft Edge. You can still type questions below."}
            </span>
            {voiceBanner && (
              <button
                type="button"
                onClick={() => setVoiceBanner(null)}
                className="text-[11px] font-medium text-cyan-300 hover:underline"
              >
                Dismiss
              </button>
            )}
          </div>
        )}

        {/* I-NET quick questions bar */}
        <div className="flex items-center gap-2 overflow-x-auto border-b border-slate-800/70 bg-[#0A111F] px-4 py-2.5 sm:px-5">
          <span className="shrink-0 text-[11px] font-medium text-slate-500">
            Ask REX:
          </span>
          {SAMPLE_VOICE_PROMPTS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => handleTurnSubmit(item.text, "auto", { inputMode: "text" })}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-slate-800 bg-[#10182A] px-3 py-1 text-[11px] font-medium text-slate-300 transition-colors hover:border-cyan-500/40 hover:bg-cyan-500/10 hover:text-cyan-200"
            >
              <Sparkles className="h-3 w-3 text-cyan-400" />
              {item.label}
            </button>
          ))}
        </div>

        {/* Scrollable Transcript Feed */}
        <div className="flex-1 space-y-4 overflow-y-auto px-4 py-5 sm:px-6">
          {messages.map((msg) => {
            const isUser = msg.sender === "user";

            return (
              <div
                key={msg.id}
                className={`flex items-end gap-3 ${isUser ? "justify-end" : "justify-start"}`}
              >
                {!isUser && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-cyan-500/25 bg-cyan-500/12 text-cyan-300">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`group max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm sm:max-w-[75%] ${
                    isUser
                      ? "rounded-br-sm border border-blue-500/30 bg-blue-600/20 text-slate-50"
                      : "rounded-bl-sm border border-slate-800 bg-[#131C31] text-slate-100"
                  }`}
                >
                  <p className="whitespace-pre-wrap break-words">{msg.text}</p>

                  <div
                    className={`mt-2 flex flex-wrap items-center gap-2 text-[11px] ${
                      isUser ? "justify-end text-blue-200/75" : "justify-between text-slate-400"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span>{msg.timestamp}</span>
                      {isUser && msg.inputMode === "voice" && (
                        <span className="inline-flex items-center gap-1 text-[10px] text-cyan-300">
                          <Mic className="h-2.5 w-2.5" />
                          Voice
                        </span>
                      )}
                      {msg.detectedLanguage && (msg.sender === "user" || msg.id !== "welcome-ai") && (
                        <LanguageBadge language={msg.detectedLanguage} />
                      )}
                      {!isUser && msg.interrupted && (
                        <span className="rounded-full border border-orange-500/35 bg-orange-500/15 px-2 py-0.5 text-[10px] font-medium text-orange-300">
                          Interrupted
                        </span>
                      )}
                      {!isUser && msg.latencyMs != null && (
                        <span className="text-[10px] text-slate-500 tabular-nums">
                          {msg.latencyMs}ms
                        </span>
                      )}
                    </div>

                    {!isUser && (
                      <div className="flex items-center gap-1.5">
                        {ttsSupported && (
                          <button
                            type="button"
                            onClick={() => speakResponse(msg.text, msg.detectedLanguage, msg.id)}
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 opacity-0 transition-opacity hover:bg-slate-800 hover:text-cyan-300 group-hover:opacity-100"
                            title="Play AI response aloud"
                          >
                            <Volume2 className="h-3 w-3" />
                            Speak
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleCopy(msg.id, msg.text)}
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 opacity-0 transition-opacity hover:bg-slate-800 hover:text-slate-200 group-hover:opacity-100"
                          title="Copy AI reply"
                        >
                          {copiedId === msg.id ? (
                            <>
                              <Check className="h-3 w-3 text-emerald-400" />
                              Copied
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              Copy
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                {isUser && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-blue-500/25 bg-blue-500/15 text-blue-300">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            );
          })}

          {/* Live interim speech transcript preview */}
          {interimTranscript && (
            <div className="flex items-end justify-end gap-3">
              <div className="max-w-[75%] rounded-2xl rounded-br-sm border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs italic text-emerald-200">
                Listening: "{interimTranscript}..."
              </div>
            </div>
          )}

          {/* Loading / thinking indicator */}
          {isSending && (
            <div className="flex items-end gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-cyan-500/25 bg-cyan-500/12 text-cyan-300">
                <Bot className="h-4 w-4" />
              </div>
              <div className="flex items-center gap-3 rounded-2xl rounded-bl-sm border border-slate-800 bg-[#131C31] px-4 py-3 text-xs text-slate-300">
                <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
                <span>REX AI is generating a response...</span>
              </div>
            </div>
          )}

          {/* Stop speaking control during TTS */}
          {callState === "speaking" && (
            <div className="flex justify-center">
              <button
                type="button"
                onClick={() => {
                  interruptCurrentResponse({
                    countInterruption: true,
                    nextState: callActiveRef.current
                      ? isMutedRef.current
                        ? "muted"
                        : "interrupted"
                      : "idle",
                  });
                }}
                className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/35 bg-violet-500/15 px-3 py-1 text-xs font-medium text-violet-200 hover:bg-violet-500/25"
              >
                <Square className="h-3 w-3 fill-current" />
                Stop AI Audio
              </button>
            </div>
          )}

          {/* Error banner with non-duplicating Retry */}
          {errorMessage && (
            <div className="mx-auto flex max-w-xl items-center justify-between gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                <div>
                  <p className="font-semibold text-rose-100">Request failed</p>
                  <p className="mt-0.5 text-rose-200/90">{errorMessage}</p>
                </div>
              </div>
              {lastFailedPayload && (
                <button
                  type="button"
                  onClick={() =>
                    handleTurnSubmit(lastFailedPayload.text, lastFailedPayload.language, {
                      skipUserMessage: true,
                      inputMode: lastFailedPayload.inputMode,
                    })
                  }
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-rose-400/30 bg-rose-500/20 px-2.5 py-1.5 font-medium text-rose-100 hover:bg-rose-500/30"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Retry
                </button>
              )}
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Text Chat Composer */}
        <div className="border-t border-slate-800/75 bg-[#090E1A] p-3.5 sm:p-4">
          <div className="flex items-end gap-2.5 rounded-xl border border-slate-800 bg-[#060A13] p-2 focus-within:border-cyan-500/60">
            <textarea
              ref={textareaRef}
              rows={1}
              value={draftInput}
              onChange={(e) => onDraftChange(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask REX in English, Tamil (தமிழ்), Tanglish, or Hindi (हिंदी)... (Enter to send)"
              className="max-h-32 min-h-[36px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
            />

            <button
              type="button"
              onClick={() => handleTurnSubmit()}
              disabled={!draftInput.trim()}
              className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-3.5 text-xs font-semibold text-white transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:from-slate-800 disabled:to-slate-800 disabled:text-slate-500"
            >
              {isSending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <SendHorizontal className="h-4 w-4" />
              )}
              <span className="hidden sm:inline">Send</span>
            </button>
          </div>
          <p className="mt-1.5 flex items-center justify-between px-1 text-[11px] text-slate-500">
            <span>Enter to send · Speak anytime to interrupt REX</span>
            <span className="tabular-nums">{draftInput.length} / 2000</span>
          </p>
        </div>
      </div>

      {/* Right Voice Visualizer & Session Inspector */}
      <div className="hidden flex-col gap-4 lg:col-span-4 lg:flex xl:col-span-3">
        {/* Live Voice Orb & Telemetry */}
        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-4 shadow-sm">
          <div className="flex flex-col items-center rounded-xl border border-slate-800/80 bg-[#070B15] px-4 py-5 text-center">
            <div
              className={`relative flex h-16 w-16 items-center justify-center rounded-full border transition-all ${
                callState === "speaking"
                  ? "border-violet-400/50 bg-violet-500/15 shadow-[0_0_24px_rgba(139,92,246,0.28)]"
                  : callState === "interrupted"
                  ? "border-orange-400/50 bg-orange-500/15 shadow-[0_0_24px_rgba(249,115,22,0.28)]"
                  : callState === "thinking"
                  ? "border-cyan-400/50 bg-cyan-500/15 shadow-[0_0_24px_rgba(34,211,238,0.24)]"
                  : isCallActive && !isMuted
                  ? "border-emerald-400/50 bg-emerald-500/15 shadow-[0_0_24px_rgba(16,185,129,0.25)]"
                  : "border-slate-700/80 bg-slate-900/80"
              }`}
            >
              <div className="flex h-6 items-center gap-1">
                {[0, 120, 240, 120, 0].map((delay, idx) => {
                  const activeWave =
                    callState === "speaking" ||
                    callState === "interrupted" ||
                    callState === "thinking" ||
                    (isCallActive && !isMuted);
                  const barColor =
                    callState === "speaking"
                      ? "bg-violet-400"
                      : callState === "interrupted"
                      ? "bg-orange-400"
                      : callState === "thinking"
                      ? "bg-cyan-400"
                      : isCallActive && !isMuted
                      ? "bg-emerald-400"
                      : "bg-slate-600";
                  return (
                    <span
                      key={idx}
                      style={activeWave ? { animationDelay: `${delay}ms` } : undefined}
                      className={`w-1 rounded-full ${barColor} ${
                        activeWave ? "h-5 rex-bar" : "h-2 opacity-60"
                      }`}
                    />
                  );
                })}
              </div>
            </div>
            <p className="mt-3 text-xs font-semibold text-slate-100">{badgeMeta.label}</p>
            <p className="mt-0.5 text-[11px] text-slate-400">
              {callState === "speaking"
                ? "Speak anytime to interrupt"
                : callState === "interrupted"
                ? "Listening to your follow-up"
                : isCallActive && !isMuted
                ? "Microphone active with echo guard"
                : isCallActive
                ? "Microphone muted"
                : "Click Start Call or type below"}
            </p>
          </div>

          <div className="mt-4 space-y-2.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Voice Monitor</span>
              <span
                className={`font-medium ${
                  isCallActive && !isMuted
                    ? "text-emerald-300"
                    : isCallActive
                    ? "text-amber-300"
                    : "text-slate-500"
                }`}
              >
                {isCallActive
                  ? isMuted
                    ? "Paused (Muted)"
                    : "Active · Barge-in"
                  : "Standby"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Interruptions</span>
              <span className="font-medium text-slate-100 tabular-nums">
                {interruptionCount}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Call Duration</span>
              <span className="font-mono text-slate-200 tabular-nums">
                {formatCallDuration(callSeconds)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Response Language</span>
              {lastAiTurn?.detectedLanguage ? (
                <LanguageBadge language={lastAiTurn.detectedLanguage} />
              ) : (
                <span className="text-slate-500">—</span>
              )}
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Turn Latency</span>
              <span className="text-slate-200 tabular-nums">
                {lastAiTurn?.latencyMs != null
                  ? `${(lastAiTurn.latencyMs / 1000).toFixed(1)}s`
                  : "—"}
              </span>
            </div>
          </div>
        </div>

        {/* I-NET Secure Labs Supported Topics */}
        <div className="rounded-2xl border border-slate-800/80 bg-[#0C1322] p-4 shadow-sm">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            I-NET Assistant Topics
          </h3>
          <ul className="mt-2.5 space-y-2 text-[11px] leading-relaxed text-slate-300">
            <li>• Company overview, leadership & ISO certifications</li>
            <li>• AI surveillance, biometrics & smart city solutions</li>
            <li>• Corpzee citizen portal & e-governance platforms</li>
            <li>• Career openings & Chennai / regional offices</li>
          </ul>
          <p className="mt-3 border-t border-slate-800/80 pt-2.5 text-[11px] text-slate-400">
            Replies match the language you speak across English, Tamil, Tanglish, and Hindi.
          </p>
        </div>
      </div>
    </div>
  );
}
