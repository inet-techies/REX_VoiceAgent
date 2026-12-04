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
import { buildTtsAudioUrl, sendChatMessageStream } from "../services/api";
import { LanguageBadge } from "../components/common/Badge";
import {
  VOICE_PROFILES,
  configureUtteranceVoice,
  copyToClipboard,
  detectTranscriptLanguage,
  evaluateBargeIn,
  formatAdapterLabel,
  formatCallDuration,
  formatTimestamp,
  getSpeechRecognitionConstructor,
  isDuplicateVoiceUtterance,
  isLikelySelfEcho,
  isSpeechSynthesisSupported,
} from "../utils/helpers";

const LANGUAGE_OPTIONS = [
  { id: "auto", label: "Auto Language" },
  { id: "english", label: "English" },
  { id: "tamil", label: "Tamil (தமிழ்)" },
  { id: "tanglish", label: "Tanglish" },
  { id: "hindi", label: "Hindi (हिंदी)" },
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
  onUpdateMessage,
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
  const speechPendingCountRef = useRef(0);
  const speechStreamActiveRef = useRef(false);
  const currentSpokenTextRef = useRef("");
  const currentSpokenMessageIdRef = useRef(null);
  const speechStartedAtRef = useRef(0);
  const lastSpeechEndedAtRef = useRef(0);
  const lastSubmittedRef = useRef({ text: "", time: 0 });
  const recognitionRestartTimerRef = useRef(null);
  const interruptedResetTimerRef = useRef(null);
  const activeAudioRef = useRef(null);
  const audioQueueRef = useRef([]);
  const isPlayingQueueRef = useRef(false);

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
    speechPendingCountRef.current = 0;
    speechStreamActiveRef.current = false;
    isPlayingQueueRef.current = false;

    const queued = audioQueueRef.current;
    audioQueueRef.current = [];
    for (const item of queued) {
      if (item?.audio) {
        item.audio.pause();
        item.audio.onended = null;
        item.audio.onerror = null;
        item.audio.removeAttribute("src");
      }
    }

    if (activeAudioRef.current) {
      activeAudioRef.current.pause();
      activeAudioRef.current.onended = null;
      activeAudioRef.current.onerror = null;
      activeAudioRef.current.removeAttribute("src");
      activeAudioRef.current = null;
    }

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

      void countInterruption;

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

  const finalizeSpeechState = useCallback(() => {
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
  }, [startRecognitionCycle]);

  const speakChunk = useCallback(
    (text, detectedLanguage, messageId = null, { appendQueue = false, force = false } = {}) => {
      const cleanedChunk = (text || "").trim();
      const settings = voiceSettingsRef.current;
      if (!cleanedChunk || (!force && !settings?.autoSpeakReplies)) {
        return false;
      }

      if (!appendQueue) {
        stopSpeechOutput();
        speechTokenRef.current += 1;
        currentSpokenTextRef.current = cleanedChunk;
      } else {
        currentSpokenTextRef.current = `${currentSpokenTextRef.current} ${cleanedChunk}`.trim();
      }

      if (callActiveRef.current && !isMutedRef.current && !recognitionRef.current) {
        startRecognitionCycle();
      }

      const mySpeechToken = speechTokenRef.current;
      currentSpokenMessageIdRef.current = messageId;
      speechStartedAtRef.current = Date.now();
      speechPendingCountRef.current += 1;
      isSpeakingRef.current = true;
      setCallState("speaking");

      const finishChunk = () => {
        if (mySpeechToken !== speechTokenRef.current) {
          return;
        }
        speechPendingCountRef.current = Math.max(0, speechPendingCountRef.current - 1);
        if (!speechStreamActiveRef.current && speechPendingCountRef.current === 0) {
          finalizeSpeechState();
        }
      };

      const ttsUrl = buildTtsAudioUrl({
        text: cleanedChunk,
        language: detectedLanguage || "english",
        voiceProfile: settings?.voiceProfile || "female",
        speechRate: settings?.speechRate || 1.0,
      });
      const preloadedAudio = typeof Audio !== "undefined" && ttsUrl ? new Audio(ttsUrl) : null;
      if (preloadedAudio) {
        preloadedAudio.preload = "auto";
      }

      const playFallbackBrowser = () => {
        if (mySpeechToken !== speechTokenRef.current) return;
        if (!isSpeechSynthesisSupported()) {
          isPlayingQueueRef.current = false;
          finishChunk();
          playNextAudio();
          return;
        }
        const utterance = new window.SpeechSynthesisUtterance(cleanedChunk);
        const voices = window.speechSynthesis.getVoices() || [];
        configureUtteranceVoice(utterance, {
          detectedLanguage,
          voiceSettings: settings,
          availableVoices: voices,
        });
        const doneBrowser = () => {
          if (mySpeechToken !== speechTokenRef.current) return;
          isPlayingQueueRef.current = false;
          finishChunk();
          playNextAudio();
        };
        utterance.onend = doneBrowser;
        utterance.onerror = doneBrowser;
        window.speechSynthesis.speak(utterance);
      };

      const playNextAudio = () => {
        if (mySpeechToken !== speechTokenRef.current || isPlayingQueueRef.current) {
          return;
        }
        const nextItem = audioQueueRef.current.shift();
        if (!nextItem) return;

        isPlayingQueueRef.current = true;
        const { audio: itemAudio, runFallback } = nextItem;

        if (!itemAudio) {
          runFallback();
          return;
        }

        activeAudioRef.current = itemAudio;
        let settled = false;
        const completeAudio = () => {
          if (settled) return;
          settled = true;
          if (activeAudioRef.current === itemAudio) {
            activeAudioRef.current = null;
          }
          isPlayingQueueRef.current = false;
          if (mySpeechToken === speechTokenRef.current) {
            nextItem.onComplete();
            playNextAudio();
          }
        };

        const handleAudioError = () => {
          if (settled) return;
          settled = true;
          if (activeAudioRef.current === itemAudio) {
            activeAudioRef.current = null;
          }
          runFallback();
        };

        itemAudio.onended = completeAudio;
        itemAudio.onerror = handleAudioError;
        itemAudio.play().catch(handleAudioError);
      };

      audioQueueRef.current.push({
        audio: preloadedAudio,
        runFallback: playFallbackBrowser,
        onComplete: finishChunk,
      });
      playNextAudio();
      return true;
    },
    [finalizeSpeechState, startRecognitionCycle, stopSpeechOutput]
  );

  const speakResponse = useCallback(
    (text, detectedLanguage, messageId = null, options = {}) => {
      speechStreamActiveRef.current = false;
      const started = speakChunk(text, detectedLanguage, messageId, {
        appendQueue: false,
        force: Boolean(options?.force),
      });
      if (!started) {
        if (callActiveRef.current) {
          setCallState(isMutedRef.current ? "muted" : "listening");
          if (!isMutedRef.current) startRecognitionCycle();
        } else {
          setCallState("idle");
        }
      }
    },
    [speakChunk, startRecognitionCycle]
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

      const explicitLang =
        overrideLang && overrideLang !== "auto"
          ? overrideLang
          : selectedLangRef.current && selectedLangRef.current !== "auto"
          ? selectedLangRef.current
          : null;
      const detectedInputLang = explicitLang || detectTranscriptLanguage(cleaned);
      const targetLanguage = explicitLang || "auto";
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

      const aiMsgId = `ai-${Date.now()}`;
      let streamMsgCreated = false;
      let spokenUpTo = 0;
      let spokenCount = 0;
      let streamSentencePrefix = false;

      try {
        const result = await sendChatMessageStream({
          customerMessage: cleaned,
          language: targetLanguage,
          signal: controller.signal,
          onDelta: (_delta, accumulated) => {
            if (myRequestToken !== requestTokenRef.current) return;
            const liveLang = detectTranscriptLanguage(accumulated);

            if (!streamMsgCreated) {
              streamMsgCreated = true;
              speechStreamActiveRef.current = true;
              streamSentencePrefix = true;
              onAppendMessages({
                id: aiMsgId,
                sender: "ai",
                text: accumulated,
                detectedLanguage: liveLang,
                latencyMs: null,
                timestamp: formatTimestamp(new Date()),
              });
            } else {
              onUpdateMessage?.(aiMsgId, {
                text: accumulated,
                detectedLanguage: liveLang,
              });
            }

            // Speak complete clauses immediately as tokens arrive during a call
            while (true) {
              const slice = accumulated.slice(spokenUpTo);
              const match = slice.match(/^([\s\S]*?[.?!।\n])(?:\s+|$)/);
              if (!match) break;
              const sentence = match[1].trim();
              if (sentence.length < 10 && spokenUpTo + match[0].length < accumulated.length) {
                break;
              }
              if (sentence.length >= 10) {
                spokenUpTo += match[0].length;
                const queued = speakChunk(sentence, detectTranscriptLanguage(sentence), aiMsgId, {
                  appendQueue: spokenCount > 0,
                });
                if (queued) spokenCount += 1;
              } else {
                break;
              }
            }
          },
        });

        if (myRequestToken !== requestTokenRef.current) {
          return;
        }

        speechStreamActiveRef.current = false;
        activeAbortControllerRef.current = null;
        isSendingRef.current = false;
        setIsSending(false);

        if (streamMsgCreated) {
          onUpdateMessage?.(aiMsgId, {
            text: result.ai_response,
            detectedLanguage: result.detected_language,
            latencyMs: result.latencyMs,
          });
        } else {
          onAppendMessages({
            id: aiMsgId,
            sender: "ai",
            text: result.ai_response,
            detectedLanguage: result.detected_language,
            latencyMs: result.latencyMs,
            timestamp: formatTimestamp(new Date()),
          });
        }

        onRecordLiveTranscript?.({
          customerMessage: cleaned,
          aiResponse: result.ai_response,
          detectedLanguage: result.detected_language,
          latencyMs: result.latencyMs,
          mode: inputMode,
        });

        if (!streamSentencePrefix || spokenCount === 0) {
          speakResponse(result.ai_response, result.detected_language, aiMsgId);
        } else {
          const tail = result.ai_response.slice(spokenUpTo).trim();
          if (tail) {
            speakChunk(tail, result.detected_language, aiMsgId, { appendQueue: true });
          } else if (speechPendingCountRef.current === 0) {
            finalizeSpeechState();
          }
        }
      } catch (err) {
        speechStreamActiveRef.current = false;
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
      finalizeSpeechState,
      interruptCurrentResponse,
      onAppendMessages,
      onDraftChange,
      onRecordLiveTranscript,
      onUpdateMessage,
      speakChunk,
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

  const badgeMeta = CALL_STATE_BADGES[callState] || CALL_STATE_BADGES.idle;
  const backendNeedsSetup = health?.reachable && health?.aiConfigured === false;
  const aiServiceOffline = Boolean(
    health?.reachable &&
      (health?.aiServiceReachable ?? health?.colabReachable) === false
  );
  const backendOffline = health && health.reachable === false;
  const activeVoiceProfile = voiceSettings?.voiceProfile || "female";

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden rounded-2xl border border-slate-800/80 bg-[#0C1322] shadow-sm">
      {/* Pinned Voice Controls & Status Header */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2.5 border-b border-slate-800/75 bg-[#090E1A] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <div
            className={`flex h-9 w-9 items-center justify-center rounded-xl border transition-colors ${
              callState === "speaking"
                ? "border-violet-400/40 bg-violet-500/15 text-violet-300"
                : callState === "interrupted"
                ? "border-orange-400/40 bg-orange-500/15 text-orange-300"
                : isCallActive && !isMuted
                ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                : "border-cyan-500/25 bg-cyan-500/10 text-cyan-300"
            }`}
          >
            <PhoneCall className="h-4 w-4" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-semibold text-slate-50">
                REX Voice Agent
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
              English, Tamil, Tanglish & Hindi
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Voice Persona Selector: Female, Male, Baby */}
          <div
            role="group"
            aria-label="Select REX voice persona"
            className="inline-flex items-center rounded-xl border border-slate-800 bg-[#060A13] p-0.5 text-[11px]"
          >
            {VOICE_PROFILES.map((profile) => {
              const selected = activeVoiceProfile === profile.id;
              return (
                <button
                  key={profile.id}
                  type="button"
                  onClick={() => onUpdateVoiceSettings({ voiceProfile: profile.id })}
                  className={`rounded-lg px-2.5 py-1 font-medium transition-colors ${
                    selected
                      ? "bg-cyan-500/20 text-cyan-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {profile.label}
                </button>
              );
            })}
          </div>

          {/* Language selector */}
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
              aria-label="Select speech recognition language"
              className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none"
            >
              {LANGUAGE_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id} className="bg-[#090E1A] text-slate-100">
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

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
      {(backendOffline || backendNeedsSetup || aiServiceOffline) && (
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-amber-500/20 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            <span>
              {backendOffline
                ? "Backend server is offline. Start services and refresh to connect."
                : aiServiceOffline
                  ? `${formatAdapterLabel(health?.aiProvider || health?.aiMode)} is offline. Check root .env or start the active AI service.`
                  : "AI service setup is incomplete. Open Preferences to review status."}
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
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-cyan-500/20 bg-cyan-500/10 px-4 py-2 text-xs text-cyan-100">
          <span>
            {voiceBanner ||
              "Live microphone calling requires Chrome or Edge. You can still type below."}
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

      {/* Quick starter questions (hidden once chat or call starts to keep UI clean) */}
      {messages.length <= 1 && !isCallActive && (
        <div className="flex shrink-0 items-center gap-2 overflow-x-auto border-b border-slate-800/70 bg-[#0A111F] px-4 py-2 sm:px-5">
          <span className="shrink-0 text-[11px] font-medium text-slate-500">
            Try asking:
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
      )}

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
                    </div>

                    {!isUser && (
                      <div className="flex items-center gap-1.5">
                        {(ttsSupported || typeof Audio !== "undefined") && (
                          <button
                            type="button"
                            onClick={() => speakResponse(msg.text, msg.detectedLanguage, msg.id, { force: true })}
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

      {/* Sticky Bottom Call Bar & Text Chat Composer */}
      <div className="sticky bottom-0 z-20 shrink-0 border-t border-slate-800/75 bg-[#090E1A] p-3 sm:px-5 sm:py-3.5">
        <div className="flex flex-wrap items-end gap-2.5">
          {/* Sticky Start / Mute / End Call Controls */}
          <div className="flex shrink-0 items-center gap-2">
            {!isCallActive ? (
              <button
                type="button"
                onClick={handleStartCall}
                disabled={backendOffline}
                className="inline-flex h-11 items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-600 px-4 text-xs font-semibold text-white shadow-sm transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:from-slate-800 disabled:to-slate-800 disabled:text-slate-500"
              >
                <PhoneCall className="h-4 w-4" />
                <span>Start Call</span>
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleToggleMute}
                  className={`inline-flex h-11 items-center gap-1.5 rounded-xl border px-3 text-xs font-medium transition-colors ${
                    isMuted
                      ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                      : "border-slate-700 bg-slate-800/90 text-slate-200 hover:bg-slate-800"
                  }`}
                >
                  {isMuted ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                  <span>{isMuted ? "Unmute" : "Mute"}</span>
                </button>

                <button
                  type="button"
                  onClick={handleEndCall}
                  className="inline-flex h-11 items-center gap-2 rounded-xl bg-rose-600 px-4 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-rose-500"
                >
                  <PhoneOff className="h-4 w-4" />
                  <span>End Call</span>
                </button>
              </>
            )}
          </div>

          <div className="flex min-w-[220px] flex-1 items-end gap-2 rounded-xl border border-slate-800 bg-[#060A13] p-1.5 focus-within:border-cyan-500/60">
            <textarea
              ref={textareaRef}
              rows={1}
              value={draftInput}
              onChange={(e) => onDraftChange(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Speak by starting a call, or type here in English, Tamil, Tanglish, or Hindi..."
              className="max-h-28 min-h-[34px] flex-1 resize-none bg-transparent px-2.5 py-1.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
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
        </div>
      </div>
    </div>
  );
}
