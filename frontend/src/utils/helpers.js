/**
 * Shared formatting, clipboard, and browser voice-capability helpers
 * for the REX_VoiceAgent Browser Voice Calling console.
 */

const STORAGE_KEY_VOICE_SETTINGS = "rex_browser_voice_settings";

export const VOICE_PROFILES = [
  { id: "female", label: "Female", description: "Warm clear tone" },
  { id: "male", label: "Male", description: "Steady deeper tone" },
  { id: "baby", label: "Baby", description: "Light playful tone" },
];

const VALID_VOICE_PROFILES = new Set(VOICE_PROFILES.map((p) => p.id));

export const DEFAULT_VOICE_SETTINGS = {
  autoSpeakReplies: true,
  voiceProfile: "female",
  speechRate: 1.0,
  englishVoiceURI: "",
  tamilVoiceURI: "",
  hindiVoiceURI: "",
};

export function formatTimestamp(date = new Date()) {
  return new Intl.DateTimeFormat("en-US", {
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

export function formatCallDuration(totalSeconds = 0) {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

export async function copyToClipboard(text) {
  if (!navigator?.clipboard?.writeText) {
    return false;
  }
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function getSpeechRecognitionConstructor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

export function isSpeechSynthesisSupported() {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance !== "undefined"
  );
}

export function loadVoiceSettings() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY_VOICE_SETTINGS);
    if (!raw) return { ...DEFAULT_VOICE_SETTINGS };
    const parsed = JSON.parse(raw);
    const profile = VALID_VOICE_PROFILES.has(parsed.voiceProfile)
      ? parsed.voiceProfile
      : DEFAULT_VOICE_SETTINGS.voiceProfile;
    return {
      ...DEFAULT_VOICE_SETTINGS,
      ...parsed,
      voiceProfile: profile,
      speechRate:
        typeof parsed.speechRate === "number"
          ? Math.min(1.5, Math.max(0.7, parsed.speechRate))
          : DEFAULT_VOICE_SETTINGS.speechRate,
    };
  } catch {
    return { ...DEFAULT_VOICE_SETTINGS };
  }
}

export function saveVoiceSettings(nextSettings) {
  const merged = {
    ...DEFAULT_VOICE_SETTINGS,
    ...nextSettings,
  };
  if (!VALID_VOICE_PROFILES.has(merged.voiceProfile)) {
    merged.voiceProfile = DEFAULT_VOICE_SETTINGS.voiceProfile;
  }
  try {
    window.localStorage.setItem(STORAGE_KEY_VOICE_SETTINGS, JSON.stringify(merged));
  } catch {
    // Ignore storage errors
  }
  return merged;
}

/**
 * Normalize speech text across English, Tamil, Tanglish, and Hindi scripts
 * for echo detection and duplicate transcript filtering.
 */
export function normalizeSpeechText(text = "") {
  return String(text)
    .normalize("NFC")
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Determine whether a SpeechRecognition candidate is likely speaker echo from
 * REX's own TTS playback (or within a short post-TTS acoustic tail window).
 */
export function isLikelySelfEcho(
  candidateText,
  spokenText,
  { isSpeaking = false, lastSpeechEndedAt = 0, now = Date.now(), echoTailMs = 700 } = {}
) {
  const withinEchoWindow = isSpeaking || (lastSpeechEndedAt > 0 && now - lastSpeechEndedAt <= echoTailMs);
  if (!withinEchoWindow) {
    return false;
  }

  const candidate = normalizeSpeechText(candidateText);
  const spoken = normalizeSpeechText(spokenText);
  if (!candidate || !spoken) {
    return false;
  }

  if (candidate.length >= 3 && spoken.includes(candidate)) {
    return true;
  }

  const candidateWords = candidate.split(" ").filter(Boolean);
  const spokenWordSet = new Set(spoken.split(" ").filter(Boolean));
  if (candidateWords.length === 0) {
    return false;
  }

  if (candidateWords.length === 1) {
    return candidateWords[0].length >= 4 && spokenWordSet.has(candidateWords[0]);
  }

  const matchedCount = candidateWords.filter((word) => spokenWordSet.has(word)).length;
  return matchedCount / candidateWords.length >= 0.65;
}

/**
 * Decide whether incoming speech (interim or final) should trigger barge-in
 * interruption of active AI TTS or an in-flight backend request.
 */
export function evaluateBargeIn({
  candidateText,
  isSpeaking = false,
  isProcessing = false,
  spokenText = "",
  lastSpeechEndedAt = 0,
  speechStartedAt = 0,
  now = Date.now(),
} = {}) {
  const trimmed = String(candidateText || "").trim();
  if (trimmed.length < 2) {
    return { shouldInterrupt: false, reason: "too_short" };
  }

  if (!isSpeaking && !isProcessing) {
    return { shouldInterrupt: false, reason: "not_interruptible" };
  }

  // Ignore brief initial transient acoustic clicks in the first 250ms of TTS start
  if (isSpeaking && speechStartedAt > 0 && now - speechStartedAt < 250 && trimmed.length < 5) {
    return { shouldInterrupt: false, reason: "echo" };
  }

  if (isLikelySelfEcho(trimmed, spokenText, { isSpeaking, lastSpeechEndedAt, now })) {
    return { shouldInterrupt: false, reason: "echo" };
  }

  return { shouldInterrupt: true, reason: "barge_in" };
}

/**
 * Guard against duplicate final transcripts emitted by browser SpeechRecognition.
 */
export function isDuplicateVoiceUtterance(
  text,
  lastSubmitted,
  windowMs = 1800,
  now = Date.now()
) {
  if (!lastSubmitted || !lastSubmitted.text) return false;
  const normalized = normalizeSpeechText(text);
  const previous = normalizeSpeechText(lastSubmitted.text);
  if (!normalized || normalized !== previous) return false;
  return now - (lastSubmitted.time || 0) <= windowMs;
}

const TANGLISH_CUE_WORDS = new Set([
  "vanakkam", "vanakam", "nandri", "nanri", "enna", "epdi", "eppadi", "eppo",
  "eppothu", "enga", "engae", "inga", "inge", "anga", "ange", "yaar", "yaaru",
  "ethu", "edhu", "idhu", "ithu", "naan", "neenga", "namma", "enaku", "enakku",
  "ungaluku", "ungalukku", "ennoda", "ungaloda", "unga", "illa", "illai", "aama",
  "sari", "seri", "romba", "konjam", "venum", "vendum", "venuma", "iruku",
  "irukku", "iruka", "irukka", "irukinga", "irukkinga", "irukum", "irukuma",
  "pannu", "pannunga", "panunga", "panren", "panrathu", "pannalama", "panlam",
  "sollu", "sollunga", "solunga", "solringa", "kudunga", "kodunga", "pesunga",
  "theriyum", "theriyala", "teriyum", "teriyuma", "teriyala", "aagala", "varala",
  "varla", "pathi", "pathina", "pannanga", "niruvanam", "sevai", "sevaigal",
  "mugavari", "velai", "thittam", "evlo", "evvalavu", "ethana", "nanba", "vaanga",
  "ponga", "thaan", "dhaan", "innum", "ippo", "appo", "apram", "thevai",
  "matrum", "illana", "ungaluku", "kooda", "aachu", "pannirukanga",
  "mudichirukkom", "pannikalam", "pottudunga", "irukke", "vishayam",
  "thayangaama", "ellame", "therinjukanum", "pannirukkom", "solliren",
  "kekkanuma", "kekkuringala", "pannittu", "panlaam", "irukkom",
  "kudukkuraanga", "tharom", "paathukalam", "kelvi", "kelunga", "varradhukku",
]);

const NEUTRAL_DOMAIN_WORDS = new Set([
  "i", "net", "inet", "rex", "ceo", "md", "vp", "ai", "ml", "ui", "ux",
  "iso", "hq", "corpzee", "inetcsc", "cctv", "sd", "wan", "iot", "api",
  "csc", "sbi", "npci", "uidai", "eci", "chennai", "bangalore", "trichy",
  "kannur", "sultanpur", "chitrakoot", "arumbakkam", "tamil", "india",
  "gajapathy", "chakaravarthy", "prabakar", "ok", "okay", "hi", "hello",
]);

const TANGLISH_PHRASE_PATTERNS = [
  /\ben\s+(?:order|parcel|package|refund|panam|kaasu|product|item|delivery|status)\b/i,
  /\b(?:order|cancel|help|track|check|return|refund|delivery)\s+panna\b/i,
  /\b(?:late|delay|damage)\s+(?:aaguthu|aagala|aachu|aayiduchu|irukku|iruku)\b/i,
  /\bunga\s+(?:order|service|support|team|delivery|office|company)\b/i,
  /\b(?!(?:a|de|o)-la\b)[a-z]{3,}-(?:la|ku|oda|nu|kitta)\b/i,
];

const HINDI_CUE_WORDS = new Set([
  "namaste", "namaskar", "aap", "aapka", "aapki", "aapke", "apka", "apki",
  "apna", "apni", "tumhara", "tumhari", "hamara", "hamari", "hamare",
  "humara", "humari", "mera", "meri", "mere", "tera", "teri",
  "kya", "kaun", "kahan", "kaha", "kahaan", "kidhar", "kaise", "kaisa",
  "kaisi", "kab", "kyu", "kyon", "kyunki", "kitna", "kitne", "kitni",
  "kisko", "kiske", "hai", "hain", "hoon", "nahi", "nahin", "haan",
  "batao", "bataiye", "bataye", "bataen", "naam", "karo", "kijiye",
  "karein", "karna", "karke", "chahiye", "milega", "milti", "milta",
  "sakta", "sakti", "sakte", "samjhao", "samjhaiye", "iska", "iski",
  "iske", "unka", "unki", "unke", "yahan", "wahan", "seva", "sevayein",
  "sevaen", "suvidha", "jankari", "jaankari", "sampark", "pata",
  "karyalaya", "mukhyalay", "naukri", "bharti", "vetan", "shukriya",
  "dhanyavaad", "dhanyawad", "alvida", "madad", "sahayata", "dijiye",
  "boliye", "sunao", "baare", "mein", "aur", "bhi", "pehle", "abhi",
  "bahut", "accha", "achha", "theek", "bilkul", "zaroor",
]);

const HINDI_PHRASE_PATTERNS = [
  /\b(?:aap|aapka|tum|mera|company|office|inet|i-net|iska|unka)\s+(?:ka|ki|ke|ko|se|mein|par|baare)\b/i,
  /\b(?:kya|kaun|kaha|kahan|kidhar|kaise|kitna)\s+(?:hai|hain|ho)\b/i,
  /\bna+m+\s+kya+h?\b/i,
  /\ba+p+\s+ka+\b/i,
];

function matchesCueSet(word, cueSet) {
  if (cueSet.has(word)) return true;
  const two = word.replace(/([a-z])\1{2,}/g, "$1$1");
  const one = word.replace(/([a-z])\1+$/g, "$1");
  const collapsed = word.replace(/([a-z])\1{2,}/g, "$1");
  return cueSet.has(two) || cueSet.has(one) || cueSet.has(collapsed);
}

const EXPLICIT_LANGUAGE_SWITCH_PATTERN =
  /(?:^|\b)(?:speak|talk|reply|answer|chat|write)\s+(?:with\s+me\s+|to\s+me\s+)?in\s+(hindi|tamil|tanglish|english)\b|(?:^|\b)(hindi|tamil|tanglish)\s+(?:mein|me)\s+(?:baat|bolo|batao|reply)\b|(?:^|\b)(hindi|tamil)\s+(?:aati\s+hai|aata\s+hai|pesu|pesunga|pesuviya)\b|हिंदी\s+में\s+(?:बात|बोलो|बताओ)|தமிழில்\s+(?:பேசு|சொல்லு)/i;

/**
 * Detect dominant language ('tamil', 'hindi', 'tanglish', or 'english') directly
 * from the actual transcribed or typed user message rather than UI locale defaults.
 */
export function detectTranscriptLanguage(text = "") {
  const input = String(text || "").trim();
  if (!input) return "english";

  const explicitReq = input.match(EXPLICIT_LANGUAGE_SWITCH_PATTERN);
  if (explicitReq) {
    const matched = explicitReq.slice(1).find(Boolean);
    if (matched) return matched.toLowerCase();
    if (input.includes("हिंदी")) return "hindi";
    if (input.includes("தமிழ்")) return "tamil";
  }

  const tamilWords = input.match(/[\u0B80-\u0BFF]+/g) || [];
  const hindiWords = input.match(/[\u0900-\u097F]+/g) || [];
  const latinWords = (input.match(/[a-zA-Z]+/g) || []).map((w) => w.toLowerCase());

  const tanglishHits =
    latinWords.filter((w) => matchesCueSet(w, TANGLISH_CUE_WORDS)).length +
    TANGLISH_PHRASE_PATTERNS.filter((re) => re.test(input)).length;

  const hindiLatinHits =
    latinWords.filter((w) => matchesCueSet(w, HINDI_CUE_WORDS)).length +
    HINDI_PHRASE_PATTERNS.filter((re) => re.test(input)).length;

  const englishProseHits = latinWords.filter(
    (w) =>
      w.length > 1 &&
      !matchesCueSet(w, TANGLISH_CUE_WORDS) &&
      !matchesCueSet(w, HINDI_CUE_WORDS) &&
      !NEUTRAL_DOMAIN_WORDS.has(w)
  ).length;

  const taCount = tamilWords.length;
  const hiCount = hindiWords.length;

  if (taCount > 0 || hiCount > 0) {
    if (taCount >= hiCount && taCount > 0) {
      if ((taCount === 1 && englishProseHits >= 4) || (englishProseHits >= taCount * 4 && englishProseHits >= 6)) {
        return "english";
      }
      return "tamil";
    }
    if ((hiCount === 1 && englishProseHits >= 4) || (englishProseHits >= hiCount * 4 && englishProseHits >= 6)) {
      return "english";
    }
    return "hindi";
  }

  if (hindiLatinHits > tanglishHits && (hindiLatinHits >= 2 || (hindiLatinHits === 1 && englishProseHits <= 4))) {
    return "hindi";
  }

  if (tanglishHits >= 2 || (tanglishHits === 1 && englishProseHits <= 5)) {
    return "tanglish";
  }

  return "english";
}

const FEMALE_VOICE_HINTS =
  /\b(female|zira|heera|kalpana|neerja|swara|pallavi|aria|jenny|samantha|susan|hazel|sara|karen|veena|lekha|meera|aditi|raveena|shreya|priya|anjali|kavya|woman|girl|natural)\b/i;
const MALE_VOICE_HINTS =
  /\b(male|david|mark|ravi|hemant|prabhat|madhur|valluvar|george|daniel|alex|ryan|guy|thomas|arjun|karthik|suresh|man|boy)\b/i;
const BABY_VOICE_HINTS = /\b(baby|child|kid|junior)\b/i;

function pickVoiceByProfile(voices, langPrefix, profile, preferredURI) {
  if (!Array.isArray(voices) || voices.length === 0) return null;

  if (preferredURI) {
    const exact = voices.find((v) => v.voiceURI === preferredURI);
    if (exact) return exact;
  }

  const langMatches = voices.filter((v) =>
    String(v.lang || "").toLowerCase().startsWith(langPrefix)
  );
  const pool = langMatches.length > 0 ? langMatches : voices;

  if (profile === "male") {
    return pool.find((v) => MALE_VOICE_HINTS.test(v.name || "")) || pool[0];
  }
  if (profile === "baby") {
    return (
      pool.find((v) => BABY_VOICE_HINTS.test(v.name || "")) ||
      pool.find((v) => FEMALE_VOICE_HINTS.test(v.name || "")) ||
      pool[0]
    );
  }
  return pool.find((v) => FEMALE_VOICE_HINTS.test(v.name || "")) || pool[0];
}

/**
 * Configure a SpeechSynthesisUtterance with language matching and the selected
 * Female, Male, or Baby voice persona.
 */
export function configureUtteranceVoice(
  utterance,
  { detectedLanguage = "english", voiceSettings = DEFAULT_VOICE_SETTINGS, availableVoices = [] } = {}
) {
  const isTamil = detectedLanguage === "tamil";
  const isHindi = detectedLanguage === "hindi";
  const langTag = isTamil ? "ta-IN" : isHindi ? "hi-IN" : "en-IN";
  const prefix = isTamil ? "ta" : isHindi ? "hi" : "en";
  const profile = VALID_VOICE_PROFILES.has(voiceSettings?.voiceProfile)
    ? voiceSettings.voiceProfile
    : "female";
  const baseRate = Number(voiceSettings?.speechRate) || 1.0;

  const preferredURI = isTamil
    ? voiceSettings?.tamilVoiceURI
    : isHindi
      ? voiceSettings?.hindiVoiceURI
      : voiceSettings?.englishVoiceURI;

  const chosenVoice = pickVoiceByProfile(availableVoices, prefix, profile, preferredURI);
  utterance.lang = langTag;
  if (chosenVoice) {
    utterance.voice = chosenVoice;
  }

  const voiceName = chosenVoice?.name || "";
  if (profile === "male") {
    const looksMale = MALE_VOICE_HINTS.test(voiceName);
    utterance.pitch = looksMale ? 0.92 : 0.72;
    utterance.rate = Math.max(0.7, Math.min(1.5, baseRate * 0.96));
  } else if (profile === "baby") {
    utterance.pitch = BABY_VOICE_HINTS.test(voiceName) ? 1.35 : 1.75;
    utterance.rate = Math.max(0.7, Math.min(1.5, baseRate * 1.12));
  } else {
    const looksFemale = FEMALE_VOICE_HINTS.test(voiceName);
    utterance.pitch = looksFemale ? 1.08 : 1.18;
    utterance.rate = Math.max(0.7, Math.min(1.5, baseRate));
  }

  return utterance;
}

const ADAPTER_LABELS = {
  local_qwen: "Local Qwen",
  local_ai: "Local Qwen",
  qwen: "Local Qwen",
  colab: "Google Colab",
  google_colab: "Google Colab",
  kaggle: "Kaggle Notebook",
  kaggle_notebook: "Kaggle Notebook",
  ollama: "Ollama",
  openai_compat: "OpenAI-Compatible API",
  mock: "Offline Mock",
};

export function formatAdapterLabel(provider = "") {
  const key = String(provider || "").trim().toLowerCase();
  return ADAPTER_LABELS[key] || (provider ? String(provider) : "AI Service");
}

