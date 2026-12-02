import React from "react";

const LANGUAGE_STYLES = {
  english: "bg-blue-500/12 text-blue-300 border-blue-500/25",
  tamil: "bg-violet-500/12 text-violet-300 border-violet-500/25",
  tanglish: "bg-cyan-500/12 text-cyan-300 border-cyan-500/25",
  hindi: "bg-amber-500/12 text-amber-300 border-amber-500/25",
};

const LANGUAGE_LABELS = {
  english: "English",
  tamil: "Tamil",
  tanglish: "Tanglish",
  hindi: "Hindi",
};

export function LanguageBadge({ language, className = "" }) {
  const key = (language || "english").toLowerCase();
  const style = LANGUAGE_STYLES[key] || "bg-slate-800 text-slate-300 border-slate-700";
  const label = LANGUAGE_LABELS[key] || language;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${style} ${className}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-80" />
      {label}
    </span>
  );
}

