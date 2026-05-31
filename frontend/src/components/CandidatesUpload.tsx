"use client";

import { useCallback, useRef } from "react";
import type { CandidateProfile } from "@/lib/types";

interface Props {
  value: string;
  onChange: (json: string) => void;
  onParsed: (candidates: CandidateProfile[] | null) => void;
}

export default function CandidatesUpload({ value, onChange, onParsed }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);

  const loadSample = useCallback(async () => {
    try {
      const resp = await fetch("/sample-candidates.json");
      const data = await resp.json();
      const json = JSON.stringify(data, null, 2);
      onChange(json);
      onParsed(data);
    } catch {
      onChange("");
      onParsed(null);
    }
  }, [onChange, onParsed]);

  const handleFile = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        const text = reader.result as string;
        onChange(text);
        try {
          onParsed(JSON.parse(text));
        } catch {
          onParsed(null);
        }
      };
      reader.readAsText(file);
    },
    [onChange, onParsed]
  );

  const handlePasteChange = useCallback(
    (e: React.ChangeEvent<HTMLTextAreaElement>) => {
      const text = e.target.value;
      onChange(text);
      try {
        const parsed = JSON.parse(text);
        onParsed(Array.isArray(parsed) ? parsed : null);
      } catch {
        onParsed(null);
      }
    },
    [onChange, onParsed]
  );

  return (
    <div className="glass rounded-2xl p-5">
      <div className="mb-3 flex items-center justify-between">
        <label className="text-sm font-semibold text-[var(--color-text)]">
          Candidates
        </label>
        <div className="flex gap-2">
          <button
            onClick={loadSample}
            className="rounded-lg px-3 py-1.5 text-xs font-medium text-[var(--color-accent)] transition-colors hover:bg-[var(--color-primary)]/10"
          >
            Load Sample
          </button>
          <button
            onClick={() => fileRef.current?.click()}
            className="rounded-lg px-3 py-1.5 text-xs font-medium text-[var(--color-text-secondary)] transition-colors hover:bg-[var(--color-surface-hover)]"
          >
            Upload JSON
          </button>
        </div>
      </div>
      <input
        ref={fileRef}
        type="file"
        accept=".json"
        onChange={handleFile}
        className="hidden"
      />
      <textarea
        value={value}
        onChange={handlePasteChange}
        placeholder='[{"id": "C1", "name": "...", "skills": ["..."], ...}]'
        rows={10}
        className="input-field resize-y font-mono text-xs leading-relaxed"
      />
      <div className="mt-2 text-xs text-[var(--color-text-muted)]">
        Paste JSON or upload a file. Must be an array of candidate objects.
      </div>
    </div>
  );
}
