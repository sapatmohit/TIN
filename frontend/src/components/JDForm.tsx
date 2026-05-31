"use client";

const SAMPLE_JD = `Senior Software Engineer (Backend)

We are looking for a Senior Software Engineer to join our backend team.

Required Skills:
- Python, Node.js, TypeScript
- PostgreSQL, MongoDB, Redis
- Docker, Kubernetes, AWS
- REST APIs, GraphQL
- CI/CD pipelines

Preferred Skills:
- Machine learning experience
- Go programming language
- Kafka or similar message queues

Requirements:
- 5+ years of software engineering experience
- Senior level or above
- Remote-friendly
- Domain: Fintech

The ideal candidate is a strong backend engineer with experience building
distributed systems at scale.`;

interface Props {
  value: string;
  onChange: (val: string) => void;
}

export default function JDForm({ value, onChange }: Props) {
  return (
    <div className="glass rounded-2xl p-5">
      <div className="mb-3 flex items-center justify-between">
        <label className="text-sm font-semibold text-[var(--color-text)]">
          Job Description
        </label>
        <button
          onClick={() => onChange(SAMPLE_JD)}
          className="rounded-lg px-3 py-1.5 text-xs font-medium text-[var(--color-accent)] transition-colors hover:bg-[var(--color-primary)]/10"
        >
          Load Sample JD
        </button>
      </div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Paste job description here..."
        rows={10}
        className="input-field resize-y font-mono text-xs leading-relaxed"
      />
      <div className="mt-2 text-xs text-[var(--color-text-muted)]">
        {value.length > 0
          ? `${value.length} chars`
          : "Enter a job description to begin"}
      </div>
    </div>
  );
}
