"use client";

interface Props {
  topK: number;
  recallK: number;
  onTopKChange: (v: number) => void;
  onRecallKChange: (v: number) => void;
}

export default function PipelineParams({
  topK,
  recallK,
  onTopKChange,
  onRecallKChange,
}: Props) {
  return (
    <div className="glass rounded-2xl p-5">
      <h3 className="mb-4 text-sm font-semibold text-[var(--color-text)]">
        Pipeline Parameters
      </h3>

      <div className="space-y-4">
        <div>
          <div className="flex items-center justify-between text-xs">
            <label className="text-[var(--color-text-secondary)]">Top K</label>
            <span className="font-mono font-medium text-[var(--color-accent)]">
              {topK}
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={50}
            value={topK}
            onChange={(e) => onTopKChange(Number(e.target.value))}
            className="mt-1.5 h-1.5 w-full appearance-none rounded-full bg-[var(--color-border)] accent-[var(--color-primary)]"
          />
        </div>

        <div>
          <div className="flex items-center justify-between text-xs">
            <label className="text-[var(--color-text-secondary)]">
              Recall K
            </label>
            <span className="font-mono font-medium text-[var(--color-accent)]">
              {recallK}
            </span>
          </div>
          <input
            type="range"
            min={10}
            max={200}
            step={10}
            value={recallK}
            onChange={(e) => onRecallKChange(Number(e.target.value))}
            className="mt-1.5 h-1.5 w-full appearance-none rounded-full bg-[var(--color-border)] accent-[var(--color-primary)]"
          />
        </div>
      </div>
    </div>
  );
}
