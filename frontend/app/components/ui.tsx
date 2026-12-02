import type { ReactNode } from "react";
import type { TrustLabel } from "@/lib/api";

export function Card({ title, action, children }: { title?: ReactNode; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-border bg-surface">
      {title && (
        <header className="flex items-center justify-between gap-3 border-b border-border px-5 py-3">
          <h2 className="text-sm font-semibold">{title}</h2>
          {action}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  );
}

const TRUST_STYLE: Record<TrustLabel, string> = {
  high: "bg-accent-soft text-accent",
  medium: "bg-warn-soft text-warn",
  low: "bg-danger-soft text-danger",
  abstained: "bg-surface-muted text-muted",
};

export function TrustBadge({ label, score }: { label: TrustLabel; score: number }) {
  return (
    <span className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ${TRUST_STYLE[label]}`}>
      <span className="uppercase tracking-wide">{label === "abstained" ? "Abstained" : `${label} trust`}</span>
      {label !== "abstained" && <span className="font-mono tabular-nums">{score.toFixed(2)}</span>}
    </span>
  );
}

function flagStyle(flag: string) {
  if (flag.startsWith("injection") || flag === "step_limit") return "border-danger/40 text-danger";
  if (flag.startsWith("pii") || flag.startsWith("output_pii") || flag.startsWith("retrieved")) return "border-warn/40 text-warn";
  return "border-border text-muted";
}

export function FlagChip({ flag }: { flag: string }) {
  return (
    <span className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${flagStyle(flag)}`}>{flag}</span>
  );
}

export function Stat({ label, value, hint, ok }: { label: string; value: string; hint?: string; ok?: boolean }) {
  return (
    <div className="rounded-lg border border-border bg-surface px-4 py-3">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 flex items-baseline gap-2">
        <span className="font-mono text-xl font-semibold tabular-nums">{value}</span>
        {ok !== undefined && (
          <span className={`text-xs ${ok ? "text-accent" : "text-danger"}`}>{ok ? "meets" : "below"} {hint}</span>
        )}
        {ok === undefined && hint && <span className="text-xs text-muted">{hint}</span>}
      </div>
    </div>
  );
}
