"use client";

import { useState } from "react";
import type { AskResponse } from "@/lib/api";
import { Card, FlagChip, TrustBadge } from "./ui";

const REASON_LABEL: Record<string, string> = {
  blocked: "Blocked by the input guard",
  invalid_input: "Invalid question",
  out_of_scope: "Not covered by the knowledge base",
  unverifiable: "Answer could not be verified",
  model_error: "Model error",
};

function AnswerText({ text, active, onCite }: { text: string; active: number | null; onCite: (n: number) => void }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="text-[15px] leading-7">
      {parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        if (!m) return <span key={i}>{part}</span>;
        const n = Number(m[1]);
        return (
          <button
            key={i}
            type="button"
            onClick={() => onCite(n)}
            className={`mx-0.5 inline-flex h-5 min-w-5 -translate-y-1 items-center justify-center rounded px-1 font-mono text-[11px] font-semibold transition-colors ${
              active === n ? "bg-accent text-surface" : "bg-accent-soft text-accent hover:bg-accent hover:text-surface"
            }`}
            aria-label={`Show source ${n}`}
          >
            {n}
          </button>
        );
      })}
    </p>
  );
}

export function AnswerView({ result }: { result: AskResponse }) {
  const [active, setActive] = useState<number | null>(result.citations[0]?.marker ?? null);
  const refused = result.status === "refused";

  return (
    <Card
      title={refused ? REASON_LABEL[result.refusal_reason ?? ""] ?? "Refused" : "Answer"}
      action={<TrustBadge label={result.trust.label} score={result.trust.score} />}
    >
      <div className="space-y-5">
        {refused ? (
          <p className="text-[15px] leading-7 text-muted">{result.answer}</p>
        ) : (
          <AnswerText text={result.answer} active={active} onCite={setActive} />
        )}

        {result.flags.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {result.flags.map((f) => (
              <FlagChip key={f} flag={f} />
            ))}
          </div>
        )}

        {result.citations.length > 0 && (
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Sources</h3>
            <ol className="space-y-2">
              {result.citations.map((c) => (
                <li key={c.marker}>
                  <button
                    type="button"
                    onClick={() => setActive(c.marker)}
                    className={`w-full rounded-lg border px-4 py-3 text-left transition-colors ${
                      active === c.marker ? "border-accent bg-accent-soft/50" : "border-border hover:bg-surface-muted"
                    }`}
                  >
                    <div className="flex items-center gap-2 text-sm">
                      <span className="font-mono text-xs font-semibold text-accent">[{c.marker}]</span>
                      <span className="font-medium">{c.title}</span>
                      <span className="text-muted">· {c.section}</span>
                    </div>
                    {active === c.marker && <p className="mt-2 text-sm leading-6 text-muted">{c.passage}</p>}
                  </button>
                </li>
              ))}
            </ol>
          </div>
        )}

        <dl className="grid grid-cols-2 gap-x-6 gap-y-1 border-t border-border pt-4 text-xs text-muted sm:grid-cols-4">
          <div>
            <dt>Latency</dt>
            <dd className="font-mono text-foreground">{result.usage.latency_ms.toFixed(1)} ms</dd>
          </div>
          <div>
            <dt>Tokens in / out</dt>
            <dd className="font-mono text-foreground">
              {result.usage.input_tokens} / {result.usage.output_tokens}
            </dd>
          </div>
          <div>
            <dt>Model calls</dt>
            <dd className="font-mono text-foreground">{result.usage.llm_calls}</dd>
          </div>
          <div>
            <dt>Verifier</dt>
            <dd className="font-mono text-foreground">
              {result.verdict ?? "—"}
              {result.revisions > 0 && ` · ${result.revisions} rewrite${result.revisions > 1 ? "s" : ""}`}
            </dd>
          </div>
        </dl>
      </div>
    </Card>
  );
}
