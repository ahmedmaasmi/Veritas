"use client";

import type { AskResponse } from "@/lib/api";
import { Card } from "./ui";

export function TraceView({ result }: { result: AskResponse }) {
  const maxMs = Math.max(...result.trace.map((t) => t.ms), 0.001);
  const ret = result.retrieval;

  return (
    <Card title="Agent trace" action={<span className="font-mono text-xs text-muted">{result.id}</span>}>
      <div className="space-y-6">
        <ol className="relative space-y-2">
          {result.trace.map((step, i) => (
            <li key={i} className="grid grid-cols-[8.5rem_1fr_4.5rem] items-center gap-3 text-sm">
              <span className="flex items-center gap-2 font-mono text-xs">
                <span className="flex h-5 w-5 items-center justify-center rounded-full bg-surface-muted text-[10px] text-muted">
                  {i + 1}
                </span>
                {step.node}
              </span>
              <span className="min-w-0">
                <span className="block truncate text-xs text-muted">{step.note}</span>
                <span className="mt-1 block h-1 rounded-full bg-surface-muted">
                  <span
                    className="block h-1 rounded-full bg-accent/70"
                    style={{ width: `${Math.max(2, (step.ms / maxMs) * 100)}%` }}
                  />
                </span>
              </span>
              <span className="text-right font-mono text-xs tabular-nums text-muted">{step.ms.toFixed(2)} ms</span>
            </li>
          ))}
        </ol>

        {result.sub_questions.length > 0 && (
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">
              Planner · {result.sub_questions.length} sub-question{result.sub_questions.length > 1 ? "s" : ""}
            </h3>
            <ul className="space-y-1 text-sm">
              {result.sub_questions.map((q) => (
                <li key={q} className="rounded-md bg-surface-muted px-3 py-1.5">
                  {q}
                </li>
              ))}
            </ul>
          </div>
        )}

        {ret.chunks.length > 0 && (
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">
              Retriever · coverage {ret.coverage?.toFixed(2)} · confidence {ret.confidence?.toFixed(2)}
            </h3>
            <table className="w-full text-left text-xs">
              <thead className="text-muted">
                <tr>
                  <th className="py-1 font-normal">Rank</th>
                  <th className="py-1 font-normal">Chunk</th>
                  <th className="py-1 text-right font-normal">RRF</th>
                  <th className="py-1 text-right font-normal">Cosine</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                {ret.chunks.map((c) => (
                  <tr key={`${c.sub_question}-${c.chunk_id}`} className="border-t border-border">
                    <td className="py-1.5">{c.rank}</td>
                    <td className="py-1.5">{c.chunk_id}</td>
                    <td className="py-1.5 text-right tabular-nums">{c.score.toFixed(4)}</td>
                    <td className="py-1.5 text-right tabular-nums">{c.cosine.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {result.claims.length > 0 && (
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Verifier · claims checked</h3>
            <ul className="space-y-1.5 text-sm">
              {result.claims.map((c, i) => (
                <li key={i} className="flex gap-3 rounded-md border border-border px-3 py-2">
                  <span className={`mt-0.5 text-xs font-semibold ${c.supported ? "text-accent" : "text-danger"}`}>
                    {c.supported ? "✓" : "✗"}
                  </span>
                  <span className="min-w-0">
                    <span className="block">{c.sentence}</span>
                    <span className="block text-xs text-muted">
                      {c.reason} · word support {(c.word_support * 100).toFixed(0)}%
                    </span>
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </Card>
  );
}
