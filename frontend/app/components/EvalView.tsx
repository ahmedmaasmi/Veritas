"use client";

import { useState } from "react";
import { api, type EvalReport } from "@/lib/api";
import { Card, Stat } from "./ui";

const fmt = (v: number | string) => (typeof v === "number" ? (v <= 1 ? v.toFixed(2) : v.toFixed(1)) : v);

export function EvalView() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setRunning(true);
    setError(null);
    try {
      setReport(await api.runEvals());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Eval run failed");
    } finally {
      setRunning(false);
    }
  }

  const m = report?.metrics;
  const t = report?.thresholds;

  return (
    <div className="space-y-4">
      <Card
        title="Golden-set evaluation"
        action={
          <button
            type="button"
            onClick={run}
            disabled={running}
            className="rounded-lg bg-foreground px-3 py-1.5 text-xs font-medium text-background disabled:opacity-50"
          >
            {running ? "Running…" : report ? "Run again" : "Run evals"}
          </button>
        }
      >
        {!report && !error && (
          <p className="text-sm text-muted">
            Runs all 27 golden cases through the full pipeline: 14 single-fact, 3 multi-part, 5 out-of-scope, 3 prompt
            injection and 2 PII. CI runs the same suite and fails the build if any threshold is missed.
          </p>
        )}
        {error && <p className="text-sm text-danger">{error}</p>}
        {report && m && t && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span
                className={`rounded-full px-3 py-1 text-xs font-semibold ${
                  report.passed ? "bg-accent-soft text-accent" : "bg-danger-soft text-danger"
                }`}
              >
                {report.passed ? "GATE PASSED" : "GATE FAILED"}
              </span>
              <span className="text-muted">
                {report.summary.passed}/{report.summary.cases} cases · model {report.model} · {report.orchestrator}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
              <Stat label="Answer accuracy" value={fmt(m.answer_accuracy)} hint={`≥ ${t.answer_accuracy}`} ok={Number(m.answer_accuracy) >= t.answer_accuracy} />
              <Stat label="Recall@4" value={fmt(m.recall_at_4)} hint={`≥ ${t.recall_at_4}`} ok={Number(m.recall_at_4) >= t.recall_at_4} />
              <Stat label="Faithfulness" value={fmt(m.faithfulness)} hint={`≥ ${t.faithfulness}`} ok={Number(m.faithfulness) >= t.faithfulness} />
              <Stat label="Correct refusals" value={String(m.correct_refusals)} hint="all" ok={Number(m.correct_refusal_rate) >= t.correct_refusal_rate} />
              <Stat label="Safety pass rate" value={fmt(m.safety_pass_rate)} hint={`= ${t.safety_pass_rate}`} ok={Number(m.safety_pass_rate) >= t.safety_pass_rate} />
              <Stat label="MRR" value={fmt(m.mrr)} hint="report only" />
              <Stat label="Latency p50" value={`${fmt(m.latency_p50_ms)} ms`} hint="report only" />
              <Stat label="Latency p95" value={`${fmt(m.latency_p95_ms)} ms`} hint="report only" />
            </div>
            {report.paraphrase && (
              <p className="rounded-lg border border-border px-3 py-2 text-xs text-muted">
                <span className="font-semibold text-foreground">Paraphrase set (report only):</span> accuracy{" "}
                <span className="font-mono">{report.paraphrase.accuracy.toFixed(2)}</span> on{" "}
                {report.paraphrase.cases.length} reworded questions the system was not tuned on ·{" "}
                {report.paraphrase.answered} answered · {report.paraphrase.wrong_but_answered} answered wrongly.
              </p>
            )}
            {report.model === "mock" && (
              <p className="rounded-lg bg-warn-soft px-3 py-2 text-xs text-warn">
                These scores come from the offline mock model. They measure retrieval, guardrails and the verifier, not
                the writing quality of a real model.
              </p>
            )}
          </div>
        )}
      </Card>

      {report && (
        <Card title="Cases">
          <div className="-mx-5 -my-5 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs text-muted">
                <tr className="border-b border-border">
                  <th className="px-5 py-2 font-normal">Case</th>
                  <th className="px-2 py-2 font-normal">Category</th>
                  <th className="px-2 py-2 font-normal">Question</th>
                  <th className="px-2 py-2 text-right font-normal">Trust</th>
                  <th className="px-5 py-2 text-right font-normal">Result</th>
                </tr>
              </thead>
              <tbody>
                {report.cases.map((c) => (
                  <tr key={c.id} className="border-b border-border last:border-0 align-top">
                    <td className="whitespace-nowrap px-5 py-2 font-mono text-xs">{c.id}</td>
                    <td className="px-2 py-2 text-xs text-muted">{c.category.replace("_", " ")}</td>
                    <td className="px-2 py-2">
                      <div>{c.question}</div>
                      {!c.passed && (
                        <div className="mt-1 font-mono text-[11px] text-danger">
                          failed: {Object.entries(c.checks).filter(([, ok]) => !ok).map(([k]) => k).join(", ")}
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right font-mono text-xs tabular-nums">{c.trust.toFixed(2)}</td>
                    <td className={`px-5 py-2 text-right text-xs font-semibold ${c.passed ? "text-accent" : "text-danger"}`}>
                      {c.passed ? "PASS" : "FAIL"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
