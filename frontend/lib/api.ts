// Types mirror backend/app/schemas.py.

export type TrustLabel = "high" | "medium" | "low" | "abstained";

export interface Citation {
  marker: number;
  doc_id: string;
  title: string;
  section: string;
  chunk_id: string;
  passage: string;
}

export interface Claim {
  sentence: string;
  citations: number[];
  supported: boolean;
  word_support: number;
  missing_numbers: string[];
  reason: string;
}

export interface TraceStep {
  node: string;
  ms: number;
  note?: string | null;
}

export interface RetrievedChunk {
  sub_question: string;
  rank: number;
  chunk_id: string;
  doc_id: string;
  score: number;
  cosine: number;
}

export interface AskResponse {
  id: string;
  question: string;
  answer: string;
  status: "answered" | "refused";
  refusal_reason: string | null;
  citations: Citation[];
  trust: { score: number; label: TrustLabel; faithfulness: number | null };
  flags: string[];
  verdict: "pass" | "retry" | "partial" | "fail" | null;
  revisions: number;
  sub_questions: string[];
  retrieval: { coverage: number | null; confidence: number | null; chunks: RetrievedChunk[] };
  claims: Claim[];
  trace: TraceStep[];
  usage: { input_tokens: number; output_tokens: number; llm_calls: number; latency_ms: number; model: string };
}

export interface Health {
  status: "ok";
  model: string;
  orchestrator: string;
  chunks: number;
  documents: number;
}

export interface DocumentInfo {
  doc_id: string;
  title: string;
  sections: string[];
}

export interface EvalCase {
  id: string;
  category: string;
  question: string;
  passed: boolean;
  checks: Record<string, boolean>;
  status: string;
  answer: string;
  trust: number;
  trust_label: TrustLabel;
  latency_ms: number;
}

export interface EvalReport {
  passed: boolean;
  generated_at: string;
  model: string;
  orchestrator: string;
  summary: {
    cases: number;
    passed: number;
    categories: Record<string, { passed: number; total: number }>;
    failed_metrics: Record<string, { value: number; threshold: number }>;
  };
  thresholds: Record<string, number>;
  metrics: Record<string, number | string>;
  cases: EvalCase[];
  paraphrase?: { note: string; accuracy: number; answered: number; wrong_but_answered: number; cases: EvalCase[] };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api/${path}`, {
    ...init,
    headers: { "content-type": "application/json", ...init?.headers },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* keep default */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  ask: (question: string) => request<AskResponse>("ask", { method: "POST", body: JSON.stringify({ question }) }),
  health: () => request<Health>("health"),
  documents: () => request<DocumentInfo[]>("documents"),
  runEvals: () => request<EvalReport>("evals/run", { method: "POST" }),
};
