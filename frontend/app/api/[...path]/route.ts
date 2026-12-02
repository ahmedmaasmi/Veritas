// Proxies /api/* to the FastAPI service. API_URL is read at request time, so the same
// image works locally (http://localhost:8000) and in docker compose (http://api:8000).
import type { NextRequest } from "next/server";

const ALLOWED = new Set(["ask", "health", "documents", "evals/run", "metrics"]);

async function proxy(request: NextRequest, ctx: RouteContext<"/api/[...path]">) {
  const { path } = await ctx.params;
  const target = path.join("/");
  if (!ALLOWED.has(target)) {
    return Response.json({ detail: "Not found" }, { status: 404 });
  }
  const base = process.env.API_URL ?? "http://localhost:8000";
  try {
    const upstream = await fetch(`${base}/${target}`, {
      method: request.method,
      headers: { "content-type": "application/json" },
      body: request.method === "POST" ? await request.text() : undefined,
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ detail: "The Veritas API is not reachable." }, { status: 502 });
  }
}

export { proxy as GET, proxy as POST };
